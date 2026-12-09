"""Protocol-neutral generation core.

The narrow interface every wire protocol (OpenAI chat, Anthropic messages, OpenAI
Responses) sits on. A protocol adapter converts its request into a ``GenSpec``
(messages + sampling + tools), submits it, and formats the resulting semantic
events (``GenEvent``) / ``GenResult`` into its own wire shape. This mirrors vLLM's
split of per-request ``to_sampling_params`` + shared preprocess + a neutral
``SamplingParams`` — no wire request type reaches the engine path.

This module is imported by ``openai_api`` / ``anthropic_api`` / ``responses_api``;
it depends on none of them.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, replace
from typing import Any

from freetoken.core import SamplingParams
from freetoken.env import ENV
from freetoken.message import TokenizeMsg, UserReply
from freetoken.mm.media import (
    collect_image_refs,
    fetch_image_bytes,
    image_reject_reason,
)
from freetoken.tokenizer.inline_system import InlineSystemError
from freetoken.tokenizer.tokenize import join_system_contents

from . import request_ring

try:
    # Chat templates render through jinja2 (a transformers dependency): a TemplateError means
    # the template rejected the specific conversation (bad role ordering, an unmatched
    # tool_result, an explicit raise_exception) — an input-driven, client-classifiable failure.
    from jinja2 import TemplateError as _TemplateError
except Exception:  # pragma: no cover — jinja2 always ships with transformers
    _TemplateError = ()

from .function_call_parser import TOOLS_TAG_LIST, FunctionCallParser, ToolCallItem
from .reasoning_parser import (
    DSV4_SPECIAL_TOKENS,
    ReasoningParser,
    build_reasoning_parser,
    strip_special_tokens,
)

#: ``UserReply.error_code`` of the replies that end in-flight requests after a backend worker death.
BACKEND_FAILED = "backend_failed"


class GenerationError(ValueError):
    """A request failed before producing output (surfaced via ``UserReply.error`` — e.g. a
    chat template the tokenizer cannot render, or a prompt that exceeds the KV budget). Each
    adapter turns this into its own wire-level error instead of hanging on a reply that never
    arrives. ``code`` carries the stable class (``UserReply.error_code``) when the failure has
    one, so an adapter can emit it as OpenAI's error ``code`` and clients need not parse prose.

    Subclasses ValueError so every adapter's invalid-request handler maps it to a 400."""

    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.code = code

    @property
    def server_fault(self) -> bool:
        return self.code == BACKEND_FAILED


class SamplingParamError(ValueError):
    """Invalid sampling parameter carrying the offending OpenAI wire ``param`` name."""

    def __init__(self, message: str, param: str | None = None):
        super().__init__(message)
        self.param = param


INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1


# --------------------------------------------------------------------------- #
# Protocol-neutral generation events.
#
# generate_events() / generate_full() yield these instead of OpenAI wire chunks.
# The OpenAI, Anthropic, and Responses streamers are thin formatters over them,
# so generation/parsing logic lives in exactly one place and no adapter has to
# re-parse a serialized OpenAI stream.
# --------------------------------------------------------------------------- #
@dataclass
class PromptAdmitted:
    """The scheduler admitted the prompt: its token count and prefix-cache hit are known
    before any output. Sent once, ahead of the first delta, so a protocol that reports
    input usage up front (Anthropic's message_start) need not wait for GenDone."""

    prompt_tokens: int
    cached_tokens: int = 0


@dataclass
class ReasoningDelta:
    text: str
    logprobs: list[dict[str, Any]] | None = None


@dataclass
class ContentDelta:
    text: str
    logprobs: list[dict[str, Any]] | None = None


@dataclass
class ToolCallStart:
    """A tool call opened mid-stream: its name is known, arguments follow as
    ToolCallArgsDelta fragments, and the matching ToolCallsDelta closes it with the
    authoritative final arguments. tool_index is the output ordinal (0, 1, ...).
    args_prefix_stable tells adapters whether the fragments are safe to forward to
    clients that concatenate them (else: send full args once at close)."""

    tool_index: int
    name: str | None
    args_prefix_stable: bool = True


@dataclass
class ToolCallArgsDelta:
    """An incremental fragment of the open call's arguments JSON. Fragments always
    concatenate to a prefix of the final arguments (detectors skip non-prefix
    diffs), so adapters may stream them and top up the remainder at close."""

    tool_index: int
    fragment: str


@dataclass
class ToolCallsDelta:
    """Complete call(s). On the streaming path this closes a ToolCallStart-opened
    call (same tool_index) carrying the final arguments; on the buffered fallback
    path it arrives standalone, without a preceding start/args events."""

    calls: list[ToolCallItem]


@dataclass
class GenDone:
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    matched_stop: str | None = None
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    timings: dict[str, Any] | None = None
    logprobs: list[dict[str, Any]] | None = None


GenEvent = (
    PromptAdmitted
    | ReasoningDelta
    | ContentDelta
    | ToolCallStart
    | ToolCallArgsDelta
    | ToolCallsDelta
    | GenDone
)


@dataclass
class GenUsage:
    """Token counts of a streaming generation so far. generate_events() updates it from each engine reply before it yields that reply's events. `timings` carries that reply's raw scheduler snapshot (the terminal one on requests that did not ask for per-token timings); streamers attach it per chunk only for requests that did."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    timings: dict[str, Any] | None = None


@dataclass
class GenResult:
    reasoning: str
    content: str
    tool_calls: list[ToolCallItem]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    matched_stop: str | None = None
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    timings: dict[str, Any] | None = None
    logprobs: list[dict[str, Any]] | None = None


def timings_block(state: Any, timings: dict[str, Any] | None) -> dict[str, Any] | None:
    """llama.cpp's per-request timings object (server_slot_stats::to_json, b10408+) as
    frontends like llama-swap read it, plus queue_ms as a FreeToken extension. The spans
    and counts are measured in the scheduler (ReqStats) and arrive on the terminal ack
    (on every ack of a timings_per_token request):
    queue_ms covers waiting-queue admission to the first prefill chunk, prompt_ms the
    first chunk to the first sampled token on the host, predicted_ms the first to the
    last committed token. prompt_n counts only the evaluated tokens and the decode rates
    divide by predicted_n - 1 steps (the first token rides the last prompt batch),
    matching llama.cpp's arithmetic. Values are not rounded. Off unless
    --enable-timings-report: usage.prompt_tokens - prompt_n would otherwise still
    reveal the prefix-cache hit that --enable-cache-report hides."""
    if timings is None:
        return None
    config = getattr(state, "config", None) if state is not None else None
    if not getattr(config, "enable_timings_report", False):
        return None
    prompt_n = timings["prompt_n"]
    predicted_n = timings["predicted_n"]
    prompt_ms = timings["prompt_ms"]
    predicted_ms = timings["predicted_ms"]
    gen_steps = max(predicted_n - 1, 0)
    block: dict[str, Any] = {
        "cache_n": timings["cache_n"],
        "prompt_n": prompt_n,
        "prompt_ms": prompt_ms,
        "prompt_per_token_ms": prompt_ms / prompt_n if prompt_n > 0 else 0.0,
        "prompt_per_second": 1e3 / prompt_ms * prompt_n if prompt_ms > 0 else 0.0,
        "predicted_n": predicted_n,
        "predicted_ms": predicted_ms,
        "predicted_per_token_ms": predicted_ms / gen_steps if gen_steps > 0 else 0.0,
        "predicted_per_second": 1e3 / predicted_ms * gen_steps
        if predicted_ms > 0
        else 0.0,
        "queue_ms": timings["queue_ms"],
    }
    if timings.get("draft_n", 0) > 0:
        block["draft_n"] = timings["draft_n"]
        block["draft_n_accepted"] = timings["draft_n_accepted"]
    return block


@dataclass
class GenSpec:
    """Protocol-neutral 'what to generate'. Each wire protocol converts its request
    into a GenSpec (like vLLM's to_sampling_params + _preprocess_chat) and the
    primitive consumes ONLY this — no wire request type reaches the engine path."""

    messages: list[dict[str, Any]]  # normalized, template-ready
    sampling_params: SamplingParams
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    template_tools: list[dict[str, Any]] | None = (
        None  # tools the model sees (TokenizeMsg.tools)
    )
    parser_tools: list[dict[str, Any]] | None = (
        None  # tools for FunctionCallParser; None disables parsing
    )
    inline_system_policy: str | None = None
    include_logprobs: bool = False
    disable_parallel_tool_use: bool = False
    tool_choice_mode: str | None = None
    response_format: dict[str, Any] | None = None
    # Opt-in agentic UX controls (default OFF / None so benchmarks stay untouched unless set).
    thinking_temperature: float | None = None
    thinking_max_codeblocks: int = 0
    # Internal two-pass state populated by submit_generation when thinking_temperature or
    # thinking_max_codeblocks is active.
    _phase1_close_tag: str | None = field(default=None, init=False, repr=False)
    _answer_temperature: float | None = field(default=None, init=False, repr=False)
    _orig_stop_strs: list[str] | None = field(default=None, init=False, repr=False)
    _orig_include_stop: bool = field(default=False, init=False, repr=False)
    _active_max_codeblocks: int = field(default=0, init=False, repr=False)

    @property
    def parse_tools(self) -> bool:
        return self.parser_tools is not None


# --------------------------------------------------------------------------- #
# Opt-in Agentic UX Guards: tool_loop_guard (infernix d2cdf9ee5),
# thinking_temperature (basalt 72d43c17c), thinking_max_codeblocks (basalt 8636be73d).
# All default-OFF unless enabled via request / CLI / env var.
# --------------------------------------------------------------------------- #
_TOOL_LOOP_MAX_PERIOD = 4
_TOOL_LOOP_FIRST_REPEATS = 3
_TOOL_LOOP_PRESENCE_PENALTY = 0.5


@dataclass(frozen=True)
class ToolLoop:
    period: int
    repeats: int
    steps: int


def _canonical_tool_arguments(raw_args: Any) -> str:
    if raw_args is None:
        return "{}"
    if isinstance(raw_args, (dict, list)):
        try:
            return json.dumps(
                raw_args, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )
        except Exception:  # noqa: BLE001
            return str(raw_args)
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            return json.dumps(
                parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )
        except Exception:  # noqa: BLE001
            return raw_args
    return str(raw_args)


def _turn_text_key(msg: dict[str, Any]) -> str | None:
    prefix = "E" if msg.get("is_error") or msg.get("tool_result_is_error") else "O"
    content = msg.get("content")
    if content is None:
        return prefix
    if isinstance(content, str):
        return f"{prefix}{len(content)}:{content}"
    if isinstance(content, list):
        parts = [prefix]
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text":
                return None
            txt = str(part.get("text") or "")
            parts.append(f"{len(txt)}:{txt}")
        return "".join(parts)
    return f"{prefix}{len(str(content))}:{content}"


def _tool_step_key(
    assistant: dict[str, Any], results: list[dict[str, Any]]
) -> str | None:
    raw_calls = assistant.get("tool_calls") or []
    if not isinstance(raw_calls, list) or not raw_calls:
        return None
    calls: list[str] = []
    for i, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            return None
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or "")
        args = _canonical_tool_arguments(fn.get("arguments"))
        tc_id = str(tc.get("id") or "")
        answer: dict[str, Any] | None = None
        if tc_id:
            for r in results:
                if str(r.get("tool_call_id") or "") == tc_id:
                    answer = r
        if answer is None and i < len(results) and not results[i].get("tool_call_id"):
            answer = results[i]
        entry = f"{len(name)}:{name}{len(args)}:{args}"
        if answer is not None:
            rkey = _turn_text_key(answer)
            if rkey is None:
                return None
            entry += rkey
        else:
            entry += "-"
        calls.append(entry)
    calls.sort()
    return "".join(f"{len(c)}|{c}" for c in calls)


def _is_annotation_turn(msg: dict[str, Any]) -> bool:
    return msg.get("role") in ("user", "system", "developer") and not msg.get(
        "tool_calls"
    )


def detect_trailing_tool_loop(
    messages: list[dict[str, Any]],
) -> tuple[ToolLoop | None, int]:
    """Scan trailing tool-call steps for repeating cycles of period 1..4 (infernix ``d2cdf9ee5``).

    Returns ``(best_loop, last_result_msg_index)`` (``(None, -1)`` if no cycle repeats >= 2x).
    """
    keys: list[str] = []
    last_result = -1
    end = len(messages)
    while end > 0:
        results_end = end
        while results_end > 0 and _is_annotation_turn(messages[results_end - 1]):
            results_end -= 1
        if results_end == 0 or messages[results_end - 1].get("role") != "tool":
            break
        begin = results_end
        while begin > 0 and messages[begin - 1].get("role") == "tool":
            begin -= 1
        if begin == 0:
            break
        assistant = messages[begin - 1]
        if assistant.get("role") != "assistant" or not assistant.get("tool_calls"):
            break
        key = _tool_step_key(assistant, messages[begin:results_end])
        if key is None:
            break
        comparable = True
        for i in range(results_end, end):
            tkey = _turn_text_key(messages[i])
            if tkey is None:
                comparable = False
                break
            key += f"|t{messages[i].get('role')}{tkey}"
        if not comparable:
            break
        if not keys:
            last_result = results_end - 1
        keys.append(key)
        end = begin - 1
    keys.reverse()
    best: ToolLoop | None = None
    n = len(keys)
    for period in range(1, _TOOL_LOOP_MAX_PERIOD + 1):
        if 2 * period > n:
            break
        run = period
        while run < n and keys[n - 1 - run] == keys[n - 1 - run + period]:
            run += 1
        repeats = run // period
        if repeats >= 2 and (best is None or repeats > best.repeats):
            best = ToolLoop(period=period, repeats=repeats, steps=run)
    return best, last_result


def tool_loop_guard_fires(loop: ToolLoop) -> bool:
    """Fire only on cycle completion at 3, 6, 12, 36, 60, ... repeats (infernix ``d2cdf9ee5``)."""
    if loop.period <= 0 or loop.steps % loop.period != 0:
        return False
    r = loop.repeats
    f = _TOOL_LOOP_FIRST_REPEATS
    return r in (f, 2 * f, 4 * f) or (r > 4 * f and (r - 4 * f) % (8 * f) == 0)


def tool_loop_note(loop: ToolLoop) -> str:
    if loop.period == 1:
        return (
            f"[Note: this same tool call has now returned this same result {loop.repeats} "
            "times in a row. Repeating it will not change the result. Try a different "
            "approach, or tell the user what is blocking you.]"
        )
    return (
        f"[Note: the same sequence of {loop.period} tool calls has now returned the same "
        f"results {loop.repeats} times in a row. Repeating it will not change the results. "
        "Try a different approach, or tell the user what is blocking you.]"
    )


def apply_tool_loop_guard(spec: GenSpec) -> tuple[GenSpec, ToolLoop | None]:
    """If ``spec.messages`` ends in a repeating tool loop that triggers the guard, return an
    updated ``GenSpec`` with a loop-break note, boosted ``presence_penalty``, and thinking
    enabled when unset. Never mutates ``spec`` or ``spec.messages`` in place."""
    loop, last_result = detect_trailing_tool_loop(spec.messages)
    if loop is None or last_result < 0 or not tool_loop_guard_fires(loop):
        return spec, None
    messages = [dict(m) for m in spec.messages]
    target = dict(messages[last_result])
    note = f"\n\n{tool_loop_note(loop)}"
    content = target.get("content")
    if isinstance(content, list):
        target["content"] = [*content, {"type": "text", "text": note}]
    else:
        target["content"] = f"{content or ''}{note}"
    messages[last_result] = target

    ctk = dict(spec.chat_template_kwargs or {})
    explicit_thinking = any(
        ctk.get(k) is not None
        for k in ("enable_thinking", "thinking", "reasoning_effort", "thinking_mode")
    )
    if not explicit_thinking:
        ctk["enable_thinking"] = True
    sp = replace(
        spec.sampling_params,
        presence_penalty=max(
            float(spec.sampling_params.presence_penalty), _TOOL_LOOP_PRESENCE_PENALTY
        ),
    )
    guarded = replace(
        spec,
        messages=messages,
        sampling_params=sp,
        chat_template_kwargs=ctk,
    )
    return guarded, loop


class CodeblockFenceCounter:
    """Count complete markdown triple-backtick code blocks across arbitrary token chunks (basalt ``8636be73d``)."""

    def __init__(self) -> None:
        self.fences: int = 0
        self._carry: str = ""

    def reset(self) -> None:
        self.fences = 0
        self._carry = ""

    @property
    def completed_blocks(self) -> int:
        return self.fences // 2

    def feed(self, piece: str) -> int:
        if not piece:
            return self.completed_blocks
        scan = self._carry + piece
        pos = 0
        while True:
            idx = scan.find("```", pos)
            if idx < 0:
                break
            self.fences += 1
            pos = idx + 3
        rem = scan[pos:]
        if rem.endswith("``"):
            self._carry = "``"
        elif rem.endswith("`"):
            self._carry = "`"
        else:
            self._carry = ""
        return self.completed_blocks


def _resolve_reasoning_close_tag(spec: GenSpec, state: Any) -> str | None:
    parser = _make_reasoning_parser(spec, state)
    if parser is None:
        return None
    for attr in ("end_token", "think_end_token", "close_tag"):
        val = getattr(parser, attr, None)
        if isinstance(val, str) and val:
            return val
    return "</think>"


def _resolve_thinking_controls(spec: GenSpec, state: Any) -> tuple[float | None, int]:
    cfg = getattr(state, "config", None)
    think_temp = spec.thinking_temperature
    if think_temp is None:
        think_temp = getattr(cfg, "thinking_temperature", None)
    if think_temp is None:
        raw = ENV.THINKING_TEMPERATURE.current().strip()
        if raw:
            try:
                think_temp = float(raw)
            except ValueError:
                think_temp = None
    max_cb = int(spec.thinking_max_codeblocks or 0)
    if max_cb <= 0:
        max_cb = int(getattr(cfg, "thinking_max_codeblocks", 0) or 0)
    if max_cb <= 0:
        max_cb = max(0, int(ENV.THINKING_MAX_CODEBLOCKS.current()))
    return think_temp, max_cb


# --------------------------------------------------------------------------- #
# Wire-neutral builders (shared by every protocol's request->GenSpec converter).
# --------------------------------------------------------------------------- #
# Default max output (decode) tokens when a request omits one. Overridable per server via
# --max-output-tokens (the Responses adapter passes that through); clamped to the remaining
# context by the scheduler regardless.
DEFAULT_MAX_OUTPUT_TOKENS = 32768


# vLLM's MAX_NUM_ALLOWED_TOKEN_IDS: bounds the per-row mask upload
MAX_ALLOWED_TOKEN_IDS = 1024
# The int32 the engine holds ids in; also keeps them within what msgpack carries. The API
# narrows this to len(tokenizer) when it has a frontend tokenizer, the tokenizer worker always.
MAX_TOKEN_ID = 2**31 - 1


def resolve_sampling(
    *,
    temperature: float | None,
    top_k: int | None,
    top_p: float | None,
    max_tokens: int | None,
    ignore_eos: bool,
    model_sampling: dict[str, Any],
    stop: str | list[str] | None = None,
    default_max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    min_p: float | None = None,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    repetition_penalty: float | None = None,
    logit_bias: dict[str, float] | dict[int, float] | None = None,
    min_tokens: int = 0,
    stop_token_ids: list[int] | None = None,
    include_stop_str_in_output: bool = False,
    skip_special_tokens: bool | None = None,
    timings_per_token: bool = False,
    allowed_token_ids: list[int] | None = None,
    logprob_token_ids: list[int] | None = None,
    seed: int | None = None,
) -> SamplingParams:
    """Map a protocol's sampling fields onto the engine's neutral SamplingParams,
    filling unspecified fields from the checkpoint's recommended defaults. Range errors
    raise ValueError (the adapters answer 400)."""

    def pick(value, key, framework):
        return value if value is not None else model_sampling.get(key, framework)

    stop_list = [stop] if isinstance(stop, str) else list(stop or [])
    # `is not None`, not truthiness: an explicit max_tokens=0 must not read as "unset" and
    # silently become the 32k default. The engine cannot serve a zero-token budget either
    # (the request would never become decodable, so the client would wait forever), so a
    # non-positive value is a client error.
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f"max_tokens must be at least 1, got {max_tokens}")
    resolved_temperature = pick(temperature, "temperature", 0.0)
    if not math.isfinite(resolved_temperature) or resolved_temperature < 0:
        raise ValueError(
            f"temperature must be a finite number >= 0, got {resolved_temperature}"
        )
    resolved_top_p = pick(top_p, "top_p", 1.0)
    if not math.isfinite(resolved_top_p) or not 0 < resolved_top_p <= 1:
        raise ValueError(f"top_p must be in (0, 1], got {resolved_top_p}")
    resolved_top_k = pick(top_k, "top_k", -1)
    # Any top_k <= 0 means "no top-k filter", as in vLLM: Open WebUI and some SDKs send 0 for
    # "off", and a checkpoint's generation_config.json can carry it too.
    if resolved_top_k <= 0:
        resolved_top_k = -1
    resolved_min_p = float(pick(min_p, "min_p", 0.0))
    # Pure greedy (temperature == 0) must not silently inherit a checkpoint default
    # repetition_penalty (basalt e3a420f5): explicit caller repetition_penalty still applies.
    if resolved_temperature == 0.0 and repetition_penalty is None:
        resolved_rep = 1.0
    else:
        resolved_rep = float(pick(repetition_penalty, "repetition_penalty", 1.0))
    if not 0.0 <= resolved_min_p <= 1.0:
        raise ValueError(f"min_p must be in [0, 1], got {resolved_min_p}")
    # not `<= 0`: NaN compares False and would poison every seen token's logit
    if not (math.isfinite(resolved_rep) and resolved_rep > 0.0):
        raise ValueError(
            f"repetition_penalty must be a positive finite number, got {resolved_rep}"
        )
    if min_tokens < 0:
        raise ValueError(f"min_tokens must be >= 0, got {min_tokens}")
    bias: list[list[float]] | None = None
    if logit_bias:
        bias = []
        for key, value in logit_bias.items():
            try:
                tid = int(key)
            except (TypeError, ValueError):
                raise ValueError(
                    f"logit_bias keys must be token ids, got {key!r}"
                ) from None
            if tid < 0:
                raise ValueError(f"logit_bias token id must be >= 0, got {tid}")
            bias.append(
                [tid, max(-100.0, min(100.0, float(value)))]
            )  # the OpenAI range
    ids = [int(t) for t in (stop_token_ids or [])]
    if any(t < 0 for t in ids):
        raise ValueError("stop_token_ids must be non-negative token ids")
    allowed = None
    if allowed_token_ids is not None:
        if not 1 <= len(allowed_token_ids) <= MAX_ALLOWED_TOKEN_IDS:
            raise ValueError(
                f"allowed_token_ids must hold 1 to {MAX_ALLOWED_TOKEN_IDS} ids, got {len(allowed_token_ids)}"
            )
        allowed = sorted({int(t) for t in allowed_token_ids})
        if allowed[0] < 0:
            raise ValueError("allowed_token_ids must be non-negative token ids")
    lp_targets = None
    if logprob_token_ids is not None:
        if not 1 <= len(logprob_token_ids) <= MAX_ALLOWED_TOKEN_IDS:
            raise ValueError(
                f"logprob_token_ids must hold 1 to {MAX_ALLOWED_TOKEN_IDS} ids, got {len(logprob_token_ids)}"
            )
        seen_lp: set[int] = set()
        lp_targets = []
        for raw_t in logprob_token_ids:
            ti = int(raw_t)
            if ti < 0:
                raise ValueError("logprob_token_ids must be non-negative token ids")
            if ti not in seen_lp:
                seen_lp.add(ti)
                lp_targets.append(ti)
    resolved_seed: int | None = None
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise SamplingParamError(
                f"seed must be a 64-bit integer, got {type(seed).__name__}",
                param="seed",
            )
        if seed < INT64_MIN or seed > INT64_MAX:
            raise SamplingParamError(
                f"seed must be within signed 64-bit integer bounds [{INT64_MIN}, {INT64_MAX}]",
                param="seed",
            )
        resolved_seed = seed
    params = SamplingParams(
        ignore_eos=ignore_eos,
        max_tokens=default_max_tokens if max_tokens is None else max_tokens,
        temperature=resolved_temperature,
        top_k=resolved_top_k,
        top_p=resolved_top_p,
        stop_strs=[
            s for s in stop_list if s
        ],  # drop empty strings (would match everything)
        min_p=resolved_min_p,
        presence_penalty=float(presence_penalty),
        frequency_penalty=float(frequency_penalty),
        repetition_penalty=resolved_rep,
        logit_bias=bias,
        min_tokens=int(min_tokens),
        stop_token_ids=ids,
        include_stop_str_in_output=bool(include_stop_str_in_output),
        timings_per_token=timings_per_token,
        seed=resolved_seed,
        allowed_token_ids=allowed,
        logprob_token_ids=lp_targets,
    )
    if skip_special_tokens is not None:
        params.skip_special_tokens = bool(skip_special_tokens)
    return params


def render_messages(
    messages: list[dict[str, Any]], *, hoist_system: bool = True
) -> list[dict[str, Any]]:
    """Normalize OpenAI-shaped message dicts for the chat template: flatten text
    content parts to a string and decode tool-call arguments from JSON. Raises
    ValueError on a non-text content part (text-only server). Shared by all adapters.

    Some chat templates (e.g. Qwen3.6) require the system message at index 0;
    hoist system messages to the front and merge multiples into one to satisfy
    that constraint. ``hoist_system=False`` leaves late system messages in place
    for the tokenizer's inline-system policy (the Anthropic path)."""
    raw_rendered = [_render_message(m) for m in messages]
    # Chat templates render role=="tool" messages as text, so defer any images inside
    # a tool message onto a synthetic user turn right after the contiguous tool run.
    rendered: list[dict[str, Any]] = []
    deferred_tool_images: list[dict[str, Any]] = []
    for m in raw_rendered:
        if m.get("role") != "tool" and deferred_tool_images:
            rendered.append({"role": "user", "content": list(deferred_tool_images)})
            deferred_tool_images.clear()
        if m.get("role") == "tool" and isinstance(m.get("content"), list):
            parts = m["content"]
            m = dict(m)
            m["content"] = "".join(
                p.get("text") or "" for p in parts if p.get("type") == "text"
            )
            deferred_tool_images.extend(p for p in parts if p.get("type") == "image")
        rendered.append(m)
    if deferred_tool_images:
        rendered.append({"role": "user", "content": list(deferred_tool_images)})
    if not hoist_system or any(m.get("role") == "developer" for m in rendered):
        # The tokenizer maps developer per template and then merges in order; hoisting system
        # alone here would put it ahead of a developer message that came first.
        return rendered
    system_msgs = [m for m in rendered if m.get("role") == "system"]
    if system_msgs and rendered[0].get("role") != "system":
        non_system = [m for m in rendered if m.get("role") != "system"]
        rendered = system_msgs + non_system
    # Merge multiple system messages into one (Qwen3.6 template rejects
    # system messages that are not at loop.first, i.e. after the first).
    system_msgs = [m for m in rendered if m.get("role") == "system"]
    if len(system_msgs) > 1:
        non_system = [m for m in rendered if m.get("role") != "system"]
        rendered = [
            {"role": "system", "content": join_system_contents(system_msgs)}
        ] + non_system
    return rendered


def _render_message(message: dict[str, Any]) -> dict[str, Any]:
    m = dict(message)
    content = m.get("content")
    if isinstance(content, list):
        thinking_chunks = [
            p.get("thinking") or p.get("text") or ""
            for p in content
            if isinstance(p, dict) and p.get("type") == "thinking"
        ]
        if thinking_chunks and not (
            m.get("reasoning_content") or m.get("reasoning") or m.get("thinking")
        ):
            m["reasoning_content"] = "\n\n".join(t for t in thinking_chunks if t)
        m["content"] = _flatten_text_parts(content)
    if m.get("refusal") and not m.get("content"):
        m["content"] = str(m["refusal"])
    # Templates read different reasoning keys (reasoning_content: most; reasoning:
    # gemma4; thinking: gpt-oss) — accept any, emit all applicable keys.
    reasoning = m.get("reasoning_content") or m.get("reasoning") or m.get("thinking")
    if reasoning:
        m.setdefault("reasoning_content", reasoning)
        m.setdefault("reasoning", reasoning)
        # gpt-oss's template raises when a tool-call assistant turn carries BOTH content and
        # thinking -- it renders one or the other. Visible text wins: dropping it would lose
        # what the user saw, and every other family reads `content` too.
        if not (m.get("tool_calls") and m.get("content")):
            m.setdefault("thinking", reasoning)
        if m.get("role") == "assistant" and m.get("content") is None:
            # gpt-oss templates concatenate message.content unconditionally.
            m["content"] = ""
    tool_calls = m.get("tool_calls")
    if tool_calls:
        rendered = []
        for tc in tool_calls:
            tc = dict(tc)
            fn = dict(tc.get("function") or {})
            arguments = fn.get("arguments")
            if isinstance(arguments, str):
                try:
                    fn["arguments"] = json.loads(arguments)
                except json.JSONDecodeError:
                    pass
            tc["function"] = fn
            rendered.append(tc)
        m["tool_calls"] = rendered
    return m


_UNSUPPORTED_MEDIA_PARTS = frozenset(
    {"input_audio", "audio_url", "video_url", "input_video", "file", "input_file"}
)


def _flatten_text_parts(parts: list[Any]) -> str | list[dict[str, Any]]:
    """Plain string for text-only parts; a template-ready part list with {"type": "image"} entries (source kept under freetoken_ref) when images are present."""
    out: list[dict[str, Any]] = []
    has_image = False
    for part in parts:
        ptype = part.get("type") if isinstance(part, dict) else None
        if ptype in ("text", "input_text", "output_text"):
            out.append({"type": "text", "text": part.get("text") or ""})
        elif ptype == "refusal":
            out.append(
                {
                    "type": "text",
                    "text": part.get("refusal") or part.get("text") or "",
                }
            )
        elif ptype in ("thinking", "redacted_thinking"):
            continue
        elif ptype in ("image_url", "input_image"):
            raw_img = part.get("image_url")
            detail = part.get("detail")
            if isinstance(raw_img, dict):
                url = raw_img.get("url")
                if detail is None:
                    detail = raw_img.get("detail")
            else:
                url = raw_img
            url = url or part.get("url")
            if not url:
                raise ValueError("image content part carries no url")
            ref: dict[str, Any] = {"kind": "url", "data": url}
            if isinstance(detail, str) and detail.strip().lower() in (
                "low",
                "high",
                "auto",
            ):
                ref["detail"] = detail.strip().lower()
            out.append({"type": "image", "freetoken_ref": ref})
            has_image = True
        elif ptype == "image" and isinstance(part.get("freetoken_ref"), dict):
            out.append(part)
            has_image = True
        elif ptype in _UNSUPPORTED_MEDIA_PARTS:
            raise ValueError(f"{ptype} content parts are not supported by this model")
        else:
            raise ValueError(f"Unsupported content part type: {ptype}")
    if not has_image:
        return "".join(p["text"] for p in out)
    return out


async def _resolve_images(refs: list[dict[str, Any]], state: Any) -> list[bytes]:
    """Gate and fetch a request's images; every failure is a GenerationError."""
    if reason := image_reject_reason(state.config):
        raise GenerationError(reason)
    try:
        return await fetch_image_bytes(refs, state.config)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc


def split_tool_lists(
    all_tool_dicts: list[dict[str, Any]] | None, selected_name: str | None = None
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]] | None]:
    """(template_tools, parser_tools): parser sees all tools; the template sees only
    the selected one when tool_choice forces a specific function. Shared by adapters."""
    if not all_tool_dicts:
        return None, None
    if selected_name:
        template = [
            t
            for t in all_tool_dicts
            if (t.get("function") or {}).get("name") == selected_name
        ]
    else:
        template = all_tool_dicts
    return template, all_tool_dicts


# --------------------------------------------------------------------------- #
# The primitive: submit + generate (consume a GenSpec, drive the engine waist).
# --------------------------------------------------------------------------- #
async def send_new_request(state: Any, uid: int, msg: TokenizeMsg) -> None:
    """Send a request registered by new_user. A field the wire cannot encode is the client's
    error, and the scheduler never sees the request, so its bookkeeping is removed here."""
    try:
        await state.send_one(msg)
    # RecursionError: serialize_type on client JSON nested too deep (measured at 500 lists)
    except (OverflowError, ValueError, TypeError, RecursionError) as exc:
        if hasattr(state, "forget_unsent_user"):
            state.forget_unsent_user(uid)
        raise GenerationError(f"request cannot be encoded: {exc}") from exc
    except BaseException:
        if hasattr(state, "forget_unsent_user"):
            state.forget_unsent_user(uid)
        raise


# uid restarts at 0 with every server process, but clients and proxies key their request logs on
# the response id (LiteLLM's spend log drops a repeated one), so a random per-process part goes first.
_RESPONSE_ID_PREFIX = uuid.uuid4().hex[:12]


def public_request_id(uid: int) -> str:
    """The response id clients see for ``uid``: unique across server restarts, ending in the uid."""
    return f"{_RESPONSE_ID_PREFIX}-{uid}"


async def submit_generation(spec: GenSpec, state: Any) -> int:
    """Enqueue one generation from a GenSpec; return its uid. Every protocol adapter
    calls this — it takes the neutral spec, not a wire request type."""
    cfg = getattr(state, "config", None)
    if bool(getattr(cfg, "tool_loop_guard", False) or ENV.TOOL_LOOP_GUARD.current()):
        spec_guarded, loop = apply_tool_loop_guard(spec)
        if loop is not None:
            spec.messages = spec_guarded.messages
            spec.sampling_params = spec_guarded.sampling_params
            spec.chat_template_kwargs = spec_guarded.chat_template_kwargs

    think_temp, max_cb = _resolve_thinking_controls(spec, state)
    submit_sp = spec.sampling_params
    spec._phase1_close_tag = None
    spec._answer_temperature = None
    spec._orig_stop_strs = None
    spec._orig_include_stop = False
    spec._active_max_codeblocks = 0

    continue_final = bool(
        (spec.chat_template_kwargs or {}).get("continue_final_message")
    )
    if not continue_final and (think_temp is not None or max_cb > 0):
        close_tag = _resolve_reasoning_close_tag(spec, state)
        if close_tag is not None:
            spec._phase1_close_tag = close_tag
            spec._orig_stop_strs = list(submit_sp.stop_strs)
            spec._orig_include_stop = bool(submit_sp.include_stop_str_in_output)
            spec._active_max_codeblocks = max_cb
            if think_temp is not None and float(think_temp) != float(
                submit_sp.temperature
            ):
                spec._answer_temperature = float(submit_sp.temperature)
                stops = list(submit_sp.stop_strs)
                if close_tag not in stops:
                    stops.append(close_tag)
                submit_sp = replace(
                    submit_sp,
                    temperature=float(think_temp),
                    stop_strs=stops,
                    include_stop_str_in_output=True,
                )

    refs = collect_image_refs(spec.messages)
    images = await _resolve_images(refs, state) if refs else None
    uid = state.new_user()
    await send_new_request(
        state,
        uid,
        TokenizeMsg(
            uid=uid,
            text=spec.messages,
            sampling_params=submit_sp,
            chat_template_kwargs=spec.chat_template_kwargs,
            tools=spec.template_tools,
            images=images,
            inline_system_policy=spec.inline_system_policy,
            tool_choice_mode=spec.tool_choice_mode,
            response_format=spec.response_format,
        ),
    )
    return uid


async def _submit_phase2_continuation(
    spec: GenSpec,
    state: Any,
    *,
    thinking_body: str,
    remaining_tokens: int,
) -> int:
    """Launch Phase 2 answer continuation after thinking closes (reusing KV/GDN prefix cache)."""
    answer_temp = (
        spec._answer_temperature
        if spec._answer_temperature is not None
        else spec.sampling_params.temperature
    )
    sp2 = replace(
        spec.sampling_params,
        temperature=float(answer_temp),
        max_tokens=max(1, int(remaining_tokens)),
        stop_strs=list(
            spec._orig_stop_strs
            if spec._orig_stop_strs is not None
            else spec.sampling_params.stop_strs
        ),
        include_stop_str_in_output=spec._orig_include_stop,
    )
    # Non-empty content="\n" ensures both Qwen4FastChatEncoder and Qwen3.8 Jinja emit </think>
    # before continuing the assistant turn cleanly without reopening <think>.
    cont_messages = [
        *spec.messages,
        {"role": "assistant", "reasoning_content": thinking_body, "content": "\n"},
    ]
    ctk2 = {**(spec.chat_template_kwargs or {}), "continue_final_message": True}
    refs = collect_image_refs(spec.messages)
    images = await _resolve_images(refs, state) if refs else None
    uid2 = state.new_user()
    await send_new_request(
        state,
        uid2,
        TokenizeMsg(
            uid=uid2,
            text=cont_messages,
            sampling_params=sp2,
            chat_template_kwargs=ctk2,
            tools=spec.template_tools,
            images=images,
            inline_system_policy=spec.inline_system_policy,
            tool_choice_mode=spec.tool_choice_mode,
            response_format=spec.response_format,
        ),
    )
    return uid2


async def _iter_raw_replies(
    uid: int, spec: GenSpec, state: Any
) -> AsyncIterator[UserReply]:
    """Yield raw engine replies for ``uid``, transparently handling Phase-1 -> Phase-2
    continuation when ``thinking_temperature`` or ``--thinking-max-codeblocks`` is active.

    When neither opt-in guard is active (the default), yields directly from ``state.wait_for_ack``
    with zero overhead.
    """
    close_tag = spec._phase1_close_tag
    switch_temp = spec._answer_temperature is not None and close_tag is not None
    max_cb = int(spec._active_max_codeblocks or 0)
    if not switch_temp and max_cb <= 0:
        async for ack in state.wait_for_ack(uid):
            yield ack
        return

    phase1_text = ""
    phase1_tokens = 0
    saw_close_tag = False
    fence_counter = CodeblockFenceCounter() if max_cb > 0 else None
    codeblock_cut = False
    phase1_matched_stop: str | None = None

    async for ack in state.wait_for_ack(uid):
        if getattr(ack, "error", None):
            yield ack
            return
        piece = ack.incremental_output or ""
        phase1_tokens += int(getattr(ack, "completion_tokens_delta", 0) or 0)
        if piece:
            phase1_text += piece
            if close_tag and close_tag in phase1_text:
                saw_close_tag = True
            if fence_counter is not None and not saw_close_tag:
                fence_counter.feed(piece)
                if fence_counter.completed_blocks >= max_cb:
                    codeblock_cut = True
                    # Close reasoning cleanly and abort the runaway thinking pass.
                    if hasattr(state, "abort_user"):
                        await state.abort_user(uid)
                    yield replace(
                        ack,
                        incremental_output=piece + f"\n{close_tag}\n",
                        finished=False,
                    )
                    break
        if ack.finished:
            phase1_matched_stop = getattr(ack, "matched_stop", None)
            if (
                switch_temp
                and close_tag
                and phase1_matched_stop == close_tag
                and spec.sampling_params.max_tokens > phase1_tokens
            ):
                # Do not emit finished=True yet; Phase 2 will finish the response.
                yield replace(ack, finished=False)
                break
            yield ack
            return
        yield ack

    remaining = max(0, int(spec.sampling_params.max_tokens) - phase1_tokens)
    need_phase2 = remaining > 0 and (
        codeblock_cut
        or (switch_temp and close_tag is not None and phase1_matched_stop == close_tag)
    )
    if not need_phase2:
        if codeblock_cut:
            yield UserReply(
                uid=uid, incremental_output="", finished=True, finish_reason="length"
            )
        return

    thinking_body = phase1_text
    if close_tag and close_tag in thinking_body:
        thinking_body = thinking_body.split(close_tag, 1)[0]
    for opener in ("<think>", "<|thought|>", "<mm:think>"):
        if thinking_body.startswith(opener):
            thinking_body = thinking_body[len(opener) :]
            break
    uid2 = await _submit_phase2_continuation(
        spec, state, thinking_body=thinking_body.strip(), remaining_tokens=remaining
    )
    async for ack2 in state.wait_for_ack(uid2):
        # Suppress Phase 2 prompt_tokens_delta so total usage reports the user's original prompt once.
        yield replace(
            ack2,
            uid=uid,
            prompt_tokens_delta=0,
            cached_tokens=0,
            reasoning_tokens=0,
        )
        if ack2.finished:
            break


async def count_prompt_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    chat_template_kwargs: dict[str, Any],
    state: Any,
    *,
    inline_system_policy: str | None = None,
) -> int:
    """Token count of an already-converted (messages, tools, chat_template_kwargs) prompt,
    using the frontend's own tokenizer (``state.frontend_tokenizer()``) so the count equals the
    ``usage.input_tokens`` a real generation of the same prompt would report. The neutral
    counterpart to ``submit_generation`` — any protocol's count endpoint converts to this triple
    and calls it. The caller validates the prompt first (non-empty, has tokenizable content).

    Failure classification mirrors ``/v1/messages``: a chat template that rejects the specific
    conversation (bad role ordering, an unmatched tool_result, an explicit raise_exception) is
    re-raised as ``GenerationError`` — an input-driven, client-classifiable failure, the same
    class the generation path maps to a 400. A tokenizer *initialization* failure (missing
    template, load error) propagates as its original exception, a server fault. Load + tokenize
    run in a worker thread so the event loop is never blocked."""
    refs = collect_image_refs(messages)
    images = await _resolve_images(refs, state) if refs else None
    msg = TokenizeMsg(
        uid=0,
        text=messages,
        sampling_params=SamplingParams(),
        chat_template_kwargs=chat_template_kwargs,
        tools=tools,
        images=images,
        inline_system_policy=inline_system_policy,
    )
    manager = await asyncio.to_thread(
        state.frontend_tokenizer
    )  # init failure -> server fault
    try:
        (user_msg,) = await asyncio.to_thread(manager.tokenize, [msg])
    except InlineSystemError as exc:
        raise GenerationError(str(exc)) from exc
    except _TemplateError as exc:
        raise GenerationError(str(exc)) from exc
    return int(user_msg.input_ids.numel())


async def prerender_error(spec: GenSpec, state: Any) -> GenerationError | None:
    """Render ``spec``'s prompt frontend-side, returning the failure a streaming
    adapter should surface as an HTTP 400 *before* committing an SSE stream —
    once headers go out, a template rejection can only ride in-stream, where
    some agents show nothing but "empty response". Render only; the worker
    still renders and encodes authoritatively. Best-effort: a state without a
    frontend tokenizer, or one that fails to *initialize*, skips validation
    rather than blocking the generation path.
    """
    build = getattr(state, "frontend_tokenizer", None)
    if build is None:
        return None
    msg = TokenizeMsg(
        uid=0,
        text=spec.messages,
        sampling_params=spec.sampling_params,
        chat_template_kwargs=spec.chat_template_kwargs,
        tools=spec.template_tools,
        inline_system_policy=spec.inline_system_policy,
        tool_choice_mode=spec.tool_choice_mode,
        response_format=spec.response_format,
    )
    try:
        manager = await asyncio.to_thread(build)
    except Exception:  # noqa: BLE001 -- server fault, not this request's problem
        return None
    if manager is None:
        return None
    try:
        await asyncio.to_thread(manager.render_prompt, msg)
    except Exception as exc:  # noqa: BLE001 -- mirror the worker's classification
        return GenerationError(f"could not encode request: {exc}")
    return None


def _make_reasoning_parser(spec: GenSpec, state: Any) -> ReasoningParser | None:
    """Build a reasoning parser for this generation, or None if the server has no
    reasoning parser configured. ``force_reasoning`` matches the encode-side
    thinking mode so chat-mode content is never mislabeled as reasoning."""
    from freetoken.grammar.schema import resolve_force_reasoning

    parser_name = getattr(state.config, "reasoning_parser", None)
    force_reasoning = resolve_force_reasoning(
        parser_name, spec.chat_template_kwargs, spec.template_tools
    )
    tool_names = [
        (tool.get("function") or {}).get("name") for tool in spec.parser_tools or []
    ]
    return build_reasoning_parser(state.config, force_reasoning, tool_names)


def _reasoning_finish(
    spec: GenSpec,
    finish_reason: str | None,
    matched_stop: str | None,
    hit_stop_token: bool | None = None,
) -> str | None:
    """The finish reason the reasoning parser sees, before any adapter default."""
    # A client stop string or stop token cuts the text as max_tokens does: the model may not have
    # ended the turn there. Real engine replies carry hit_stop_token (True/False); unit-test mocks
    # leave it None, falling back to whether stop_token_ids were configured.
    stopped_on_client_token = (
        bool(getattr(spec.sampling_params, "stop_token_ids", None))
        if hit_stop_token is None
        else bool(hit_stop_token)
    )
    if matched_stop is not None or stopped_on_client_token:
        return None
    return finish_reason


def _split_reasoning(
    text: str, spec: GenSpec, state: Any, finish_reason: str | None = None
) -> tuple[str, str]:
    """Return ``(reasoning, content)``. A no-op (``("", text)``) when no reasoning
    parser is configured, preserving the original behavior for other models."""
    parser = _make_reasoning_parser(spec, state)
    if parser is None:
        return "", text
    return parser.parse_non_stream(text, finish_reason)


def _leaked_special_tokens(state: Any) -> list[str]:
    """Special-token strings to strip from output. Empty (no-op) unless the dsv4
    reasoning parser is configured, so non-dsv4 output is untouched."""
    return (
        DSV4_SPECIAL_TOKENS
        if getattr(state.config, "reasoning_parser", None) == "deepseekv32"
        else []
    )


def _make_tool_parser(spec: GenSpec, state: Any) -> FunctionCallParser:
    """Build the tool-call parser with its turn-start state read from the prompt:
    a muse detector receives the raw turn bytes (opened by the template's
    ``<|start|>assistant``) only when its reasoning parser is not stacked above,
    which otherwise delivers tool slices with full headers."""
    return FunctionCallParser(
        spec.parser_tools or [],
        getattr(state.config, "tool_call_parser", "llama3"),
        turn_starts_open=getattr(state.config, "reasoning_parser", None)
        != "muse_glimmer",
    )


def _parse_tool_response(
    text: str,
    spec: GenSpec,
    state: Any,
) -> tuple[str, list[ToolCallItem]] | None:
    if not spec.parse_tools or not text:
        return None
    parser = _make_tool_parser(spec, state)
    if not parser.has_tool_call(text) and not any(
        tag in text for tag in TOOLS_TAG_LIST
    ):
        return None
    result = parser.parse_non_stream(text)
    # A detector that replays its stream can drop markup without producing a call
    # (an empty <tool_call> block): the one-shot content must drop it too.
    if not result.calls and result.normal_text == text:
        return None
    return result.normal_text, result.calls


def _valid_json(text: str) -> bool:
    if not text:
        return False
    try:
        json.loads(text)
        return True
    except (json.JSONDecodeError, ValueError):
        return False


def _strip_json_fences(text: str, response_format: dict[str, Any] | None) -> str:
    """Unwrap markdown ```json ... ``` fences when JSON mode was requested and inner text is valid JSON."""
    if not isinstance(response_format, dict) or response_format.get("type") not in (
        "json_object",
        "json_schema",
    ):
        return text
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            inner = "\n".join(lines[1:-1]).strip()
            if _valid_json(inner):
                return inner
    return text


KEEPALIVE = object()
"""Sentinel yielded by with_keepalive() when the event stream has been silent."""


async def with_keepalive(events: AsyncIterator[GenEvent], interval: float):
    """Yield events from ``events``, interspersing the KEEPALIVE sentinel whenever
    ``interval`` seconds pass without one (covers queue/prefill silence before the
    first event too). Exceptions propagate unchanged; the pending read is cancelled
    when the consumer closes."""
    aiter = events.__aiter__()
    task = None
    try:
        while True:
            if task is None:
                task = asyncio.ensure_future(aiter.__anext__())
            try:
                ev = await asyncio.wait_for(asyncio.shield(task), interval)
            except TimeoutError:
                yield KEEPALIVE
                continue
            except StopAsyncIteration:
                return
            task = None
            yield ev
    finally:
        from freetoken.env import ENV

        if task is not None:
            if not task.done():
                task.cancel()
            if ENV.SSE_DISCONNECT_DRAIN.current():
                await asyncio.gather(task, return_exceptions=True)
        if ENV.SSE_DISCONNECT_DRAIN.current():
            aclose = getattr(aiter, "aclose", None)
            if callable(aclose):
                try:
                    await aclose()
                except BaseException:
                    pass


def _record_generation(
    *,
    source: str | None,
    stream: bool,
    start: float,
    prompt_tokens: int,
    completion_tokens: int,
    error: str | None,
    first_token_at: float | None = None,
    cached_tokens: int = 0,
) -> None:
    """Log one generation request into the request ring. Every protocol adapter converges here,
    so token totals are captured whatever endpoint served the request — unlike the HTTP
    middleware, which for a stream records before the totals are known. `source is None` opts
    out (those paths stay logged by the middleware)."""
    if source is None:
        return
    from .api_server import _served_model_name  # lazy: api_server imports this module

    request_ring.record_request(
        request_ring.RequestRecord(
            ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            method="POST",
            path=source,
            status=500 if error else 200,
            model=_served_model_name(),
            duration_ms=int((time.monotonic() - start) * 1000),
            ttft_ms=int((first_token_at - start) * 1000)
            if first_token_at is not None
            else None,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            stream=stream,
            error=error,
        )
    )


async def generate_events(
    uid: int,
    spec: GenSpec,
    state: Any,
    *,
    source: str | None = None,
    usage: GenUsage | None = None,
) -> AsyncIterator[GenEvent]:
    """Wraps `_generate_events_impl` to log the request with its totals, read off the terminal
    `GenDone`. The `finally` still records the row on a mid-stream disconnect — but with 0 tokens
    if the drop lands before `GenDone`, the only event carrying the totals."""
    start = time.monotonic()
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    first_token_at: float | None = None
    error: str | None = None
    try:
        async for ev in _generate_events_impl(
            uid, spec, state, usage if usage is not None else GenUsage()
        ):
            if isinstance(ev, GenDone):
                prompt_tokens = ev.prompt_tokens
                completion_tokens = ev.completion_tokens
                cached_tokens = ev.cached_tokens
            elif first_token_at is None and not isinstance(ev, PromptAdmitted):
                first_token_at = time.monotonic()
            yield ev
    except GenerationError as exc:
        error = str(exc)
        raise
    finally:
        _record_generation(
            source=source,
            stream=True,
            start=start,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            error=error,
            first_token_at=first_token_at,
            cached_tokens=cached_tokens,
        )


async def generate_full(
    uid: int, spec: GenSpec, state: Any, *, source: str | None = None
) -> GenResult:
    """Wraps `_generate_full_impl` to log the request with its totals; the `finally` also records
    a `GenerationError` as a failed row."""
    start = time.monotonic()
    result: GenResult | None = None
    error: str | None = None
    try:
        result = await _generate_full_impl(uid, spec, state)
        return result
    except GenerationError as exc:
        error = str(exc)
        raise
    finally:
        _record_generation(
            source=source,
            stream=False,
            start=start,
            prompt_tokens=result.prompt_tokens if result else 0,
            completion_tokens=result.completion_tokens if result else 0,
            cached_tokens=result.cached_tokens if result else 0,
            error=error,
        )


async def _generate_events_impl(
    uid: int, spec: GenSpec, state: Any, usage: GenUsage
) -> AsyncIterator[GenEvent]:
    """Protocol-neutral streaming generation. Yields semantic events (reasoning /
    content / tool-call deltas) terminated by exactly one GenDone. Produces no wire
    format — the OpenAI/Anthropic/Responses streamers format these into their own.

    With tools configured, content is parsed incrementally: plain text streams live
    (the detector holds back only a suffix that could still grow into a tool-call
    tag) and each tool call is emitted as one complete ToolCallsDelta as soon as it
    closes — mid-generation, not after the whole response. Emitted ToolCallItems
    carry the output ordinal (0, 1, ...) in tool_index. Formats whose detector
    cannot parse incrementally (supports_streaming=False) keep the previous
    buffer-everything-then-parse-at-the-end behavior."""
    pending = ""
    parse_tools = spec.parse_tools
    reasoning_parser = _make_reasoning_parser(spec, state)
    specials = _leaked_special_tokens(state)

    tool_parser: FunctionCallParser | None = None
    if parse_tools:
        try:
            candidate = _make_tool_parser(spec, state)
        except ValueError:
            candidate = (
                None  # unsupported parser name: keep the buffered path's behavior
            )
        if candidate is not None and candidate.supports_streaming():
            tool_parser = candidate
    frag_stable = tool_parser.args_fragments_prefix_stable() if tool_parser else True
    # A detector that replays its stream for the one-shot parse already decides which
    # whitespace after a call is a separator; dropping more here would split the modes.
    detector_owns_ws = (
        tool_parser is not None and tool_parser.detector.one_shot_replays_stream
    )

    # Streaming tool-call assembly: detectors emit fragments (name first, then
    # argument diffs); they accumulate here and the call is emitted complete when
    # the next call starts, trailing text arrives, or the stream ends.
    open_call: dict[str, Any] | None = None
    calls_emitted = 0
    # Swallow whitespace-only text only between a call's close and the next real
    # text (markup separators) — NOT inside post-call prose, where a lone " "
    # chunk is a legitimate word gap.
    suppress_ws = False

    def _close_open_call() -> ToolCallsDelta | None:
        nonlocal open_call, calls_emitted
        if open_call is None:
            return None
        # Streamed fragments concatenate to the exact final arguments (detectors
        # emit prefix-stable fragments and close the JSON before the call ends);
        # fall back to the detector's parse state when the stream was cut short.
        params = open_call["params"]
        if not _valid_json(params):
            params = (
                tool_parser.unstreamed_arguments(open_call["detector_index"]) or params
            )
        call = ToolCallItem(
            tool_index=open_call["ordinal"],
            name=open_call["name"],
            parameters=params or "{}",
        )
        open_call = None
        calls_emitted += 1
        nonlocal suppress_ws
        suppress_ws = not detector_owns_ws
        return ToolCallsDelta([call])

    def _route_tool_text(piece: str) -> list[GenEvent]:
        nonlocal open_call, suppress_ws
        out: list[GenEvent] = []
        if not piece:
            return out
        for kind, payload in tool_parser.parse_stream_events(piece):
            if kind == "text":
                # Text arriving while a call is open means the call finished:
                # close it first so wire order matches generation order.
                done = _close_open_call()
                if done is not None:
                    out.append(done)
                stripped = strip_special_tokens(payload, specials)
                if stripped and not (stripped.strip() == "" and suppress_ws):
                    out.append(ContentDelta(stripped))
                    if stripped.strip():
                        suppress_ws = False
                continue
            for frag in payload:
                starts_new = frag.name is not None and (
                    open_call is None or frag.tool_index != open_call["detector_index"]
                )
                if starts_new:
                    done = _close_open_call()
                    if done is not None:
                        out.append(done)
                if spec.disable_parallel_tool_use and calls_emitted >= 1:
                    continue
                if open_call is None or starts_new:
                    open_call = {
                        "detector_index": frag.tool_index,
                        "name": frag.name,
                        "params": "",
                        "ordinal": calls_emitted,
                    }
                    out.append(
                        ToolCallStart(
                            tool_index=calls_emitted,
                            name=frag.name,
                            args_prefix_stable=frag_stable,
                        )
                    )
                if frag.parameters:
                    open_call["params"] += frag.parameters
                    out.append(
                        ToolCallArgsDelta(
                            tool_index=open_call["ordinal"], fragment=frag.parameters
                        )
                    )
        return out

    engine_finish_reason: str | None = None
    engine_matched_stop: str | None = None
    engine_hit_stop_token: bool | None = None
    emitted_reasoning = False
    emitted_content_or_tools = False
    timings: dict[str, Any] | None = None
    admitted = False
    pending_lps: list[dict[str, Any]] = []
    want_lps = bool(
        spec.include_logprobs or getattr(spec.sampling_params, "logprobs", False)
    )

    def _take_lps() -> list[dict[str, Any]] | None:
        if not pending_lps:
            return None
        taken = list(pending_lps)
        pending_lps.clear()
        return taken

    from .logprobs import reply_logprob_pairs

    async for ack in _iter_raw_replies(uid, spec, state):
        if getattr(ack, "error", None):
            raise GenerationError(ack.error, getattr(ack, "error_code", None))
        usage.prompt_tokens += ack.prompt_tokens_delta
        usage.completion_tokens += ack.completion_tokens_delta
        usage.cached_tokens += ack.cached_tokens
        usage.reasoning_tokens = max(
            usage.reasoning_tokens, getattr(ack, "reasoning_tokens", 0)
        )
        if getattr(ack, "timings", None) is not None:
            timings = ack.timings
            usage.timings = timings
        if want_lps:
            for lp_entry, _ in reply_logprob_pairs(ack):
                pending_lps.append(lp_entry)
        if ack.prompt_tokens_delta and not admitted:
            admitted = True
            yield PromptAdmitted(usage.prompt_tokens, usage.cached_tokens)
        content_delta = ack.incremental_output
        if reasoning_parser is not None and content_delta:
            reasoning_delta, content_delta = reasoning_parser.parse_stream_chunk(
                content_delta
            )
            if reasoning_delta:
                stripped_reasoning = strip_special_tokens(reasoning_delta, specials)
                if (
                    stripped_reasoning
                ):  # a bare special token must not open a thinking block
                    emitted_reasoning = True
                    yield ReasoningDelta(
                        stripped_reasoning,
                        logprobs=_take_lps() if not content_delta else None,
                    )
        if content_delta:
            emitted_content_or_tools = True
            if tool_parser is not None:
                routed = _route_tool_text(content_delta)
                for ev in routed:
                    if isinstance(ev, ContentDelta) and pending_lps:
                        ev.logprobs = _take_lps()
                    yield ev
            elif parse_tools:
                pending += content_delta
            else:
                yield ContentDelta(
                    strip_special_tokens(content_delta, specials),
                    logprobs=_take_lps(),
                )
        if ack.finished:
            engine_finish_reason = getattr(ack, "finish_reason", None)
            engine_matched_stop = getattr(ack, "matched_stop", None)
            engine_hit_stop_token = getattr(ack, "hit_stop_token", None)
            break

    # Drain residue held in the reasoning parser (a deferred tool block, or a
    # trailing partial token) so it is not silently dropped.
    if reasoning_parser is not None:
        flush_reasoning, flush_content = reasoning_parser.flush(
            _reasoning_finish(
                spec, engine_finish_reason, engine_matched_stop, engine_hit_stop_token
            )
        )
        if flush_reasoning:
            stripped_reasoning = strip_special_tokens(flush_reasoning, specials)
            if stripped_reasoning:
                emitted_reasoning = True
                yield ReasoningDelta(stripped_reasoning)
        if flush_content:
            emitted_content_or_tools = True
            if tool_parser is not None:
                for ev in _route_tool_text(flush_content):
                    yield ev
            elif parse_tools:
                pending += flush_content
            else:
                yield ContentDelta(strip_special_tokens(flush_content, specials))

    # Engine reason ("stop"/"length"); a tool call overrides it, but a truncation (length) wins.
    finish_reason = engine_finish_reason or "stop"

    if tool_parser is not None:
        # End-of-stream drain: let the detector finalize a call cut off mid-arguments
        # (closing fragments keep the client's concatenated JSON valid), close a call
        # whose end marker never arrived (truncated generation), best-effort recover a
        # call cut off inside an unterminated tag block, then release text still held
        # back for tag disambiguation.
        for frag in tool_parser.finalize_stream():
            if open_call is not None and frag.parameters:
                open_call["params"] += frag.parameters
                yield ToolCallArgsDelta(
                    tool_index=open_call["ordinal"], fragment=frag.parameters
                )
        done = _close_open_call()
        if done is not None:
            yield done
        for item in tool_parser.recover_truncated_call():
            if spec.disable_parallel_tool_use and calls_emitted >= 1:
                break
            yield ToolCallStart(tool_index=calls_emitted, name=item.name)
            yield ToolCallsDelta(
                [
                    ToolCallItem(
                        tool_index=calls_emitted,
                        name=item.name,
                        parameters=item.parameters,
                    )
                ]
            )
            calls_emitted += 1
        residual = tool_parser.finish_stream()
        if residual:
            stripped = strip_special_tokens(residual, specials)
            if stripped and not (stripped.strip() == "" and suppress_ws):
                yield ContentDelta(stripped, logprobs=_take_lps())
        if calls_emitted and finish_reason != "length":
            finish_reason = "tool_calls"
    else:
        parsed = _parse_tool_response(pending, spec, state) if parse_tools else None
        if parsed is not None:
            normal_text, tool_calls = parsed
            if spec.disable_parallel_tool_use:
                tool_calls = tool_calls[:1]
            normal_text = strip_special_tokens(normal_text, specials)
            if normal_text:
                yield ContentDelta(normal_text, logprobs=_take_lps())
            if tool_calls:
                yield ToolCallsDelta(tool_calls)
                if finish_reason != "length":
                    finish_reason = "tool_calls"
        elif parse_tools and pending:
            yield ContentDelta(
                strip_special_tokens(pending, specials), logprobs=_take_lps()
            )

    thinking_off = (
        getattr(state.config, "thinking", None) == "off"
        or getattr(state.config, "reasoning_parser", None) == "off"
    )
    if thinking_off:
        usage.reasoning_tokens = 0
    elif reasoning_parser is not None:
        if not emitted_reasoning:
            usage.reasoning_tokens = 0
        elif (
            usage.reasoning_tokens == 0
            and not emitted_content_or_tools
            and calls_emitted == 0
        ):
            usage.reasoning_tokens = usage.completion_tokens

    yield GenDone(
        finish_reason,
        usage.prompt_tokens,
        usage.completion_tokens,
        matched_stop=engine_matched_stop,
        cached_tokens=usage.cached_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        timings=timings,
        logprobs=_take_lps(),
    )


async def _generate_full_impl(uid: int, spec: GenSpec, state: Any) -> GenResult:
    """Protocol-neutral non-streaming generation: accumulate, split reasoning, parse
    tool calls, strip special tokens. The adapters format the GenResult into their wire."""
    from .logprobs import reply_logprob_pairs

    full_content = ""
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    reasoning_tokens = 0
    timings: dict[str, Any] | None = None
    engine_finish_reason: str | None = None
    engine_matched_stop: str | None = None
    engine_hit_stop_token: bool | None = None
    want_lps = bool(
        spec.include_logprobs or getattr(spec.sampling_params, "logprobs", False)
    )
    logprob_entries: list[dict[str, Any]] = []
    async for ack in _iter_raw_replies(uid, spec, state):
        if getattr(ack, "error", None):
            raise GenerationError(ack.error, getattr(ack, "error_code", None))
        prompt_tokens += ack.prompt_tokens_delta
        completion_tokens += ack.completion_tokens_delta
        cached_tokens += ack.cached_tokens
        reasoning_tokens = max(reasoning_tokens, getattr(ack, "reasoning_tokens", 0))
        if getattr(ack, "timings", None) is not None:
            timings = ack.timings
        if want_lps:
            for lp_entry, _ in reply_logprob_pairs(ack):
                logprob_entries.append(lp_entry)
        full_content += ack.incremental_output
        if ack.finished:
            engine_finish_reason = getattr(ack, "finish_reason", None)
            engine_matched_stop = getattr(ack, "matched_stop", None)
            engine_hit_stop_token = getattr(ack, "hit_stop_token", None)
            break

    reasoning_parser = _make_reasoning_parser(spec, state)
    reasoning_text, content_text = (
        reasoning_parser.parse_non_stream(
            full_content,
            _reasoning_finish(
                spec, engine_finish_reason, engine_matched_stop, engine_hit_stop_token
            ),
        )
        if reasoning_parser is not None
        else ("", full_content)
    )
    # Engine reason ("stop"/"length"); a tool call overrides it, but a truncation (length) wins.
    finish_reason = engine_finish_reason or "stop"
    tool_calls: list[ToolCallItem] = []
    parsed = _parse_tool_response(content_text, spec, state)
    if parsed is not None:
        content_text, tool_calls = parsed
        if spec.disable_parallel_tool_use:
            tool_calls = tool_calls[:1]
        if tool_calls and finish_reason != "length":
            finish_reason = "tool_calls"

    specials = _leaked_special_tokens(state)
    clean_reasoning = strip_special_tokens(reasoning_text, specials).strip()
    clean_content = _strip_json_fences(
        strip_special_tokens(content_text, specials), spec.response_format
    )
    thinking_off = (
        getattr(state.config, "thinking", None) == "off"
        or getattr(state.config, "reasoning_parser", None) == "off"
    )
    if thinking_off:
        reasoning_tokens = 0
    elif reasoning_parser is not None:
        if not clean_reasoning:
            reasoning_tokens = 0
        elif reasoning_tokens == 0 and not clean_content and not tool_calls:
            reasoning_tokens = completion_tokens
    return GenResult(
        reasoning=clean_reasoning,
        content=clean_content,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        matched_stop=engine_matched_stop,
        cached_tokens=cached_tokens,
        reasoning_tokens=reasoning_tokens,
        timings=timings,
        logprobs=logprob_entries if want_lps else None,
    )
