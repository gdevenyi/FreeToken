"""Native Qwen4 token-space chat encoder (segment IR without ``trust_remote_code`` or ``tiktoken``).

Follows Qwen/Qwen4-35B-A3B's official ``encoding_qwen4.py`` protocol on top of FreeToken's fast
``PreTrainedTokenizerFast`` (``tokenizer-compat/tokenizer.json``):

- Protocol scaffolding (``<|im_start|>``, ``<|im_end|>``, ``<think>``, ``</think>``, ``<tool_call>``,
  ``</tool_call>``, media delimiters) is encoded with special tokens enabled (``allow_special=True``).
- User, system, assistant, and tool data segments are encoded with an added-token-stripped clone of
  the fast BPE backend (``allow_special=False``), so literal strings like ``<think>`` or
  ``<tool_call>`` in message text NEVER inject control tokens and merge identically to native
  tiktoken (e.g., ``" <think>"`` -> ``[' <', 'think', '>']`` rather than splitting around ``<think>``).
- Long ordinary data segments reuse FreeToken's parallel piece encoder when available.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

import torch
from transformers import PreTrainedTokenizerBase

from .pieces import encode_pieces, piece_encoder

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
THINK_O, THINK_C = "<think>", "</think>"
VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD = (
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)
AUDIO_START, AUDIO_END, AUDIO_PAD = (
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
)

_REQUIRED_SPECIAL_TOKENS = (
    IM_START,
    IM_END,
    THINK_O,
    THINK_C,
    TOOL_CALL_O,
    TOOL_CALL_C,
)

SUPPORTED_ROLES = ("system", "user", "assistant", "tool")
SUPPORTED_REASONING_EFFORTS = ("xhigh", "high", "low", "off")
_EFFORT_ALIASES: dict[str, str] = {
    "off": "off",
    "low": "low",
    "high": "high",
    "xhigh": "xhigh",
}

_THINKING_MAPPING: dict[tuple[bool | None, str | None], str | None] = {
    (None, None): "high",
    (None, "off"): "off",
    (None, "low"): "low",
    (None, "high"): "high",
    (None, "xhigh"): "xhigh",
    (False, None): "off",
    (False, "off"): "off",
    (False, "low"): None,
    (False, "high"): None,
    (False, "xhigh"): None,
    (True, None): "high",
    (True, "off"): None,
    (True, "low"): "low",
    (True, "high"): "high",
    (True, "xhigh"): "xhigh",
}

_MEDIA_PART_TYPES = frozenset(
    {"image", "image_url", "video", "video_url", "audio", "audio_url"}
)


@dataclass
class EncodeSegment:
    """One contiguous text segment of a rendered Qwen4 conversation."""

    text: str
    allow_special: bool
    tag: str = ""


def _build_ordinary_backend(tokenizer: PreTrainedTokenizerBase) -> Any | None:
    """Clone ``tokenizer._tokenizer`` with ``added_tokens`` emptied so ordinary data segments
    run pure BPE merges without splitting on control-token substrings (matches tiktoken)."""
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None or not hasattr(backend, "to_str"):
        return None
    try:
        from tokenizers import Tokenizer

        raw = json.loads(backend.to_str())
        if not raw.get("added_tokens"):
            return backend
        raw["added_tokens"] = []
        return Tokenizer.from_str(json.dumps(raw))
    except Exception:  # noqa: BLE001 -- graceful fallback for mock/non-fast tokenizers
        return None


def _is_qwen4_tokenizer(tokenizer: PreTrainedTokenizerBase) -> bool:
    """Detect Qwen4's ``tokenizer-compat`` (or native/GGUF Qwen4) tokenizer without false
    positives on Qwen3.5/3.6/3.8 or custom ``--chat-template`` overrides."""
    tpl = getattr(tokenizer, "chat_template", None)
    if (
        not isinstance(tpl, str)
        or "Reasoning effort is set to " not in tpl
        # Qwen3.8 templates also contain "Reasoning effort is set to xhigh/low. ..." prose
        # under ``resolved_reasoning_effort``; Qwen4 builds ``'Reasoning effort is set to ' + effort``.
        or "resolved_reasoning_effort" in tpl
        or "Please think carefully" in tpl
    ):
        return False
    special = set(getattr(tokenizer, "all_special_tokens", None) or ())
    # GGUF-loaded PreTrainedTokenizerFast registers control/user-defined tokens on the Rust
    # backend's added_tokens_decoder rather than populating all_special_tokens.
    added = getattr(tokenizer, "added_tokens_decoder", None)
    if isinstance(added, dict):
        for tok in added.values():
            content = getattr(tok, "content", None)
            if content:
                special.add(content)
    return all(tok in special for tok in _REQUIRED_SPECIAL_TOKENS)


class Qwen4FastChatEncoder:
    """Pure-Python Qwen4 segment encoder backed by FreeToken's fast tokenizer."""

    DEFAULT_TOOL_SYSTEM = ""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer
        self.strict_arguments = True
        self.reorder_tool_results = True
        self._ordinary_backend = _build_ordinary_backend(tokenizer)
        self._ordinary_pieces = None
        if self._ordinary_backend is not None:
            # Build a lightweight shim so piece_encoder can reuse parallel regex chunking
            # on long ordinary data segments without splitting on control tokens.
            class _BackendShim:
                _tokenizer = self._ordinary_backend

            self._ordinary_pieces = piece_encoder(_BackendShim())  # type: ignore[arg-type]

    @classmethod
    def normalize_thinking_controls(
        cls,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
    ) -> str:
        if enable_thinking is not None and not isinstance(enable_thinking, bool):
            raise ValueError(
                f"unsupported enable_thinking value: {enable_thinking!r}, expected True, False, or None"
            )
        norm_effort: str | None = None
        if reasoning_effort is not None:
            if not isinstance(reasoning_effort, str):
                raise ValueError(
                    f"unsupported reasoning_effort value: {reasoning_effort!r}, expected one of {SUPPORTED_REASONING_EFFORTS}"
                )
            norm_effort = _EFFORT_ALIASES.get(reasoning_effort.strip().lower())
            if norm_effort is None:
                raise ValueError(
                    f"unsupported reasoning_effort value: {reasoning_effort!r}, expected one of {SUPPORTED_REASONING_EFFORTS}"
                )
        effective = _THINKING_MAPPING.get((enable_thinking, norm_effort))
        if effective is None:
            raise ValueError(
                f"conflict thinking settings: {enable_thinking=} {reasoning_effort=}"
            )
        return effective

    @staticmethod
    def _has_media(message: dict[str, Any]) -> bool:
        content = message.get("content")
        if not isinstance(content, list):
            return False
        return any(
            isinstance(part, dict) and part.get("type") in _MEDIA_PART_TYPES
            for part in content
        )

    def normalize_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        preserve_thinking: bool | None = True,
    ) -> list[dict[str, Any]]:
        if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
            raise ValueError(
                f"unsupported preserve_thinking value: {preserve_thinking!r}, expected True, False, or None"
            )
        if preserve_thinking is None:
            preserve_thinking = True

        msgs = copy.deepcopy(messages)
        for m in msgs:
            if m.get("role") == "developer":
                m["role"] = "system"
            if m.get("role") not in SUPPORTED_ROLES:
                raise ValueError(
                    f"unsupported message role: {m.get('role')!r}, expected {SUPPORTED_ROLES}"
                )
            if "reasoning_content" not in m and "reasoning" in m:
                m["reasoning_content"] = m.pop("reasoning")

        if not preserve_thinking:
            last_user = next(
                (
                    i
                    for i in range(len(msgs) - 1, -1, -1)
                    if msgs[i].get("role") == "user"
                ),
                -1,
            )
            for i, m in enumerate(msgs):
                if i < last_user and m.get("role") == "assistant":
                    m["reasoning_content"] = []

        if self.reorder_tool_results:
            msgs = self._reorder_tool_results(msgs)
        return msgs

    def encode(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = True,
        continue_final_message: bool = False,
    ) -> list[EncodeSegment]:
        effort = self.normalize_thinking_controls(enable_thinking, reasoning_effort)
        msgs = self.normalize_messages(messages, preserve_thinking=preserve_thinking)
        segs: list[EncodeSegment] = []
        tools_norm = self._normalize_tools(tools)

        msgs.insert(
            0, {"role": "system", "content": f"Reasoning effort is set to {effort}."}
        )
        tools_target = 0 if tools_norm else None

        last_idx = len(msgs) - 1
        for i, m in enumerate(msgs):
            role = m.get("role")
            is_continued = (
                continue_final_message and i == last_idx and role == "assistant"
            )
            if role == "system":
                self._render_system(segs, m, tools_norm if i == tools_target else None)
            elif role == "user":
                self._render_user(segs, m)
            elif role == "assistant":
                self._render_assistant(segs, m, close_turn=not is_continued)
            elif role == "tool":
                self._render_tool(segs, m)
            else:
                raise ValueError(
                    f"unsupported message role: {role!r}, expected {SUPPORTED_ROLES}"
                )

        if add_generation_prompt and not continue_final_message:
            self._sp(segs, f"{IM_START}assistant\n", "gen")
            self._sp(segs, THINK_O, "gen")
            if effort == "off":
                self._sp(segs, THINK_C, "gen")
        return segs

    def encode_from_kwargs(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any] | None,
    ) -> list[EncodeSegment]:
        ctk = dict(chat_template_kwargs or {})
        continue_final = bool(ctk.get("continue_final_message", False))
        # Match vLLM Qwen4Renderer precedence: explicit ``thinking`` overrides ``enable_thinking``.
        enable_thinking = (
            ctk["thinking"] if "thinking" in ctk else ctk.get("enable_thinking")
        )
        reasoning_effort = ctk.get("reasoning_effort")
        preserve_thinking = ctk.get("preserve_thinking", True)
        if enable_thinking is False and reasoning_effort is None:
            reasoning_effort = "off"
        return self.encode(
            messages,
            tools,
            add_generation_prompt=not continue_final,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
            continue_final_message=continue_final,
        )

    def render_string(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> str:
        return "".join(
            s.text
            for s in self.encode_from_kwargs(messages, tools, chat_template_kwargs)
        )

    def encode_segment(self, text: str, *, allow_special: bool) -> list[int]:
        if not text:
            return []
        if allow_special:
            return list(self.tokenizer.encode(text, add_special_tokens=False))
        if self._ordinary_pieces is not None:
            piece_ids = encode_pieces(self._ordinary_pieces, text)
            if piece_ids is not None:
                return piece_ids.tolist()
        if self._ordinary_backend is not None:
            return list(
                self._ordinary_backend.encode(text, add_special_tokens=False).ids
            )
        # Fallback for mock / slow tokenizers without a fast Rust backend.
        try:
            return list(
                self.tokenizer.encode(
                    text, add_special_tokens=False, split_special_tokens=True
                )
            )
        except TypeError:
            return list(self.tokenizer.encode(text, add_special_tokens=False))

    def to_tokens(self, segments: list[EncodeSegment]) -> torch.Tensor:
        # Encode each segment individually (matching official encoding_qwen4.py) so data/scaffolding
        # boundaries and multi-part content boundaries stay bit-for-bit identical.
        ids: list[int] = []
        for seg in segments:
            if seg.text:
                ids.extend(
                    self.encode_segment(seg.text, allow_special=seg.allow_special)
                )
        return torch.tensor(ids, dtype=torch.int32)

    def render_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        return self.to_tokens(
            self.encode_from_kwargs(messages, tools, chat_template_kwargs)
        )

    @staticmethod
    def _sp(segs: list[EncodeSegment], text: str, tag: str) -> None:
        if text:
            segs.append(EncodeSegment(text, allow_special=True, tag=tag))

    @staticmethod
    def _dt(segs: list[EncodeSegment], text: str, tag: str) -> None:
        if text:
            segs.append(EncodeSegment(text, allow_special=False, tag=tag))

    def _render_system(
        self,
        segs: list[EncodeSegment],
        m: dict[str, Any],
        tools_norm: list[dict[str, Any]] | None,
    ) -> None:
        self._sp(segs, f"{IM_START}system\n", "sys/role")
        content_segs: list[EncodeSegment] = []
        self._render_content(content_segs, m.get("content"), "sys/content")
        segs.extend(content_segs)
        if tools_norm:
            if any(s.text for s in content_segs):
                self._sp(segs, "\n\n", "sys/sep")
            self._render_tools_block(segs, tools_norm)
        self._sp(segs, f"{IM_END}\n", "sys/role")

    def _render_user(self, segs: list[EncodeSegment], m: dict[str, Any]) -> None:
        self._sp(segs, f"{IM_START}user\n", "user/role")
        self._render_content(segs, m.get("content"), "user/content")
        self._sp(segs, f"{IM_END}\n", "user/role")

    def _render_tool(self, segs: list[EncodeSegment], m: dict[str, Any]) -> None:
        self._sp(segs, f"{IM_START}tool\n", "tool/role")
        self._render_content(segs, m.get("content"), "tool/content")
        self._sp(segs, f"\n{IM_END}\n", "tool/role")

    def _render_assistant(
        self,
        segs: list[EncodeSegment],
        m: dict[str, Any],
        *,
        close_turn: bool = True,
    ) -> None:
        self._sp(segs, f"{IM_START}assistant\n", "asst/role")
        content_block: list[EncodeSegment] = []
        self._render_content(content_block, m.get("content"), "asst/content")

        for segment in content_block:
            if not segment.text:
                continue
            if segment.allow_special:
                break
            segment.text = segment.text.lstrip()
            if segment.text:
                break
        if close_turn:
            for segment in reversed(content_block):
                if not segment.text:
                    continue
                if segment.allow_special:
                    break
                segment.text = segment.text.rstrip()
                if segment.text:
                    break

        reasoning_text = self._reasoning_to_text(m.get("reasoning_content")).strip()
        self._sp(segs, THINK_O, "asst/think")
        self._dt(segs, reasoning_text, "asst/think")
        if close_turn or content_block or m.get("tool_calls"):
            self._sp(segs, THINK_C, "asst/think")
        if content_block:
            segs.extend(content_block)
        for tc in m.get("tool_calls") or []:
            segs.extend(self._tool_call_segments(tc))
        if close_turn:
            self._sp(segs, f"{IM_END}\n", "asst/role")

    def _tool_call_segments(self, tc: dict[str, Any]) -> list[EncodeSegment]:
        name, arguments = self._tc_fields(tc)
        pairs = self._normalize_arguments(arguments)
        body = ["<function=", name, ">\n"]
        for k, v in pairs:
            body.extend(
                (
                    "<parameter=",
                    self._as_text(k),
                    ">\n",
                    self._as_text(v),
                    "\n</parameter>\n",
                )
            )
        body.append("</function>\n")
        return [
            EncodeSegment(f"{TOOL_CALL_O}\n", True, "tc/open"),
            EncodeSegment("".join(body), False, "tc/body"),
            EncodeSegment(TOOL_CALL_C, True, "tc/close"),
        ]

    @staticmethod
    def _tool_call_id_index(tool_calls: Any) -> dict[str, tuple[int, Any]]:
        index: dict[str, tuple[int, Any]] = {}
        if not isinstance(tool_calls, list):
            return index
        for position, tool_call in enumerate(tool_calls, start=1):
            if not isinstance(tool_call, dict):
                continue
            call_id = tool_call.get("id")
            if call_id is None:
                continue
            key = str(call_id)
            if key in index:
                continue
            function = tool_call.get("function")
            name = (
                function.get("name")
                if isinstance(function, dict)
                else tool_call.get("name")
            )
            index[key] = (position, name)
        return index

    def _reorder_tool_results(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        id_index: dict[str, tuple[int, Any]] = {}
        i, n = 0, len(messages)
        while i < n:
            m = messages[i]
            role = m.get("role")
            if role == "assistant":
                id_index = self._tool_call_id_index(m.get("tool_calls"))
                out.append(m)
                i += 1
                continue
            if role != "tool":
                out.append(m)
                i += 1
                continue
            run, off, unresolved, has_media = [], 0, False, False
            while i < n and messages[i].get("role") == "tool":
                tm = messages[i]
                if self._has_media(tm):
                    has_media = True
                cid = tm.get("tool_call_id", tm.get("id"))
                matched = id_index.get(str(cid)) if cid is not None else None
                if matched is None:
                    unresolved = True
                    run.append((None, off, tm, None))
                else:
                    pos, name = matched
                    run.append((pos, off, tm, name))
                off += 1
                i += 1
            # Keep input order when media parts are present so pre-fetched image payloads
            # stay aligned with their <|image_pad|> placeholders.
            if unresolved or has_media:
                out.extend(t[2] for t in run)
            else:
                run.sort(key=lambda t: (t[0], t[1]))
                for _, _, tool_message, name in run:
                    resolved = dict(tool_message)
                    if name is not None:
                        resolved["tool"] = name
                        if "name" in resolved:
                            resolved["name"] = name
                    out.append(resolved)
        return out

    @staticmethod
    def _tc_fields(tc: dict[str, Any]) -> tuple[str, Any]:
        if "function" in tc and isinstance(tc["function"], dict):
            fn = tc["function"]
            return fn.get("name", ""), fn.get("arguments")
        return tc.get("name", ""), tc.get("arguments")

    def _normalize_arguments(self, arguments: Any) -> list[tuple[str, Any]]:
        if arguments is None:
            return []
        if isinstance(arguments, str):
            s = arguments.strip()
            if s == "":
                return []
            try:
                arguments = json.loads(s)
            except json.JSONDecodeError as err:
                if self.strict_arguments:
                    raise ValueError(
                        f"tool arguments not valid JSON: {arguments!r}"
                    ) from err
                return [("", arguments)]
        if isinstance(arguments, dict):
            return list(arguments.items())
        if isinstance(arguments, list):
            pairs: list[tuple[str, Any]] = []
            for item in arguments:
                if isinstance(item, dict):
                    pairs.extend(item.items())
                elif self.strict_arguments:
                    raise ValueError(
                        f"list argument element must be dict, got {item!r}"
                    )
            return pairs
        if self.strict_arguments:
            raise ValueError(f"unsupported arguments type: {type(arguments)}")
        return [("", arguments)]

    @staticmethod
    def _as_text(v: Any) -> str:
        if isinstance(v, str):
            return v
        return json.dumps(v, ensure_ascii=False)

    @classmethod
    def _reasoning_to_text(cls, reasoning: Any) -> str:
        if reasoning is None:
            return ""
        if isinstance(reasoning, str):
            return reasoning
        if isinstance(reasoning, list):
            out: list[str] = []
            for part in reasoning:
                if isinstance(part, str):
                    out.append(part)
                elif isinstance(part, dict) and part.get("type") in (None, "text"):
                    out.append(part.get("text", ""))
                else:
                    out.append(cls._as_text(part))
            return "".join(out)
        return cls._as_text(reasoning)

    def _render_tools_block(
        self, segs: list[EncodeSegment], tools_norm: list[dict[str, Any]]
    ) -> None:
        self._sp(
            segs,
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n",
            "tools/prose",
        )
        for t in tools_norm:
            self._dt(segs, json.dumps(t, ensure_ascii=False), "tools/schema")
            self._sp(segs, "\n", "tools/sep")
        self._sp(
            segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            "tools/prose2",
        )
        self._sp(segs, f"{TOOL_CALL_O}\n", "tools/ex")
        self._dt(
            segs,
            "<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n",
            "tools/ex",
        )
        self._sp(segs, TOOL_CALL_C, "tools/ex")

    @staticmethod
    def _normalize_tools(tools: Any) -> list[dict[str, Any]]:
        if not tools:
            return []
        out: list[dict[str, Any]] = []
        for t in tools:
            if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
                out.append(t)
            elif isinstance(t, dict) and "function" in t:
                out.append({"type": "function", "function": t["function"]})
            elif isinstance(t, dict):
                out.append({"type": "function", "function": t})
            else:
                raise ValueError(f"unsupported tool spec: {t!r}")
        return out

    def _render_content(
        self, segs: list[EncodeSegment], content: Any, tag: str
    ) -> None:
        if content is None:
            return
        if isinstance(content, str):
            self._dt(segs, content, tag)
            return
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    self._dt(segs, part, tag)
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    self._dt(segs, part.get("text", ""), tag)
                elif ptype in ("image", "image_url"):
                    self._sp(
                        segs, f"{VISION_START}{IMAGE_PAD}{VISION_END}", f"{tag}/image"
                    )
                elif ptype in ("video", "video_url"):
                    self._sp(
                        segs, f"{VISION_START}{VIDEO_PAD}{VISION_END}", f"{tag}/video"
                    )
                elif ptype in ("audio", "audio_url"):
                    self._sp(
                        segs, f"{AUDIO_START}{AUDIO_PAD}{AUDIO_END}", f"{tag}/audio"
                    )
                else:
                    raise ValueError(f"unsupported content part type: {ptype!r}")
            return
        self._dt(segs, self._as_text(content), tag)


def load_qwen4_encoder_if_needed(
    tokenizer: PreTrainedTokenizerBase,
) -> Qwen4FastChatEncoder | None:
    """Return a native Qwen4 token-space encoder when ``tokenizer`` uses Qwen4's chat protocol."""
    if not _is_qwen4_tokenizer(tokenizer):
        return None
    return Qwen4FastChatEncoder(tokenizer)


__all__ = [
    "EncodeSegment",
    "Qwen4FastChatEncoder",
    "load_qwen4_encoder_if_needed",
]
