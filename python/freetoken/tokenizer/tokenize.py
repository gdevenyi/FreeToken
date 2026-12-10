from __future__ import annotations

import bisect
import importlib.util
import itertools
import json
import os
import threading
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase

from freetoken.env import ENV
from freetoken.message import TokenizeMsg, UserMsg
from freetoken.utils import init_logger

if TYPE_CHECKING:
    from freetoken.mm.processor import MMProcessor

from .effort import (
    THINKING_OFF_KWARGS,
    THINKING_ON_KWARGS,
    EffortProfile,
    ThinkingProfile,
    effective_efforts,
    probe_effort_profile,
    probe_thinking_profile,
    quantize_effort,
    thinking_off_kwargs,
)
from .inline_system import (
    has_inline_system,
    normalize_inline_system,
    probe_inline_system,
)
from .pieces import (
    _MAX_PIECES,
    _PIECE_CHARS,
    encode_pieces,
    piece_cuts,
    piece_encoder,
    warm,
)
from .qwen4_encoding import load_qwen4_encoder_if_needed

logger = init_logger(__name__)


def resolve_thinking_mode(
    chat_template_kwargs: dict[str, Any] | None, tools: Any | None
) -> str:
    """Resolve the thinking mode (``"thinking"`` or ``"chat"``) for a chat request.

    The single source of truth for this decision: the encode side
    (``_apply_dsv4_chat_encoder`` below) uses it to pick the prompt the model
    sees, and the frontend parse side (``server/openai_api.py``) imports it to
    decide whether the model's output begins inside a reasoning block. Keeping
    one implementation prevents the two sides from disagreeing. Thinking is on
    when tools are offered (dsv4 only emits well-formed tool calls in thinking
    mode) or when the caller requests it via ``chat_template_kwargs``.
    """
    ctk = chat_template_kwargs or {}
    mode = str(ctk.get("thinking_mode") or "chat")
    # Accept both spellings: minimax-m3's dialect and the chat/thinking one dsv4 validates.
    mode = _THINKING_MODE_DIALECT.get(mode, mode)
    if tools or ctk.get("enable_thinking") or ctk.get("thinking"):
        mode = "thinking"
    if mode not in ("chat", "thinking"):
        mode = "chat"
    return mode


_EFFORT_PROBE_MESSAGES = [{"role": "user", "content": "ping"}]

#: Broadcast ``thinking_mode`` values (the minimax-m3 dialect) and the chat/thinking
#: spelling that templates validating ``thinking_mode`` read instead (dsv4).
_THINKING_MODE_DIALECT = {"enabled": "thinking", "disabled": "chat"}


def _translate_thinking_mode(chat_template_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Translate a broadcast ``thinking_mode`` into the chat/thinking spelling."""
    mode = chat_template_kwargs.get("thinking_mode")
    mapped = _THINKING_MODE_DIALECT.get(mode) if isinstance(mode, str) else None
    if mapped is None:
        return chat_template_kwargs
    return {**chat_template_kwargs, "thinking_mode": mapped}


def _wants_chat_thinking_dialect(render: Callable[[dict[str, Any]], Any]) -> bool:
    """Whether a template rejects the broadcast ``thinking_mode`` dialect and accepts
    the translated chat/thinking spelling instead."""
    try:
        render(dict(THINKING_ON_KWARGS))
    except Exception:  # noqa: BLE001 -- rejection is the signal; confirm translated spelling works
        try:
            render(_translate_thinking_mode(dict(THINKING_ON_KWARGS)))
        except Exception:  # noqa: BLE001 -- unrelated template failure; do not translate
            return False
        return True
    return False


def join_system_contents(messages: list[dict[str, Any]]) -> str:
    """The contents of several system/developer messages as one system prompt, in order.
    Image content (a part list left by text flattening) cannot be joined into text: raise
    the error templates give for an image in the system turn."""
    contents = [m.get("content") for m in messages if m.get("content")]
    if any(not isinstance(c, str) for c in contents):
        raise ValueError("System message cannot contain images")
    return "\n\n".join(contents)


def _map_developer_role(
    messages: list[dict[str, Any]],
    chat_template: str | None,
    *,
    has_dsv4_encoder: bool = False,
    preserve_inline_system: bool = False,
) -> list[dict[str, Any]]:
    """OpenAI's ``developer`` role is the current spelling of ``system`` (clients such as pi
    and Codex send the system prompt that way by default). Most chat templates and the DSV4
    encoder do not know it and raise ("Unexpected message role"), so map it to ``system``
    unless a Jinja template explicitly handles ``developer``."""
    if (
        not has_dsv4_encoder
        and "developer" in str(chat_template or "")
        or not any(m.get("role") == "developer" for m in messages)
    ):
        return messages
    mapped = [
        {**m, "role": "system"} if m.get("role") == "developer" else m for m in messages
    ]
    if preserve_inline_system:
        # Merge only the leading run of system/developer messages; mid-turn system reminders
        # stay in place for normalize_inline_system.
        lead: list[dict[str, Any]] = []
        idx = 0
        while idx < len(mapped) and mapped[idx].get("role") == "system":
            lead.append(mapped[idx])
            idx += 1
        if len(lead) <= 1:
            return mapped
        return [{"role": "system", "content": join_system_contents(lead)}] + mapped[
            idx:
        ]
    # Templates such as Qwen's raise on a system message that is not first, so merge every
    # system/developer message into one leading system message.
    system = [m for m in mapped if m.get("role") == "system"]
    if len(system) == 1 and mapped[0] is system[0]:
        return mapped
    rest = [m for m in mapped if m.get("role") != "system"]
    return [{"role": "system", "content": join_system_contents(system)}] + rest


def _ids_below(ids: list[int], bound: int) -> bool:
    return min(ids) >= 0 and max(ids) < bound


def _render_directives(
    tool_choice_mode: str | None, response_format: dict[str, Any] | None
) -> str | None:
    parts: list[str] = []
    if tool_choice_mode == "required":
        parts.append(
            "You MUST respond by calling at least one of the provided tools. "
            "Do not reply with plain text only."
        )
    elif isinstance(tool_choice_mode, str) and tool_choice_mode.startswith("named:"):
        fn_name = tool_choice_mode.removeprefix("named:")
        parts.append(
            f"You MUST respond by calling the `{fn_name}` tool with valid JSON arguments "
            "matching its schema. Do not call any other tool or reply with plain text."
        )
    if isinstance(response_format, dict):
        fmt_type = response_format.get("type")
        if fmt_type == "json_object":
            parts.append(
                "You MUST output ONLY a valid JSON object. "
                "Do not wrap the JSON in markdown code fences or include any extra text."
            )
        elif fmt_type == "json_schema":
            js = response_format.get("json_schema")
            schema = (
                js.get("schema")
                if isinstance(js, dict)
                else response_format.get("schema")
            )
            schema_txt = (
                json.dumps(schema, ensure_ascii=False)
                if isinstance(schema, dict)
                else "{}"
            )
            parts.append(
                f"You MUST output ONLY valid JSON that strictly conforms to this JSON Schema: {schema_txt}. "
                "Do not wrap the JSON in markdown code fences or include any extra text."
            )
    return "\n\n".join(parts) if parts else None


def _inject_leading_directive(
    messages: list[dict[str, Any]], directive: str
) -> list[dict[str, Any]]:
    copied = [dict(m) for m in messages]
    if (
        copied
        and copied[0].get("role") in ("system", "developer")
        and isinstance(copied[0].get("content"), str)
    ):
        existing = copied[0]["content"]
        copied[0]["content"] = f"{existing}\n\n{directive}" if existing else directive
        return copied
    return [{"role": "system", "content": directive}, *copied]


_PREFIX_CACHE_MIN_CHARS = 2048
_PREFIX_CACHE_MIN_PREFIX_CHARS = 512
_PREFIX_CACHE_MAX_ENTRIES = 16
_PREFIX_CACHE_MAX_BYTES = 16 * 1024 * 1024
_LCP_BLOCK = 2048


def _common_prefix_len(a: str, b: str) -> int:
    """Exact longest common prefix length in Unicode code points using C-level slice memcmp."""
    if a == b:
        return len(a)
    n = min(len(a), len(b))
    i = 0
    while i + _LCP_BLOCK <= n and a[i : i + _LCP_BLOCK] == b[i : i + _LCP_BLOCK]:
        i += _LCP_BLOCK
    lo = i
    hi = min(n, i + _LCP_BLOCK)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _probe_word(backend: Any) -> str:
    added = backend.get_added_tokens_decoder()
    cap = min(int(backend.get_vocab_size(with_added_tokens=False)), 512)
    for tid in range(cap):
        if tid in added:
            continue
        try:
            s = backend.decode([tid], skip_special_tokens=True)
        except Exception:  # noqa: BLE001
            continue
        if s and s.isascii() and s.isalnum():
            return s
    return "a"


@dataclass
class _PrefixEntry:
    text: str
    ids: list[int]
    barriers: list[tuple[int, int]]  # (char_start, tok_idx)
    barrier_chars: list[int]
    approx_bytes: int


@dataclass
class _PrefixHit:
    cut: int
    barrier_id: int
    lcp: int
    hit_len: int
    prefix_ids: list[int]
    prefix_barriers: list[tuple[int, int]]


class PrefixCache:
    """Bounded thread-safe LRU incremental prefix cache for multi-turn tokenization.

    Ported from tessera ``frontend/tokenize/src/prefix_cache.rs`` (#2690 / ``bfe5c919``):
    splices multi-turn prompts ONLY at verified non-normalized added special-token
    boundaries (``not normalized and not lstrip and not rstrip and not single_word``),
    verified at load time with ``_verify_tokenizer`` and at runtime via
    ``tail_ids[0] == barrier_id`` and exact prefix length ``cut <= lcp - max_added_len``.
    Produces 100% bit-identical token IDs (``KL=0.0``).
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        *,
        min_cache_chars: int = _PREFIX_CACHE_MIN_CHARS,
        min_prefix_chars: int = _PREFIX_CACHE_MIN_PREFIX_CHARS,
        max_entries: int = _PREFIX_CACHE_MAX_ENTRIES,
        max_cache_bytes: int = _PREFIX_CACHE_MAX_BYTES,
    ) -> None:
        self.min_cache_chars = min_cache_chars
        self.min_prefix_chars = min_prefix_chars
        self.max_entries = max_entries
        self.max_cache_bytes = max_cache_bytes
        self._lock = threading.Lock()
        self._entries: list[_PrefixEntry] = []
        self._backend: Any = None
        self.safe_barriers: set[int] = set()
        self._sample_barrier: str | None = None
        self.max_added_len: int = 0
        self.exact_hits: int = 0
        self.prefix_hits: int = 0
        self.misses: int = 0

        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None or getattr(tokenizer, "split_special_tokens", False):
            return
        if not hasattr(backend, "get_added_tokens_decoder") or not hasattr(
            backend, "encode"
        ):
            return
        try:
            added = backend.get_added_tokens_decoder()
        except Exception:  # noqa: BLE001
            return

        sample_barrier: str | None = None
        max_added_len = 0
        safe: set[int] = set()
        for tid, tok in added.items():
            content = getattr(tok, "content", "") or ""
            max_added_len = max(max_added_len, len(content))
            if (
                content
                and not getattr(tok, "normalized", True)
                and not getattr(tok, "lstrip", True)
                and not getattr(tok, "rstrip", True)
                and not getattr(tok, "single_word", True)
            ):
                safe.add(int(tid))
                if sample_barrier is None or len(content) < len(sample_barrier):
                    sample_barrier = content

        self._backend = backend
        self.safe_barriers = safe
        self._sample_barrier = sample_barrier
        self.max_added_len = max_added_len
        self._verify_tokenizer(backend)

    @property
    def active(self) -> bool:
        return self._backend is not None and bool(self.safe_barriers)

    def _verify_tokenizer(self, backend: Any) -> None:
        if not self._sample_barrier:
            self.safe_barriers.clear()
            return
        plain = _probe_word(backend)
        barrier = self._sample_barrier
        for sep in ("", " "):
            prefix = f"{plain}{sep}"
            tail = f"{barrier}{sep}{plain}"
            full = f"{prefix}{tail}"
            try:
                e_full = backend.encode(full, add_special_tokens=False).ids
                e_pre = backend.encode(prefix, add_special_tokens=False).ids
                e_tail = backend.encode(tail, add_special_tokens=False).ids
            except Exception:  # noqa: BLE001
                self.safe_barriers.clear()
                return
            if list(e_pre) + list(e_tail) != list(e_full):
                self.safe_barriers.clear()
                return

    def _extract_barriers(
        self,
        ids: list[int],
        offsets: list[tuple[int, int]],
        char_base: int,
        tok_base: int,
    ) -> list[tuple[int, int]]:
        safe = self.safe_barriers
        out: list[tuple[int, int]] = []
        for i, (tid, (s, e)) in enumerate(zip(ids, offsets)):
            if e > s and tid in safe:
                out.append((char_base + s, tok_base + i))
        return out

    def _lookup_exact(self, text: str) -> list[int] | None:
        with self._lock:
            for idx, entry in enumerate(self._entries):
                if entry.text == text:
                    if idx != 0:
                        self._entries.insert(0, self._entries.pop(idx))
                    self.exact_hits += 1
                    return list(entry.ids)
        return None

    def _lookup_prefix(self, text: str) -> _PrefixHit | None:
        with self._lock:
            best_idx = -1
            best_lcp = 0
            for idx, entry in enumerate(self._entries):
                lcp = _common_prefix_len(entry.text, text)
                if lcp >= self.min_prefix_chars and lcp > best_lcp:
                    best_idx = idx
                    best_lcp = lcp
            if best_idx < 0:
                return None
            entry = self._entries[best_idx]
            limit = max(0, best_lcp - self.max_added_len)
            part = bisect.bisect_right(entry.barrier_chars, limit)
            for bi in range(part - 1, -1, -1):
                b_char, b_tok = entry.barriers[bi]
                if b_tok > 0 and b_char >= self.min_prefix_chars:
                    return _PrefixHit(
                        cut=b_char,
                        barrier_id=entry.ids[b_tok],
                        lcp=best_lcp,
                        hit_len=len(entry.text),
                        prefix_ids=entry.ids[:b_tok],
                        prefix_barriers=entry.barriers[:bi],
                    )
        return None

    def _encode_suffix(
        self, text: str, hit: _PrefixHit
    ) -> tuple[list[int], list[tuple[int, int]]] | None:
        enc = self._backend.encode(text[hit.cut :], add_special_tokens=False)
        tail_ids = enc.ids
        if not tail_ids or tail_ids[0] != hit.barrier_id:
            return None
        ids = hit.prefix_ids + list(tail_ids)
        barriers = hit.prefix_barriers + self._extract_barriers(
            tail_ids, enc.offsets, hit.cut, len(hit.prefix_ids)
        )
        return ids, barriers

    def _encode_full(
        self, text: str, piece_backend: Any | None
    ) -> tuple[list[int], list[tuple[int, int]]]:
        if piece_backend is not None and len(text) >= _PIECE_CHARS * 2:
            bounds = [
                0,
                *piece_cuts(text, min(_MAX_PIECES, len(text) // _PIECE_CHARS)),
                len(text),
            ]
            if len(bounds) > 2:
                encodings = piece_backend.encode_batch(
                    [text[a:b] for a, b in itertools.pairwise(bounds)],
                    add_special_tokens=False,
                )
                ids: list[int] = []
                barriers: list[tuple[int, int]] = []
                tok_base = 0
                for (a, _), enc in zip(itertools.pairwise(bounds), encodings):
                    piece_ids = enc.ids
                    barriers.extend(
                        self._extract_barriers(piece_ids, enc.offsets, a, tok_base)
                    )
                    ids.extend(piece_ids)
                    tok_base += len(piece_ids)
                return ids, barriers
        enc = self._backend.encode(text, add_special_tokens=False)
        ids = list(enc.ids)
        barriers = self._extract_barriers(ids, enc.offsets, 0, 0)
        return ids, barriers

    def _store(
        self,
        text: str,
        ids: list[int],
        barriers: list[tuple[int, int]],
        replace_hint: tuple[int, int, int] | None,
    ) -> None:
        approx_bytes = len(text) + len(ids) * 4 + len(barriers) * 16
        if approx_bytes > self.max_cache_bytes:
            return
        entry = _PrefixEntry(
            text=text,
            ids=ids,
            barriers=barriers,
            barrier_chars=[b[0] for b in barriers],
            approx_bytes=approx_bytes,
        )
        with self._lock:
            # Update matching conversation slot in place to prevent multi-turn lane thrash.
            if replace_hint is not None:
                cut, lcp, hit_len = replace_hint
                if lcp * 4 >= hit_len * 3:
                    for pos, cur in enumerate(self._entries):
                        if len(cur.text) == hit_len and cur.text[:cut] == text[:cut]:
                            self._entries.pop(pos)
                            break
            self._entries.insert(0, entry)
            total = sum(e.approx_bytes for e in self._entries)
            while len(self._entries) > self.max_entries or (
                total > self.max_cache_bytes and len(self._entries) > 1
            ):
                old = self._entries.pop()
                total -= old.approx_bytes

    def encode(
        self, text: str, *, piece_backend: Any | None = None
    ) -> torch.Tensor | None:
        if (
            not ENV.TOKENIZE_PREFIX_CACHE.current()
            or not self.active
            or len(text) < self.min_cache_chars
        ):
            return None
        exact = self._lookup_exact(text)
        if exact is not None:
            return torch.from_numpy(np.asarray(exact, dtype=np.int32))
        hit = self._lookup_prefix(text)
        if hit is not None:
            spliced = self._encode_suffix(text, hit)
            if spliced is not None:
                ids, barriers = spliced
                with self._lock:
                    self.prefix_hits += 1
                self._store(text, ids, barriers, (hit.cut, hit.lcp, hit.hit_len))
                return torch.from_numpy(np.asarray(ids, dtype=np.int32))
        with self._lock:
            self.misses += 1
        ids, barriers = self._encode_full(text, piece_backend)
        self._store(text, ids, barriers, None)
        return torch.from_numpy(np.asarray(ids, dtype=np.int32))


@dataclass
class _SegmentCacheEntry:
    seg_keys: list[tuple[str, bool]]
    seg_offsets: list[int]  # cumulative token count after each segment
    ids: list[int]
    approx_bytes: int


class SegmentPrefixCache:
    """Verified LRU segment-prefix cache for ``Qwen4FastChatEncoder`` segment lists.

    Each ``EncodeSegment(text, allow_special)`` is encoded independently by
    ``Qwen4FastChatEncoder.to_tokens``, so matching leading ``(text, allow_special)``
    segments is 100% bit-exact (``KL=0.0``) across multi-turn Qwen4 conversations.
    """

    def __init__(
        self,
        *,
        min_cache_chars: int = _PREFIX_CACHE_MIN_CHARS,
        max_entries: int = _PREFIX_CACHE_MAX_ENTRIES,
        max_cache_bytes: int = _PREFIX_CACHE_MAX_BYTES,
    ) -> None:
        self.min_cache_chars = min_cache_chars
        self.max_entries = max_entries
        self.max_cache_bytes = max_cache_bytes
        self._lock = threading.Lock()
        self._entries: list[_SegmentCacheEntry] = []
        self.exact_hits: int = 0
        self.prefix_hits: int = 0
        self.misses: int = 0

    def encode_segments(self, encoder: Any, segments: list[Any]) -> torch.Tensor:
        if not ENV.TOKENIZE_PREFIX_CACHE.current():
            return encoder.to_tokens(segments)
        non_empty = [seg for seg in segments if seg.text]
        total_chars = sum(len(seg.text) for seg in non_empty)
        if total_chars < self.min_cache_chars:
            return encoder.to_tokens(segments)
        seg_keys = [(seg.text, bool(seg.allow_special)) for seg in non_empty]
        best_prefix_segs = 0
        prefix_ids: list[int] = []
        prefix_offsets: list[int] = []
        replace_len: int | None = None

        with self._lock:
            for idx, entry in enumerate(self._entries):
                if entry.seg_keys == seg_keys:
                    if idx != 0:
                        self._entries.insert(0, self._entries.pop(idx))
                    self.exact_hits += 1
                    return torch.from_numpy(np.asarray(entry.ids, dtype=np.int32))
            best_idx = -1
            for idx, entry in enumerate(self._entries):
                limit = min(len(entry.seg_keys), len(seg_keys))
                k = 0
                while k < limit and entry.seg_keys[k] == seg_keys[k]:
                    k += 1
                if k > best_prefix_segs:
                    best_prefix_segs = k
                    best_idx = idx
            if best_idx >= 0 and best_prefix_segs > 0:
                entry = self._entries[best_idx]
                tok_cut = entry.seg_offsets[best_prefix_segs - 1]
                prefix_ids = entry.ids[:tok_cut]
                prefix_offsets = entry.seg_offsets[:best_prefix_segs]
                if best_prefix_segs * 4 >= len(entry.seg_keys) * 3:
                    replace_len = len(entry.seg_keys)

        ids = list(prefix_ids)
        seg_offsets = list(prefix_offsets)
        for seg in non_empty[best_prefix_segs:]:
            ids.extend(
                encoder.encode_segment(seg.text, allow_special=seg.allow_special)
            )
            seg_offsets.append(len(ids))

        approx_bytes = total_chars + len(ids) * 4 + len(seg_offsets) * 16
        with self._lock:
            if best_prefix_segs > 0:
                self.prefix_hits += 1
            else:
                self.misses += 1
            if approx_bytes <= self.max_cache_bytes:
                if replace_len is not None:
                    for pos, cur in enumerate(self._entries):
                        if (
                            len(cur.seg_keys) == replace_len
                            and cur.seg_keys[:best_prefix_segs]
                            == seg_keys[:best_prefix_segs]
                        ):
                            self._entries.pop(pos)
                            break
                self._entries.insert(
                    0,
                    _SegmentCacheEntry(
                        seg_keys=seg_keys,
                        seg_offsets=seg_offsets,
                        ids=ids,
                        approx_bytes=approx_bytes,
                    ),
                )
                total = sum(e.approx_bytes for e in self._entries)
                while len(self._entries) > self.max_entries or (
                    total > self.max_cache_bytes and len(self._entries) > 1
                ):
                    old = self._entries.pop()
                    total -= old.approx_bytes
        return torch.from_numpy(np.asarray(ids, dtype=np.int32))


class TokenizeManager:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        mm_processor: MMProcessor | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.mm_processor = mm_processor  # None: the model takes no images
        self._dsv4_encoder = _load_dsv4_encoder_if_needed(tokenizer)
        self._qwen4_encoder = (
            None
            if self._dsv4_encoder is not None
            else load_qwen4_encoder_if_needed(tokenizer)
        )
        self._effort_profile: EffortProfile | None = None
        self._thinking_profile: ThinkingProfile | None = None
        self._effort_lock = threading.Lock()
        self._thinking_dialect_lock = threading.Lock()
        self._chat_thinking_dialect: bool | None = None
        self._logged_effort_maps: set[tuple[Any, str | int | None]] = set()
        self._inline_system_lock = threading.Lock()
        self._inline_system_modes: dict[str, str] = {}
        # a long prompt without auto-added special tokens is encoded in pieces in parallel where bit-exact
        self._pieces = piece_encoder(tokenizer)
        # incremental verified PrefixCache (tessera #2690) for multi-turn prompts (KL=0.0)
        self._prefix_cache = PrefixCache(tokenizer)
        self._qwen4_segment_cache = SegmentPrefixCache()

    def warm(self) -> None:
        """Start the pieces encode's thread pool, so that the first long prompt does not."""
        if self._pieces is not None:
            warm(self._pieces)

    def tokenize(self, msgs: list[TokenizeMsg]) -> list[UserMsg]:
        results: list[UserMsg] = []
        # TODO: batch tokenization
        for msg in msgs:
            allowed = msg.sampling_params.allowed_token_ids
            # past the real vocabulary an id indexes the padded logits tail or beyond them
            if allowed and not _ids_below(allowed, len(self.tokenizer)):
                raise ValueError(
                    f"allowed_token_ids must be in [0, {len(self.tokenizer)})"
                )
            logprob_ids = getattr(msg.sampling_params, "logprob_token_ids", None)
            if logprob_ids and not _ids_below(logprob_ids, len(self.tokenizer)):
                raise ValueError(
                    f"logprob_token_ids must be in [0, {len(self.tokenizer)})"
                )
            if msg.input_ids is not None:
                # an id past the embedding rows would fault the engine, not just this request
                if msg.input_ids and not _ids_below(msg.input_ids, len(self.tokenizer)):
                    raise ValueError(
                        f"prompt token ids must be in [0, {len(self.tokenizer)})"
                    )
                ids = torch.tensor(msg.input_ids, dtype=torch.int32)
                results.append(
                    UserMsg(
                        uid=msg.uid, input_ids=ids, sampling_params=msg.sampling_params
                    )
                )
                continue
            explicit_special = getattr(msg, "add_special_tokens", None)
            if (
                self._qwen4_encoder is not None
                and isinstance(msg.text, list)
                and explicit_special is None
            ):
                messages, kwargs = self._prepare_chat_render(msg)
                if ENV.TOKENIZE_PREFIX_CACHE.current():
                    segments = self._qwen4_encoder.encode_from_kwargs(
                        messages, msg.tools, kwargs
                    )
                    input_ids = self._qwen4_segment_cache.encode_segments(
                        self._qwen4_encoder, segments
                    )
                else:
                    input_ids = self._qwen4_encoder.render_tokens(
                        messages, msg.tools, kwargs
                    )
            else:
                prompt = self.render_prompt(msg)
                # A jinja chat template owns every special token (HF's apply_chat_template
                # tokenizes with add_special_tokens=False for the same reason): tokenizers
                # that auto-add bos (muse-glimmer's, llama's) would otherwise double it --
                # the template already rendered one. Raw-string prompts honor explicit
                # add_special_tokens, or suppress BOS auto-insertion if prompt already starts with bos_token.
                if explicit_special is not None:
                    add_special = bool(explicit_special)
                else:
                    templated = (
                        isinstance(msg.text, list) and self._dsv4_encoder is None
                    )
                    add_special = not templated
                    if add_special and isinstance(prompt, str):
                        bos = getattr(self.tokenizer, "bos_token", None)
                        if isinstance(bos, str) and bos and prompt.startswith(bos):
                            add_special = False
                input_ids = (
                    self._prefix_cache.encode(prompt, piece_backend=self._pieces)
                    if not add_special and isinstance(prompt, str)
                    else None
                )
                if input_ids is None:
                    input_ids = (
                        encode_pieces(self._pieces, prompt)
                        if not add_special
                        and isinstance(prompt, str)
                        and self._pieces is not None
                        else None
                    )
                if input_ids is None:
                    input_ids = self.tokenizer.encode(  # type: ignore
                        prompt, return_tensors="pt", add_special_tokens=add_special
                    )
                input_ids = input_ids.view(-1).to(torch.int32)
            if msg.images:
                if self.mm_processor is None:
                    raise ValueError("image input is not supported for this model")
                mm = self.mm_processor.apply(input_ids, msg.images)
                results.append(
                    UserMsg(
                        uid=msg.uid,
                        input_ids=mm.input_ids,
                        sampling_params=msg.sampling_params,
                        mm_items=mm.mm_items,
                        mrope_positions=mm.mrope_positions,
                        mrope_delta=mm.mrope_delta,
                    )
                )
            else:
                results.append(
                    UserMsg(
                        uid=msg.uid,
                        input_ids=input_ids,
                        sampling_params=msg.sampling_params,
                    )
                )
        return results

    def _prepare_chat_render(
        self, msg: TokenizeMsg
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        assert isinstance(msg.text, list)
        kwargs = self._sanitize_effort(msg.chat_template_kwargs or {})
        if self._template_rejects_thinking_dialect():
            kwargs = _translate_thinking_mode(kwargs)
        if kwargs.get("enable_thinking") is False:
            kwargs = thinking_off_kwargs(kwargs, self.thinking_profile())
        raw_messages = msg.text
        # When grammar-constrained decoding is active on the sampler, do not mutate
        # messages[0] with format/tool prose directives — keeping the leading system
        # prompt byte-identical preserves GPU/host KV and GDN prefix cache hits across
        # requests with varying schemas or tool constraints. If no grammar backend is
        # installed, fall back to prompt directives so clients do not lose guidance.
        has_grammar_spec = (
            getattr(msg.sampling_params, "structured_output", None) is not None
        )
        if has_grammar_spec:
            from freetoken.grammar.backend import is_grammar_available

            skip_directive = is_grammar_available()
        else:
            skip_directive = False
        if not skip_directive:
            directive = _render_directives(
                getattr(msg, "tool_choice_mode", None),
                getattr(msg, "response_format", None),
            )
            if directive:
                raw_messages = _inject_leading_directive(raw_messages, directive)
        if self._qwen4_encoder is not None:
            messages = raw_messages
        else:
            messages = _map_developer_role(
                raw_messages,
                getattr(self.tokenizer, "chat_template", None),
                has_dsv4_encoder=self._dsv4_encoder is not None,
                preserve_inline_system=msg.inline_system_policy is not None,
            )
        if msg.inline_system_policy is not None:
            if msg.inline_system_policy not in ("auto", "preserve", "fold"):
                raise ValueError(
                    f"invalid inline system policy: {msg.inline_system_policy}"
                )
            if has_inline_system(messages):
                mode = msg.inline_system_policy
                if mode == "auto":
                    mode = self.inline_system_mode(msg.tools, kwargs)
                messages = normalize_inline_system(messages, mode)
        return messages, kwargs

    def render_prompt(self, msg: TokenizeMsg) -> str:
        """The template/encoder half of ``tokenize``, exposed so the frontend can
        validate a request before committing an SSE stream. Sanitizes
        ``reasoning_effort`` first: every render path (worker, frontend
        validation, count_tokens) must quantize identically."""
        if not isinstance(msg.text, list):
            return msg.text
        messages, kwargs = self._prepare_chat_render(msg)
        return self._render(messages, msg.tools, kwargs, images=msg.images)

    def inline_system_mode(
        self, tools: list[dict] | None, kwargs: dict[str, Any]
    ) -> str:
        key = json.dumps([tools, kwargs], sort_keys=True)
        with self._inline_system_lock:
            if key not in self._inline_system_modes:
                mode, reason = probe_inline_system(
                    lambda messages: self._render(
                        messages, deepcopy(tools), deepcopy(kwargs)
                    ),
                    self.tokenizer,
                )
                if len(self._inline_system_modes) >= 128:
                    self._inline_system_modes.pop(next(iter(self._inline_system_modes)))
                self._inline_system_modes[key] = mode
                logger.info("Anthropic inline system policy: %s (%s)", mode, reason)
            return self._inline_system_modes[key]

    def _render(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        chat_template_kwargs: dict[str, Any],
        *,
        images: list[bytes] | None = None,
    ) -> str:
        """Raw render, no effort sanitation — the probe needs unsupported values
        to actually reach the template so rejection is observable."""
        if self._qwen4_encoder is not None:
            return self._qwen4_encoder.render_string(
                messages, tools, chat_template_kwargs
            )
        messages = _map_developer_role(
            messages,
            getattr(self.tokenizer, "chat_template", None),
            has_dsv4_encoder=self._dsv4_encoder is not None,
        )
        if self._dsv4_encoder is not None:
            return _apply_dsv4_chat_encoder(
                self._dsv4_encoder, messages, tools, chat_template_kwargs, images=images
            )
        # Broadcast the effort in every spelling the ecosystem's templates read
        # (muse-glimmer grades ``reasoning_strength``; Jinja ignores undeclared
        # variables) -- the same rule the thinking toggles use. An explicit
        # caller-provided spelling wins over the broadcast.
        if "reasoning_effort" in chat_template_kwargs:
            chat_template_kwargs = dict(chat_template_kwargs)
            chat_template_kwargs.setdefault(
                "reasoning_strength", chat_template_kwargs["reasoning_effort"]
            )
        if tools is not None:
            chat_template_kwargs = {**chat_template_kwargs, "tools": tools}
        # continue_final_message (an OpenAI-compatible extra, as in vLLM / SGLang): the last
        # message is an assistant prefix the model must continue, so no generation prompt.
        chat_template_kwargs = dict(chat_template_kwargs)
        continue_final = bool(chat_template_kwargs.pop("continue_final_message", False))
        if continue_final:
            chat_template_kwargs["continue_final_message"] = True
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=not continue_final,
            **chat_template_kwargs,
        )
        assert isinstance(prompt, str)
        return prompt

    def effort_profile(self) -> EffortProfile:
        """The checkpoint's effort vocabulary, probed on first use and cached
        for the process lifetime."""
        with self._effort_lock:
            if self._effort_profile is None:
                self._effort_profile = probe_effort_profile(self._probe_render)
                logger.info(
                    "reasoning-effort profile: supported=%s default=%s",
                    sorted(self._effort_profile.supported) or "(none)",
                    self._effort_profile.default,
                )
            return self._effort_profile

    def thinking_profile(self) -> ThinkingProfile:
        """The checkpoint's thinking controls (toggle behavior + effort
        vocabulary), probed on first use and cached for the process lifetime.
        Feeds the /v1/cache/status gear derivation."""
        efforts = self.effort_profile()
        with self._effort_lock:
            if self._thinking_profile is None:
                self._thinking_profile = probe_thinking_profile(
                    self._probe_render, efforts
                )
            return self._thinking_profile

    def _probe_render(
        self, kwargs: dict[str, Any], tools: list[dict[str, Any]] | None
    ) -> str:
        # Same dialect translation as render_prompt, so the toggle profile probes the
        # kwargs the template will actually see rather than the ones it rejects.
        if self._template_rejects_thinking_dialect():
            kwargs = _translate_thinking_mode(kwargs)
        return self._render(_EFFORT_PROBE_MESSAGES, tools, kwargs)

    def _template_rejects_thinking_dialect(self) -> bool:
        """Whether this checkpoint's template raises on the broadcast ``thinking_mode``
        strings (dsv4) instead of ignoring them (M3, and templates without the knob).
        Probed once per process; the raw ``_render`` path is used so the translation
        below cannot mask the rejection it is meant to work around."""
        with self._thinking_dialect_lock:
            if self._chat_thinking_dialect is None:
                self._chat_thinking_dialect = _wants_chat_thinking_dialect(
                    lambda kwargs: self._render(_EFFORT_PROBE_MESSAGES, None, kwargs)
                )
                if self._chat_thinking_dialect:
                    logger.info(
                        "chat template rejects the broadcast thinking_mode dialect; "
                        "translating to chat/thinking"
                    )
            return self._chat_thinking_dialect

    def _sanitize_effort(self, chat_template_kwargs: dict[str, Any]) -> dict[str, Any]:
        if "reasoning_effort" not in chat_template_kwargs:
            return chat_template_kwargs
        raw = chat_template_kwargs.get("reasoning_effort")
        norm = raw.strip().lower() if isinstance(raw, str) else None
        # Qwen4 natively accepts reasoning_effort="off" (and OpenAI's "none" synonym); preserve
        # it instead of letting effort_profile drop it to the default "high" gear.
        if self._qwen4_encoder is not None and norm in ("off", "none"):
            if raw == "off":
                return chat_template_kwargs
            return {**chat_template_kwargs, "reasoning_effort": "off"}
        # For Jinja / non-Qwen4 templates (including Unsloth Qwen4/Qwen3.8 GGUFs and safetensors
        # Qwen3.8), ``reasoning_effort="off"`` / ``"none"`` disables thinking unless the caller
        # explicitly enabled thinking in the same kwargs. Dropping it to the template default
        # would silently turn thinking ON.
        if (
            norm in ("off", "none")
            and chat_template_kwargs.get("enable_thinking") is not True
            and chat_template_kwargs.get("thinking") is not True
        ):
            profile = self.thinking_profile()
            efforts = effective_efforts(profile.efforts)
            if norm in efforts:
                if raw == norm:
                    return chat_template_kwargs
                return {**chat_template_kwargs, "reasoning_effort": norm}
            if profile.toggleable:
                sanitized = {
                    k: v
                    for k, v in chat_template_kwargs.items()
                    if k != "reasoning_effort"
                }
                for k, v in THINKING_OFF_KWARGS.items():
                    sanitized.setdefault(k, v)
                return sanitized
            if "none" in efforts:
                return {**chat_template_kwargs, "reasoning_effort": "none"}
        mapped = quantize_effort(raw, self.effort_profile())
        if mapped == raw:
            return chat_template_kwargs
        # raw is client-controlled and may be unhashable (a JSON list/dict).
        key = (raw if isinstance(raw, str) else repr(raw), mapped)
        if key not in self._logged_effort_maps:
            self._logged_effort_maps.add(key)
            logger.info(
                "reasoning_effort %r is not supported by this checkpoint; using %s",
                raw,
                mapped if mapped is not None else "the template default",
            )
        sanitized = dict(chat_template_kwargs)
        if mapped is None:
            del sanitized["reasoning_effort"]
        else:
            sanitized["reasoning_effort"] = mapped
        return sanitized


def _load_dsv4_encoder_if_needed(
    tokenizer: PreTrainedTokenizerBase,
) -> ModuleType | None:
    if getattr(tokenizer, "chat_template", None):
        return None
    model_path = getattr(tokenizer, "name_or_path", None) or getattr(
        tokenizer, "_name_or_path", ""
    )
    if not model_path:
        return None
    # DeepSeek-V4 ships encoding/encoding_dsv4.py, V4.1 encoding/encoding.py; same encode_messages contract
    encoder_path = next(
        (
            p
            for p in (
                os.path.join(str(model_path), "encoding", name)
                for name in ("encoding_dsv4.py", "encoding.py")
            )
            if os.path.isfile(p)
        ),
        None,
    )
    if encoder_path is None:
        return None
    spec = importlib.util.spec_from_file_location("encoding_dsv4", encoder_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "encode_messages"):
        return None
    return module


def _apply_dsv4_chat_encoder(
    encoder: ModuleType,
    messages: list[dict],
    tools: list[dict] | None,
    chat_template_kwargs: dict,
    *,
    images: list[bytes] | None = None,
) -> str:
    rendered_messages = [dict(message) for message in messages]
    image_data = iter(images) if images is not None else None
    for message in rendered_messages:
        if isinstance(message.get("content"), list):
            content = []
            for part in message["content"]:
                if isinstance(part, dict) and part.get("type") == "image":
                    # Prerender still has refs; the tokenizer worker receives fetched bytes.
                    # The checkpoint encoder validates sources even when rendering only text.
                    ref = part.get("freetoken_ref")
                    if image_data is not None:
                        try:
                            part = {"type": "image", "data": next(image_data)}
                        except StopIteration:
                            raise ValueError(
                                "image blocks outnumber fetched images"
                            ) from None
                    elif ref is not None:
                        key = "data" if ref["kind"] == "b64" else "url"
                        part = {"type": "image", key: ref["data"]}
                content.append(part)
            message["content"] = content
        if message.get("tool_calls"):
            message["tool_calls"] = _dsv4_tool_calls(message["tool_calls"])
    if tools:
        _attach_tools_to_dsv4_messages(rendered_messages, tools)

    # No effort filtering here: the caller sanitized already, and the probe
    # needs raw values to reach the encoder's own validation.
    return encoder.encode_messages(
        rendered_messages,
        thinking_mode=resolve_thinking_mode(chat_template_kwargs, tools),
        reasoning_effort=chat_template_kwargs.get("reasoning_effort"),
    )


def _dsv4_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """The dsv4 encoder's contract is ``function.arguments`` = JSON-object STRING
    (it json.loads then iterates .items()); a dict (what ``render_messages``
    produces for Jinja templates) trips its bare-except fallback, which wraps the
    whole payload in a bogus parameter literally named ``arguments``. Re-serialize
    here. Copies each tool-call dict: the outer message copy is shallow, so these
    are shared with the caller."""
    rendered = []
    for tc in tool_calls:
        tc = dict(tc)
        fn = dict(tc.get("function") or {})
        fn["arguments"] = _dsv4_arguments_str(fn.get("arguments"))
        tc["function"] = fn
        rendered.append(tc)
    return rendered


def _dsv4_arguments_str(arguments: Any) -> str:
    """Missing/empty means no arguments (vLLM parity); anything else that is not
    a JSON object is rejected -- ValueError becomes a per-request "could not
    encode request" error, never a worker crash -- matching sglang's
    validate-then-400. A non-object would otherwise raise uncaught in the
    encoder's .items() or be wrapped as garbage."""
    if arguments is None or (isinstance(arguments, str) and not arguments.strip()):
        return "{}"
    if isinstance(arguments, dict):
        return json.dumps(arguments, ensure_ascii=False)
    shown = f"{arguments!r:.200}"
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as err:
            raise ValueError(
                f"tool call function.arguments must be valid JSON, got {shown}"
            ) from err
        if isinstance(parsed, dict):
            return arguments
    raise ValueError(f"tool call function.arguments must be a JSON object, got {shown}")


def _attach_tools_to_dsv4_messages(messages: list[dict], tools: list[dict]) -> None:
    for message in messages:
        if message.get("role") == "system":
            message["tools"] = tools
            return
    messages.insert(0, {"role": "system", "content": "", "tools": tools})
