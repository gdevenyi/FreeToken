"""Pure-CPU zero-VRAM Suffix Automaton & lazy JSON/diff shadow matcher (``FREETOKEN_SUFFIX_DRAFT``).

Proposes exact continuation tokens from earlier occurrences of the current suffix in the prompt
and generated output in microseconds on CPU (0 VRAM). On code edits, refactors, repeated JSON
records, and tool calls:
  - Mode A (GPU bypass): skips the DFlash2 GPU forward completely when every request in the batch
    has a strong suffix match (``match_len >= FREETOKEN_SUFFIX_BYPASS_MIN``).
  - Mode B (mixed splice / tail grafting): substitutes strong per-request hits in mixed batches
    and supports ``propose_after`` suffix tail grafting past ``block_size``.
  - Lazy JSON-escaped & unified-diff ``ShadowSam``: watches reply bytes for JSON escape cues
    (rejecting LaTeX macros) or unified-diff cues, lazily building a linear-time Suffix Automaton
    over the transformed prompt slice to recover BPE-boundary-shifted copies with zero overhead
    on plain prose and ``KL = 0.0`` target exactness.

References:
  - strata ``engine/include/strata/spec/suffix_drafter.hpp`` & ``suffix_drafter.cpp`` (``50351fc75``, ``26c4ac73e``)
  - tessera ``engine/speculate/core/src/suffix/mod.rs`` (``#2288``)
  - basalt ``batch_round.cpp`` (``70c2e8428``)
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from freetoken.env import ENV

SHADOW_SENTINEL = -1
MAX_ENTRIES = 262_144
WAYS = 8
MAX_NEEDLE = 32


def suffix_draft_enabled() -> bool:
    """Whether ``FREETOKEN_SUFFIX_DRAFT`` is active (default False)."""
    raw = os.getenv("FREETOKEN_SUFFIX_DRAFT")
    if raw is not None and raw.strip():
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return bool(ENV.SUFFIX_DRAFT.value)


def suffix_min_match() -> int:
    raw = os.getenv("FREETOKEN_SUFFIX_MIN_MATCH")
    if raw is not None and raw.strip():
        return max(1, int(raw.strip()))
    return max(1, int(ENV.SUFFIX_MIN_MATCH.value))


def suffix_bypass_min() -> int:
    raw = os.getenv("FREETOKEN_SUFFIX_BYPASS_MIN")
    if raw is not None and raw.strip():
        return max(1, int(raw.strip()))
    return max(1, int(ENV.SUFFIX_BYPASS_MIN.value))


def suffix_shadow_enabled() -> bool:
    raw = os.getenv("FREETOKEN_SUFFIX_SHADOW")
    if raw is not None and raw.strip():
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return bool(ENV.SUFFIX_SHADOW.value)


# ---------------------------------------------------------------------- JSON & diff transforms and cues


def shadow_json_escape(raw: str) -> str:
    """Escape raw UTF-8 text as a JSON string body (without enclosing quotes)."""
    out: list[str] = []
    for ch in raw:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif o < 0x20:
            out.append(f"\\u{o:04x}")
        else:
            out.append(ch)
    return "".join(out)


def shadow_diff_variants(raw: str) -> list[str]:
    """Build unified-diff context/remove/add transformed variants of ``raw`` for BPE-shift recovery."""
    lines = raw.splitlines(keepends=True)
    if not lines:
        return []
    return [
        "".join(" " + ln for ln in lines),
        "".join("-" + ln for ln in lines),
        "".join("+" + ln for ln in lines),
    ]


def _normalize_gpt2_piece(piece: str | bytes) -> str:
    if isinstance(piece, bytes):
        piece = piece.decode("utf-8", errors="ignore")
    # Convert GPT-2 byte-level space (Ġ = \u0120) and newline (Ċ = \u010a).
    return piece.replace("\u0120", " ").replace("\u010a", "\n")


class JsonCueState:
    """Detect JSON string-value escape cues (``\"`` / ``\\n``) while rejecting LaTeX macros."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.triggered = False
        self.saw_json_struct = False
        self.prev_backslash = False
        self.pending_bs_n = False
        self.esc_quote_count = 0
        self._tail: deque[str] = deque(maxlen=4)

    def push_char(self, c: str, *, struct_only: bool = False) -> None:
        if self.triggered:
            return
        self._tail.append(c)
        tlen = len(self._tail)
        if not self.saw_json_struct:
            if (
                tlen >= 2
                and self._tail[-2] in ("{", "[")
                and self._tail[-1] == '"'
                or (
                    tlen >= 3
                    and self._tail[-3] == '"'
                    and self._tail[-2] == ":"
                    and self._tail[-1] == '"'
                )
                or (
                    tlen == 4
                    and self._tail[0] == '"'
                    and self._tail[1] == ":"
                    and self._tail[2] in (" ", "\t")
                    and self._tail[3] == '"'
                )
            ):
                self.saw_json_struct = True
        if struct_only:
            return
        if self.pending_bs_n:
            self.pending_bs_n = False
            # Without JSON framing, reject LaTeX macros (\nabla, \neq, \newline, ...).
            if not ("a" <= c <= "z"):
                self.triggered = True
                return
        if self.prev_backslash:
            self.prev_backslash = False
            if c == "n":
                if self.saw_json_struct:
                    self.triggered = True
                    return
                self.pending_bs_n = True
                return
            if c == '"':
                self.esc_quote_count += 1
                if self.saw_json_struct or self.esc_quote_count >= 2:
                    self.triggered = True
                    return
        elif c == "\\":
            self.prev_backslash = True

    def feed_piece(self, piece: str | bytes, *, struct_only: bool = False) -> None:
        if self.triggered or not piece:
            return
        text = _normalize_gpt2_piece(piece)
        for ch in text:
            self.push_char(ch, struct_only=struct_only)
            if self.triggered:
                break


class DiffCueState:
    """Detect unified-diff cues (``@@ -``, ``--- `` + ``+++ ``, or ``\\n-`` & ``\\n+`` within 256 B)."""

    PAIR_WINDOW_BYTES = 256

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.triggered = False
        self.saw_hdr_minus = False
        self.saw_hdr_plus = False
        self.bytes_seen = 0
        self.last_minus_byte = 0
        self.last_plus_byte = 0
        self.has_minus = False
        self.has_plus = False
        self._tail: deque[str] = deque(maxlen=4)

    def push_char(self, c: str) -> None:
        if self.triggered:
            return
        self.bytes_seen += 1
        self._tail.append(c)
        tlen = len(self._tail)
        if tlen >= 2:
            a, b = self._tail[-2], self._tail[-1]
            if a == "\n" and b == "-":
                self.last_minus_byte = self.bytes_seen
                self.has_minus = True
            elif a == "\n" and b == "+":
                self.last_plus_byte = self.bytes_seen
                self.has_plus = True
        if tlen == 4:
            s = "".join(self._tail)
            if s == "@@ -":
                self.triggered = True
                return
            if s == "--- ":
                self.saw_hdr_minus = True
            elif s == "+++ ":
                self.saw_hdr_plus = True
        if self.saw_hdr_minus and self.saw_hdr_plus:
            self.triggered = True
            return
        if self.has_minus and self.has_plus:
            if (
                abs(self.last_minus_byte - self.last_plus_byte)
                <= self.PAIR_WINDOW_BYTES
            ):
                self.triggered = True

    def feed_piece(self, piece: str | bytes) -> None:
        if self.triggered or not piece:
            return
        text = _normalize_gpt2_piece(piece)
        for ch in text:
            self.push_char(ch)
            if self.triggered:
                break


class SilenceTracker:
    """8-round ring silencing a shadow automaton for 16 rounds after 8 consecutive zero-accept hits."""

    WINDOW = 8
    SILENT_ROUNDS = 16

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._ring = [0] * self.WINDOW
        self._count = 0
        self._pos = 0
        self.silent_for = 0

    def check_and_tick(self) -> bool:
        if self.silent_for > 0:
            self.silent_for -= 1
            return True
        return False

    def observe(self, proposed: int, accepted: int) -> None:
        if proposed <= 0:
            return
        self._ring[self._pos] = 1 if accepted > 0 else 0
        self._pos = (self._pos + 1) % self.WINDOW
        if self._count < self.WINDOW:
            self._count += 1
        if self._count == self.WINDOW and sum(self._ring) == 0:
            self.silent_for = self.SILENT_ROUNDS
            self._ring = [0] * self.WINDOW
            self._count = 0
            self._pos = 0


# ---------------------------------------------------------------------- Linear-time Suffix Automaton


class ShadowSam:
    """Compact linear-time Suffix Automaton over a token sequence with rightmost continuation propagation."""

    __slots__ = ("_edges", "_last_valid", "_len", "_link", "_tokens")

    def __init__(self) -> None:
        self._tokens: list[int] = []
        self._link: list[int] = []
        self._len: list[int] = []
        self._edges: list[dict[int, int]] = []
        self._last_valid: list[int] = []

    def clear(self) -> None:
        self._tokens.clear()
        self._link.clear()
        self._len.clear()
        self._edges.clear()
        self._last_valid.clear()

    @property
    def empty(self) -> bool:
        return not self._tokens or not self._link

    def build(self, tokens: Sequence[int]) -> None:
        self.clear()
        n = len(tokens)
        if n < 2:
            return
        self._tokens = [int(t) for t in tokens]
        link = [-1]
        length = [0]
        edges: list[dict[int, int]] = [{}]
        last_valid = [-1]
        last = 0

        for p, tok in enumerate(self._tokens):
            cur = len(link)
            link.append(-1)
            length.append(length[last] + 1)
            edges.append({})
            lv = p if (p + 1 < n and self._tokens[p + 1] != SHADOW_SENTINEL) else -1
            last_valid.append(lv)

            v = last
            while v >= 0 and tok not in edges[v]:
                edges[v][tok] = cur
                v = link[v]
            if v < 0:
                link[cur] = 0
            else:
                q = edges[v][tok]
                if length[v] + 1 == length[q]:
                    link[cur] = q
                else:
                    clone = len(link)
                    link.append(link[q])
                    length.append(length[v] + 1)
                    edges.append(dict(edges[q]))
                    last_valid.append(-1)
                    while v >= 0 and edges[v].get(tok) == q:
                        edges[v][tok] = clone
                        v = link[v]
                    link[q] = clone
                    link[cur] = clone
            last = cur

        # O(N) bucket-order propagation of rightmost valid continuation position up suffix links.
        buckets: list[list[int]] = [[] for _ in range(n + 1)]
        for st_idx, st_len in enumerate(length):
            buckets[st_len].append(st_idx)
        for st_len in range(n, 0, -1):
            for u in buckets[st_len]:
                lv = last_valid[u]
                if lv >= 0:
                    par = link[u]
                    if par >= 0 and lv > last_valid[par]:
                        last_valid[par] = lv

        self._link = link
        self._len = length
        self._edges = edges
        self._last_valid = last_valid

    def match(
        self, hist: Sequence[int], min_match: int, max_match: int
    ) -> tuple[int, int]:
        """Return ``(match_len, cont_pos)`` of the longest suffix match, or ``(0, 0)``."""
        if self.empty or not hist or max_match <= 0:
            return 0, 0
        total = len(hist)
        span = min(total, max_match)
        edges = self._edges
        link = self._link
        length = self._len
        v = 0
        cur_len = 0
        for i in range(total - span, total):
            tok = int(hist[i])
            nx = edges[v].get(tok, -1)
            while v >= 0 and nx < 0:
                v = link[v]
                cur_len = length[v] if v >= 0 else 0
                nx = edges[v].get(tok, -1) if v >= 0 else -1
            if v < 0:
                v = 0
                cur_len = 0
            else:
                v = nx
                cur_len += 1
        while v > 0 and self._last_valid[v] < 0:
            v = link[v]
            cur_len = length[v] if v >= 0 else 0
        if v > 0 and self._last_valid[v] >= 0 and cur_len >= min_match:
            cont = self._last_valid[v] + 1
            if cont < len(self._tokens) and self._tokens[cont] != SHADOW_SENTINEL:
                return cur_len, cont
        return 0, 0

    def emit(self, cont_pos: int, max_k: int) -> list[int]:
        out: list[int] = []
        toks = self._tokens
        n = len(toks)
        p = cont_pos
        while p < n and len(out) < max_k:
            t = toks[p]
            if t == SHADOW_SENTINEL:
                break
            out.append(t)
            p += 1
        return out


@dataclass
class ShadowCodec:
    """Tokenizer callbacks for lazy JSON-escaped & unified-diff shadow suffix automata."""

    piece: Callable[[int], str | bytes | None]
    decode: Callable[[Sequence[int]], str]
    encode: Callable[[str], list[int]]


def build_hf_shadow_codec(model_path: str) -> ShadowCodec | None:
    """Best-effort lazy HuggingFace tokenizer codec loader (never raises on missing/offline paths)."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    except Exception:  # noqa: BLE001
        return None
    piece_cache: dict[int, str] = {}

    def get_piece(tid: int) -> str | None:
        cached = piece_cache.get(tid)
        if cached is not None:
            return cached
        try:
            s = tok.convert_ids_to_tokens(int(tid))
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(s, str):
            return None
        piece_cache[tid] = s
        return s

    def decode(ids: Sequence[int]) -> str:
        return tok.decode(list(ids), skip_special_tokens=False)

    def encode(text: str) -> list[int]:
        return list(tok.encode(text, add_special_tokens=False))

    return ShadowCodec(piece=get_piece, decode=decode, encode=encode)


# ---------------------------------------------------------------------- SuffixDrafter


class SuffixDrafter:
    """Zero-VRAM CPU suffix drafter (3-gram + 6-gram 8-way index + O(1) cursor hint + lazy JSON/diff ShadowSam)."""

    def __init__(
        self,
        *,
        min_match: int = 4,
        max_match: int = MAX_NEEDLE,
        max_entries: int = MAX_ENTRIES,
        shadow_codec: ShadowCodec | None = None,
        enable_shadow: bool = True,
    ) -> None:
        self.min_match = max(1, int(min_match))
        self.max_match = max(self.min_match, int(max_match))
        self.max_entries = max(64, int(max_entries))
        self.enable_shadow = enable_shadow
        self._codec = shadow_codec

        self._hist: list[int] = []
        self._prompt_len: int = 0
        self._table3: dict[tuple[int, int, int], list[int]] = {}
        self._table6: dict[tuple[int, int, int, int, int, int], list[int]] = {}

        # O(1) sequential cursor hint: (matched_end_pos, hist_len_at_match)
        self._cursor_end: int = -1
        self._cursor_cur: int = -1

        # Lazy shadow SAM state
        self._cue_scanned: int = 0
        self._json_cue = JsonCueState()
        self._diff_cue = DiffCueState()
        self._json_built = False
        self._diff_built = False
        self._json_sam = ShadowSam()
        self._diff_sam = ShadowSam()
        self._json_silence = SilenceTracker()
        self._diff_silence = SilenceTracker()
        self._prompt_raw: str | None = None

        self.last_match: int = 0
        self.last_source: int = 0  # 0=none, 1=raw, 3=json_shadow, 4=diff_shadow

    @property
    def size(self) -> int:
        return len(self._hist)

    def set_prompt_len(self, prompt_len: int) -> None:
        self._prompt_len = max(0, int(prompt_len))

    def set_shadow_codec(self, codec: ShadowCodec | None) -> None:
        self._codec = codec

    def _push_pos(self, table: dict, key: tuple, pos: int) -> None:
        slots = table.get(key)
        if slots is not None:
            slots.append(pos)
            if len(slots) > WAYS:
                del slots[0]
            return
        table[key] = [pos]

    def _compact_if_needed(self) -> None:
        if len(self._table3) + len(self._table6) <= self.max_entries:
            return
        self._table3.clear()
        self._table6.clear()
        n = len(self._hist)
        p_end = min(self._prompt_len, n, self.max_entries // 4)
        t_start = max(p_end, n - max(64, self.max_entries // 4))
        for pos in range(2, p_end):
            self._index_position(pos)
        for pos in range(max(2, t_start), n):
            self._index_position(pos)

    def _index_position(self, pos: int) -> None:
        h = self._hist
        if pos >= 2:
            self._push_pos(self._table3, (h[pos - 2], h[pos - 1], h[pos]), pos)
        if pos >= 5:
            self._push_pos(
                self._table6,
                (h[pos - 5], h[pos - 4], h[pos - 3], h[pos - 2], h[pos - 1], h[pos]),
                pos,
            )

    def append(self, tokens: Sequence[int]) -> None:
        if not tokens:
            return
        h = self._hist
        start = len(h)
        h.extend(int(t) for t in tokens)
        end = len(h)
        table3 = self._table3
        table6 = self._table6
        ways = WAYS
        for pos in range(max(2, start), end):
            k3 = (h[pos - 2], h[pos - 1], h[pos])
            s3 = table3.get(k3)
            if s3 is not None:
                s3.append(pos)
                if len(s3) > ways:
                    del s3[0]
            else:
                table3[k3] = [pos]
            if pos >= 5:
                k6 = (
                    h[pos - 5],
                    h[pos - 4],
                    h[pos - 3],
                    h[pos - 2],
                    h[pos - 1],
                    h[pos],
                )
                s6 = table6.get(k6)
                if s6 is not None:
                    s6.append(pos)
                    if len(s6) > ways:
                        del s6[0]
                else:
                    table6[k6] = [pos]
        self._compact_if_needed()

    def sync_history(self, full_tokens: Sequence[int]) -> None:
        """Incrementally index any newly appended tokens from ``full_tokens``."""
        cur_n = len(self._hist)
        new_n = len(full_tokens)
        if new_n < cur_n:
            # Sequence shrunk / reused slot: rebuild cleanly.
            self._hist.clear()
            self._table3.clear()
            self._table6.clear()
            self._cursor_end = -1
            self._cursor_cur = -1
            self._cue_scanned = 0
            self._json_cue.reset()
            self._diff_cue.reset()
            self._json_built = False
            self._diff_built = False
            self._json_sam.clear()
            self._diff_sam.clear()
            self._prompt_raw = None
            cur_n = 0
        if new_n > cur_n:
            self.append(full_tokens[cur_n:new_n])

    def sync_history_tensor(self, ids, hi: int) -> None:
        """O(delta) incremental history sync from a CPU token tensor (avoids O(N) ``.tolist()`` per step)."""
        cur_n = len(self._hist)
        if hi < cur_n:
            self.sync_history(ids[:hi].tolist())
        elif hi > cur_n:
            self.append(ids[cur_n:hi].tolist())

    def _scan_shadow_cues(self) -> None:
        if not self.enable_shadow or self._codec is None or self._prompt_len <= 0:
            return
        n = len(self._hist)
        start = max(self._cue_scanned, self._prompt_len)
        if start >= n:
            return
        piece_fn = self._codec.piece
        # Seed JSON struct state from last 8 prompt tokens once if needed.
        if self._cue_scanned == 0 and self._prompt_len > 0:
            for tid in self._hist[max(0, self._prompt_len - 8) : self._prompt_len]:
                p = piece_fn(tid)
                if p:
                    self._json_cue.feed_piece(p, struct_only=True)
        for idx in range(start, n):
            p = piece_fn(self._hist[idx])
            if p:
                if not self._json_cue.triggered:
                    self._json_cue.feed_piece(p, struct_only=False)
                if not self._diff_cue.triggered:
                    self._diff_cue.feed_piece(p)
        self._cue_scanned = n

    def _ensure_prompt_raw(self) -> str:
        if self._prompt_raw is not None:
            return self._prompt_raw
        if self._codec is None or self._prompt_len <= 0:
            self._prompt_raw = ""
            return ""
        try:
            self._prompt_raw = self._codec.decode(self._hist[: self._prompt_len])
        except Exception:  # noqa: BLE001
            self._prompt_raw = ""
        return self._prompt_raw

    def _ensure_json_sam(self) -> None:
        if self._json_built or not self._json_cue.triggered or self._codec is None:
            return
        self._json_built = True
        raw = self._ensure_prompt_raw()
        if not raw:
            return
        escaped = shadow_json_escape(raw)
        try:
            toks = self._codec.encode(escaped)
        except Exception:  # noqa: BLE001
            return
        self._json_sam.build(toks)

    def _ensure_diff_sam(self) -> None:
        if self._diff_built or not self._diff_cue.triggered or self._codec is None:
            return
        self._diff_built = True
        raw = self._ensure_prompt_raw()
        if not raw:
            return
        combined: list[int] = []
        for variant in shadow_diff_variants(raw):
            try:
                toks = self._codec.encode(variant)
            except Exception:  # noqa: BLE001
                continue
            if toks:
                if combined:
                    combined.append(SHADOW_SENTINEL)
                combined.extend(toks)
        if combined:
            self._diff_sam.build(combined)

    def _match_raw(
        self, extra: Sequence[int], max_k: int
    ) -> tuple[list[int], int, int]:
        """Match trailing suffix of ``self._hist + extra`` against earlier positions in ``self._hist``."""
        h = self._hist
        nh = len(h)
        ne = len(extra)
        nt = nh + ne
        if nt <= self.min_match or max_k <= 0 or nh < 3:
            return [], 0, -1

        def at(idx: int) -> int:
            return h[idx] if idx < nh else int(extra[idx - nh])

        candidates: list[int] = []
        # O(1) sequential cursor hint when extending cleanly along an active copy streak.
        if ne == 0 and self._cursor_end >= 0 and self._cursor_cur > 0:
            delta = nh - self._cursor_cur
            if 0 < delta <= 32:
                hint = self._cursor_end + delta
                if 0 <= hint < nh - 1:
                    candidates.append(hint)

        if nt >= 6:
            k6 = (
                at(nt - 6),
                at(nt - 5),
                at(nt - 4),
                at(nt - 3),
                at(nt - 2),
                at(nt - 1),
            )
            c6 = self._table6.get(k6)
            if c6:
                candidates.extend(reversed(c6))
        if nt >= 3:
            k3 = (at(nt - 3), at(nt - 2), at(nt - 1))
            c3 = self._table3.get(k3)
            if c3:
                candidates.extend(reversed(c3))

        best_len = 0
        best_pos = -1
        seen_pos: set[int] = set()
        for pos in candidates:
            if pos in seen_pos or pos >= nh or pos + 1 >= nt:
                continue
            # Do not match the current suffix against itself at the very end.
            if ne == 0 and pos == nh - 1:
                continue
            seen_pos.add(pos)
            lim = min(self.max_match, pos + 1, nt - 1)
            matched = 0
            while matched < lim and h[pos - matched] == at(nt - 1 - matched):
                matched += 1
            if matched >= self.min_match and matched > best_len:
                best_len = matched
                best_pos = pos
                if best_len >= self.max_match:
                    break

        if best_pos < 0 or best_len < self.min_match:
            return [], 0, -1

        out: list[int] = []
        idx = best_pos + 1
        while len(out) < max_k:
            if idx < nh:
                out.append(h[idx])
            elif idx < nt:
                out.append(int(extra[idx - nh]))
            else:
                out.append(out[idx - nt])
            idx += 1
        return out, best_len, best_pos

    def propose(self, max_k: int) -> tuple[list[int], int, int]:
        """Propose up to ``max_k`` continuation tokens: returns ``(tokens, match_len, source)``."""
        return self._propose_impl((), max_k)

    def propose_after(
        self, extra: Sequence[int], max_k: int
    ) -> tuple[list[int], int, int]:
        """Mode B tail grafting: propose continuation tokens after ``history + extra``."""
        return self._propose_impl(extra, max_k)

    def _propose_impl(
        self, extra: Sequence[int], max_k: int
    ) -> tuple[list[int], int, int]:
        self.last_match = 0
        self.last_source = 0
        if max_k <= 0:
            return [], 0, 0

        raw_toks, raw_len, raw_pos = self._match_raw(extra, max_k)
        best_toks, best_len, best_src = raw_toks, raw_len, (1 if raw_toks else 0)

        # Lazy JSON-escaped and unified-diff shadow SAM fallback/override when a cue fired.
        if self.enable_shadow and self._codec is not None:
            self._scan_shadow_cues()
            query = self._hist if not extra else (self._hist + [int(t) for t in extra])
            if self._json_cue.triggered and not self._json_silence.check_and_tick():
                self._ensure_json_sam()
                mlen, cpos = self._json_sam.match(query, self.min_match, self.max_match)
                if mlen > best_len:
                    em = self._json_sam.emit(cpos, max_k)
                    if em:
                        best_toks, best_len, best_src = em, mlen, 3
            if self._diff_cue.triggered and not self._diff_silence.check_and_tick():
                self._ensure_diff_sam()
                mlen, cpos = self._diff_sam.match(query, self.min_match, self.max_match)
                if mlen > best_len:
                    em = self._diff_sam.emit(cpos, max_k)
                    if em:
                        best_toks, best_len, best_src = em, mlen, 4

        if best_src == 1 and not extra and raw_pos >= 0:
            self._cursor_end = raw_pos
            self._cursor_cur = len(self._hist)
        self.last_match = best_len
        self.last_source = best_src
        return best_toks, best_len, best_src

    def observe(self, proposed: int, accepted: int) -> None:
        if self.last_source == 3:
            self._json_silence.observe(proposed, accepted)
        elif self.last_source == 4:
            self._diff_silence.observe(proposed, accepted)


class SuffixDraftManager:
    """Per-request CPU suffix-drafter registry integrated with ``SpecRunner``."""

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        min_match: int | None = None,
        bypass_min: int | None = None,
        enable_shadow: bool | None = None,
        model_path: str | None = None,
        shadow_codec: ShadowCodec | None = None,
    ) -> None:
        self.enabled = suffix_draft_enabled() if enabled is None else enabled
        self.min_match = suffix_min_match() if min_match is None else min_match
        self.bypass_min = suffix_bypass_min() if bypass_min is None else bypass_min
        self.enable_shadow = (
            suffix_shadow_enabled() if enable_shadow is None else enable_shadow
        )
        self._model_path = model_path
        self._codec = shadow_codec
        self._codec_attempted = shadow_codec is not None
        self._drafters: dict[int, SuffixDrafter] = {}
        self.bypass_steps: int = 0
        self.spliced_reqs: int = 0
        # Pre-load local HF shadow tokenizer during engine init (before server READY) so
        # the first user request never stalls on synchronous AutoTokenizer.from_pretrained().
        if (
            self.enabled
            and self.enable_shadow
            and self._codec is None
            and self._model_path
            and Path(self._model_path).exists()
        ):
            self._get_codec()

    def _get_codec(self) -> ShadowCodec | None:
        if not self.enable_shadow:
            return None
        if not self._codec_attempted:
            self._codec_attempted = True
            if self._model_path:
                self._codec = build_hf_shadow_codec(self._model_path)
        return self._codec

    def get_or_create(self, req) -> SuffixDrafter:
        d = self._drafters.get(req.uid)
        if d is None:
            d = SuffixDrafter(
                min_match=self.min_match,
                shadow_codec=self._get_codec(),
                enable_shadow=self.enable_shadow,
            )
            prompt_len = int(getattr(req, "prompt_len", 0) or 0)
            if prompt_len > 0:
                d.set_prompt_len(prompt_len)
            self._drafters[req.uid] = d
        return d

    def on_prefill(self, reqs: Sequence) -> None:
        if not self.enabled:
            return
        for req in reqs:
            ids = getattr(req, "input_ids", None)
            if ids is None or ids.numel() == 0:
                continue
            d = self.get_or_create(req)
            prompt_len = int(getattr(req, "prompt_len", 0) or ids.numel())
            d.set_prompt_len(prompt_len)
            end = min(int(getattr(req, "device_len", ids.numel())), ids.numel())
            d.sync_history_tensor(ids, end)

    def try_propose_batch(
        self, reqs: Sequence, k: int
    ) -> tuple[list[list[int]] | None, dict[int, list[int]]]:
        """Try CPU suffix drafting over ``reqs`` before calling the GPU drafter (zero GPU sync).

        Returns ``(full_bypass_tokens, partial_hits)``:
          - If EVERY request has a strong match (``match_len >= bypass_min`` and ``len == k``),
            returns ``(all_rows, {})`` so the caller skips the GPU DFlash2 forward completely.
          - Otherwise returns ``(None, {req_idx: tokens})`` for strong individual hits in mixed batches.
        """
        if not self.enabled or k <= 0 or not reqs:
            return None, {}
        all_rows: list[list[int]] = []
        partial_hits: dict[int, list[int]] = {}
        all_bypass = True
        for i, req in enumerate(reqs):
            ids = getattr(req, "input_ids", None)
            if ids is None or ids.numel() == 0:
                all_bypass = False
                continue
            d = self.get_or_create(req)
            hi = min(int(req.cached_len) + 1, ids.numel())
            d.sync_history_tensor(ids, hi)
            toks, mlen, _ = d.propose(k)
            if mlen >= self.bypass_min and len(toks) == k:
                all_rows.append(toks)
                partial_hits[i] = toks
            else:
                all_bypass = False
        if all_bypass and len(all_rows) == len(reqs):
            self.bypass_steps += 1
            return all_rows, {}
        if partial_hits:
            self.spliced_reqs += len(partial_hits)
        return None, partial_hits

    def graft_tails(
        self, reqs: Sequence, draft_tokens: Sequence[Sequence[int]], k_target: int
    ) -> list[list[int]]:
        """Mode B tail grafting: extend drafted prefixes using ``propose_after`` up to ``k_target``."""
        out: list[list[int]] = []
        for req, base in zip(reqs, draft_tokens):
            row = [int(t) for t in base]
            if not self.enabled or len(row) >= k_target:
                out.append(row[:k_target])
                continue
            d = self.get_or_create(req)
            ids = getattr(req, "input_ids", None)
            if ids is not None and ids.numel() > 0:
                hi = min(int(req.cached_len) + 1, ids.numel())
                d.sync_history_tensor(ids, hi)
            need = k_target - len(row)
            ext, mlen, _ = d.propose_after(row, need)
            if mlen >= self.min_match and ext:
                row.extend(ext[:need])
            out.append(row)
        return out

    def observe_batch(
        self, reqs: Sequence, proposed: int, accepted: Sequence[int]
    ) -> None:
        if not self.enabled:
            return
        for req, acc in zip(reqs, accepted):
            d = self._drafters.get(req.uid)
            if d is not None:
                d.observe(proposed, int(acc))

    def release(self, req) -> None:
        self._drafters.pop(req.uid, None)
