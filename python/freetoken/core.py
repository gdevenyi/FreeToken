from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import torch

if TYPE_CHECKING:
    from freetoken.attention import BaseAttnBackend, BaseAttnMetadata
    from freetoken.attention.linear import FLAMetadata
    from freetoken.benchmark.kld import KldCapture
    from freetoken.kvcache import BaseCacheHandle, BaseKVCachePool
    from freetoken.kvcache.linear_state_pool import LinearStatePool
    from freetoken.models.blocks import FeatureSink


@dataclass
class StructuredOutputSpec:
    """Protocol-neutral grammar constraint carried across tokenizer -> scheduler -> engine.

    All fields are msgpack-safe primitives so ``TokenizeMsg`` and ``UserMsg`` cross ZMQ
    boundaries cleanly without custom codecs.
    """

    kind: Literal["json_object", "json_schema", "regex", "ebnf", "structural_tag"]
    payload: str = ""
    strict: bool = True
    # When reasoning is forced open by the chat template, defer activating the grammar
    # until this closing tag (e.g. "</think>") or token id is committed.
    defer_until_tag: str | None = None
    defer_until_token_id: int | None = None
    # When thinking is explicitly disabled under a grammar, ban the opening think tag
    # token (e.g. "<think>") so a lazy auto tool grammar cannot open a think block (basalt 60e7b913).
    ban_tag: str | None = None


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    ignore_eos: bool = False
    max_tokens: int = 1024
    # Stop strings (OpenAI `stop` / Anthropic `stop_sequences`). Generation finishes when one
    # appears in the decoded output; the matched substring (and anything after) is trimmed.
    stop_strs: list[str] = field(default_factory=list)
    # ---- logits processors (engine/sample.py), all off by default ----
    # min_p: drop tokens whose probability is below min_p x the top probability.
    min_p: float = 0.0
    # OpenAI presence/frequency penalties over generated tokens; repetition_penalty is the HF/vLLM
    # multiplicative penalty over prompt + generated tokens. The sampler keeps both on the device.
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    # OpenAI logit_bias as [[token id, bias], ...] (clamped to [-100, 100] by the API). A list,
    # not a dict: the messages cross process boundaries as msgpack, which refuses int map keys.
    logit_bias: list[list[float]] | None = None
    # No EOS / stop token before this many generated tokens (vLLM min_tokens, SGLang
    # min_new_tokens). The scheduler fills min_tokens_stop_ids with the ids to mask.
    min_tokens: int = 0
    min_tokens_stop_ids: list[int] = field(default_factory=list)
    # Extra token ids that end generation with finish_reason "stop" (vLLM stop_token_ids).
    stop_token_ids: list[int] = field(default_factory=list)
    # Keep the matched stop string in the output instead of trimming it (vLLM
    # include_stop_str_in_output, SGLang no_stop_trim).
    include_stop_str_in_output: bool = False
    # Decode with skip_special_tokens. Off by default here: the reasoning and tool parsers
    # consume the <think>/tool tags from the decoded text.
    skip_special_tokens: bool = False
    # Stamp the ReqStats snapshot on every reply, not just the terminal one (llama.cpp's
    # timings_per_token; the API layer has already ANDed it with --enable-timings-report).
    timings_per_token: bool = False
    # Sampled-token logprobs (completions `logprobs`): when on, the sampler reports the chosen
    # token's raw (pre-temperature) logprob and the top_logprobs best alternatives.
    logprobs: bool = False
    top_logprobs: int = 0
    # Per-request PRNG seed for deterministic non-greedy sampling across batch sizes and spec steps.
    seed: int | None = None
    # vLLM allowed_token_ids: sampling is masked to these ids (sorted, unique). A request that
    # also asks for logprobs gets them renormalized over this set (Sampler.compute_logprobs).
    allowed_token_ids: list[int] | None = None
    # vLLM logprob_token_ids: specific token ids whose full-vocab logprobs are returned at each
    # generated position (in addition to the sampled token), without masking sampling.
    logprob_token_ids: list[int] | None = None
    # One chunk of a KL-divergence base file ({"path", "chunk", "slice_rows", "bos_token_id"}), set
    # only by the /v1/internal/kld endpoint (--enable-kld-endpoint); see freetoken.benchmark.kld.
    kld: dict | None = None
    # Grammar-constrained decoding spec (Structured Outputs, guided_*, strict/forced tools).
    structured_output: StructuredOutputSpec | None = None

    def __post_init__(self) -> None:
        if self.repetition_penalty <= 0.0 or not (
            self.repetition_penalty == self.repetition_penalty
        ):
            raise ValueError(
                f"repetition_penalty must be > 0, got {self.repetition_penalty}"
            )

    def client_token_ids(self) -> list[tuple[str, list[int]]]:
        """The token ids a client supplied, by request field (empty ones left out): each
        must be checked against the tokenizer before the request reaches the engine."""
        fields = [
            ("allowed_token_ids", self.allowed_token_ids or []),
            ("logprob_token_ids", self.logprob_token_ids or []),
            ("logit_bias", [int(tid) for tid, _ in self.logit_bias or ()]),
            ("stop_token_ids", self.stop_token_ids),
        ]
        return [(name, ids) for name, ids in fields if ids]

    @property
    def is_logprob_read(self) -> bool:
        """A scoring read (e.g. AnyJev label logprobs): one token whose logprobs are the answer."""
        return bool(self.logprobs) and self.max_tokens == 1

    def isolated(self, isolate_logprob_reads: bool) -> bool:
        """Prefills in a pass of its own and neither resumes from nor feeds the prefix cache: a KLD
        chunk always, a logprob read under --logprob-read-isolate."""
        return self.kld is not None or (isolate_logprob_reads and self.is_logprob_read)

    @property
    def is_greedy(self) -> bool:
        return self.temperature <= 0.0 or self.top_k == 1

    @property
    def needs_logits_processing(self) -> bool:
        # the penalties are not LogitsPlan work: the sampler applies them from its own
        # device-side state (Sampler.prepare's penalties).
        return bool(
            self.min_p > 0.0
            or self.logit_bias
            or self.min_tokens > 0
            or self.allowed_token_ids
        )


@dataclass
class ReqStats:
    """Per-request timing and draft counters, stamped by the scheduler with
    time.perf_counter(). Spans follow llama.cpp's server_slot_stats plus a queue
    span: queue = waiting queue -> first prefill chunk launch, prompt = first
    chunk launch -> first sampled token on the host (chunk gaps included),
    predicted = first token -> last committed token. One instance is shared by
    every chunk Req of a request, so the stamps survive chunked prefill."""

    enqueued_at: float | None = None  # entered the scheduler's waiting queue
    first_chunk_at: float | None = None  # first prefill chunk launched
    first_token_at: float | None = None  # first sampled token back on the host
    last_token_at: float | None = None  # last committed token
    max_token_gap_ms: float = 0.0  # largest inter-token gap observed on the host
    cache_n: int = 0  # prompt tokens served from the prefix cache at admission
    prompt_n: int = 0  # prompt tokens actually computed
    draft_n: int = 0  # drafted tokens summed over verify steps
    draft_n_accepted: int = (
        0  # accepted drafts that were committed, after stop truncation
    )

    def stamp_token(self, now: float) -> None:
        if self.first_token_at is None:
            self.first_token_at = now
        elif self.last_token_at is not None:
            gap_ms = (now - self.last_token_at) * 1000.0
            self.max_token_gap_ms = max(self.max_token_gap_ms, gap_ms)
        self.last_token_at = now

    def finish(self, completion_tokens: int) -> dict | None:
        """Raw spans and counts for the terminal reply; None when no prefill ever
        launched or no token was committed (errors and aborts emit nothing)."""
        if self.first_chunk_at is None or self.first_token_at is None:
            return None
        return {
            "queue_ms": (self.first_chunk_at - self.enqueued_at) * 1000.0
            if self.enqueued_at is not None
            else 0.0,
            "cache_n": self.cache_n,
            "prompt_n": self.prompt_n,
            "prompt_ms": (self.first_token_at - self.first_chunk_at) * 1000.0,
            "predicted_n": completion_tokens,
            # 1 us floor as in llama.cpp: the first token can land in the same instant
            "predicted_ms": max(
                (self.last_token_at - self.first_token_at) * 1000.0, 0.001
            ),
            "output_pause_max_ms": self.max_token_gap_ms,
            "draft_n": self.draft_n,
            "draft_n_accepted": self.draft_n_accepted,
        }


@dataclass(eq=False)
class Req:
    input_ids: torch.Tensor  # cpu tensor
    table_idx: int
    cached_len: int
    output_len: int
    uid: int
    sampling_params: SamplingParams
    cache_handle: BaseCacheHandle
    # per-item processor outputs and the tokenizer's precomputed mrope rows and delta
    mm_items: list | None = None
    mrope_positions_full: torch.Tensor | None = None  # [3, prompt_len] int32, CPU
    mrope_delta: int = 0
    # The whole prompt's length; 0 = this request's input_ids (a ChunkedReq's end at its chunk).
    prompt_len: int = 0

    # --- hybrid-radix (GDN linear-state) per-request slots; None for non-hybrid models or
    # until allocated from LinearStatePool. Set by the scheduler (P2). ---
    linear_slot_idx: int | None = None  # live GDN state slot (sglang mamba_pool_idx)
    mamba_ping_pong: tuple[int, int] | None = (
        None  # 2 donatable track slots under overlap
    )
    mamba_next_track_idx: int = 0  # which ping-pong slot is the next snapshot dst (0/1)
    mamba_last_track_seqlen: int | None = (
        None  # chunk-aligned committed len of the last snapshot
    )
    mamba_restore_src: int | None = (
        None  # on a prefix hit: tree snapshot slot to COW into the live slot (first chunk only)
    )
    mamba_restore_host: int | None = (
        None  # the same from the host bank (--mamba-host-slots), when the tree's copy is there
    )
    kv_restore: Any = None  # --kv-host-tier-gb: the KVRestore copies before the first forward (first chunk only)
    gdn_track: bool = True  # this prefill chunk snapshots its deepest x64 boundary (structural policy: only at a snapshot point)
    snapshot_pin: int | None = (
        None  # structural policy: the first turn boundary, whose snapshot is pinned
    )
    swa_evicted_seqlen: int = 0  # SWA radix: positions < this had their swa KV freed (slid out of window) during decode
    # SWA window states (tier 2, ...): per tier, the [lo, hi) position spans of this request's own live rows
    state_live: tuple = ()
    decode_batch_idx: int = 0  # SWA radix: # of decode forwards done; the proactive free_swa skips the first (overlap guard)
    # Set once, at the first sampled tool-call opener token (scheduler detection): the state
    # length just after that token (its index + 1). A client-side rewrite of the echoed tool
    # call diverges strictly after this point, so it is the deepest reuse boundary that
    # survives such a rewrite. GDN: the state is frozen into a ping-pong slot when cached_len
    # reaches it (snapshot_toolcall_anchor) and donated at finish. SWA: caps the proactive
    # out-of-window eviction so the window ending here stays resumable.
    toolcall_anchor_len: int | None = None
    toolcall_anchor_counted: bool = (
        False  # KVSTATS: this anchor's outcome is counted (statistics only)
    )
    # Abort arrived while this request's forward was in flight (overlap scheduling). The abort
    # handler must not free resources under an in-flight forward; it sets this flag and
    # _process_last_data frees the request when the batch drains (after copy_done.synchronize).
    aborted: bool = False
    # Timing/draft counters shared with every other chunk Req of this request (set by
    # the PrefillManager from the PendingReq's instance; a default blank otherwise).
    stats: ReqStats = field(default_factory=ReqStats, init=False, repr=False)
    output_token_counts: torch.Tensor | None = field(
        default=None, init=False, repr=False
    )
    # [vocab] bool on the device: the prompt's ids, for repetition_penalty. Built once.
    prompt_token_mask: torch.Tensor | None = field(default=None, init=False, repr=False)
    # Active per-request grammar matcher (TP rank 0 only) and reasoning-deferral state.
    grammar_matcher: Any = field(default=None, init=False, repr=False)
    grammar_waiting_reasoning_end: bool = field(default=False, init=False, repr=False)
    grammar_think_end_ids: tuple[int, ...] = field(default=(), init=False, repr=False)
    grammar_failed: bool = field(default=False, init=False, repr=False)
    grammar_error: str | None = field(default=None, init=False, repr=False)
    grammar_error_sent: bool = field(default=False, init=False, repr=False)
    grammar_force_eos_id: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        assert self.input_ids.is_cpu
        self.device_len = len(self.input_ids)
        self.max_device_len = len(self.input_ids) + self.output_len
        self.prompt_len = self.prompt_len or self.device_len
        assert 0 <= self.cached_len < self.device_len <= self.max_device_len
        self._alloc_ids_buf()

    def _alloc_ids_buf(self) -> None:
        self._ids_buf = torch.empty(self.max_device_len, dtype=self.input_ids.dtype)
        self._ids_buf[: self.device_len] = self.input_ids
        self.input_ids = self._ids_buf[: self.device_len]

    @property
    def remain_len(self) -> int:
        return self.max_device_len - self.device_len

    @property
    def extend_len(self) -> int:
        return self.device_len - self.cached_len

    def complete_one(self) -> None:
        self.cached_len = self.device_len
        self.device_len += 1

    def widen_pending(self, k: int) -> None:
        """Extend the pending token at cached_len by k provisional draft tokens."""
        self.device_len += k

    def commit_pending(self, n: int) -> None:
        """Make n tokens final and leave the last committed one pending at cached_len."""
        self.cached_len += n
        self.device_len = self.cached_len + 1

    def append_host(self, next_token: torch.Tensor) -> None:
        n = self.input_ids.numel()
        m = n + next_token.numel()
        assert m <= self.max_device_len
        self._ids_buf[n:m] = next_token
        self.input_ids = self._ids_buf[:m]

    @property
    def can_decode(self) -> bool:
        return self.remain_len > 0

    def __repr__(self) -> str:
        return (
            f"{type(self)}(table_idx={self.table_idx}, "
            f"cached_len={self.cached_len}, device_len={self.device_len}, "
            f"max_device_len={self.max_device_len})"
        )


@dataclass
class Batch:
    reqs: list[Req]
    phase: Literal["prefill", "decode", "verify"]
    # query rows per request: 1 on decode, more on verify, None on prefill (ragged)
    rows_per_req: int | None = None
    # these fields should be set by scheduler
    input_ids: torch.Tensor = field(init=False)
    positions: torch.Tensor = field(init=False)
    # [3, n] t/h/w rope positions on mrope models; positions keeps its sequence-index meaning for token_pool / page_table
    mrope_positions: torch.Tensor | None = field(default=None, init=False)
    out_loc: torch.Tensor | None = field(init=False)
    # Per-forward GatedDeltaNet metadata (cu_seqlens / cache_indices / continuation
    # flags), built once and shared by all GDN layers. Lazily built by the GDN op if
    # the scheduler/graph didn't set it.
    fla_metadata: FLAMetadata | None = field(default=None, init=False)
    padded_reqs: list[Req] = field(init=False)
    # DSV4 paged-KV out-locations for this batch (None for non-DSV4 models). Set by the scheduler.
    # This decode batch's padded per-row page-table rows. Attention backends that must read
    # positions anywhere in a request's history snapshot those rows before a captured replay
    # (DSV4), since the next batch's allocate_paged mutates the live table.
    active_table_idx: torch.Tensor | None = None
    # this field should be set by attention backend
    attn_metadata: BaseAttnMetadata = field(init=False)
    # concatenated multimodal soft-token embeddings for a prefill batch (or None) and the batch rows they land on
    mm_embeds: torch.Tensor | None = field(default=None, init=False)
    mm_rows: torch.Tensor | None = field(default=None, init=False)
    # per batch token, the end (exclusive, in its request) of the image span holding it, 0 for text: the block a bidirectional layer attends within
    mm_block_ends: torch.Tensor | None = field(default=None, init=False)
    # this chunk's cache-miss items to encode and the gather plan [(uid, hash, row_lo, row_hi, n, pos), ...] in scatter order
    mm_encoder_jobs: list | None = field(default=None, init=False)
    mm_gather_plan: list | None = field(default=None, init=False)
    # Prefill log stats snapshotted at schedule time (before forward's complete_one()
    # advances cached_len), so the prefill log reports the tokens actually forwarded and
    # the prefix-cache hit -- matching SGLang's #new-token / #cached-token. Set by the
    # PrefillManager; 0 on decode batches.
    log_new_tokens: int = field(default=0, init=False)
    log_cached_tokens: int = field(default=0, init=False)
    # (uid, complete prompt length, prefix-cache hit) for requests entering their first
    # prepared prefill batch. The scheduler turns these into PromptAdmittedMsg only AFTER
    # _prepare_batch succeeds. Continuation chunks leave this empty, so accounting is
    # exactly-once.
    prompt_admissions: list[tuple[int, int, int]] = field(
        default_factory=list, init=False
    )
    # per-row hidden states a draft model reads from this forward; None when nothing reads them
    features: FeatureSink | None = field(default=None, init=False)
    # the lm_head scores every row of this cold prefill against a KLD base chunk; None otherwise
    kld: KldCapture | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.rows_per_req is None and self.phase == "decode":
            self.rows_per_req = 1
        # without it, input_mapping[0][::None] would read every row as its own request
        assert self.phase != "verify" or self.rows_per_req is not None, (
            "a verify batch needs rows_per_req"
        )

    @property
    def is_prefill(self) -> bool:
        return self.phase == "prefill"

    @property
    def is_decode(self) -> bool:
        return self.phase == "decode"

    def get_attn_positions(self) -> torch.Tensor:
        return (
            self.mrope_positions if self.mrope_positions is not None else self.positions
        )

    @property
    def size(self) -> int:
        return len(self.reqs)

    @property
    def padded_size(self) -> int:
        return len(self.padded_reqs)


@dataclass
class Context:
    page_size: int
    # NOTE: this table always treat page_size = 1
    page_table: torch.Tensor = field(init=False)
    attn_backend: BaseAttnBackend = field(init=False)
    kv_cache: BaseKVCachePool = field(init=False)
    # Per-request recurrent state for GatedDeltaNet layers; set by the engine for
    # hybrid linear-attention models, otherwise None.
    linear_state_pool: LinearStatePool | None = None
    _batch: Batch | None = field(default=None, init=False)

    @property
    def batch(self) -> Batch:
        assert self._batch is not None, "No active batch in context"
        return self._batch

    @contextmanager
    def override(
        self,
        *,
        kv_cache: BaseKVCachePool | None = None,
        attn_backend: BaseAttnBackend | None = None,
        hide_target_state: bool = False,
    ):
        """Swap the KV pool and attention backend for a draft forward; hide_target_state also hides the target's GDN pool."""
        swaps = {}
        if kv_cache is not None:
            swaps["kv_cache"] = kv_cache
        if attn_backend is not None:
            swaps["attn_backend"] = attn_backend
        if hide_target_state:
            swaps["linear_state_pool"] = None
        saved = {name: getattr(self, name) for name in swaps}
        try:
            for name, value in swaps.items():
                setattr(self, name, value)
            yield
        finally:
            for name, value in saved.items():
                setattr(self, name, value)

    @contextmanager
    def forward_batch(self, batch: Batch, **override):
        assert self._batch is None, "Nested forward_batch is not allowed"
        try:
            self._batch = batch
            with self.override(**override):
                yield
        finally:
            self._batch = None


_GLOBAL_CTX: Context | None = None


def set_global_ctx(ctx: Context):
    global _GLOBAL_CTX
    assert _GLOBAL_CTX is None, "Global context is already set"
    _GLOBAL_CTX = ctx


def get_global_ctx() -> Context:
    assert _GLOBAL_CTX is not None, "Global context is not set"
    return _GLOBAL_CTX
