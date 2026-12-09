from __future__ import annotations

import math
import os
import time
from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn, TypeAlias

import torch

from freetoken.core import Batch, Req, SamplingParams
from freetoken.env import ENV
from freetoken.gpu_select import gpu_identity
from freetoken.kernel.sm_upload import upload_step_tensor
from freetoken.message import (
    AbortBackendMsg,
    BaseBackendMsg,
    BatchBackendMsg,
    CacheRebuildBackendMsg,
    CacheRebuildResultMsg,
    DetokenizeMsg,
    ErrorReplyMsg,
    ExitMsg,
    FlushCacheBackendMsg,
    FlushCacheResultMsg,
    PromptAdmittedMsg,
    UserMsg,
)
from freetoken.utils import (
    init_logger,
    load_eos_token_ids,
    load_tokenizer,
    load_toolcall_anchor_id,
)

from .cache import CacheManager, kv_admission_fits
from .config import SchedulerConfig
from .decode import DecodeManager
from .interleave import DecodeInterleavePolicy
from .io import SchedulerIOMixin
from .mm import cut_image_spans, plan_mm_batch
from .prefill import ChunkedReq, PrefillManager
from .status import SchedulerStatusReporter
from .table import TableManager

if TYPE_CHECKING:
    from freetoken.engine import BatchSamplingArgs, ForwardOutput
    from freetoken.engine.spec_protocol import SpecRuntime


logger = init_logger(__name__)

Indice2D: TypeAlias = tuple[torch.Tensor, torch.Tensor]

# Seconds between reads of the reserved GPU memory for the replies' status field.
GPU_MEM_REFRESH_INTERVAL = 1.0


def _gib(n_bytes: int) -> str:
    return f"{n_bytes / (1 << 30):.2f} GiB"


def _prefill_tail_tokens(config, cache_manager) -> int:
    """The rest past the prefill budget a prompt's last chunk takes with it (SchedulerConfig.prefill_tail_tokens), or 0
    where the budget is a pool's cap (DSV4's window pool) or the sliding-window pool charges every chunk."""
    if cache_manager.prefill_chunk_budget or cache_manager.swa_paged:
        return 0
    return getattr(config, "prefill_tail_tokens", 0)


# For overlap scheduling, we also need to cache some other data to avoid IMA
class ForwardInput(NamedTuple):
    batch: Batch
    sample_args: BatchSamplingArgs
    input_tuple: Indice2D  # (token_mapping, positions)
    write_tuple: (
        Indice2D | None
    )  # (req_mapping, seq_lens or -1); None on verify, whose drain writes the pending token


ForwardData: TypeAlias = "tuple[ForwardInput, ForwardOutput]"


# one-token chat-turn ends, in order of preference (ChatML, Llama 3, Gemma, Phi)
_TURN_END_MARKERS = ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>")

# Negative synthetic UID ceiling for idle prefill_ahead requests (never collides with user UIDs >= 0 or dummy -1).
_PREFILL_AHEAD_UID_START = -100_000
_PREFILL_AHEAD_MIN_GENERATED = 16


def is_prefill_ahead_uid(uid: int) -> bool:
    return uid <= _PREFILL_AHEAD_UID_START


class Scheduler(SchedulerIOMixin):
    def __init__(self, config: SchedulerConfig):
        from freetoken.engine import Engine

        self.engine = Engine(config)

        # use another stream to overlap metadata processing with computation
        self.device = self.engine.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.engine_stream_ctx = torch.cuda.stream(self.engine.stream)
        torch.cuda.set_stream(self.stream)
        # sent on the readiness ack for /v1/stats gpus; a list so TP can add one entry per rank
        self.gpus = (
            [gpu_identity(self.device.index)] if self.device.type == "cuda" else []
        )

        # initialize other managers
        self.table_manager = TableManager(
            config.max_running_req, self.engine.page_table
        )
        self.spec: SpecRuntime | None = self.engine.spec
        # ONE cache manager for every model (ShadowRadix layering): the shared page table is the
        # virtual full-token coordinate; model-specific tiers ride the plug-ins -- DSV4's
        # window/cmp/idx shadows via swa_pool, Gemma's swa via swa_pool, GDN state via
        # linear_state_pool. No model supplies its own manager.
        self.cache_manager = CacheManager(
            self.engine.num_pages,
            config.page_size,
            self.engine.page_table,
            config.cache_type,
            linear_state_pool=self.engine.linear_state_pool,
            swa_pool=self.engine.kv_cache,
            sliding_window_size=next(
                (
                    g.sliding_window
                    for g in config.model_config.kv_cache_group_specs()
                    if g.is_swa
                ),
                None,
            )
            or getattr(self.engine.kv_cache, "sliding_window_size", None),
            radix_lookahead=self.spec is not None and self.spec.radix_lookahead,
            logprob_read_snapshot_donate=config.logprob_read_snapshot_donate,
            isolate_logprob_reads=config.logprob_read_isolate,
            snapshot_policy=getattr(config, "gdn_snapshot_policy", "chunk"),
            kv_host=self.engine.kv_cache,  # used only when it has host pages (--kv-host-tier-gb)
            elastic_pool=getattr(self.engine, "elastic_pool", None),
        )
        token_headroom = config.decode_rows_per_req - 1
        self.decode_manager = DecodeManager(
            config.page_size, token_headroom=token_headroom
        )
        # A long prompt chunked at the window budget is hundreds of consecutive prefill steps, which left
        # an already-decoding request unscheduled for 267-317 s on 8xRTX4090; unset keeps prefill-first.
        self._interleave = DecodeInterleavePolicy(
            getattr(config, "decode_interleave_every", None),
            getattr(config, "decode_interleave_burst", 1),
        )
        self._bidirectional_mm = any(
            getattr(g, "bidirectional_mm_blocks", False)
            for g in config.model_config.attention_groups
        )
        self.prefill_manager = PrefillManager(
            self.cache_manager,
            self.table_manager,
            self.decode_manager,
            encoder_cache=self.engine.encoder_cache,
            keep_images_whole=self._bidirectional_mm,
            token_headroom=token_headroom,
            isolate_logprob_reads=config.logprob_read_isolate,
            kv_host_restore_tokens=getattr(config, "kv_host_restore_tokens", 131072),
        )

        # some alias for easy access
        self.finished_reqs: set[Req] = set()
        # Abort acknowledgements are a terminal accounting barrier. Queue them while processing
        # inbound control messages, then flush only AFTER _process_last_data publishes any
        # sampled replies from the prior overlapped forward.
        self._pending_abort_acks: set[int] = set()
        # With multiple tokenizer workers, an AbortBackendMsg and its earlier UserMsg can arrive
        # through different PUSH producers and be observed out of order. Preserve a bounded
        # tombstone so an abort-before-admission request can never be resurrected after its
        # terminal accounting acknowledgement has already been published.
        self._abort_tombstones: dict[int, None] = {}
        # The launched-but-not-yet-drained batch (overlap): set at the top of each overlap_loop
        # iteration so the abort handler can tell whether a request's forward is still in flight
        # (mark it, defer the free to _process_last_data) or not (free immediately). Stays None
        # in normal_loop, where a batch launches and drains within one iteration.
        self._last_data: ForwardData | None = None
        # A received-but-not-yet-executed runtime cache rebuild (CacheRebuildBackendMsg),
        # run at the next idle safe point in overlap_loop. None when no rebuild is pending.
        self._pending_rebuild: CacheRebuildBackendMsg | None = None
        # A /v1/cache/flush waiting for the idle safe point, with its time.monotonic() deadline.
        self._pending_flush: tuple[FlushCacheBackendMsg, float] | None = None
        # Idle prefill_ahead queue (FREETOKEN_PREFILL_AHEAD=1, tqllm 2847e23): holds completed
        # prompt+assistant token sequences to prefill into the KV/GDN prefix cache during idle ticks.
        # Maintained identically on every TP rank so scheduling stays 100% lockstep-safe.
        self._prefill_ahead_queue: deque[torch.Tensor] = deque(maxlen=4)
        self._prefill_ahead_uid_seq: int = _PREFILL_AHEAD_UID_START
        self.tokenizer = load_tokenizer(
            config.model_path, chat_template=getattr(config, "chat_template", None)
        )
        self.eos_token_ids = load_eos_token_ids(config.model_path, self.tokenizer)
        self.toolcall_anchor_id = None
        if config.special_token_ckpt and (
            self.cache_manager.is_hybrid or self.cache_manager.is_swa
        ):
            from freetoken.server.function_call_parser import toolcall_opener_for

            self.toolcall_anchor_id = load_toolcall_anchor_id(
                self.tokenizer,
                toolcall_opener_for(getattr(config, "tool_call_parser", "")),
            )
        if self.cache_manager.structural:
            # the first turn boundary's snapshot is the pinned root; the marker must be one token
            marker = next(
                (
                    m
                    for m in _TURN_END_MARKERS
                    if load_toolcall_anchor_id(self.tokenizer, m) is not None
                ),
                None,
            )
            self.cache_manager.turn_end_id = load_toolcall_anchor_id(
                self.tokenizer, marker
            )
            logger.info_rank0(
                f"GDN snapshot policy structural: turn end {marker!r} (id {self.cache_manager.turn_end_id})"
                if marker
                else "GDN snapshot policy structural: no one-token turn end, so no pinned root"
            )
        self.token_pool = self.table_manager.token_pool
        # Floor the prefill chunk by the cache manager's cap (DSV4: ~half the window pool) so a
        # sliding-window cache chunks long prompts and frees out-of-window pages between chunks
        # instead of OOMing _alloc_window on a prompt longer than the window pool.
        _chunk_cap = self.cache_manager.prefill_chunk_budget
        self.prefill_budget = (
            min(config.max_extend_tokens, _chunk_cap)
            if _chunk_cap
            else config.max_extend_tokens
        )
        self.prefill_manager.tail_tokens = _prefill_tail_tokens(
            config, self.cache_manager
        )
        self.config = config
        # Grammar-constrained decoding state (lazy compiler initialized on TP rank 0 only).
        self._grammar_compiler: Any = None
        self._grammar_futures: dict[int, tuple[Any, Any]] = {}
        self._think_end_cache: dict[str, tuple[int, ...]] = {}
        self.gpu_mem_reserved = 0
        self.gpu_mem_read_at = float("-inf")
        # Off-critical-path GPU memory probe generation tracking (magnitude b3f4b66c9).
        self._mem_holdings_gen: int = 1
        self._mem_holdings_read_gen: int = 0
        self._kv_defer_last_log_at: float = float("-inf")
        self._model_is_mrope = config.model_config.model_is_mrope
        self._warned_cut_image = False
        moe_cache = getattr(self.engine, "moe_offload_cache", None)
        kv_stats_interval = float(ENV.KVSTATS_INTERVAL.value)
        kv_stats = config.tp_info.is_primary() and kv_stats_interval > 0
        self.cache_manager.set_stats_enabled(kv_stats)
        # the qsa part rides the KVSTATS line, so it samples only where that line is written
        self._qsa_selection = None
        if kv_stats and ENV.QSA_SELECTION_STATS.value > 0:
            from freetoken.attention.qsa_sparse import QSASelectionSampler

            self._qsa_selection = QSASelectionSampler(ENV.QSA_SELECTION_STATS.value)
        self.status_reporter = SchedulerStatusReporter(
            log=logger.info_rank0,
            decode_log_interval=config.decode_log_interval,
            moe_stats=self._moe_stats_line
            if config.moe_collect_stats and moe_cache is not None
            else None,
            kv_stats=self._kv_stats_line if kv_stats else None,
            kv_stats_interval=kv_stats_interval,
        )

        # Initialize the I/O mixin
        super().__init__(config, self.engine.tp_cpu_group)

    def _moe_stats_line(self) -> str | None:
        # on the engine stream, so the read and the zeroing fall between decode replays
        with torch.cuda.stream(self.engine.stream):
            return self.engine.moe_offload_cache.decode_stats_line()

    def _kv_stats_line(self) -> str | None:
        qsa = self._qsa_selection.line() if self._qsa_selection is not None else None
        return self.cache_manager.kv_stats_line(qsa)

    def run_when_idle(self) -> None:
        """Called when the scheduler is idle to perform background tasks."""
        logger.info_rank0("Scheduler is idle, waiting for new reqs...")
        if hasattr(self, "_refresh_gpu_mem_offpath"):
            self._refresh_gpu_mem_offpath(force=True)
        self.cache_manager.check_integrity()

    @torch.inference_mode()
    def rebuild_cache(
        self,
        *,
        moe_cache_size: int | None = None,
        num_pages: int | None = None,
        num_mamba_slots: int | None = None,
        num_swa_pages: int | None = None,
    ) -> None:
        """Idle-only runtime cache rebuild: resize the MoE slot cache, KV pages, GDN (mamba) state
        pool, and/or the window pool (num_swa_pages), re-capture CUDA graphs, and re-thread the
        page managers (clearing the prefix cache on a KV/mamba/window resize). The caller MUST
        guarantee the scheduler is idle — no pending prefill, no running decode, no in-flight
        finished requests. All TP ranks must call this with identical arguments.
        """
        if not getattr(self.cache_manager, "supports_runtime_rebuild", True):
            raise RuntimeError(
                "runtime cache rebuild is not supported when --kv-moe-elastic is active"
            )
        assert not self.prefill_manager.runnable, "rebuild requires no pending prefill"
        assert not self.decode_manager.runnable, "rebuild requires no running decode"
        torch.cuda.synchronize(self.device)
        if self.config.tp_info.size > 1:
            self.sync_all_ranks()
        self.engine.rebuild_runtime_cache(
            moe_cache_size=moe_cache_size,
            num_pages=num_pages,
            num_mamba_slots=num_mamba_slots,
            num_swa_pages=num_swa_pages,
        )
        if (
            num_pages is not None
            or num_mamba_slots is not None
            or num_swa_pages is not None
        ):
            # Any of these resizes invalidates the prefix cache: a KV resize leaves stale page
            # indices, a mamba resize leaves stale GDN-snapshot slot ids, and a window-pool resize
            # (num_swa_pages) reallocates the SWA/window token pool, leaving stale slot ids in the
            # radix tree. Rebuild the prefix cache + reclaim the resized free-lists.
            self.cache_manager.rebuild(self.engine.num_pages, self.engine.page_table)
            if num_pages is not None:
                # token_pool is sized to the page table; only a KV-page resize reallocates it.
                # A mamba-only rebuild leaves the page table untouched, so skip this (else it
                # needlessly reallocates + zeros the whole GPU token_pool every mamba resize).
                self.table_manager.rebuild(self.engine.page_table)
                self.token_pool = self.table_manager.token_pool
            self.cache_manager.check_integrity()
        # The prefill chunk cap tracks the CURRENT window-pool size (DSV4); a rebuild that
        # shrank the pool must shrink the cap too, or the next long prompt is chunked against
        # the stale budget and crashes _alloc_window.
        _chunk_cap = self.cache_manager.prefill_chunk_budget
        self.prefill_budget = (
            min(self.config.max_extend_tokens, _chunk_cap)
            if _chunk_cap
            else self.config.max_extend_tokens
        )
        self.prefill_manager.tail_tokens = _prefill_tail_tokens(
            self.config, self.cache_manager
        )
        if self.config.tp_info.size > 1:
            self.sync_all_ranks()

    def overlap_loop(self, last_data: ForwardData | None) -> ForwardData | None:
        """
        The main loop of overlapping scheduling and execution.

        It will overlap the execution of current batch and processing of last batch's results,
        which can effectively hide CPU latency and improve GPU utilization.
        """
        # Expose the un-drained batch to _process_one_msg (abort in-flight check). Assigning
        # before the message loop is what makes the check airtight: the batch launched later
        # this iteration can only be probed by messages of the NEXT iteration, which sees it here.
        self._last_data = last_data
        blocking = not (
            last_data is not None  # don't block if we have a batch to be processed
            or self.prefill_manager.runnable
            or self.decode_manager.runnable
            or self._pending_rebuild
            is not None  # a queued rebuild to drain toward + execute
            or self._pending_flush
            is not None  # a deferred flush to run at idle or time out
            or (
                hasattr(self, "_has_idle_prefill_ahead")
                and self._has_idle_prefill_ahead()
            )
        )
        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)

        # Execute a queued cache rebuild once the scheduler is fully idle (the safe point):
        # no last batch to process, no pending prefill, no running decode. finished_reqs is
        # NOT a gate — those requests are already freed (no live GPU/page resources).
        if (
            self._pending_rebuild is not None
            and last_data is None
            and not (self.prefill_manager.runnable or self.decode_manager.runnable)
        ):
            self._execute_pending_rebuild()
        self._check_pending_flush()

        # Grammar-aware overlap barrier: when the in-flight batch includes a constrained
        # request, its next-step grammar bitmask depends on step N's sampled token. Drain
        # last_data early (zero overhead for unconstrained batches; TP-symmetric predicate).
        if self._needs_grammar_sync(last_data):
            self.stream.wait_stream(self.engine.stream)
            self._process_last_data(last_data)
            self._flush_abort_acks()
            last_data = None
            self._last_data = None

        # Order this iteration's host->device token_pool copies (issued on ``self.stream``
        # during scheduling) after the previous batch's sampled-token writes (issued on the
        # engine stream in ``_forward``). Without this, a request that reuses a just-freed
        # table_idx can have its freshly copied prompt clobbered by the prior occupant's
        # still-pending output write -- corrupting tokens (e.g. dropping an image
        # placeholder, which the multimodal merge then rejects).
        self.stream.wait_stream(self.engine.stream)
        forward_input = self._schedule_next_batch()
        ongoing_data = None
        if forward_input is not None:
            with self.engine_stream_ctx:  # run the batch in the engine's stream
                self.engine.stream.wait_stream(self.stream)
                # COW-restore GDN snapshots for prefix hits ON THE ENGINE STREAM, after the
                # cross-stream wait and before the forward reads the live slot (program order
                # vs the prior batch's snapshot writes). Doing this on self.stream would race.
                self._restore_linear_states(forward_input.batch)
                ongoing_data = (forward_input, self._forward(forward_input))

        # The drain issues GPU-visible writes to state the batch just launched still reads: the
        # page-table re-point and, for the paged-SWA pools, the full->swa (DSV4: full->window)
        # sentinel scatter. DSV4 stages the page table at replay time and translates
        # full_to_window INSIDE the captured graph, so an unordered drain can redirect an
        # in-flight forward. copy_done only covers batch N; order against N+1 explicitly.
        self.stream.wait_stream(self.engine.stream)
        self._process_last_data(last_data)
        self._flush_abort_acks()
        return ongoing_data

    def normal_loop(self) -> None:
        blocking = not (
            self.prefill_manager.runnable
            or self.decode_manager.runnable
            or self._pending_rebuild is not None  # a queued rebuild to execute at idle
            or self._pending_flush
            is not None  # a deferred flush to run at idle or time out
            or (
                hasattr(self, "_has_idle_prefill_ahead")
                and self._has_idle_prefill_ahead()
            )
        )
        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)

        # Non-overlap mode has no last_data to drain; execute a queued rebuild as soon as
        # the scheduler is idle (no pending prefill / running decode). Without this, a
        # rebuild in DISABLE_OVERLAP_SCHEDULING mode stays pending until the HTTP timeout.
        if self._pending_rebuild is not None and not (
            self.prefill_manager.runnable or self.decode_manager.runnable
        ):
            self._execute_pending_rebuild()
        self._check_pending_flush()

        forward_input = self._schedule_next_batch()
        ongoing_data = None
        if forward_input is not None:
            # already inside engine_stream_ctx (run_forever); restore on the engine stream
            self._restore_linear_states(forward_input.batch)
            ongoing_data = (forward_input, self._forward(forward_input))

        self._process_last_data(ongoing_data)
        self._flush_abort_acks()

    @torch.inference_mode()
    def run_forever(self) -> NoReturn:
        # DSV4 (owned-KV) decode reads its per-token window/cmp/idx slot maps off the attention
        # backend's per-batch SNAPSHOT (staged in prepare_for_replay right before the replay, on
        # the same stream, like the generic out_loc copy_from), not the live slot maps -- so the
        # next batch's allocate_paged cannot corrupt the in-flight graph replay. DSV4 overlaps.
        if ENV.DISABLE_OVERLAP_SCHEDULING or self.spec is not None:
            with self.engine_stream_ctx:
                self.engine.stream.wait_stream(self.stream)
                while True:
                    self.normal_loop()
        else:
            assert torch.cuda.current_stream() == self.stream
            data = None
            while True:
                data = self.overlap_loop(data)

    def shutdown(self) -> None:
        if getattr(self, "_grammar_compiler", None) is not None:
            self._grammar_compiler.shutdown()
        torch.cuda.synchronize(self.device)
        self.sync_all_ranks()
        self.engine.shutdown()

    @staticmethod
    def _needs_grammar_sync(last_data: ForwardData | None) -> bool:
        """True when ``last_data`` contains any active non-chunked grammar-constrained request.

        Reads only TP-identical fields (``ChunkedReq``, ``aborted``, ``sampling_params.structured_output``)
        so all TP ranks take the exact same barrier decision.
        """
        if last_data is None or not isinstance(last_data, tuple) or not last_data:
            return False
        batch = getattr(last_data[0], "batch", None)
        if batch is None:
            return False
        return any(
            not getattr(req, "aborted", False)
            and not isinstance(req, ChunkedReq)
            and getattr(req.sampling_params, "structured_output", None) is not None
            for req in batch.reqs
        )

    def _get_grammar_compiler(self):
        compiler = getattr(self, "_grammar_compiler", None)
        if compiler is None:
            from freetoken.grammar import GrammarCompiler

            vocab_size = getattr(
                getattr(self.engine, "sampler", None), "vocab_size", None
            ) or len(self.tokenizer)
            compiler = GrammarCompiler(
                self.tokenizer,
                vocab_size=vocab_size,
                stop_token_ids=list(getattr(self, "eos_token_ids", ()) or ()),
            )
            self._grammar_compiler = compiler
        return compiler

    def _resolve_think_end_ids(self, tag: str) -> tuple[int, ...]:
        cache = getattr(self, "_think_end_cache", None)
        if cache is None:
            cache = self._think_end_cache = {}
        if tag in cache:
            return cache[tag]
        ids: tuple[int, ...] = ()
        tok = getattr(self, "tokenizer", None)
        if tok is not None:
            convert = getattr(tok, "convert_tokens_to_ids", None)
            if callable(convert):
                tid = convert(tag)
                unk = getattr(tok, "unk_token_id", None)
                if isinstance(tid, int) and tid >= 0 and tid != unk:
                    ids = (tid,)
            if not ids:
                encode = getattr(tok, "encode", None)
                if callable(encode):
                    enc = encode(tag, add_special_tokens=False)
                    if isinstance(enc, list) and enc:
                        ids = tuple(int(x) for x in enc)
        cache[tag] = ids
        return ids

    def _submit_grammar_compile(self, uid: int, spec: Any) -> None:
        if not self.config.tp_info.is_primary():
            return
        from freetoken.grammar.backend import is_grammar_available

        if not is_grammar_available():
            return
        try:
            compiler = self._get_grammar_compiler()
            fut = compiler.compile_async(spec)
            self._grammar_futures[uid] = (spec, fut)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to submit grammar compilation for uid=%d: %s", uid, exc
            )

    def _attach_grammars_for_batch(self, batch: Batch) -> None:
        if not self.config.tp_info.is_primary():
            return
        from freetoken.grammar.backend import GrammarUnavailableError

        max_rollback = max(
            32, int(getattr(self.config, "speculative_num_steps", 0) or 0) + 4
        )
        futures = getattr(self, "_grammar_futures", None)
        for req in batch.reqs:
            if not getattr(req, "can_decode", True):
                continue
            spec = getattr(req.sampling_params, "structured_output", None)
            if (
                spec is None
                or getattr(req, "grammar_matcher", None) is not None
                or getattr(req, "grammar_failed", False)
            ):
                continue
            try:
                compiler = self._get_grammar_compiler()
                entry = futures.pop(req.uid, None) if futures is not None else None
                compiled = (
                    entry[1].result() if entry is not None else compiler.compile(spec)
                )
                req.grammar_matcher = compiler.create_matcher(
                    compiled, max_rollback_tokens=max_rollback
                )
                if spec.defer_until_token_id is not None:
                    req.grammar_think_end_ids = (int(spec.defer_until_token_id),)
                    req.grammar_waiting_reasoning_end = True
                elif spec.defer_until_tag:
                    end_ids = self._resolve_think_end_ids(spec.defer_until_tag)
                    if end_ids:
                        req.grammar_think_end_ids = end_ids
                        req.grammar_waiting_reasoning_end = True
                if getattr(spec, "ban_tag", None):
                    ban_ids = self._resolve_think_end_ids(spec.ban_tag)
                    if len(ban_ids) == 1:
                        req.grammar_ban_token_id = int(ban_ids[0])
            except GrammarUnavailableError as exc:
                logger.warning(
                    "Grammar backend unavailable for uid=%d (using prompt fallback): %s",
                    req.uid,
                    exc,
                )
                req.grammar_failed = True
                req.grammar_matcher = None
                req.grammar_waiting_reasoning_end = False
            except Exception as exc:  # noqa: BLE001
                logger.warning("Grammar attachment failed for uid=%d: %s", req.uid, exc)
                req.grammar_failed = True
                req.grammar_error = f"Grammar compilation failed: {exc}"
                req.grammar_matcher = None
                req.grammar_waiting_reasoning_end = False
                eos_ids = getattr(self, "eos_token_ids", None) or ()
                if eos_ids:
                    req.grammar_force_eos_id = min(int(t) for t in eos_ids)

    def _process_last_data(self, last_data: ForwardData | None) -> None:
        if last_data is None:
            return

        batch, output = last_data[0].batch, last_data[1]
        _, next_tokens_cpu, copy_done = output[:3]
        copy_done.synchronize()
        # tokens are on the host from here: the per-request timings' token stamps
        now = time.perf_counter()
        reply: list[DetokenizeMsg | ErrorReplyMsg] = []
        new_finished_reqs: set[Req] = set()
        deferred_free: list[Req] = []
        deferred_cache_prefill: list[Req] = []
        generated = None
        with self.cache_manager.lazy_free_region():
            if batch.phase == "verify":
                generated = self._drain_verify(
                    batch, output, reply, new_finished_reqs, deferred_free
                )
            else:
                for i, req in enumerate(batch.reqs):
                    if isinstance(req, ChunkedReq):
                        # Don't cache intermediate chunks; the full prompt is cached once when the
                        # final chunk is processed. Caching here snapshots a handle the next chunk
                        # already copied (overlap), so cache_req double-frees the prior chunk.
                        if req.aborted:
                            # Aborted mid-chunked-prefill while this chunk was in flight: the abort
                            # popped the pending continuation (no next chunk launches), and this
                            # drain point frees the chunk's pages/slots exactly once.
                            self._free_req_resources(req)
                        else:
                            # --gdn-snapshot-policy structural: donate a snapshot point's track now
                            # and hand the new handle to an already-built next chunk
                            self.cache_manager.commit_chunk(req)
                        continue
                    if req.aborted:
                        # Aborted while this final-chunk prefill / decode step was in flight: free
                        # here (the forward is drained) and finish the request. No DetokenizeMsg --
                        # the abort ack flushed after this method stays the uid's terminal reply.
                        self.decode_manager.remove_req(req)
                        self._free_req_resources(req)
                        new_finished_reqs.add(req)
                        continue
                    if req in self.finished_reqs:
                        # Overlap scheduling launched one more decode step for a request that
                        # already terminated (filter_reqs keeps it while output budget remains,
                        # and the next batch is scheduled before this drain runs). Its resources
                        # are freed below/already; shipping this token would append past the
                        # client's terminal reply.
                        continue
                    if is_prefill_ahead_uid(req.uid):
                        # Synthetic idle prefill_ahead request: emit no frontend reply; let
                        # deferred_free commit its KV + GDN snapshot into the prefix cache.
                        self.decode_manager.remove_req(req)
                        deferred_free.append(req)
                        new_finished_reqs.add(req)
                        continue
                    msg, _ = self._commit_tokens(req, next_tokens_cpu[i : i + 1])
                    if msg.finished and getattr(self, "_kld_jobs", None):
                        msg.kld = self._finish_kld(req.uid)
                    if req.sampling_params.logprobs:
                        _attach_logprobs(
                            msg,
                            output,
                            i,
                            req.sampling_params.top_logprobs,
                            req.sampling_params.allowed_token_ids,
                            req.sampling_params.logprob_token_ids,
                        )
                    req.stats.stamp_token(now)
                    if getattr(req, "grammar_error", None):
                        tp_info = getattr(
                            getattr(self, "config", None), "tp_info", None
                        )
                        if tp_info is None or getattr(tp_info, "size", 1) == 1:
                            msg.finished = True
                        if not getattr(req, "grammar_error_sent", False):
                            req.grammar_error_sent = True
                            reply.append(
                                ErrorReplyMsg(
                                    uid=req.uid,
                                    error=req.grammar_error,
                                    code="invalid_json_schema",
                                )
                            )
                    elif not getattr(req, "grammar_error_sent", False):
                        reply.append(msg)
                        # a timings_per_token request gets the snapshot on every reply, growing
                        if msg.finished or req.sampling_params.timings_per_token:
                            msg.timings = req.stats.finish(
                                req.input_ids.numel() - req.prompt_len
                            )
                    finished = msg.finished

                    # NOTE: overlap scheduling may make the request freed twice, skip second free
                    if finished and req not in self.finished_reqs:
                        self.decode_manager.remove_req(req)
                        deferred_free.append(req)
                        new_finished_reqs.add(req)
                        if hasattr(self, "_maybe_enqueue_prefill_ahead"):
                            self._maybe_enqueue_prefill_ahead(req)
                    elif batch.is_prefill and req.table_idx != -1:
                        # Defer prefix-cache insertion until after send_result(reply) so the
                        # client gets the first token before radix-tree / host-tier bookkeeping.
                        deferred_cache_prefill.append(req)

        self.finished_reqs = new_finished_reqs
        # Stamp each reply with the KV page occupancy and dispatch it to the detokenizer
        # BEFORE radix-tree insertion / resource free (sglang #50051) to cut final-token latency.
        used, total = self._kv_usage_pages()
        mamba_slots = self._mamba_slot_usage()
        swa_tokens = self._swa_token_usage()
        if reply:
            mem = self._gpu_mem_bytes()
            mamba_used, mamba_total = mamba_slots or (0, 0)
            swa_used, swa_total = swa_tokens or (0, 0)
            for m in reply:
                if not isinstance(m, DetokenizeMsg):
                    continue
                m.kv_used_pages = used
                m.kv_total_pages = total
                m.mamba_used_slots = mamba_used
                m.mamba_total_slots = mamba_total
                m.swa_used_tokens = swa_used
                m.swa_total_tokens = swa_total
                m.gpu_mem_bytes = mem
        self.send_result(reply)
        if deferred_free or deferred_cache_prefill:
            with self.cache_manager.lazy_free_region():
                for req in deferred_free:
                    self._free_req_resources(req)
                for req in deferred_cache_prefill:
                    if req.table_idx != -1:
                        self.cache_manager.cache_req(req, finished=False)
            self._mem_holdings_gen = getattr(self, "_mem_holdings_gen", 0) + 1
            used, total = self._kv_usage_pages()
            mamba_slots = self._mamba_slot_usage()
            swa_tokens = self._swa_token_usage()
        # Off-critical-path GPU memory refresh (magnitude b3f4b66c9): runs AFTER send_result(reply)
        # so replies reach the client before any allocator stats / cuMemGetInfo query.
        if hasattr(self, "_refresh_gpu_mem_offpath"):
            self._refresh_gpu_mem_offpath(force=False)
        self.status_reporter.report_batch(
            batch,
            running_reqs=len(self.decode_manager.running_reqs),
            queue_reqs=len(self.prefill_manager.pending_list),
            kv_used_pages=used,
            kv_total_pages=total,
            page_size=self.config.page_size,
            mamba_slots=mamba_slots,
            swa_tokens=swa_tokens,
            generated=generated,
        )

    def _drain_verify(
        self,
        batch: Batch,
        output,
        reply: list[DetokenizeMsg | ErrorReplyMsg],
        new_finished_reqs: set[Req],
        deferred_free: list[Req] | None = None,
    ) -> int:
        """Commit each request's accepted tokens, return the slots its rejected rows took, then the target state; returns the tokens committed."""
        k = batch.rows_per_req - 1  # 0 on a step past --speculative-max-batch-size
        counts, finished = [], []
        now = time.perf_counter()
        for i, req in enumerate(batch.reqs):
            # spec forces normal_loop, which frees an aborted request between steps; overlap would need rollback_tail here and must not donate the GDN slot the verify rolled
            assert not req.aborted, "a verify batch drained an aborted request"
            cached = req.cached_len
            emitted = int(output.emitted_cpu[i])
            msg, n = self._commit_tokens(req, output.next_tokens_cpu[i, : emitted + 1])
            if req.sampling_params.logprobs:
                _attach_verify_logprobs(
                    msg,
                    output,
                    i,
                    n,
                    req.sampling_params.top_logprobs,
                    req.sampling_params.allowed_token_ids,
                    req.sampling_params.logprob_token_ids,
                )
            # k drafts were proposed; the step hands _commit_tokens the emitted accepted
            # drafts plus the target's own token, so when a stop lands on a draft every
            # committed token is an accepted draft: count min(n, emitted), with n already
            # post stop-truncation. Never exceeds predicted_n - 1: the request's first
            # committed token came from prefill, outside every verify step.
            req.stats.stamp_token(now)
            req.stats.draft_n += k
            req.stats.draft_n_accepted += min(n, emitted)
            self.cache_manager.stats.note_accept(cached, n)
            if getattr(req, "grammar_error", None):
                tp_info = getattr(getattr(self, "config", None), "tp_info", None)
                if tp_info is None or getattr(tp_info, "size", 1) == 1:
                    msg.finished = True
                if not getattr(req, "grammar_error_sent", False):
                    req.grammar_error_sent = True
                    reply.append(
                        ErrorReplyMsg(
                            uid=req.uid,
                            error=req.grammar_error,
                            code="invalid_json_schema",
                        )
                    )
            elif not getattr(req, "grammar_error_sent", False):
                reply.append(msg)
                # a timings_per_token request gets the snapshot on every reply, growing
                if msg.finished or req.sampling_params.timings_per_token:
                    msg.timings = req.stats.finish(
                        req.input_ids.numel() - req.prompt_len
                    )
            req.commit_pending(n)
            self.cache_manager.rollback_tail(req, req.cached_len, cached + k + 1)
            counts.append(n)
            if msg.finished:
                finished.append(req)
        # before any finish free: the hybrid finish donates the live GDN slot the commit writes
        self.engine.commit_verify(batch.reqs, counts, output.next_tokens_gpu)
        # the last committed token is pending at cached_len, like a decode step's sampled token
        from freetoken.kernel.sm_upload import upload_step_tensor

        triples = torch.tensor(
            [(r.table_idx, r.cached_len, n - 1) for r, n in zip(batch.reqs, counts)],
            dtype=torch.int64,
        )
        table, pos, last = upload_step_tensor(triples, self.device).unbind(1)
        self.token_pool[table, pos] = (
            output.next_tokens_gpu.gather(1, last.unsqueeze(1))
            .squeeze(1)
            .to(self.token_pool.dtype)
        )
        for req in finished:
            self.decode_manager.remove_req(req)
            if deferred_free is not None:
                deferred_free.append(req)
            else:
                self._free_req_resources(req)
            new_finished_reqs.add(req)
        return sum(counts)

    def _commit_tokens(
        self, req: Req, tokens: torch.Tensor
    ) -> tuple[DetokenizeMsg, int]:
        """Append sampled tokens in order until one finishes the request; returns the reply and how many tokens were committed."""
        params = req.sampling_params
        committed: list[int] = []
        finished, finish_reason, matched_stop = False, None, None
        trim_last_token, hit_stop_token = False, False
        for j in range(tokens.numel()):
            req.append_host(tokens[j : j + 1])
            token = int(tokens[j].item())
            committed.append(token)
            # EOS / stop-string -> "stop", output budget exhausted -> "length";
            # EOS and stop strings win over length.
            # Overlap can advance device_len one token ahead of this host reply.
            hit_length = req.input_ids.numel() >= req.max_device_len
            has_structured = getattr(params, "structured_output", None) is not None
            hit_natural_eos = (
                not params.ignore_eos or has_structured
            ) and token in self.eos_token_ids
            hit_stop_tok = token in params.stop_token_ids
            hit_eos = hit_natural_eos or hit_stop_tok
            matched_stop = (
                self._match_stop_str(req) if not hit_eos and params.stop_strs else None
            )
            if hit_length or hit_eos or matched_stop is not None:
                finished = True
                finish_reason = (
                    "stop" if (hit_eos or matched_stop is not None) else "length"
                )
                hit_stop_token = bool(hit_stop_tok and not hit_natural_eos)
                trim_last_token = bool(
                    hit_natural_eos
                    or (hit_stop_tok and not params.include_stop_str_in_output)
                )
                break
            matcher = getattr(req, "grammar_matcher", None)
            if matcher is not None:
                if getattr(req, "grammar_waiting_reasoning_end", False):
                    end_ids = getattr(req, "grammar_think_end_ids", ())
                    n_end = len(end_ids)
                    if (
                        n_end > 0
                        and req.input_ids.numel() >= n_end
                        and tuple(req.input_ids[-n_end:].tolist()) == end_ids
                    ):
                        req.grammar_waiting_reasoning_end = False
                else:
                    matcher.accept_token(token)
                    # Only rank 0 holds grammar_matcher: on TP > 1, never finish a request
                    # from rank-0-only matcher.is_terminated() (which would desync decode_manager
                    # across TP ranks). Both xgrammar and llguidance force EOS on the next step,
                    # which terminates all TP ranks symmetrically via hit_natural_eos above.
                    tp_size = getattr(getattr(self, "config", None), "tp_info", None)
                    if matcher.is_terminated() and (
                        tp_size is None or getattr(tp_size, "size", 1) == 1
                    ):
                        finished = True
                        finish_reason = "stop"
                        trim_last_token = False
                        break
            if token == self.toolcall_anchor_id and req.toolcall_anchor_len is None:
                req.toolcall_anchor_len = req.input_ids.numel()
                self.cache_manager.note_toolcall_opener(req)
        msg = DetokenizeMsg(
            uid=req.uid,
            next_tokens=committed,
            finished=finished,
            finish_reason=finish_reason,
            matched_stop=matched_stop,
            stop_strs=params.stop_strs or None,
            keep_stop_str=params.include_stop_str_in_output,
            skip_special_tokens=params.skip_special_tokens,
            trim_last_token=trim_last_token,
            hit_stop_token=hit_stop_token,
        )
        return msg, len(committed)

    def _in_open_tool_call(self, generated_text: str) -> bool:
        """True if ``generated_text`` currently sits inside an unclosed tool-call block so
        user stop strings do not prematurely truncate structured tool arguments (infernix 28478842)."""
        for opener, closer in (
            ("<tool_call>", "</tool_call>"),
            ("<function=", "</function>"),
            ("<｜DSML｜function_calls>", "</｜DSML｜function_calls>"),
            ("<｜DSML｜ calls>", "</｜DSML｜ calls>"),
            ("<minimax:tool_call>", "</minimax:tool_call>"),
        ):
            if generated_text.count(opener) > generated_text.count(closer):
                return True
        return False

    def _match_stop_str(self, req: Req) -> str | None:
        """First stop string present in this request's generated tail, else None. Decodes
        only a short suffix (bounded by the longest stop string's char length, so a stop of
        N chars spans at most N tokens) to keep the per-step cost small."""
        stop_strs = req.sampling_params.stop_strs
        prompt_len = req.max_device_len - req.output_len
        if len(req.input_ids) <= prompt_len:
            return None
        max_chars = max(len(s) for s in stop_strs)
        tail_start = max(prompt_len, len(req.input_ids) - (max_chars + 1))
        tail = self.tokenizer.decode(req.input_ids[tail_start:].tolist())
        matched = None
        for s in stop_strs:
            if s in tail:
                matched = s
                break
        if matched is None:
            return None
        # Do not fire stop strings inside an open tool-call block when tool parsing is enabled.
        if getattr(getattr(self, "config", None), "tool_call_parser", None):
            gen_text = self.tokenizer.decode(req.input_ids[prompt_len:].tolist())
            if self._in_open_tool_call(gen_text):
                return None
        return matched

    def _kv_usage_pages(self) -> tuple[int, int]:
        """(used_pages, total_pages) of the KV page pool.

        ``used`` follows SGLang's logging semantics: allocated pages that are not
        evictable (active requests + protected prefix cache). Evictable prefix-cache
        pages are available to future requests, so they are excluded from usage.
        Always the manager's own primary pool (for DSV4 the FULL cmp/idx tier); the
        window (swa) tier is reported separately by ``_swa_token_usage``.
        """
        return self.cache_manager.page_usage()

    def _mamba_slot_usage(self) -> tuple[int, int] | None:
        """(used_slots, total_slots) of the GDN-state (mamba) pool for hybrid models, else None.

        Mirrors SGLang's mamba-pool semantics: ``total`` excludes the reserved padding
        sink (slot 0); ``used`` excludes free slots and evictable tree snapshots.
        """
        if not self.cache_manager.is_hybrid:
            return None
        total = self.cache_manager.linear_state_pool.num_slots - 1
        return total - self.cache_manager.mamba_available_size, total

    def _swa_token_usage(self) -> tuple[int, int] | None:
        """(used_tokens, total_tokens) of the window (swa) pool for SWA models, else None.

        Mirrors the mamba accounting: ``total`` excludes the pool's reserved sentinel
        unit; ``used`` excludes free slots and evictable (unlocked) tree tokens.
        """
        cm = self.cache_manager
        if not cm.swa_paged:
            return None
        total = cm.swa_pool.swa_num_tokens - 1
        return total - cm.swa_available_size, total

    def _refresh_gpu_mem_offpath(self, *, force: bool = False) -> int:
        """Refresh ``gpu_mem_reserved`` off the critical reply path (magnitude ``b3f4b66c9``).

        Only queries CUDA memory when physical holdings changed (``_mem_holdings_gen``) or
        ``force=True`` (at idle before parking), bounded by ``GPU_MEM_REFRESH_INTERVAL``.
        """
        dev = getattr(self, "device", None)
        if dev is None or dev.type != "cuda":
            return 0
        now = time.monotonic()
        holdings_gen = int(getattr(self, "_mem_holdings_gen", 1))
        read_gen = int(getattr(self, "_mem_holdings_read_gen", 0))
        if not force:
            if holdings_gen == read_gen and getattr(self, "gpu_mem_reserved", 0) > 0:
                return int(self.gpu_mem_reserved)
            if (
                now - getattr(self, "gpu_mem_read_at", float("-inf"))
                < GPU_MEM_REFRESH_INTERVAL
            ):
                return int(getattr(self, "gpu_mem_reserved", 0))
        self.gpu_mem_reserved = torch.cuda.memory_reserved(dev)
        self.gpu_mem_read_at = now
        self._mem_holdings_read_gen = holdings_gen
        return int(self.gpu_mem_reserved)

    def _gpu_mem_bytes(self) -> int:
        """Bytes this engine process holds on the GPU (torch's reserved caching-allocator
        pool: weights + KV + MoE cache + graphs). 0 on CPU. No device sync.

        When ``FREETOKEN_OFFPATH_MEM_INFO=1`` (default), returns the last off-path reading in
        O(1) on the critical token-delivery path and defers refresh to post-send / idle ticks.
        """
        if self.device.type != "cuda":
            return 0
        if ENV.OFFPATH_MEM_INFO.current():
            return int(getattr(self, "gpu_mem_reserved", 0))
        now = time.monotonic()
        if now - self.gpu_mem_read_at >= GPU_MEM_REFRESH_INTERVAL:
            self.gpu_mem_reserved = torch.cuda.memory_reserved(self.device)
            self.gpu_mem_read_at = now
        return self.gpu_mem_reserved

    def _process_one_msg(self, msg: BaseBackendMsg) -> None:
        if isinstance(msg, BatchBackendMsg):
            for msg in msg.data:
                self._process_one_msg(msg)
        elif isinstance(msg, ExitMsg):
            raise KeyboardInterrupt
        elif isinstance(msg, UserMsg):
            logger.debug_rank0("Received user msg: %s", msg)
            ahead_q = getattr(self, "_prefill_ahead_queue", None)
            if ahead_q:
                # Real interactive traffic immediately preempts queued background prefill_ahead work.
                ahead_q.clear()
            tombstones = getattr(self, "_abort_tombstones", None)
            if tombstones is not None and msg.uid in tombstones:
                tombstones.pop(msg.uid, None)
                logger.debug_rank0(
                    "Dropping request %d because its abort arrived before admission",
                    msg.uid,
                )
                return
            if msg.mm_items and self.engine.encoder_cache is None:
                # no encoder runtime: fail loudly instead of decoding unexpanded placeholders
                self.send_result(
                    [
                        ErrorReplyMsg(
                            uid=msg.uid,
                            error="image input is not supported by this server",
                        )
                    ]
                )
                return
            input_len, max_seq_len = len(msg.input_ids), self.engine.max_seq_len
            max_output_len = max_seq_len - input_len
            if max_output_len <= 0:
                logger.warning_rank0(
                    f"Input sequence length {input_len} exceeds {max_seq_len}, "
                    f"request {msg.uid} is dropped."
                )
                # Tell the client instead of dropping silently — otherwise its wait_for_ack
                # never sees a `finished` reply and hangs until the request times out.
                self.send_result(
                    [
                        ErrorReplyMsg(
                            uid=msg.uid,
                            # "prompt is too long: N tokens > M" is the phrasing Claude Code and
                            # OpenClaw match on; the Anthropic wire has no error code to read.
                            error=(
                                f"prompt is too long: {input_len} tokens > {max_seq_len} maximum "
                                f"(prompt + generation); shorten the prompt or increase the KV "
                                f"cache budget"
                            ),
                            # OpenAI's standard class for this, for clients that read a code.
                            code="context_length_exceeded",
                        )
                    ]
                )
                return
            if msg.sampling_params.max_tokens > max_output_len:
                # Offline requests can share SamplingParams; clip only this request.
                msg = replace(
                    msg,
                    sampling_params=replace(
                        msg.sampling_params, max_tokens=max_output_len
                    ),
                )
                logger.warning_rank0(
                    f"Adjust max_tokens to {max_output_len} for request {msg.uid}."
                )
            sp = msg.sampling_params
            if sp.min_tokens > 0:
                # min_tokens: the sampler masks these ids while the output is shorter.
                sp.min_tokens = min(sp.min_tokens, sp.max_tokens)
                sp.min_tokens_stop_ids = sorted(
                    set(self.eos_token_ids) | set(sp.stop_token_ids)
                )
            if sp.kld is not None and not self._admit_kld(msg):
                return
            if getattr(sp, "structured_output", None) is not None:
                self._submit_grammar_compile(msg.uid, sp.structured_output)
            self.prefill_manager.add_one_req(msg)
        elif isinstance(msg, AbortBackendMsg):
            logger.debug_rank0("Aborting request %d", msg.uid)
            tombstones = getattr(self, "_abort_tombstones", None)
            if tombstones is None:
                tombstones = self._abort_tombstones = {}
            tombstones[msg.uid] = None
            # Unknown aborts normally consume their tombstone when the cross-worker UserMsg
            # catches up. Bound hostile/no-followup abort traffic without affecting realistic
            # in-flight concurrency.
            while len(tombstones) > 65_536:
                tombstones.pop(next(iter(tombstones)))
            if (kld_jobs := getattr(self, "_kld_jobs", None)) is not None:
                kld_jobs.pop(msg.uid, None)
            if (g_futs := getattr(self, "_grammar_futures", None)) is not None:
                g_futs.pop(msg.uid, None)
            req_to_free = self.prefill_manager.abort_req(msg.uid)
            req_to_free = req_to_free or self.decode_manager.abort_req(msg.uid)
            if (
                req_to_free is not None
                and req_to_free.mm_items
                and self.engine.encoder_cache is not None
            ):
                # drop the aborted request's claims; entries it held alone die here
                self.engine.encoder_cache.release(
                    msg.uid, [item.hash for item in req_to_free.mm_items]
                )
            if req_to_free is not None:
                # SGLang-style abort: never free resources under an in-flight forward. If the
                # request is in the launched-but-not-drained batch (overlap), only mark it;
                # _process_last_data frees it this same iteration, after copy_done.synchronize()
                # -- so its KV pages / GDN slots are never recycled mid-write, and the
                # finished=False prefix-commit can't run on a freed request. A request with no
                # forward in flight (e.g. a decode req starved behind a long chunked prefill)
                # is freed immediately -- deferring would leak until its next batch, which
                # strict prefill-priority puts arbitrarily far away.
                inflight = (
                    self._last_data is not None
                    and req_to_free in self._last_data[0].batch.reqs
                )
                if inflight:
                    req_to_free.aborted = True
                else:
                    self._free_req_resources(req_to_free)
            # Always acknowledge the abort, even when the request already left the manager,
            # but NOT yet: overlap_loop still has to publish the prior forward's sampled reply.
            # _flush_abort_acks runs after _process_last_data, making this a true terminal
            # accounting barrier for FrontendManager/prepare-stop.
            self._pending_abort_acks.add(msg.uid)
        elif isinstance(msg, CacheRebuildBackendMsg):
            # v1 scope: only if_idle, single-rank, non-owned-KV. drain mode and TP rebuild
            # need the drain-gate / all-rank failure-agreement machinery (deferred), so we
            # reject them cleanly rather than ship hang-prone half-wired paths.
            if not self.cache_manager.supports_runtime_rebuild:
                self._reply_rebuild(
                    msg.request_id,
                    "unsupported",
                    "this model's cache does not support runtime rebuild",
                )
            elif msg.mode != "if_idle":
                self._reply_rebuild(
                    msg.request_id,
                    "unsupported",
                    f"mode {msg.mode!r} unsupported (use if_idle)",
                )
            elif self.config.tp_info.size > 1:
                self._reply_rebuild(
                    msg.request_id,
                    "unsupported",
                    "runtime rebuild unsupported under TP > 1",
                )
            elif self.prefill_manager.runnable or self.decode_manager.runnable:
                # if_idle: refuse rather than wait. (finished_reqs hold no resources — they
                # are already freed — so they do not block a rebuild.)
                self._reply_rebuild(msg.request_id, "busy")
            else:
                self._pending_rebuild = msg
        elif isinstance(msg, FlushCacheBackendMsg):
            self._handle_flush(msg)
        else:
            logger.error(f"Unknown message type: {type(msg)}")
            raise NotImplementedError

    def _restore_linear_states(self, batch) -> None:
        """COW-restore a hybrid prefix hit's GDN snapshot into its freshly-allocated live slot
        (first chunk only), from the tree's device slot or its host-bank copy. MUST run on the
        ENGINE stream so it is program-ordered after the prior batch's snapshot writes and before
        this forward reads the live slot."""
        pool = self.engine.linear_state_pool
        kv = self.engine.kv_cache
        has_host_kv = bool(getattr(kv, "num_host_pages", 0))
        if pool is None and not has_host_kv:
            return
        # every batch: a slot a demotion freed may be written by this forward (any phase), and a
        # host copy may be read below, so both wait for the demotions' device->host copies
        if pool is not None:
            pool.fence_host_copies()
        if has_host_kv:  # --kv-host-tier-gb: the same for KV pages
            kv.fence_host_copies()
        if not batch.is_prefill:
            return
        for req in batch.reqs:
            if (
                req.kv_restore is not None
            ):  # the pages the request's host-only prefix adopted
                kv.pages_from_host(req.kv_restore.host_pages, req.kv_restore.dev_pages)
                req.kv_restore = None
            if pool is None:
                continue
            if req.mamba_restore_src is not None:
                pool.copy_from(req.mamba_restore_src, req.linear_slot_idx)
                req.mamba_restore_src = None  # consumed: restore exactly once
            elif req.mamba_restore_host is not None:
                pool.from_host(req.mamba_restore_host, req.linear_slot_idx)
                req.mamba_restore_host = None

    def _admit_kld(self, msg: UserMsg) -> bool:
        """A KLD chunk request (--enable-kld-endpoint): check it alike on every rank; refuse it with an error reply."""
        from freetoken.benchmark.kld import check_kld_request, new_chunk_result

        sp = msg.sampling_params
        try:
            if not getattr(self.config, "kld_endpoint", False):
                raise ValueError(
                    "kld: the server was not started with --enable-kld-endpoint"
                )
            if not self.cache_manager.is_hybrid:
                # only the hybrid manager frees a non-donating request's pages instead of caching them
                raise ValueError("kld: needs a hybrid (GDN) prefix cache")
            if msg.mm_items or sp.max_tokens != 1:
                raise ValueError("kld: a chunk is a text-only prompt with max_tokens=1")
            base = check_kld_request(
                sp.kld, msg.input_ids.tolist(), self.config.model_config.vocab_size
            )
        except ValueError as exc:
            self.send_result([ErrorReplyMsg(uid=msg.uid, error=str(exc))])
            return False
        jobs = getattr(self, "_kld_jobs", None)
        if jobs is None:
            jobs = self._kld_jobs = {}
        jobs[msg.uid] = (base, new_chunk_result(int(sp.kld["chunk"])))
        return True

    def _attach_kld(self, batch: Batch) -> None:
        """Hand the lm_head a KldCapture when this pass is a KLD chunk's whole cold prefill."""
        from freetoken.benchmark.kld import KldCapture, capture_targets

        for req in batch.reqs:
            job = self._kld_jobs.get(req.uid)
            if job is None or job[1]["error"] is not None:
                continue
            base, result = job
            if (
                len(batch.reqs) != 1
                or req.cached_len != 0
                or req.extend_len != base.n_ctx
            ):
                result["error"] = (
                    f"kld: chunk {result['chunk']} did not prefill cold in one pass (batch of {len(batch.reqs)}, "
                    f"cached {req.cached_len}, extend {req.extend_len} of {base.n_ctx} tokens)"
                )
                continue
            batch.kld = KldCapture(
                base,
                result["chunk"],
                capture_targets(base, req.input_ids),
                slice_rows=int(req.sampling_params.kld["slice_rows"]),
                primary=self.config.tp_info.is_primary(),
                result=result,
            )

    def _finish_kld(self, uid: int) -> dict | None:
        job = self._kld_jobs.pop(uid, None)
        if job is None:
            return None
        base, result = job
        if result["error"] is None and len(result["kld"]) != base.n_rows:
            result["error"] = f"kld: {len(result['kld'])} of {base.n_rows} rows scored"
        return result

    def _free_req_resources(self, req: Req) -> None:
        # Idempotent: an EOS-finished request can stay in running_reqs (output budget left), so an
        # abort in the same overlap iteration races _process_last_data and would free it twice --
        # double-freeing its table_idx and (hybrid) GDN slots onto the free-list, handing the same
        # slots to two later requests. table_idx == -1 marks an already-freed request.
        if req.table_idx == -1:
            return
        if getattr(req, "grammar_matcher", None) is not None:
            req.grammar_matcher = None
        if getattr(req, "grammar_waiting_reasoning_end", False):
            req.grammar_waiting_reasoning_end = False
        if getattr(req, "grammar_force_eos_id", None) is not None:
            req.grammar_force_eos_id = None
        if (g_futs := getattr(self, "_grammar_futures", None)) is not None:
            g_futs.pop(req.uid, None)
        if self.spec is not None:
            self.spec.release(req)
        # Polymorphic free: the DSV4 manager returns the request's window pages + cmp/idx blocks
        # to their tier free-lists; the generic manager frees its KV pages (it reads
        # page_table[req.table_idx], so free the table entry after).
        self.cache_manager.cache_req(req, finished=True)
        self.table_manager.free(req.table_idx)
        req.table_idx = -1

    def _reply_rebuild(
        self, request_id: str, status: str, error: str | None = None
    ) -> None:
        # Single source of truth with the rollback snapshot (_current_cache_geometry): mamba is
        # usable slots (padding sink excluded, matching the status-bar gauge), and num_swa_pages
        # reports 0 unless the model actually has a window pool.
        geo = self._current_cache_geometry()
        self.send_result(
            [
                CacheRebuildResultMsg(
                    request_id=request_id,
                    status=status,
                    moe_cache_size=geo["moe_cache_size"] or 0,
                    num_pages=geo["num_pages"],
                    mamba_slots=geo["num_mamba_slots"] or 0,
                    num_swa_pages=geo["num_swa_pages"] or 0,
                    error=error,
                )
            ]
        )

    def _execute_pending_rebuild(self) -> None:
        from freetoken.engine.engine import CacheRebuildRejected

        msg = self._pending_rebuild
        assert msg is not None
        self._pending_rebuild = None
        requested = {
            "moe_cache_size": msg.moe_cache_size,
            "num_pages": msg.num_pages,
            "num_mamba_slots": msg.num_mamba_slots,
            "num_swa_pages": msg.num_swa_pages,
        }
        # Rollback target: the CURRENT (serving) sizes of ONLY the pools this request touches.
        # Passing the untouched pools too would trip rebuild_cache's KV/mamba/SWA gate and wipe
        # the prefix cache that a successful resize of just the requested pool preserves.
        snapshot = self._current_cache_geometry()
        prior = {k: snapshot[k] for k, v in requested.items() if v is not None}
        # Cleared here, set by engine.rebuild_runtime_cache at its point of no return — lets the
        # except below tell a pre-teardown failure (engine untouched) from a mid-teardown one.
        self.engine.rebuild_teardown_started = False
        try:
            self.rebuild_cache(**requested)
        except CacheRebuildRejected as e:
            # Rejected before any destructive free — old cache intact, keep serving.
            logger.warning(f"cache rebuild rejected: {e}")
            self._reply_rebuild(msg.request_id, "rejected", error=str(e))
            return
        except Exception as e:  # noqa: BLE001
            if not getattr(self.engine, "rebuild_teardown_started", True):
                # Failed before the destructive phase began: graphs and pools are untouched and
                # the engine is still serving. A destructive rollback would only add risk.
                logger.error(
                    f"cache rebuild failed before teardown: {e!r} — old cache intact"
                )
                self._reply_rebuild(msg.request_id, "rejected", error=repr(e))
                return
            if self.config.tp_info.size > 1:
                # A lone-rank failure cannot be rolled back symmetrically: rebuild_cache runs TP
                # barriers, and ranks that succeeded will not re-enter them — a solo rollback
                # would desync the group. Keep the latch-failed behavior for tp>1.
                logger.error(f"cache rebuild failed: {e!r} — tp>1, latching failed")
                self._reply_rebuild(msg.request_id, "failed", error=repr(e))
                return
            # The destructive phase failed — typically a CUDA OOM while reallocating a pool or
            # recapturing graphs. The graphs/pools are already torn down, so the engine cannot
            # serve as-is. Rather than latch "failed" (which forces a full process restart),
            # rebuild the touched pools back to the sizes that were serving a moment ago: they
            # fit before, so shrinking back frees the just-attempted allocation and restores
            # service. Only if the rollback ALSO fails is the engine genuinely wedged. (Post-OOM
            # CUDA state is not guaranteed sane — a rollback that succeeds here may still surface
            # a deferred fault on a later request; that residual risk is accepted over always
            # forcing a restart.)
            logger.error(
                f"cache rebuild failed: {e!r} — rolling back to the previous geometry"
            )
            try:
                self.rebuild_cache(**prior)
            except Exception as e2:  # noqa: BLE001 — rollback failed too; genuinely unrecoverable
                logger.error(
                    f"cache rebuild rollback failed: {e2!r} — server latched failed"
                )
                self._reply_rebuild(
                    msg.request_id,
                    "failed",
                    error=f"{e!r}; rollback to the prior geometry also failed: {e2!r}",
                )
                return
            logger.warning(
                "cache rebuild rolled back to the previous geometry — still serving"
            )
            self._log_cache_geometry("Cache rolled back")
            self._reply_rebuild(
                msg.request_id,
                "rejected",
                error=f"rebuild failed and was rolled back: {e!r}",
            )
            return
        # Outside the try: an ack/send failure after a fully-applied rebuild must not be
        # mistaken for a rebuild failure and roll back the geometry the engine now serves.
        self._log_cache_geometry("Cache rebuilt")
        self._reply_rebuild(msg.request_id, "ok")

    def _handle_flush(self, msg: FlushCacheBackendMsg) -> None:
        # Same idle/timeout contract as sglang's /flush_cache. Even timeout=0 waits for this iteration's safe point.
        if self.config.tp_info.size > 1:
            # each rank checks the deadline on its own clock, so a deferred flush could run on only some ranks
            self._reply_flush(
                msg.request_id, "unsupported", "cache flush unsupported under TP > 1"
            )
        elif self._pending_flush is not None:
            self._reply_flush(
                msg.request_id, "busy", "another cache flush is already waiting"
            )
        else:
            self._pending_flush = (msg, time.monotonic() + msg.timeout)

    def _check_pending_flush(self) -> None:
        """Run the pending flush once the scheduler is fully idle, or fail it at its deadline."""
        if self._pending_flush is None:
            return
        msg, deadline = self._pending_flush
        if self._last_data is None and not (
            self.prefill_manager.runnable or self.decode_manager.runnable
        ):
            self._pending_flush = None
            freed = self.cache_manager.flush()
            self.cache_manager.check_integrity()
            logger.info_rank0(f"Cache flushed: {freed} prefix-cache tokens freed")
            self._reply_flush(msg.request_id, "ok")
        elif time.monotonic() >= deadline:
            self._pending_flush = None
            error = (
                "scheduler is not idle: "
                f"{len(self.prefill_manager.pending_list)} queued, "
                f"{len(self.decode_manager.running_reqs)} running"
                + (
                    ", last batch still in flight"
                    if self._last_data is not None
                    else ""
                )
            )
            logger.warning_rank0(f"Cache not flushed, {error}")
            self._reply_flush(
                msg.request_id, "timeout" if msg.timeout > 0 else "busy", error
            )

    def _reply_flush(
        self, request_id: str, status: str, error: str | None = None
    ) -> None:
        self.send_result(
            [FlushCacheResultMsg(request_id=request_id, status=status, error=error)]
        )

    def _current_cache_geometry(self) -> dict:
        """The pools' current (serving) sizes as rebuild_cache kwargs — the rollback snapshot and
        the single source for _reply_rebuild's readout. None for a pool this model lacks
        (rebuild_cache skips those; the reply maps them to the wire format's 0). num_swa_pages is
        the CONCRETE current window (usable pages) so a rollback restores it byte-for-byte,
        whether it was pinned or ratio-derived."""
        eng = self.engine
        from freetoken.kvcache.cache_status import window_pool_spec

        spec = window_pool_spec(self.config)
        num_swa_pages = eng.kv_cache.window_pages if spec is not None else None
        return dict(
            num_pages=eng.num_pages,
            moe_cache_size=eng.moe_offload_cache.cache_size
            if eng.moe_offload_cache is not None
            else None,
            num_mamba_slots=(eng.linear_state_pool.num_slots - 1)
            if eng.linear_state_pool is not None
            else None,
            num_swa_pages=num_swa_pages,
        )

    def _log_cache_geometry(self, event: str) -> None:
        """One-line readout of every pool's new size + VRAM after a rebuild changed them:
        full KV always; swa/mamba/MoE only for models with the pool. Byte figures are
        best-effort (0 when a unit cost cannot be measured) and must never block the reply."""
        from freetoken.kvcache.cache_status import (
            compute_cache_pools,
            compute_cache_unit_bytes,
        )

        try:
            pools = compute_cache_pools(self.engine)
            unit = compute_cache_unit_bytes(self.engine)
            kv_tokens = pools["num_pages"] * pools["page_size"]
            parts = [
                f"KV {pools['num_pages']} pages"
                f" ({kv_tokens} tokens, {_gib(kv_tokens * unit['kv_bytes_per_token'])})"
            ]
            if pools["num_swa_pages"]:
                swa_tokens = pools["num_swa_pages"] * pools["swa_page_size"]
                parts.append(
                    f"swa {pools['num_swa_pages']} pages"
                    f" ({swa_tokens} tokens, {_gib(swa_tokens * unit['swa_bytes_per_token'])})"
                )
            if pools["num_mamba_slots"]:
                parts.append(
                    f"mamba {pools['num_mamba_slots']} slots"
                    f" ({_gib(pools['num_mamba_slots'] * unit['mamba_bytes_per_slot'])})"
                )
            moe = self.engine.moe_offload_cache
            if moe is not None:
                parts.append(
                    f"MoE cache {moe.cache_size}/{moe.num_layers * moe.num_experts}"
                    f" ({_gib(moe.cache_size * unit['moe_bytes_per_expert'])})"
                )
            logger.info_rank0(f"{event}: " + ", ".join(parts))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"could not log cache geometry: {e!r}")

    def _prepare_batch(self, batch: Batch) -> ForwardInput:
        if self.spec is not None and batch.is_decode:
            batch.phase, batch.rows_per_req = (
                "verify",
                self.config.verify_rows_for(batch.size),
            )
        self.engine.graph_runner_for(batch).pad_batch(batch)
        if not batch.is_prefill:
            # Free each decoding request's now-out-of-window SWA slots BEFORE the alloc below,
            # so they can back the new token -- this is what bounds the per-request swa
            # footprint during decode. (no-op unless the model is SWA / paged swa pool.)
            self.cache_manager.maybe_free_swa_out_of_window(batch.reqs)
            for req in batch.reqs:
                req.decode_batch_idx += 1
        else:
            # Prefill sibling of the decode driver: free out-of-window swa BEFORE allocating
            # this chunk, so a chunked prompt longer than the swa pool never accumulates its
            # whole swa footprint (which would exhaust alloc_swa). No-op unless SWA/paged.
            self.cache_manager.free_swa_out_of_window_extend(batch.reqs)
        # Attach compiled grammar matchers (TP rank 0) before sampler.prepare builds bitmasks.
        self._attach_grammars_for_batch(batch)
        # before the widening below, so the penalty check reads each request's real remain_len
        sample_args = self.engine.sampler.prepare(batch)
        # widened after the window free above, whose threshold reads device_len
        if batch.phase == "verify":
            for req in batch.reqs:
                req.widen_pending(batch.rows_per_req - 1)
        # Polymorphic page allocation: DSV4 allocates window pages + cmp/idx blocks into its
        # slot maps; the generic manager allocates KV pages into the page table.
        self.cache_manager.allocate_paged(batch.reqs)
        if batch.phase == "verify" and batch.rows_per_req > 1:
            # the drafts run on the GPU while the host builds this batch's metadata below
            self.spec.propose_into(batch.reqs, self.token_pool)
        if batch.is_prefill:
            self._gather_multimodal(batch)
        batch.positions = _make_positions(batch, self.device)
        if self._model_is_mrope:
            batch.mrope_positions = _make_mrope_positions(batch, self.device)
        input_mapping = _make_input_tuple(batch, self.device)
        write_mapping = (
            None if batch.phase == "verify" else _make_write_tuple(batch, self.device)
        )
        batch.out_loc = self.engine.page_table[input_mapping]
        # the backends whose captured graphs serve this batch's width stage its metadata
        attn_backend, linear_backend = self.engine.backends_for(batch)
        if linear_backend is not None:
            linear_backend.prepare_metadata(batch)
        if not batch.is_prefill:
            # This batch's padded per-row page-table rows. Backends that snapshot the table for
            # a captured replay (DSV4) read them in prepare_metadata / prepare_for_replay.
            batch.active_table_idx = input_mapping[0][:: batch.rows_per_req].view(-1)
        attn_backend.prepare_metadata(batch)
        if batch.is_prefill and getattr(self, "_kld_jobs", None):
            self._attach_kld(batch)
        return ForwardInput(
            batch=batch,
            sample_args=sample_args,
            input_tuple=input_mapping,
            write_tuple=write_mapping,
        )

    def _gather_multimodal(self, batch: Batch) -> None:
        """Plan the chunk's encoder jobs, gather rows and scatter rows over the batch; the engine runs them before the LM forward."""
        jobs, plan, rows, block_ends = plan_mm_batch(
            batch.padded_reqs, self.engine.encoder_cache
        )
        if plan:
            batch.mm_encoder_jobs = jobs
            batch.mm_gather_plan = plan
            batch.mm_rows = upload_step_tensor(
                torch.tensor(rows, dtype=torch.int64), self.device
            )
            batch.mm_block_ends = upload_step_tensor(
                torch.tensor(block_ends, dtype=torch.int32), self.device
            )
        if (
            self._bidirectional_mm
            and not self._warned_cut_image
            and (cut := cut_image_spans(batch.padded_reqs))
        ):
            # only a bidirectional image span loses context when cut, and only an image longer than the chunk still gets cut
            lo, hi = cut[0]
            self._warned_cut_image = True
            logger.warning_rank0(
                f"an image of {hi - lo} tokens does not fit one prefill chunk (--max-extend-tokens {self.prefill_budget}, or the sliding-window pool's share of it): its earlier rows attend within the first part only"
            )

    def _has_idle_prefill_ahead(self) -> bool:
        return bool(
            ENV.PREFILL_AHEAD.current()
            and getattr(self, "_prefill_ahead_queue", None)
            and getattr(self, "_pending_rebuild", None) is None
            and getattr(self, "_pending_flush", None) is None
        )

    def _maybe_enqueue_prefill_ahead(self, req: Req) -> None:
        """Record a just-completed assistant turn for idle KV/GDN prefix-cache prefill (tqllm 2847e23)."""
        if not ENV.PREFILL_AHEAD.current():
            return
        ahead_q = getattr(self, "_prefill_ahead_queue", None)
        if ahead_q is None:
            return
        if (
            is_prefill_ahead_uid(req.uid)
            or req.aborted
            or req.mm_items
            or getattr(req, "grammar_error", None)
        ):
            return
        sp = req.sampling_params
        isolate = bool(
            getattr(getattr(self, "config", None), "logprob_read_isolate", False)
        )
        if sp is None or sp.isolated(isolate) or sp.is_logprob_read:
            return
        generated = int(req.input_ids.numel()) - int(req.prompt_len)
        max_seq_len = getattr(getattr(self, "engine", None), "max_seq_len", 0)
        if generated < _PREFILL_AHEAD_MIN_GENERATED:
            return
        if max_seq_len > 0 and int(req.input_ids.numel()) >= max_seq_len:
            return
        ahead_q.append(req.input_ids.detach().cpu().clone())

    def _pop_idle_prefill_ahead(self) -> Batch | None:
        """Pop one queued assistant turn during an idle scheduler tick and schedule a 1-token prefill."""
        if not self._has_idle_prefill_ahead():
            return None
        ahead_q = self._prefill_ahead_queue
        cm = getattr(self, "cache_manager", None)
        ps = getattr(cm, "page_size", 1) if cm is not None else 1
        while ahead_q:
            ahead_ids = ahead_q.popleft()
            n_tok = int(ahead_ids.numel())
            if n_tok <= 0:
                continue
            # Skip if the entire page-aligned span is already warm in the prefix cache.
            if cm is not None and hasattr(cm, "prefix_cache"):
                pc = cm.prefix_cache
                if hasattr(pc, "match_prefix"):
                    try:
                        matched = pc.match_prefix(ahead_ids)
                        cached = int(getattr(matched, "cached_len", 0))
                        if cached >= (n_tok // max(1, ps)) * max(1, ps):
                            continue
                    except Exception:  # noqa: BLE001
                        pass
            uid = int(getattr(self, "_prefill_ahead_uid_seq", _PREFILL_AHEAD_UID_START))
            self._prefill_ahead_uid_seq = uid - 1
            self.prefill_manager.add_one_req(
                UserMsg(
                    uid=uid,
                    input_ids=ahead_ids,
                    sampling_params=SamplingParams(max_tokens=1, temperature=0.0),
                )
            )
            return self.prefill_manager.schedule_next_batch(self.prefill_budget)
        return None

    def _kv_backpressure_defers_prefill(self) -> bool:
        """Admission backpressure guard (SmallTide ``4619182``): defer admitting a new concurrent
        prompt when active decode lanes would lose their ``KV_DECODE_HEADROOM_PAGES`` reserve.

        Never defers when no decode lane is active (zero deadlock guarantee) or when the front
        pending entry is an already-admitted chunked prefill continuation.
        """
        headroom = max(0, int(ENV.KV_DECODE_HEADROOM_PAGES.current()))
        if headroom <= 0:
            return False
        decode_mgr = getattr(self, "decode_manager", None)
        prefill_mgr = getattr(self, "prefill_manager", None)
        cm = getattr(self, "cache_manager", None)
        if (
            decode_mgr is None
            or prefill_mgr is None
            or cm is None
            or not getattr(decode_mgr, "runnable", False)
            or not getattr(prefill_mgr, "runnable", False)
        ):
            return False
        pending = getattr(prefill_mgr, "pending_list", None)
        if not pending:
            return False
        front = pending[0]
        if getattr(front, "chunked_req", None) is not None:
            return False
        page_usage_fn = getattr(cm, "page_usage", None)
        if not callable(page_usage_fn):
            return False
        used_pages, total_pages = page_usage_fn()
        if total_pages <= 0:
            return False
        # Do not squeeze tiny mock/unit-test pools unless the operator explicitly configured the env var.
        explicit_env = os.getenv("FREETOKEN_KV_DECODE_HEADROOM_PAGES") is not None
        if not explicit_env and total_pages < max(256, headroom * 4):
            return False
        active_count = len(getattr(decode_mgr, "running_reqs", ()))
        if active_count <= 0:
            return False
        ps = max(1, int(getattr(cm, "page_size", 1)))
        job_prompt_pages = -(-int(getattr(front, "input_len", 0)) // ps)
        active_committed_pages = int(used_pages) + active_count * headroom
        fits = kv_admission_fits(
            active_count=active_count,
            active_committed_pages=active_committed_pages,
            job_prompt_pages=job_prompt_pages,
            decode_headroom_pages=headroom,
            kv_pool_max_pages=int(total_pages),
        )
        if not fits:
            now = time.monotonic()
            if now - getattr(self, "_kv_defer_last_log_at", float("-inf")) >= 10.0:
                logger.info_rank0(
                    "KV admission backpressure: deferring queued prompt (%d pages); "
                    "active=%d committed+headroom=%d/%d pages (headroom=%d)",
                    job_prompt_pages,
                    active_count,
                    active_committed_pages,
                    total_pages,
                    headroom,
                )
                self._kv_defer_last_log_at = now
        return not fits

    def _schedule_next_batch(self) -> ForwardInput | None:
        # Prefill keeps priority -- a request that never prefills never starts -- but a
        # long run of prefill chunks must not starve in-flight decodes. When the policy
        # says a decode is due, take one if a decode is actually runnable; otherwise stay
        # with prefill (never spend a slot idle just to keep a promise).
        # getattr, not attribute access: the accounting tests drive this method on a
        # partially built Scheduler, and interleaving must be an opt-in that a stripped
        # object simply does not have rather than something that breaks it. A missing
        # policy is the historical prefill-first order.
        policy = getattr(self, "_interleave", None)
        batch = None
        if policy is not None and policy.wants_decode():
            batch = self.decode_manager.schedule_next_batch()
            if batch is not None:
                policy.note_decode()
            else:
                policy.note_no_decode()
        if batch is None and not (
            hasattr(self, "_kv_backpressure_defers_prefill")
            and self._kv_backpressure_defers_prefill()
        ):
            batch = self.prefill_manager.schedule_next_batch(self.prefill_budget)
            if batch is not None and policy is not None:
                policy.note_prefill()
        if batch is None:
            batch = self.decode_manager.schedule_next_batch()
            if batch is not None and policy is not None:
                policy.note_decode()
        if batch is None and hasattr(self, "_pop_idle_prefill_ahead"):
            batch = self._pop_idle_prefill_ahead()
        if batch is None:
            return None
        forward_input = self._prepare_batch(batch)
        self._report_prompt_admissions(batch)
        return forward_input

    def _report_prompt_admissions(self, batch: Batch) -> None:
        """Publish first-prefill accounting only after batch preparation succeeded.

        ``send_result`` is rank-aware: TP rank 0 forwards the signal, other ranks are
        no-ops. The offline handler explicitly ignores this online-accounting message.
        """
        if not batch.is_prefill or not batch.prompt_admissions:
            return
        admissions = [
            PromptAdmittedMsg(
                uid=uid, prompt_tokens=prompt_tokens, cached_tokens=cached_tokens
            )
            for uid, prompt_tokens, cached_tokens in batch.prompt_admissions
            if not is_prefill_ahead_uid(uid)
        ]
        if admissions:
            self.send_result(admissions)

    def _flush_abort_acks(self) -> None:
        pending = getattr(self, "_pending_abort_acks", None)
        if not pending:
            return
        uids = sorted(pending)
        pending.clear()
        self.send_result(
            [ErrorReplyMsg(uid=uid, error="request aborted") for uid in uids]
        )

    def _forward(self, forward_input: ForwardInput) -> ForwardOutput:
        batch, sample_args, input_mapping, output_mapping = forward_input
        batch.input_ids = self.token_pool[input_mapping]
        if self.toolcall_anchor_id is not None and not batch.is_prefill:
            self.cache_manager.snapshot_toolcall_anchor(batch.reqs)
        if batch.phase == "verify":
            forward_output = self.spec.verify_step(batch, sample_args)
        else:
            forward_output = self.engine.forward_batch(batch, sample_args)
            self.token_pool[output_mapping] = forward_output.next_tokens_gpu
            self.decode_manager.filter_reqs(forward_input.batch.reqs)
        # getattr: the drain tests run this method on a stub scheduler
        if (
            sampler := getattr(self, "_qsa_selection", None)
        ) is not None and not batch.is_prefill:
            sampler.after_forward(batch, self.engine.backends_for(batch)[0])
        return forward_output


def logprob_candidates(
    ids: list[int],
    logprobs: list[float],
    allowed_ids: set[int] | frozenset[int] | bool | None = None,
) -> tuple[list[int], list[float]]:
    """A row's top-logprob slice minus what is not a candidate: padding (-1 ids) and the
    -inf tail of a row restricted to fewer allowed_token_ids than it asked for."""
    if allowed_ids is None:
        keep = [
            k
            for k, (t, lp) in enumerate(zip(ids, logprobs))
            if t >= 0 and math.isfinite(lp)
        ]
    elif allowed_ids is False:
        keep = [
            k
            for k, (t, lp) in enumerate(zip(ids, logprobs))
            if t >= 0 and not math.isnan(lp)
        ]
    else:
        keep = [
            k
            for k, (t, lp) in enumerate(zip(ids, logprobs))
            if t >= 0 and t in allowed_ids and not math.isnan(lp)
        ]
    return [int(ids[k]) for k in keep], [logprobs[k] for k in keep]


def _extract_row_logprobs(
    chosen_val: float,
    raw_top_ids: list[int] | None,
    raw_top_lps: list[float] | None,
    top: int,
    allowed_token_ids: list[int] | None = None,
    logprob_token_ids: list[int] | None = None,
) -> tuple[float, list[int], list[float]]:
    effective_top = (len(logprob_token_ids) + 1) if logprob_token_ids else top
    if effective_top > 0 and raw_top_ids is not None and raw_top_lps is not None:
        allowed_set: frozenset[int] | bool = (
            frozenset(allowed_token_ids) if allowed_token_ids else False
        )
        top_ids, top_lps = logprob_candidates(
            raw_top_ids[:effective_top],
            raw_top_lps[:effective_top],
            allowed_ids=allowed_set,
        )
    else:
        top_ids, top_lps = [], []
    return float(chosen_val), top_ids, top_lps


def _attach_logprobs(
    msg: DetokenizeMsg,
    output: ForwardOutput,
    row: int,
    top: int,
    allowed_token_ids: list[int] | None = None,
    logprob_token_ids: list[int] | None = None,
) -> None:
    """Copy batch row ``row``'s sampled-token logprobs onto its reply, cut to ``top`` alternatives."""
    if output.chosen_logprobs_cpu is None:
        return
    chosen, top_ids, top_lps = _extract_row_logprobs(
        float(output.chosen_logprobs_cpu[row].item()),
        output.top_ids_cpu[row].tolist() if output.top_ids_cpu is not None else None,
        output.top_logprobs_cpu[row].tolist()
        if output.top_logprobs_cpu is not None
        else None,
        top,
        allowed_token_ids,
        logprob_token_ids,
    )
    msg.chosen_logprob = chosen
    msg.top_ids = top_ids
    msg.top_logprobs = top_lps


def _attach_verify_logprobs(
    msg: DetokenizeMsg,
    output,
    row: int,
    committed_n: int,
    top: int,
    allowed_token_ids: list[int] | None = None,
    logprob_token_ids: list[int] | None = None,
) -> None:
    """Copy committed tokens ``0..committed_n-1``'s logprobs from a verify step onto ``msg``."""
    chosen_cpu = getattr(output, "chosen_logprobs_cpu", None)
    if chosen_cpu is None or committed_n <= 0:
        return
    top_ids_cpu = getattr(output, "top_ids_cpu", None)
    top_lps_cpu = getattr(output, "top_logprobs_cpu", None)
    steps: list[tuple[int, float, list[int], list[float]]] = []
    for j in range(committed_n):
        chosen, top_ids, top_lps = _extract_row_logprobs(
            float(chosen_cpu[row, j].item()),
            top_ids_cpu[row, j].tolist() if top_ids_cpu is not None else None,
            top_lps_cpu[row, j].tolist() if top_lps_cpu is not None else None,
            top,
            allowed_token_ids,
            logprob_token_ids,
        )
        steps.append((int(msg.next_tokens[j]), chosen, top_ids, top_lps))
    msg.chosen_logprob = steps[0][1]
    msg.top_ids = steps[0][2]
    msg.top_logprobs = steps[0][3]
    msg.step_logprobs = steps


def _make_mrope_positions(batch: Batch, device: torch.device) -> torch.Tensor:
    """[3, N] rope rows: an image request's prompt tokens use their precomputed columns, everything else is sequence index + per-request delta."""
    needed = sum(r.extend_len for r in batch.padded_reqs)
    host = torch.empty((3, needed), dtype=torch.int32)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        out = host[:, offset : offset + length]
        full = req.mrope_positions_full
        if full is not None and req.device_len <= full.shape[1]:
            out.copy_(full[:, req.cached_len : req.device_len])
        else:
            row = torch.arange(
                req.cached_len + req.mrope_delta,
                req.device_len + req.mrope_delta,
                dtype=torch.int32,
            )
            out.copy_(row.unsqueeze(0).expand(3, -1))
        offset += length
    return upload_step_tensor(host, device)


def _make_positions(batch: Batch, device: torch.device) -> torch.Tensor:
    needed_size = sum(r.extend_len for r in batch.padded_reqs)
    indices_host = torch.empty(needed_size, dtype=torch.int32)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        torch.arange(
            req.cached_len,
            req.device_len,
            dtype=torch.int32,
            out=indices_host[offset : offset + length],
        )
        offset += length
    return upload_step_tensor(indices_host, device)


def _make_input_tuple(batch: Batch, device: torch.device) -> Indice2D:
    mapping_host = torch.empty(len(batch.positions), dtype=torch.int64)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        mapping_host[offset : offset + length].fill_(req.table_idx)
        offset += length
    return upload_step_tensor(mapping_host, device), batch.positions.to(torch.int64)


def _make_write_tuple(batch: Batch, device: torch.device) -> Indice2D:
    mapping_list = [req.table_idx for req in batch.reqs]
    mapping_host = torch.tensor(mapping_list, dtype=torch.int64)
    write_list = [(req.device_len if req.can_decode else -1) for req in batch.reqs]
    write_host = torch.tensor(write_list, dtype=torch.int64)
    return upload_step_tensor(mapping_host, device), upload_step_tensor(
        write_host, device
    )
