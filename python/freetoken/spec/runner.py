"""SpecRunner: the target side of speculative decoding and the order of one step; the Proposer it holds is the draft side."""

from __future__ import annotations

import secrets
import time
from typing import TYPE_CHECKING

import torch

from freetoken.distributed import get_parallel
from freetoken.engine.spec_protocol import SpecForwardOutput

from .adaptive import (
    AdaptiveDraftController,
    adaptive_draft_enabled,
    is_moe_target,
    resolve_spec_max_batch,
)
from .gumbel import gumbel_reject, gumbel_verify_enabled, sparse_gumbel_reject
from .proposer import DraftContext, Proposer, SpecProposal
from .rejection import reject, reject_with_draft_probs
from .sparse_verify import (
    gather_sparse_verify_support,
    sparse_reject,
    sparse_reject_with_draft_probs,
    sparse_verify_eligibility,
    sparse_verify_enabled,
)
from .suffix import SuffixDraftManager

if TYPE_CHECKING:
    from freetoken.core import Batch, Req
    from freetoken.engine.sample import BatchSamplingArgs
    from freetoken.models.blocks import FeatureSink
    from freetoken.models.config import SlotStateSpec


def proposer_class(config) -> type[Proposer]:
    from freetoken.models.register import _load_attr
    from freetoken.spec import DRAFT_PROPOSERS, PROPOSERS

    algorithm = config.speculative_algorithm
    if algorithm == "mtp":
        # a family's draft method picks the proposer behind the mtp CLI name; one with no draft of the
        # right method falls through to MTPProposer, whose adjust_config refuses draft-less families
        drafts = dict(config.model_spec.spec_drafts)
        for method, ref in DRAFT_PROPOSERS.items():
            if method in drafts:
                return _load_attr(*ref.split(":"))
    module, attr = PROPOSERS[algorithm].split(":")
    return _load_attr(module, attr)


class SpecRunner:
    """Implements engine.spec_protocol.SpecRuntime; the engine loads it by name and never imports freetoken.spec."""

    def __init__(self, config, engine) -> None:
        self.config = config
        self.device = engine.device
        self.k = config.speculative_num_steps
        self._tp_info = config.tp_info
        self._comm = get_parallel().tp if self._tp_info.size > 1 else None
        self.proposer = proposer_class(config)(config, engine.model)
        self.radix_lookahead = self.proposer.radix_lookahead
        self.engine = None
        # the step's drafts, from propose_into to the verify_step of the same batch
        self._proposal: SpecProposal | None = None
        self._propose_bufs: (
            tuple[
                list[torch.Tensor],
                list[torch.Tensor],
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ]
            | None
        ) = None
        self._propose_buf_idx = 0
        self._sparse_verify_head = None
        self._sparse_verify_count = 0
        if self._comm is not None and sparse_verify_enabled():
            from freetoken.layers.embedding import ParallelLMHead

            lm_head = getattr(getattr(engine, "model", None), "lm_head", None)
            if isinstance(lm_head, ParallelLMHead) and lm_head.tp_size > 1:
                lm_head._defer_verify_gather = True
                self._sparse_verify_head = lm_head
        self._adaptive = AdaptiveDraftController(
            enabled=adaptive_draft_enabled(),
            algorithm=str(
                getattr(config, "speculative_algorithm", "dflash") or "dflash"
            ),
            max_k=self.k,
            is_moe=is_moe_target(config),
        )
        self._gumbel_seeds: dict[int, int] = {}
        if hasattr(self.proposer, "_gumbel_seeds_ref"):
            self.proposer._gumbel_seeds_ref = self._gumbel_seeds
        self._pending_round: dict | None = None
        self._last_drafted_count: int = 0
        self._last_draft_cpu_ms: float = 0.0
        self._timing_events_ring: list[tuple] | None = (
            [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(2)
            ]
            if self.device.type == "cuda"
            else None
        )
        self._timing_events_idx: int = 0
        self._active_timing_events: tuple | None = None
        self._timing_has_draft: bool = False
        self._adaptive_skipped_drafts: int = 0
        self._timing_host_bufs: list[torch.Tensor] | None = None
        self._timing_host_idx: int = 0
        self._suffix_bufs = None
        self._suffix_buf_idx: int = 0
        self._verify_gumbel_bufs = None
        self._verify_gumbel_idx: int = 0
        self._suffix = SuffixDraftManager(
            model_path=getattr(config, "model_path", None)
        )

    def _ensure_suffix_bufs(self, bs: int):
        bufs = getattr(self, "_suffix_bufs", None)
        if (
            bufs is not None
            and bufs[0][0].shape[0] >= bs
            and bufs[1][0].shape[1] == self.k
        ):
            return bufs
        cap = max(
            bs, int(getattr(getattr(self, "config", None), "max_running_req", 0)) + 1
        )
        pin = self.device.type == "cuda"
        h_idx = [torch.empty(cap, dtype=torch.int64, pin_memory=pin) for _ in range(2)]
        h_toks = [
            torch.empty((cap, self.k), dtype=torch.int64, pin_memory=pin)
            for _ in range(2)
        ]
        d_idx = torch.empty(cap, dtype=torch.int64, device=self.device)
        d_toks = torch.empty((cap, self.k), dtype=torch.int64, device=self.device)
        bufs = (h_idx, h_toks, d_idx, d_toks)
        self._suffix_bufs = bufs
        return bufs

    def _ensure_verify_gumbel_bufs(self, bs: int, dev: torch.device):
        bufs = getattr(self, "_verify_gumbel_bufs", None)
        if bufs is not None and bufs[0][0].shape[0] >= bs and bufs[2].device == dev:
            return bufs
        cap = max(
            bs, int(getattr(getattr(self, "config", None), "max_running_req", 0)) + 1
        )
        pin = dev.type == "cuda"
        h_seeds = [
            torch.empty(cap, dtype=torch.int64, pin_memory=pin) for _ in range(2)
        ]
        h_starts = [
            torch.empty(cap, dtype=torch.int64, pin_memory=pin) for _ in range(2)
        ]
        d_seeds = torch.empty(cap, dtype=torch.int64, device=dev)
        d_starts = torch.empty(cap, dtype=torch.int64, device=dev)
        bufs = (h_seeds, h_starts, d_seeds, d_starts)
        self._verify_gumbel_bufs = bufs
        return bufs

    def _ensure_propose_bufs(self, bs: int):
        bufs = getattr(self, "_propose_bufs", None)
        if bufs is not None and bufs[0][0].shape[0] >= bs:
            return bufs
        cap = max(
            bs, int(getattr(getattr(self, "config", None), "max_running_req", 0)) + 1
        )
        pin = self.device.type == "cuda"
        h_rows = [torch.empty(cap, dtype=torch.int64, pin_memory=pin) for _ in range(2)]
        h_cols = [torch.empty(cap, dtype=torch.int64, pin_memory=pin) for _ in range(2)]
        d_rows = torch.empty(cap, dtype=torch.int64, device=self.device)
        d_cols = torch.empty(cap, dtype=torch.int64, device=self.device)
        k_offs = torch.arange(1, self.k + 1, dtype=torch.int64, device=self.device)
        bufs = (h_rows, h_cols, d_rows, d_cols, k_offs)
        self._propose_bufs = bufs
        return bufs

    @classmethod
    def adjust_config(cls, config, override) -> None:
        proposer_cls = proposer_class(config)
        proposer_cls.adjust_config(config, override)
        default_k, max_k = proposer_cls.num_steps(config)
        if config.speculative_num_steps == 0:
            override("speculative_num_steps", default_k)
        if not 1 <= config.speculative_num_steps <= max_k:
            raise ValueError(
                f"--speculative-num-steps must be in [1, {max_k}] for "
                f"{config.speculative_algorithm}, got {config.speculative_num_steps}"
            )
        gate = getattr(config, "speculative_max_batch_size", None)
        if gate is None:
            env_gate = resolve_spec_max_batch(config)
            if env_gate is not None and getattr(proposer_cls, "one_row_verify", False):
                if env_gate < config.max_running_req:
                    override("speculative_max_batch_size", env_gate)
                    gate = env_gate
        if gate is not None:
            if not getattr(proposer_cls, "one_row_verify", False):
                # the mtp name can resolve to another proposer (a family's spec_drafts), e.g. SharedKVMTPProposer
                raise ValueError(
                    "--speculative-max-batch-size needs a draft that extends one row per request (MTPProposer/DFlashProposer); "
                    f"{proposer_cls.__name__} does not"
                )
            if gate < 1:
                raise ValueError(
                    f"--speculative-max-batch-size must be >= 1, got {gate}"
                )
            if gate >= config.max_running_req:
                override(
                    "speculative_max_batch_size", None
                )  # every batch drafts: the gate never fires

    @classmethod
    def prepare_target(cls, config, model) -> None:
        proposer_class(config).prepare_target(config, model)

    @classmethod
    def budget(cls, config) -> tuple[int, int]:
        return proposer_class(config).budget(config)

    @classmethod
    def slot_states(cls, config) -> tuple[SlotStateSpec, ...]:
        return proposer_class(config).slot_states(config)

    @classmethod
    def target_may_be_windowed(cls, config) -> bool:
        return proposer_class(config).target_may_be_windowed(config)

    def attach(self, engine) -> None:
        """Second construction phase, after the pools and before graph capture."""
        self.engine = engine
        self._host = torch.zeros(
            self.config.max_running_req + 1,
            self.k + 2,
            dtype=torch.int64,
            pin_memory=True,
        )
        pool = engine.linear_state_pool
        states = (
            {s.name: pool.slot_state(s.name) for s in self.config.spec_slot_states}
            if pool is not None
            else {}
        )
        self.proposer.attach(
            DraftContext(
                page_table=engine.page_table,
                num_pages=engine.num_pages,
                device=engine.device,
                stream=engine.stream,
                dummy_req=engine.dummy_req,
                slot_states=states,
                kv_cache=engine.kv_cache,
                dummy_req_narrow=getattr(engine, "dummy_req_narrow", None),
            )
        )

    def detach(self, *, keep_kv: bool) -> None:
        self.proposer.detach(keep_kv=keep_kv)

    def capture_graphs(
        self, bs_list: list[int], pool, rows_per_req: int | None = None
    ) -> None:
        """The draft's graphs next to the target's; ``rows_per_req`` 1 is the no-draft family of --speculative-max-batch-size."""
        if rows_per_req is None:
            self.proposer.capture_graphs(bs_list, pool)
        else:
            self.proposer.capture_graphs(bs_list, pool, rows_per_req=rows_per_req)

    def feature_sink(self, batch: Batch) -> FeatureSink | None:
        return self.proposer.feature_sink(batch)

    def on_prefill(self, batch: Batch, next_tokens_gpu: torch.Tensor) -> None:
        suffix = getattr(self, "_suffix", None)
        if suffix is not None and suffix.enabled:
            suffix.on_prefill(batch.reqs)
        self.proposer.on_prefill(batch, next_tokens_gpu)

    def _ensure_gumbel_seeds(self, reqs: list[Req]) -> None:
        seeds = getattr(self, "_gumbel_seeds", None)
        if seeds is None:
            return
        for req in reqs:
            if req.uid not in seeds:
                # 63-bit positive random seed (rank 0 decides both draft and verify via TP all_reduce).
                seeds[req.uid] = secrets.randbits(63)

    def _select_round_timing_events(self) -> tuple | None:
        """Advance to the other half of the double-buffered CUDA timing event ring."""
        ring = getattr(self, "_timing_events_ring", None)
        if ring is None:
            return getattr(self, "_timing_events", None)
        idx = getattr(self, "_timing_events_idx", 0)
        events = ring[idx]
        self._timing_events_idx = 1 - idx
        self._active_timing_events = events
        return events

    def _measure_pending_timings(self) -> tuple[float, float]:
        """Read non-blocking (draft_ms, verify_ms) for the previously completed step."""
        pending = getattr(self, "_pending_round", None)
        if pending is None:
            return 0.0, 0.0
        return self._measure_pending_timings_for(pending)

    def _flush_pending_round(
        self, override_timings: tuple[float, float] | None = None
    ) -> None:
        """Feed the already-completed previous step into ``AdaptiveDraftController`` (zero GPU sync)."""
        adaptive = getattr(self, "_adaptive", None)
        pending = getattr(self, "_pending_round", None)
        if adaptive is None or not adaptive.enabled or pending is None:
            self._pending_round = None
            return
        self._pending_round = None
        d_ms, v_ms = (
            self._measure_pending_timings_for(pending)
            if override_timings is None
            else override_timings
        )
        accepted = [int(x) for x in pending["emitted_host"].tolist()]
        suffix = getattr(self, "_suffix", None)
        if suffix is not None and suffix.enabled and pending.get("reqs"):
            suffix.observe_batch(pending["reqs"], self.k, accepted)
        adaptive.observe_round(
            batch_size=int(pending["bs"]),
            total_drafted=int(pending["total_drafted"]),
            total_verify_tokens=int(pending["total_verify"]),
            draft_ms=d_ms,
            verify_ms=v_ms,
            accepted_per_req=accepted,
        )

    def _flush_tp_synced_round(self) -> None:
        """Observe the TP-broadcast previous round whose timing host copy already finished."""
        synced = getattr(self, "_tp_synced_round", None)
        if synced is None:
            return
        self._tp_synced_round = None
        adaptive = getattr(self, "_adaptive", None)
        if adaptive is None or not adaptive.enabled:
            return
        t_host = synced["timing_host"]
        d_ms = float(int(t_host[0].item())) * 1e-3
        v_ms = float(int(t_host[1].item())) * 1e-3
        accepted = synced["accepted_list"]
        suffix = getattr(self, "_suffix", None)
        if suffix is not None and suffix.enabled and synced.get("reqs"):
            suffix.observe_batch(synced["reqs"], self.k, accepted)
        adaptive.observe_round(
            batch_size=int(synced["bs"]),
            total_drafted=int(synced["total_drafted"]),
            total_verify_tokens=int(synced["total_verify"]),
            draft_ms=d_ms,
            verify_ms=v_ms,
            accepted_per_req=accepted,
        )

    def propose_into(self, reqs: list[Req], token_pool: torch.Tensor) -> None:
        """Draft k tokens per request into token_pool after its pending token at cached_len."""
        if self._comm is None:
            self._flush_pending_round()
        else:
            self._flush_tp_synced_round()
        if gumbel_verify_enabled():
            self._ensure_gumbel_seeds(reqs)
        bs = len(reqs)
        h_rows_b, h_cols_b, d_rows_b, d_cols_b, k_offs = self._ensure_propose_bufs(bs)
        buf_i = getattr(self, "_propose_buf_idx", 0)
        self._propose_buf_idx = 1 - buf_i
        h_rows, h_cols = h_rows_b[buf_i][:bs], h_cols_b[buf_i][:bs]
        for i, r in enumerate(reqs):
            h_rows[i] = r.table_idx
            h_cols[i] = r.cached_len
        nb = self.device.type == "cuda"
        rows = d_rows_b[:bs]
        cols = d_cols_b[:bs]
        rows.copy_(h_rows, non_blocking=nb)
        cols.copy_(h_cols, non_blocking=nb)
        pending = token_pool[rows, cols]
        draft_cols = cols.unsqueeze(1) + k_offs

        # P0 #5 Mode A: pure-CPU suffix/SAM bypass (0 VRAM, 0 GPU sync, TP-identical).
        suffix = getattr(self, "_suffix", None)
        partial_hits: dict[int, list[int]] = {}
        if suffix is not None and suffix.enabled:
            bypass_rows, partial_hits = suffix.try_propose_batch(reqs, self.k)
            if bypass_rows is not None:
                _, h_toks_b, _, d_toks_b = self._ensure_suffix_bufs(bs)
                s_idx = getattr(self, "_suffix_buf_idx", 0)
                self._suffix_buf_idx = 1 - s_idx
                h_toks = h_toks_b[s_idx][:bs]
                h_toks_np = h_toks.numpy()
                for row_i, toks in enumerate(bypass_rows):
                    h_toks_np[row_i] = toks
                toks_t = d_toks_b[:bs]
                toks_t.copy_(h_toks, non_blocking=nb)
                self._proposal = SpecProposal(toks_t)
                self._last_drafted_count = bs * self.k
                self._last_draft_cpu_ms = 0.0
                self._timing_has_draft = False
                token_pool[rows.unsqueeze(1), draft_cols] = toks_t.to(token_pool.dtype)
                return

        adaptive = getattr(self, "_adaptive", None)
        budget = (
            adaptive.draft_budget_for_batch(bs, self.k)
            if adaptive is not None and adaptive.enabled
            else self.k
        )
        if budget == 0:
            # Option A gated off drafting for this batch bucket: skip GPU drafter completely.
            self._proposal = None
            self._last_drafted_count = 0
            self._last_draft_cpu_ms = 0.0
            self._timing_has_draft = False
            self._active_timing_events = None
            self._adaptive_skipped_drafts = (
                getattr(self, "_adaptive_skipped_drafts", 0) + 1
            )
            token_pool[rows.unsqueeze(1), draft_cols] = pending.unsqueeze(1).expand(
                bs, self.k
            )
            return

        events = self._select_round_timing_events()
        stream = (
            getattr(self.engine, "stream", None) if self.engine is not None else None
        )
        t0 = time.perf_counter()
        if events is not None and stream is not None:
            events[0].record(stream)
        proposal = self.proposer.propose(reqs, rows, pending)
        if events is not None and stream is not None:
            events[1].record(stream)
        self._last_draft_cpu_ms = (time.perf_counter() - t0) * 1000.0
        self._last_drafted_count = bs * self.k
        self._timing_has_draft = True

        # Mixed-batch CPU suffix splice (zero GPU->CPU sync; marks spliced rows one-hot for KL=0.0).
        if partial_hits:
            draft_ids = proposal.draft_token_ids.clone()
            hit_idx_list = sorted(partial_hits)
            nh = len(hit_idx_list)
            h_idx_b, h_toks_b, d_idx_b, d_toks_b = self._ensure_suffix_bufs(nh)
            s_idx = getattr(self, "_suffix_buf_idx", 0)
            self._suffix_buf_idx = 1 - s_idx
            h_idx_h = h_idx_b[s_idx][:nh]
            h_toks_h = h_toks_b[s_idx][:nh]
            h_idx_np = h_idx_h.numpy()
            h_toks_np = h_toks_h.numpy()
            for j, req_i in enumerate(hit_idx_list):
                h_idx_np[j] = req_i
                h_toks_np[j] = partial_hits[req_i]
            h_idx = d_idx_b[:nh]
            h_toks = d_toks_b[:nh]
            h_idx.copy_(h_idx_h, non_blocking=nb)
            h_toks.copy_(h_toks_h, non_blocking=nb)
            draft_ids.index_copy_(0, h_idx, h_toks)
            if proposal.draft_support_probs is not None:
                q_mod = proposal.draft_support_probs.clone()
                q_mod.index_fill_(0, h_idx, 0.0)
                proposal = SpecProposal(draft_ids, proposal.draft_support_ids, q_mod)
            else:
                proposal = SpecProposal(draft_ids)

        self._proposal = proposal
        token_pool[rows.unsqueeze(1), draft_cols] = self._proposal.draft_token_ids.to(
            token_pool.dtype
        )

    def verify_step(
        self, batch: Batch, sample_args: BatchSamplingArgs
    ) -> SpecForwardOutput:
        engine = self.engine
        # k + 1, or 1 on a step past --speculative-max-batch-size (no drafts, no proposal)
        bs, width = batch.size, batch.rows_per_req
        if width == 1:
            if self._comm is None:
                self._flush_pending_round()
            else:
                self._flush_tp_synced_round()
            self._last_drafted_count = 0
            self._last_draft_cpu_ms = 0.0
            self._timing_has_draft = False
            self._active_timing_events = None
        use_gumbel = (
            gumbel_verify_enabled()
            and sample_args is not None
            and getattr(sample_args, "temperatures", None) is not None
            and not getattr(sample_args, "all_non_greedy_seeded", False)
            and getattr(batch, "reqs", None) is not None
        )
        if use_gumbel:
            self._ensure_gumbel_seeds(batch.reqs)
        # each request's rows read its pending token then its drafts
        drafts = batch.input_ids[: bs * width].view(bs, width)[:, 1:].to(torch.int64)
        if self._tp_info.is_primary():
            engine.sampler.attach_verify_grammar(batch, sample_args, drafts)
        batch.features = self.feature_sink(batch)

        events = getattr(self, "_active_timing_events", None)
        self._active_timing_events = None
        if events is None:
            events = self._select_round_timing_events()
            self._active_timing_events = None
        t_v0 = time.perf_counter()
        if events is not None and engine.stream is not None:
            events[2].record(engine.stream)
        logits = engine.forward_logits(batch)[: bs * width]
        if events is not None and engine.stream is not None:
            events[3].record(engine.stream)
        verify_cpu_ms = (time.perf_counter() - t_v0) * 1000.0

        # Overlap DFlash2 context KV commit on aux CUDA stream with verify all-gather & rejection.
        start_early = getattr(self.proposer, "start_early_commit", None)
        if start_early is not None:
            start_early(batch, engine.stream)

        proposal, self._proposal = self._proposal, None
        head = getattr(self, "_sparse_verify_head", None) or getattr(
            getattr(engine, "model", None), "lm_head", None
        )
        is_local_shard = (
            head is not None
            and getattr(head, "tp_size", 1) > 1
            and logits.shape[-1] == head.num_embeddings_tp
            and head.num_embeddings_tp < head.num_embeddings
        )
        gumbel_seeds_t = gumbel_starts_t = None
        if use_gumbel:
            seeds_map = getattr(self, "_gumbel_seeds", {})
            h_gs_b, h_gp_b, d_gs_b, d_gp_b = self._ensure_verify_gumbel_bufs(
                bs, logits.device
            )
            g_idx = getattr(self, "_verify_gumbel_idx", 0)
            self._verify_gumbel_idx = 1 - g_idx
            h_gs = h_gs_b[g_idx][:bs]
            h_gp = h_gp_b[g_idx][:bs]
            h_gs_np = h_gs.numpy()
            h_gp_np = h_gp.numpy()
            for i, r in enumerate(batch.reqs):
                h_gs_np[i] = int(seeds_map.get(r.uid, 0))
                h_gp_np[i] = int(r.cached_len)
            nb_v = logits.device.type == "cuda"
            gumbel_seeds_t = d_gs_b[:bs]
            gumbel_starts_t = d_gp_b[:bs]
            gumbel_seeds_t.copy_(h_gs, non_blocking=nb_v)
            gumbel_starts_t.copy_(h_gp, non_blocking=nb_v)

        used_sparse = False
        if is_local_shard:
            eligible, max_top_k = sparse_verify_eligibility(batch, sample_args, head)
            if eligible:
                sup_vals, sup_ids = gather_sparse_verify_support(
                    logits, head, max_top_k, self._comm
                )
                if (
                    use_gumbel
                    and gumbel_seeds_t is not None
                    and gumbel_starts_t is not None
                ):
                    out, emitted = sparse_gumbel_reject(
                        sup_vals,
                        sup_ids,
                        drafts,
                        sample_args,
                        gumbel_seeds_t,
                        gumbel_starts_t,
                    )
                elif proposal is not None and proposal.draft_support_probs is not None:
                    out, emitted = sparse_reject_with_draft_probs(
                        sup_vals,
                        sup_ids,
                        drafts,
                        proposal.draft_support_ids,
                        proposal.draft_support_probs,
                        sample_args,
                        engine.sampler,
                    )
                else:
                    out, emitted = sparse_reject(
                        sup_vals, sup_ids, drafts, sample_args, engine.sampler
                    )
                used_sparse = True
                self._sparse_verify_count = getattr(self, "_sparse_verify_count", 0) + 1
            else:
                logits = head.gather_local_logits(logits)
        if not used_sparse:
            if (
                use_gumbel
                and gumbel_seeds_t is not None
                and gumbel_starts_t is not None
            ):
                out, emitted = gumbel_reject(
                    logits,
                    drafts,
                    sample_args,
                    engine.sampler,
                    gumbel_seeds_t,
                    gumbel_starts_t,
                )
            elif proposal is not None and proposal.draft_support_probs is not None:
                out, emitted = reject_with_draft_probs(
                    logits,
                    drafts,
                    proposal.draft_support_ids,
                    proposal.draft_support_probs,
                    sample_args,
                    engine.sampler,
                )
            else:
                out, emitted = reject(logits, drafts, sample_args, engine.sampler)

        packed = torch.cat([out, emitted.unsqueeze(1)], dim=1)
        adaptive = getattr(self, "_adaptive", None)
        sync_prev_timing = (
            self._comm is not None
            and adaptive is not None
            and adaptive.enabled
            and getattr(self, "_pending_round", None) is not None
        )
        prev_for_tp = None
        timing_host = None
        if self._comm is not None:
            if sync_prev_timing:
                prev_for_tp = self._pending_round
                self._pending_round = None
                # Previous step's copy_done already finished in _drain_verify; snapshot accepted
                # counts before this step overwrites self._host.
                prev_for_tp["accepted_list"] = [
                    int(x) for x in prev_for_tp["emitted_host"].tolist()
                ]
                if self._tp_info.is_primary():
                    d_ms, v_ms = self._measure_pending_timings_for(prev_for_tp)
                    d_us = max(0, min(1_000_000_000, int(round(d_ms * 1000.0))))
                    v_us = max(0, min(1_000_000_000, int(round(v_ms * 1000.0))))
                    trailer = torch.tensor(
                        [d_us, v_us], dtype=torch.int32, device=packed.device
                    )
                    flat_i32 = torch.cat(
                        [packed.to(torch.int32).reshape(-1), trailer], dim=0
                    ).contiguous()
                else:
                    flat_i32 = torch.zeros(
                        packed.numel() + 2, dtype=torch.int32, device=packed.device
                    )
                reduced = self._comm.all_reduce(flat_i32)
                packed = reduced[:-2].view_as(packed).to(packed.dtype)
                timing_dev = reduced[-2:]
                if getattr(self, "_timing_host_bufs", None) is None:
                    pin = self.device.type == "cuda"
                    self._timing_host_bufs = [
                        torch.zeros(2, dtype=torch.int32, pin_memory=pin)
                        for _ in range(2)
                    ]
                    self._timing_host_idx = 0
                t_idx = self._timing_host_idx
                self._timing_host_idx = 1 - t_idx
                timing_host = self._timing_host_bufs[t_idx]
                timing_host.copy_(timing_dev, non_blocking=True)
            else:
                packed_i32 = (
                    packed.to(torch.int32).contiguous()
                    if self._tp_info.is_primary()
                    else torch.zeros(
                        packed.shape, dtype=torch.int32, device=packed.device
                    )
                )
                packed = self._comm.all_reduce(packed_i32).to(packed.dtype)
            out, emitted = packed[:, :width], packed[:, width]
        # one contiguous block of the pinned buffer: a strided slice (width < k + 1) would make the non-blocking copy go
        # through a pageable temporary and block the host
        host = self._host.view(-1)[: bs * (width + 1)].view(bs, width + 1)
        host.copy_(packed, non_blocking=True)
        logprobs = (
            None
            if used_sparse
            else engine.sampler.compute_verify_logprobs(logits, out, sample_args, width)
        )
        copy_done = torch.cuda.Event()
        copy_done.record(engine.stream)

        if adaptive is not None and adaptive.enabled:
            if prev_for_tp is not None and timing_host is not None:
                prev_for_tp["timing_host"] = timing_host
                self._tp_synced_round = prev_for_tp
            self._pending_round = {
                "bs": bs,
                "reqs": list(batch.reqs),
                "total_drafted": getattr(self, "_last_drafted_count", 0),
                "total_verify": bs * width,
                "emitted_host": host[:, width].clone()
                if self.device.type != "cuda"
                else host[:, width],
                "has_draft": getattr(self, "_timing_has_draft", False),
                "timing_events": events,
                "cpu_draft_ms": getattr(self, "_last_draft_cpu_ms", 0.0),
                "cpu_verify_ms": verify_cpu_ms,
            }

        # after the D2H is queued: the drain waits for the copy only, while the draft's work overlaps it
        self.proposer.post_verify(batch, out, emitted)
        if logprobs is None:
            return SpecForwardOutput(out, host[:, :width], copy_done, host[:, width])
        return SpecForwardOutput(
            out,
            host[:, :width],
            copy_done,
            host[:, width],
            logprobs[0],
            logprobs[1],
            logprobs[2],
        )

    def _measure_pending_timings_for(self, pending: dict) -> tuple[float, float]:
        events = pending.get("timing_events")
        if events is None:
            events = getattr(self, "_timing_events", None)
        if events is not None and self.device.type == "cuda":
            d_s, d_e, v_s, v_e = events
            try:
                if v_e.query():
                    v_ms = float(v_s.elapsed_time(v_e))
                    d_ms = (
                        float(d_s.elapsed_time(d_e))
                        if pending["has_draft"] and d_e.query()
                        else 0.0
                    )
                    return d_ms, v_ms
            except Exception:  # noqa: BLE001
                pass
        return float(pending["cpu_draft_ms"]), float(pending["cpu_verify_ms"])

    def release(self, req: Req) -> None:
        if hasattr(self, "_gumbel_seeds"):
            self._gumbel_seeds.pop(req.uid, None)
        suffix = getattr(self, "_suffix", None)
        if suffix is not None:
            suffix.release(req)
        self.proposer.release(req)
