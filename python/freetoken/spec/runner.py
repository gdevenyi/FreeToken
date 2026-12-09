"""SpecRunner: the target side of speculative decoding and the order of one step; the Proposer it holds is the draft side."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from freetoken.distributed import get_parallel
from freetoken.engine.spec_protocol import SpecForwardOutput

from .proposer import DraftContext, Proposer, SpecProposal
from .rejection import reject, reject_with_draft_probs
from .sparse_verify import (
    gather_sparse_verify_support,
    sparse_reject,
    sparse_reject_with_draft_probs,
    sparse_verify_eligibility,
    sparse_verify_enabled,
)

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
        if gate is not None:
            if not getattr(proposer_cls, "one_row_verify", False):
                # the mtp name can resolve to another proposer (a family's spec_drafts), e.g. SharedKVMTPProposer
                raise ValueError(
                    "--speculative-max-batch-size needs a draft that extends one row per request (MTPProposer); "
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
        self.proposer.on_prefill(batch, next_tokens_gpu)

    def propose_into(self, reqs: list[Req], token_pool: torch.Tensor) -> None:
        """Draft k tokens per request into token_pool after its pending token at cached_len."""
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
        self._proposal = self.proposer.propose(reqs, rows, token_pool[rows, cols])
        draft_cols = cols.unsqueeze(1) + k_offs
        token_pool[rows.unsqueeze(1), draft_cols] = self._proposal.draft_token_ids.to(
            token_pool.dtype
        )

    def verify_step(
        self, batch: Batch, sample_args: BatchSamplingArgs
    ) -> SpecForwardOutput:
        engine = self.engine
        # k + 1, or 1 on a step past --speculative-max-batch-size (no drafts, no proposal)
        bs, width = batch.size, batch.rows_per_req
        # each request's rows read its pending token then its drafts
        drafts = batch.input_ids[: bs * width].view(bs, width)[:, 1:].to(torch.int64)
        if self._tp_info.is_primary():
            engine.sampler.attach_verify_grammar(batch, sample_args, drafts)
        batch.features = self.feature_sink(batch)
        logits = engine.forward_logits(batch)[: bs * width]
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
        used_sparse = False
        if is_local_shard:
            eligible, max_top_k = sparse_verify_eligibility(batch, sample_args, head)
            if eligible:
                sup_vals, sup_ids = gather_sparse_verify_support(
                    logits, head, max_top_k, self._comm
                )
                if proposal is not None and proposal.draft_support_probs is not None:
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
            if proposal is not None and proposal.draft_support_probs is not None:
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
        if self._comm is not None:
            packed_i32 = (
                packed.to(torch.int32).contiguous()
                if self._tp_info.is_primary()
                else torch.zeros(packed.shape, dtype=torch.int32, device=packed.device)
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

    def release(self, req: Req) -> None:
        self.proposer.release(req)
