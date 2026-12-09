"""DFlashProposer: drafts one block of k tokens per step with a DFlash 2 draft over the target's tapped layer outputs.

The draft's context rows live in a per-table-row K/V ring (positions ``p % R``) that the prefill and every verify extend from the target's features; on a hybrid target the same rows also go to a window on the GDN slots, so a prefix-cache hit restores them and the ring is rebuilt from the window.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from freetoken.attention.linear import gdn_slot
from freetoken.distributed import get_parallel
from freetoken.engine.sample import (
    _DRAFT_SEED_DOMAIN,
    make_device_tensor,
    step_uniform,
)
from freetoken.kernel.triton.dflash import ring_attention_workspace
from freetoken.models.dflash.config import tp_heads
from freetoken.models.gguf.reader import is_gguf_path
from freetoken.spec.dflash.window import DFlashWindow
from freetoken.spec.proposer import (
    DraftContext,
    Proposer,
    SpecProposal,
    check_draft_path,
)
from freetoken.utils import cached_load_hf_config, init_logger

if TYPE_CHECKING:
    from freetoken.core import Batch, Req
    from freetoken.models.config import SlotStateSpec
    from freetoken.models.dflash import DFlashDraftConfig

logger = init_logger(__name__)


def _write_tap(
    dst: torch.Tensor,
    col: int,
    x: torch.Tensor,
    residual: torch.Tensor | None,
    num_streams: int,
    hidden: int,
) -> None:
    """Column block ``col`` of ``dst`` takes the rows of ``x`` (plus ``residual`` when given), averaged over their ``num_streams`` residual streams."""
    assert x.shape[1] == num_streams * hidden, (
        f"a tapped layer gave {x.shape[1]} columns, expected {num_streams} x {hidden}"
    )
    out = dst[: x.shape[0], col * hidden : (col + 1) * hidden]
    if num_streams > 1:
        x = x if residual is None else x + residual
        out.copy_(x.view(x.shape[0], num_streams, hidden).float().mean(1))
    elif residual is None:
        out.copy_(x)
    else:
        torch.add(x, residual, out=out)


class DFlashPrefillSink:
    """The tapped layers' outputs of each request's last ``m`` chunk rows, side by side in one feature block; ``spans`` holds each request's (cached_len, device_len, m) when the batch was formed."""

    needs_final_hidden = False

    def __init__(
        self,
        taps: tuple[int, ...],
        rows_idx: torch.Tensor,
        aux: torch.Tensor,
        hidden: int,
        spans: list[tuple[int, int, int]],
    ) -> None:
        self.wanted_layers = frozenset(taps)
        self.cols = {layer: j for j, layer in enumerate(taps)}
        self.rows_idx, self.aux, self.hidden, self.spans = rows_idx, aux, hidden, spans
        self.got: set[int] = set()

    def final_hidden(self, x: torch.Tensor) -> None:
        pass

    def layer_output(
        self,
        layer_id: int,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        num_streams: int = 1,
    ) -> None:
        self.got.add(layer_id)
        kept = None if residual is None else residual.index_select(0, self.rows_idx)
        _write_tap(
            self.aux,
            self.cols[layer_id],
            x.index_select(0, self.rows_idx),
            kept,
            num_streams,
            self.hidden,
        )


class DFlashVerifySink:
    """Every verify row's tapped outputs into the persistent feature buffer, so a captured verify graph writes it too."""

    def __init__(
        self, taps: tuple[int, ...], buffer: torch.Tensor, hidden: int
    ) -> None:
        self.wanted_layers = frozenset(taps)
        self.cols = {layer: j for j, layer in enumerate(taps)}
        self.buffer, self.hidden = buffer, hidden

    def final_hidden(self, x: torch.Tensor) -> None:
        pass

    def layer_output(
        self,
        layer_id: int,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        num_streams: int = 1,
    ) -> None:
        _write_tap(
            self.buffer, self.cols[layer_id], x, residual, num_streams, self.hidden
        )


def _draft_entry(config) -> tuple[str, str]:
    """(module, class name) of the target family's DFlash draft."""
    drafts = dict(config.model_spec.spec_drafts)
    if "dflash" not in drafts:
        raise ValueError(
            f"DFlash is not supported for {config.hf_config.architectures[0]} yet"
        )
    module, name = drafts["dflash"].split(":")
    return module, name


class DFlashProposer(Proposer):
    @classmethod
    def num_steps(cls, config) -> tuple[int, int]:
        # one forward drafts [bonus, mask x k], and the draft is trained on blocks of block_size
        k = cls._draft_config(config).block_size - 1
        return k, k

    @classmethod
    def adjust_config(cls, config, override) -> None:
        # not the base TP refusal: rank 0 decides the drafts (see _draft), and the draft shards by head like the target
        if config.speculative_token_map:
            raise ValueError(
                "--speculative-token-map only works with --speculative-algorithm mtp"
            )
        module, name = _draft_entry(config)
        path = config.speculative_draft_model_path
        if not path:
            raise ValueError(
                "--speculative-algorithm dflash needs --speculative-draft-model-path: a DFlash 2 draft checkpoint"
            )
        check_draft_path(path)
        if not is_gguf_path(path):
            archs = list(
                getattr(cached_load_hf_config(path), "architectures", None) or []
            )
            if archs[:1] != [name]:
                raise ValueError(
                    f"{path}: expected a {name} checkpoint, got architectures {archs}"
                )
        draft, target, arch = (
            cls._draft_config(config),
            config.model_config,
            config.hf_config.architectures[0],
        )
        if max(draft.target_layer_ids) >= target.num_layers:
            raise ValueError(
                f"{path} reads target layers {list(draft.target_layer_ids)}, but {arch} has {target.num_layers} layers"
            )
        if (
            draft.num_target_layers is not None
            and draft.num_target_layers != target.num_layers
        ):
            raise ValueError(
                f"{path} is a draft for a {draft.num_target_layers}-layer target, but {arch} has {target.num_layers} layers"
            )
        if (draft.hidden_size, draft.vocab_size) != (
            target.hidden_size,
            target.vocab_size,
        ) or draft.mask_token_id >= target.vocab_size:
            raise ValueError(
                f"{path} (hidden {draft.hidden_size}, vocab {draft.vocab_size}, mask token {draft.mask_token_id}) does not fit "
                f"{arch} (hidden {target.hidden_size}, vocab {target.vocab_size})"
            )
        tp_heads(draft, config.tp_info.size)
        if config.tp_info.size > 1:
            shard_vocab = -(-target.vocab_size // config.tp_info.size)
            last_shard_vocab = (
                target.vocab_size - (config.tp_info.size - 1) * shard_vocab
            )
            if last_shard_vocab < draft.selector_top_k:
                raise ValueError(
                    f"DFlash selector_top_k ({draft.selector_top_k}) exceeds the last TP rank's vocab shard ({last_shard_vocab}) at --tp-size {config.tp_info.size}"
                )
        if config.tp_info.size > 1 and is_gguf_path(path):
            raise ValueError(
                f"{path}: GGUF DFlash drafts load at --tp-size 1 only; use the safetensors draft at TP > 1"
            )
        if target.linear_attention_group() is None and config.cache_type != "naive":
            raise ValueError(
                "DFlash keeps its context window on the target's GDN slots, which a prefix-cache hit restores; "
                f"{arch} has no linear-attention layers, so run it with --cache-type naive"
            )

    @classmethod
    def _draft_config(cls, config) -> DFlashDraftConfig:
        from freetoken.models.register import _load_attr

        module, _ = _draft_entry(config)
        path = config.speculative_draft_model_path
        if is_gguf_path(path):
            return _load_attr(module, "parse_gguf_config")(path)
        return _load_attr(module, "parse_config")(cached_load_hf_config(path))

    @classmethod
    def budget(cls, config) -> tuple[int, int]:
        c = cls._draft_config(config)
        block, rows, item = (
            config.speculative_num_steps + 1,
            config.max_running_req + 1,
            config.dtype.itemsize,
        )
        ring_len = DFlashWindow.length(c.window, block)
        # the ring and the scratch of this rank's heads, as the draft builds them
        heads, kv_heads = tp_heads(c, config.tp_info.size)
        kv = 2 * c.num_layers * rows * ring_len * kv_heads * c.head_dim * item
        scratch = sum(
            t.nbytes
            for t in ring_attention_workspace(
                rows, block, heads, kv_heads, c.head_dim, ring_len, torch.device("meta")
            )
        )
        aux = (
            config.max_running_req
            * block
            * len(c.target_layer_ids)
            * c.hidden_size
            * item
        )
        # the rope table is sized by the page table at attach; max_seq_len bounds its width
        rope = config.max_seq_len * c.head_dim * 4
        return kv + scratch + aux + rope, 0

    @classmethod
    def slot_states(cls, config) -> tuple[SlotStateSpec, ...]:
        # naive GDN keeps no snapshots, so nothing is ever restored
        if config.cache_type != "hybrid_radix":
            return ()
        c = cls._draft_config(config)
        return DFlashWindow.slot_specs(
            DFlashWindow.length(c.window, config.speculative_num_steps + 1),
            c.hidden_size,
        )

    def __init__(self, config, target_model) -> None:
        from freetoken.models.register import _load_attr

        super().__init__(config, target_model)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.dtype = config.dtype
        self._tp_info = config.tp_info
        self._comm = get_parallel().tp if self._tp_info.size > 1 else None
        module, name = _draft_entry(config)
        path = config.speculative_draft_model_path
        self.draft_config = c = self._draft_config(config)
        self.draft = _load_attr(module, name).load(
            c, target_model, path, self.device, self.dtype
        )
        self.taps, self.hidden, self.block = (
            c.target_layer_ids,
            c.hidden_size,
            self.k + 1,
        )
        self.ring_len = DFlashWindow.length(c.window, self.block)
        self._seen: dict[
            int, int
        ] = {}  # table row -> uid of the request whose chunks its ring holds
        self._prefill_sink: DFlashPrefillSink | None = None
        self.dflash_ring = self.window = self.aux_buf = None
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._inject_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._graph_grammar_bufs: tuple[torch.Tensor, torch.Tensor] | None = None
        state = self.draft.state_dict()
        size_bytes = sum(t.nbytes for t in state.values())
        from freetoken.layers.base import iter_ops

        for op in iter_ops(self.draft):
            mp = getattr(op, "_marlin_pack", None)
            if mp is not None:
                size_bytes += mp[0].nbytes + mp[1].nbytes
        draft_head = getattr(self.draft, "_draft_head", None)
        if draft_head is not None:
            size_bytes += draft_head.nbytes
        size = size_bytes / 2**20
        qwen4_args = getattr(config.model_config, "qwen4_args", None)
        if qwen4_args is None:
            tap = ""
        elif qwen4_args.dflash_tap_via_attn_mix:
            tap = " through the next layer's attention mix"
        else:
            tap = " averaged over the residual streams"
        logger.info_rank0(
            f"speculative decoding: DFlash 2 draft {path} resident ({size:.0f} MiB, {c.num_layers} layers, "
            f"{'causal' if c.causal else 'non-causal'} block attention, window {c.window}, block {self.block}, "
            f"top-{c.selector_top_k} selector, features of target layers {list(self.taps)}{tap})"
        )
        self._propose_host_bufs: (
            tuple[
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
                torch.Tensor,
            ]
            | None
        ) = None
        self._propose_buf_idx = 0
        self._slots_buf_idx = 0

    def _ensure_propose_host_bufs(self, cap: int):
        bufs = getattr(self, "_propose_host_bufs", None)
        if bufs is not None and bufs[0][0].shape[0] >= cap:
            return bufs
        size = max(
            cap, int(getattr(getattr(self, "config", None), "max_running_req", 0)) + 1
        )
        pin = self.device.type == "cuda"
        h_starts = [
            torch.empty(size, dtype=torch.int64, pin_memory=pin) for _ in range(2)
        ]
        h_flags = [
            torch.empty(size, dtype=torch.bool, pin_memory=pin) for _ in range(2)
        ]
        h_temps = [
            torch.empty(size, dtype=torch.float32, pin_memory=pin) for _ in range(2)
        ]
        h_slots = [
            torch.empty(size, dtype=torch.int64, pin_memory=pin) for _ in range(2)
        ]
        d_slots = torch.empty(size, dtype=torch.int64, device=self.device)
        bufs = (h_starts, h_flags, h_temps, h_slots, d_slots)
        self._propose_host_bufs = bufs
        return bufs

    # ------------------------------------------------------------------ lifecycle

    def attach(self, ctx: DraftContext) -> None:
        super().attach(ctx)
        mr = self.config.max_running_req
        self.dflash_ring = self.draft.make_dflash_ring(
            mr + 1, self.block, self.ring_len, ctx.page_table.shape[1], ctx.device
        )
        self.window = (
            DFlashWindow(ctx.slot_states, self.ring_len, self.hidden)
            if DFlashWindow.NAME in ctx.slot_states
            else None
        )
        self.aux_buf = torch.zeros(
            mr * self.block,
            len(self.taps) * self.hidden,
            dtype=self.dtype,
            device=ctx.device,
        )

    def detach(self, *, keep_kv: bool) -> None:
        # the ring is keyed by table row and position, not by KV slot, and a rebuild finds no request running
        self._graphs, self._inject_graphs = {}, {}
        self._graph_grammar_bufs = None
        self.dflash_ring = self.window = self.aux_buf = None
        self._seen.clear()
        super().detach(keep_kv=keep_kv)

    def release(self, req: Req) -> None:
        self._seen.pop(req.table_idx, None)

    # ------------------------------------------------------------------ draft step

    def _mask_candidates_with_grammar(
        self,
        reqs: list[Req],
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Phase 2 DFlash grammar filter: mask disallowed top-K candidates to ``-inf``
        before selector path sampling so drafted tokens stay schema-valid."""
        from freetoken.grammar.bitmask import (
            allocate_host_bitmask,
            bitmask_allows_token,
        )

        default_vocab = int(self.draft_config.vocab_size)
        masked = unary_logits.clone()
        cand_cpu = candidate_ids.to("cpu")
        logits_cpu = unary_logits.float().to("cpu")
        bm_cache: dict[int, torch.Tensor] = {}
        neg_inf = float("-inf")

        for b, req in enumerate(reqs):
            matcher = getattr(req, "grammar_matcher", None)
            if matcher is None or getattr(req, "grammar_waiting_reasoning_end", False):
                continue
            vocab_size = int(getattr(matcher, "vocab_size", 0) or default_vocab)
            bm = bm_cache.get(vocab_size)
            if bm is None:
                bm = allocate_host_bitmask(1, vocab_size, pin_memory=False)
                bm_cache[vocab_size] = bm
            accepted = 0
            for slot in range(self.k):
                if getattr(matcher, "stop_token_accepted", False):
                    break
                bm.fill_(-1)
                matcher.fill_next_token_bitmask(bm, 0)
                cids = cand_cpu[b, slot].tolist()
                allowed = [bitmask_allows_token(bm, 0, int(tid)) for tid in cids]
                if not any(allowed):
                    break
                disallowed_idx = [j for j, ok in enumerate(allowed) if not ok]
                if disallowed_idx:
                    idx_t = make_device_tensor(
                        disallowed_idx, torch.int64, masked.device
                    )
                    masked[b, slot].index_fill_(0, idx_t, neg_inf)
                # Advance matcher along the highest-scoring grammar-allowed candidate so
                # subsequent draft slots reflect the drafted prefix, then roll back after.
                best_j = max(
                    (j for j, ok in enumerate(allowed) if ok),
                    key=lambda j: float(logits_cpu[b, slot, j].item()),
                )
                if matcher.accept_token(int(cids[best_j])):
                    accepted += 1
                    if getattr(matcher, "stop_token_accepted", False):
                        break
                else:
                    break
            if accepted > 0:
                matcher.rollback(accepted)
        return masked

    def _select_and_sync(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        pred: torch.Tensor,
        pending: torch.Tensor,
        temperature: torch.Tensor,
        greedy: torch.Tensor,
        uniforms: torch.Tensor | None = None,
        *,
        reqs: list[Req] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if reqs is not None and (self._tp_info is None or self._tp_info.is_primary()):
            unary_logits = self._mask_candidates_with_grammar(
                reqs, candidate_ids, unary_logits
            )
        if uniforms is None:
            uniforms = torch.rand(pred.shape[:2], device=pred.device)
        tokens, q = self.draft.candidate_selector.sample_path(
            candidate_ids, unary_logits, pred, pending, temperature, greedy, uniforms
        )
        if self._comm is not None:
            # every rank verifies the same drafts but walked its own path: rank 0's go to all, here so that every graph replay sends them
            tokens_i32 = (
                tokens.to(torch.int32).contiguous()
                if self._tp_info.is_primary()
                else torch.zeros(tokens.shape, dtype=torch.int32, device=tokens.device)
            )
            tokens = self._comm.all_reduce(tokens_i32).to(tokens.dtype)
        return tokens, candidate_ids, q

    def _draft_with_candidates(
        self,
        pending,
        starts,
        rows,
        temperature,
        greedy,
        uniforms: torch.Tensor | None = None,
        *,
        reqs: list[Req] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.draft.forward_block(pending, starts, rows, self.dflash_ring)
        # row 0 of each block is the pending token; rows 1..k predict the drafts
        pred = hidden.view(pending.shape[0], self.block, -1)[:, 1:]
        candidate_ids, unary_logits = self.draft.compute_candidates(pred)
        tokens, candidate_ids, q = self._select_and_sync(
            candidate_ids,
            unary_logits,
            pred,
            pending,
            temperature,
            greedy,
            uniforms,
            reqs=reqs,
        )
        return tokens, candidate_ids, q, pred, unary_logits

    def _draft(
        self,
        pending,
        starts,
        rows,
        temperature,
        greedy,
        uniforms: torch.Tensor | None = None,
        *,
        reqs: list[Req] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens, candidate_ids, q, _, _ = self._draft_with_candidates(
            pending, starts, rows, temperature, greedy, uniforms, reqs=reqs
        )
        return tokens, candidate_ids, q

    def _inject(
        self,
        features: torch.Tensor,
        positions: torch.Tensor,
        rows: torch.Tensor,
        slots: torch.Tensor | None,
    ) -> None:
        """The context rows of ``features`` into the ring rows ``rows`` and the window slots ``slots`` at ``positions``."""
        ctx = self.draft.context_rows(features)
        self.draft.store_context(ctx, positions, rows, self.dflash_ring)
        if self.window is not None:
            self.window.write(ctx, positions, slots)

    def capture_graphs(self, bs_list: list[int], pool) -> None:
        """One graph per batch size for the draft step (block forward + selector) and one for the verify's context inject."""
        if not bs_list:
            return
        ctx, dev, k, top_k = (
            self.ctx,
            self.ctx.device,
            self.k,
            self.draft_config.selector_top_k,
        )
        max_bs, dummy = max(bs_list), ctx.dummy_req.table_idx
        self._in = (
            torch.zeros(max_bs, dtype=torch.int64, device=dev),  # bonus
            torch.zeros(max_bs, dtype=torch.int64, device=dev),  # starts
            torch.full((max_bs,), dummy, dtype=torch.int64, device=dev),  # ring rows
            torch.ones(max_bs, dtype=torch.float32, device=dev),  # temperature
            torch.ones(max_bs, dtype=torch.bool, device=dev),  # greedy
            torch.zeros(max_bs, k, dtype=torch.float32, device=dev),  # uniforms
        )
        self._out = (
            torch.zeros(max_bs, k, dtype=torch.int64, device=dev),
            torch.zeros(max_bs, k, top_k, dtype=torch.int64, device=dev),
            torch.zeros(max_bs, k, top_k, dtype=torch.float32, device=dev),
        )
        # Static post-graph buffers for grammar-constrained candidate filtering so constrained
        # and mixed batches still replay the captured DFlash transformer + LM-head graph.
        self._graph_grammar_bufs = (
            torch.zeros(max_bs, k, self.hidden, dtype=self.dtype, device=dev),
            torch.zeros(max_bs, k, top_k, dtype=torch.float32, device=dev),
        )
        n = max_bs * self.block
        self._inject_in = (
            torch.zeros(n, dtype=torch.int32, device=dev),  # positions
            torch.full((n,), dummy, dtype=torch.int64, device=dev),  # ring rows
            torch.zeros(n, dtype=torch.int64, device=dev),  # window slots
        )

        def draft(bs: int) -> None:
            tokens, cand, q, pred, unary = self._draft_with_candidates(
                *(t[:bs] for t in self._in)
            )
            for out, got in zip(self._out, (tokens, cand, q)):
                out[:bs].copy_(got)
            self._graph_grammar_bufs[0][:bs].copy_(pred)
            self._graph_grammar_bufs[1][:bs].copy_(unary)

        def inject(bs: int) -> None:
            n = bs * self.block
            self._inject(self.aux_buf[:n], *(t[:n] for t in self._inject_in))

        for bs in sorted(bs_list, reverse=True):
            for fn, graphs in ((draft, self._graphs), (inject, self._inject_graphs)):
                # outside the graph: triton compiles and the scratch is allocated here
                with torch.cuda.stream(ctx.stream):
                    fn(bs)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=ctx.stream):
                    fn(bs)
                if pool is None:
                    pool = graph.pool()
                graphs[bs] = graph
        logger.info_rank0(
            f"speculative decoding: DFlash draft graphs captured for bs {sorted(self._graphs)}"
        )

    def _draft_uniforms(
        self, reqs: list[Req], greedy: list[bool], total_rows: int
    ) -> torch.Tensor:
        """Build ``[total_rows, k]`` float32 uniforms on ``self.device``.

        Seeded non-greedy requests get domain-separated deterministic uniforms keyed by
        ``(seed, gen_len + j)`` so DFlash drafts at the request's real temperature while
        keeping exact target-deterministic verify invariance in ``reject_with_draft_probs``.
        """
        if all(greedy):
            return torch.zeros(
                total_rows, self.k, dtype=torch.float32, device=self.device
            )
        seeded_idx: list[int] = []
        seeded_vals: list[list[float]] = []
        has_unseeded = False
        for i, (r, g) in enumerate(zip(reqs, greedy)):
            if g:
                continue
            seed = r.sampling_params.seed
            if seed is None:
                has_unseeded = True
                continue
            # propose() runs after req.widen_pending(k); cached_len + 1 - prompt_len matches
            # Sampler.prepare()'s pre-widening gen_len.
            prompt_len = r.max_device_len - r.output_len
            gen_len = max(0, r.cached_len + 1 - prompt_len)
            seeded_idx.append(i)
            seeded_vals.append(
                [
                    step_uniform(seed, gen_len + j, domain=_DRAFT_SEED_DOMAIN)
                    for j in range(self.k)
                ]
            )
        if not has_unseeded:
            u_host = [[0.0] * self.k for _ in range(total_rows)]
            for idx, vals in zip(seeded_idx, seeded_vals):
                u_host[idx] = vals
            return make_device_tensor(u_host, torch.float32, self.device)
        uniforms = torch.rand(
            total_rows, self.k, dtype=torch.float32, device=self.device
        )
        if seeded_idx:
            uniforms.index_copy_(
                0,
                make_device_tensor(seeded_idx, torch.int64, self.device),
                make_device_tensor(seeded_vals, torch.float32, self.device),
            )
        return uniforms

    def _stage_draft_head_context(
        self, reqs: list[Req], *, is_prefill: bool = False
    ) -> None:
        """Stage newly seen unlisted prompt/output tokens into the compressed draft head (outside CUDA graph)."""
        draft_head = getattr(self.draft, "_draft_head", None)
        if draft_head is None or draft_head.vocab_map is None:
            return
        for req in reqs:
            ids = getattr(req, "input_ids", None)
            if ids is None or ids.numel() == 0:
                continue
            if is_prefill:
                end = min(int(req.device_len), ids.numel())
                start = max(0, min(int(req.cached_len), end))
                if end > start:
                    draft_head.note_tokens(ids[start:end].tolist())
            else:
                # Stage the recent committed window ending at cached_len (CPU tensor, zero GPU sync).
                hi = min(int(req.cached_len) + 1, ids.numel())
                lo = max(0, hi - (self.block + 2))
                if hi > lo:
                    draft_head.note_tokens(ids[lo:hi].tolist())

    def propose(
        self, reqs: list[Req], rows: torch.Tensor, pending: torch.Tensor
    ) -> SpecProposal:
        self._stage_draft_head_context(reqs, is_prefill=False)
        bs = len(reqs)
        greedy = [r.sampling_params.is_greedy for r in reqs]
        tp_info = getattr(self, "_tp_info", None)
        tp_size = getattr(tp_info, "size", 1) if tp_info is not None else 1
        if tp_size > 1:
            # TP-symmetric predicate: req.grammar_matcher exists only on rank 0, so every
            # rank must agree on eager vs CUDA-graph replay from TP-identical SamplingParams.
            has_active_grammar = any(
                getattr(r.sampling_params, "structured_output", None) is not None
                for r in reqs
            )
        else:
            has_active_grammar = any(
                getattr(r, "grammar_matcher", None) is not None
                and not getattr(r, "grammar_waiting_reasoning_end", False)
                for r in reqs
            )
        has_graph_grammar_bufs = getattr(self, "_graph_grammar_bufs", None) is not None
        padded = (
            next((b for b in sorted(self._graphs) if b >= bs), None)
            if (not has_active_grammar or has_graph_grammar_bufs)
            else None
        )
        total = padded or bs
        pad = total - bs
        h_starts_b, h_flags_b, h_temps_b, _, _ = self._ensure_propose_host_bufs(total)
        buf_i = getattr(self, "_propose_buf_idx", 0)
        self._propose_buf_idx = 1 - buf_i
        starts = h_starts_b[buf_i][:total]
        flags = h_flags_b[buf_i][:total]
        temps = h_temps_b[buf_i][:total]
        for i, (r, g) in enumerate(zip(reqs, greedy)):
            starts[i] = r.cached_len
            flags[i] = g
            temps[i] = 1.0 if g else max(r.sampling_params.temperature, 1e-5)
        if pad:
            starts[bs:total].zero_()
            flags[bs:total].fill_(True)
            temps[bs:total].fill_(1.0)
        uniforms = self._draft_uniforms(reqs, greedy, total)
        if padded is None:
            to = lambda t: t.to(self.device, non_blocking=self.device.type == "cuda")
            tokens, cand, q = self._draft(
                pending.to(torch.int64),
                to(starts),
                rows,
                to(temps),
                to(flags),
                uniforms,
                reqs=reqs if has_active_grammar else None,
            )
        else:
            bonus, g_starts, g_rows, g_temps, g_flags, g_uniforms = self._in
            bonus[:bs].copy_(pending)
            g_rows[:bs].copy_(rows)
            if pad:
                # padded rows draft on the dummy ring row at position 0
                bonus[bs:padded].zero_()
                g_rows[bs:padded].fill_(self.ctx.dummy_req.table_idx)
            g_starts[:padded].copy_(starts, non_blocking=True)
            g_temps[:padded].copy_(temps, non_blocking=True)
            g_flags[:padded].copy_(flags, non_blocking=True)
            g_uniforms[:padded].copy_(uniforms)
            self._graphs[padded].replay()
            tokens, cand, q = (t[:bs] for t in self._out)
            if has_active_grammar and self._graph_grammar_bufs is not None:
                pred_buf, unary_buf = self._graph_grammar_bufs
                tokens, cand, q = self._select_and_sync(
                    cand,
                    unary_buf[:bs],
                    pred_buf[:bs],
                    bonus[:bs],
                    g_temps[:bs],
                    g_flags[:bs],
                    g_uniforms[:bs],
                    reqs=reqs,
                )
        return SpecProposal(tokens) if all(greedy) else SpecProposal(tokens, cand, q)

    # ------------------------------------------------------------------ target features

    def feature_sink(self, batch: Batch) -> DFlashPrefillSink | DFlashVerifySink:
        if batch.phase == "verify":
            return DFlashVerifySink(self.taps, self.aux_buf, self.hidden)
        # a later block reads at most the ring's length of rows behind it
        idx, spans, off = [], [], 0
        for req in batch.reqs:
            s, e = req.cached_len, req.device_len
            m = min(e - s, self.ring_len)
            idx.extend(range(off + e - s - m, off + e - s))
            spans.append((s, e, m))
            off += e - s
        aux = torch.empty(
            len(idx), len(self.taps) * self.hidden, dtype=self.dtype, device=self.device
        )
        self._prefill_sink = DFlashPrefillSink(
            self.taps,
            make_device_tensor(idx, torch.int64, self.device),
            aux,
            self.hidden,
            spans,
        )
        return self._prefill_sink

    def post_verify(
        self, batch: Batch, out: torch.Tensor, emitted: torch.Tensor
    ) -> None:
        """Every verify row's context into the ring and the window; the rows past the accepted ones are overwritten by the next block before anything reads them."""
        padded, block = batch.padded_size, self.block
        n = padded * block
        rows = batch.active_table_idx.repeat_interleave(block)
        slots = None
        if self.window is not None:
            _, _, _, h_slots_b, d_slots = self._ensure_propose_host_bufs(padded)
            buf_i = getattr(self, "_slots_buf_idx", 0)
            self._slots_buf_idx = 1 - buf_i
            h_s = h_slots_b[buf_i][:padded]
            for i, r in enumerate(batch.padded_reqs):
                h_s[i] = gdn_slot(r)
            d_s = d_slots[:padded]
            d_s.copy_(h_s, non_blocking=self.device.type == "cuda")
            slots = d_s.repeat_interleave(block)
        graph = self._inject_graphs.get(padded)
        if graph is None:
            self._inject(self.aux_buf[:n], batch.positions[:n], rows, slots)
            return
        g_pos, g_rows, g_slots = self._inject_in
        g_pos[:n].copy_(batch.positions[:n])
        g_rows[:n].copy_(rows)
        if slots is not None:
            g_slots[:n].copy_(slots)
        graph.replay()

    def on_prefill(self, batch: Batch, next_tokens_gpu: torch.Tensor) -> None:
        """The chunk's context rows into the ring and the window; a prefix hit's first chunk first rebuilds the ring from the restored window, and a tracked request's window is copied to its snapshot slot."""
        sink, self._prefill_sink = self._prefill_sink, None
        self._stage_draft_head_context(batch.reqs, is_prefill=True)
        if sink.got != sink.wanted_layers:
            raise RuntimeError(
                f"the target handed the draft the outputs of layers {sorted(sink.got)}, not {sorted(sink.wanted_layers)}: "
                "its forward does not export every tapped layer to the feature sink"
            )
        ctx = self.draft.context_rows(sink.aux)
        window, W = self.window, self.draft_config.window
        pos, rows, slots, restore = [], [], [], []
        for req, (s, e, m) in zip(batch.reqs, sink.spans):
            row, first = req.table_idx, self._seen.get(req.table_idx) != req.uid
            self._seen[row] = req.uid
            # a first chunk past position 0 continues a restored snapshot; the prompt's own rows cover the first block's window only when at least W-1 of them follow
            if first and s > 0 and window is not None and req.prompt_len - s < W - 1:
                restore.append((gdn_slot(req), max(0, s - W + 1), s, row))
            pos.extend(range(e - m, e))
            rows.extend([row] * m)
            slots.extend([gdn_slot(req)] * m)
        if restore:
            # before this chunk's rows: with a long chunk they take the same ring slots
            self.draft.store_context(
                torch.cat(
                    [window.read(slot, lo, hi - lo) for slot, lo, hi, _ in restore]
                ),
                make_device_tensor(
                    [p for _, lo, hi, _ in restore for p in range(lo, hi)],
                    torch.int32,
                    self.device,
                ),
                make_device_tensor(
                    [row for _, lo, hi, row in restore for _ in range(lo, hi)],
                    torch.int64,
                    self.device,
                ),
                self.dflash_ring,
            )
        positions = make_device_tensor(pos, torch.int32, self.device)
        self.draft.store_context(
            ctx,
            positions,
            make_device_tensor(rows, torch.int64, self.device),
            self.dflash_ring,
        )
        if window is None:
            return
        window.write(
            ctx, positions, make_device_tensor(slots, torch.int64, self.device)
        )
        fla = batch.fla_metadata
        if fla is not None and fla.track_dst is not None:
            # the snapshot at the tracked boundary b holds [b-W, b): inside the live window [e-R, e), since e - b <= R - W
            window.tensor[fla.track_dst] = window.tensor[fla.track_src]
