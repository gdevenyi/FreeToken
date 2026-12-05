from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from freetoken.core import Batch, Req, ReqStats
from freetoken.utils import align_down, div_ceil, init_logger

from .mm import mm_chunk_end, mm_rows_after
from .utils import PendingReq

if TYPE_CHECKING:
    from freetoken.kvcache import BaseCacheHandle
    from freetoken.message import UserMsg
    from freetoken.mm.encoder_cache import EncoderCache

    from .cache import CacheManager
    from .decode import DecodeManager
    from .table import TableManager

logger = init_logger(__name__)


def _maybe_pinned(t: torch.Tensor) -> torch.Tensor:
    """Pinning only buys the async H2D copy below; without a device it just raises."""
    return t.pin_memory() if torch.cuda.is_available() else t


class ChunkedReq(Req):
    # the next chunk, when overlap scheduling builds it before this one drains (structural commit)
    next_chunk: Req | None = None

    def _alloc_ids_buf(self) -> None:
        pass  # never sampled; keep input_ids a view of the pending prompt

    def append_host(self, next_token: torch.Tensor) -> None:
        raise NotImplementedError("ChunkedReq should not be sampled")

    @property
    def can_decode(self) -> bool:
        return False  # avoid being added to decode manager


@dataclass
class PrefillAdder:
    token_budget: int
    reserved_size: int
    cache_manager: CacheManager
    table_manager: TableManager
    encoder_cache: EncoderCache | None = None
    # end a chunk before an image it would cut; only models whose image spans attend in both directions need it
    keep_images_whole: bool = False
    # the whole budget of this pass; token_budget shrinks as requests are admitted
    pass_budget: int = 0
    # SWA-pool tokens charged to reqs admitted so far this pass. Mirrors reserved_size: swa is
    # allocated only in allocate_paged (after the pass), so swa_available_size does not decrement
    # across the admission loop -- without this, successive admits all see the full pool.
    reserved_swa: int = 0
    # slots a decode step may hold past a request's own length; reserved with it
    token_headroom: int = 0
    # a rest of at most this many tokens past the budget goes into a request's last chunk instead of a chunk of its own
    tail_tokens: int = 0
    # a logprob read (max_tokens=1 + logprobs) neither resumes from nor feeds the prefix cache
    isolate_logprob_reads: bool = False
    # P3: cap total host-KV tokens restored in one pass while decodes are active (0 = unlimited)
    restore_token_budget: int = 0
    restored_tokens: int = 0
    deferred_restore: bool = False

    def __post_init__(self) -> None:
        if not self.pass_budget:
            self.pass_budget = self.token_budget

    def _kv_reservation_size(self, total_len: int, cached_len: int) -> int:
        """Return the token-equivalent cost of the additional KV pages for a request."""
        page_size = self.cache_manager.page_size
        return (
            div_ceil(total_len, page_size) - div_ceil(cached_len, page_size)
        ) * page_size

    def _try_allocate_one(self, req: PendingReq):
        self.deferred_restore = False
        stats = self.cache_manager.stats
        if self.table_manager.available_size == 0:
            stats.note_refusal("table", req.uid)
            return None

        replay = self.cache_manager.prefix_replay_tokens
        if req.sampling_params.isolated(self.isolate_logprob_reads):
            max_len = 0  # a resumed prefill differs numerically from a cold one
        else:
            max_len = max(0, req.input_len - replay) if replay else None
        mr = self.cache_manager.match_req(req, max_len=max_len)
        handle = mr.cuda_handle
        cached_len = handle.cached_len
        # TODO: better estimate policy
        extend_len = req.input_len - cached_len
        # --kv-host-tier-gb: the matched span past the device pages is on the host; it takes device
        # pages at admission (restore_host_kv), charged here and allocated at once, not reserved
        host_kv = getattr(handle, "host_kv", None)
        host_tokens = 0 if host_kv is None else len(host_kv)
        if (
            host_tokens > 0
            and self.restore_token_budget > 0
            and self.restored_tokens > 0
            and self.restored_tokens + host_tokens > self.restore_token_budget
        ):
            self.deferred_restore = True
            if self.cache_manager.is_hybrid:
                self.cache_manager.prefix_cache.counts["kv_restore_defer"] += 1
            return None
        estimated_size = (
            self._kv_reservation_size(
                req.input_len + req.output_len + self.token_headroom, cached_len
            )
            + host_tokens
        )

        if estimated_size + self.reserved_size > self.cache_manager.available_size:
            stats.note_refusal("kv", req.uid)
            return None
        self.cache_manager.lock(handle)
        if estimated_size + self.reserved_size > self.cache_manager.available_size:
            stats.note_refusal("kv", req.uid)
            return self.cache_manager.unlock(handle)

        # Second currency (hybrid GDN): reserve 1 live + 2 ping-pong state slots; evict tree
        # snapshots if the pool is short, fail admission if still short (mirrors the KV gate).
        if self.cache_manager.is_hybrid:
            pool = self.cache_manager.linear_state_pool
            if pool.num_free_slots < 3:
                self.cache_manager.ensure_mamba_slots(3)
            if pool.num_free_slots < 3:
                stats.note_refusal("gdn", req.uid)
                return self.cache_manager.unlock(handle)

        # Third currency (SWA): refuse admission unless the swa pool can seat this request's first
        # chunk / one window (the per-chunk charge is in _add_one_req; the reclaim -- radix
        # evict_swa -- happens in allocate_paged, so no ensure here; swa_available_size already
        # folds the evictable tree). For naive (no tree) this can only refuse, which is correct.
        if self.cache_manager.swa_paged:
            ps = self.cache_manager.page_size
            # swa is charged per WHOLE page (allocate_paged -> alloc_swa), so the seat check is
            # in page units too; identical at page_size==1.
            need_swa = (
                div_ceil(
                    min(max(extend_len, 1), self.cache_manager.sliding_window_size) + 1,
                    ps,
                )
                * ps
            )
            if self.cache_manager.swa_available_size - self.reserved_swa < need_swa:
                stats.note_refusal("swa", req.uid)
                return self.cache_manager.unlock(handle)

        # past the last refusal: only try_add_one's undo has to reverse it
        handle, kv_restore = self.cache_manager.restore_host_kv(handle)
        table_idx = self.table_manager.allocate()
        self.cache_manager.note_admission(req, handle)
        req.snapshot_ends, req.snapshot_pin = self.cache_manager.snapshot_plan(
            req, handle
        )
        if cached_len > 0:  # NOTE: set the cached part
            device_ids = self.table_manager.token_pool[table_idx][:cached_len]
            device_ids.copy_(
                _maybe_pinned(req.input_ids[:cached_len]), non_blocking=True
            )
            # Write the matched indices into the TAIL of the page_entry: a cache may return
            # fewer matched indices than cached_len, in which case only the trailing n slots are
            # known-live. Today both the generic radix and the SWA radix match a prefix whose
            # full-loc row is entirely live (n == cached_len), so the tail IS the whole prefix.
            # (DSV4 reads this table too: its pool's full_loc_map is attached to it.)
            matched = handle.get_matched_indices()
            n = int(matched.numel())
            self.table_manager.page_table[table_idx][cached_len - n : cached_len].copy_(
                matched
            )

        linear_slot_idx = ping_pong = None
        if self.cache_manager.is_hybrid:
            pool = self.cache_manager.linear_state_pool
            linear_slot_idx = pool.alloc(1)[0]
            ping_pong = tuple(pool.alloc(2))

        # a device snapshot wins; else the host copy (--mamba-host-slots), locked with the handle
        restore_host = mr.mamba_host if mr.mamba_value is None else None
        if restore_host is not None:
            self.cache_manager.prefix_cache.counts["host_hit"] += 1  # KVSTATS only
        return (
            handle,
            table_idx,
            linear_slot_idx,
            ping_pong,
            mr.mamba_value,
            restore_host,
            kv_restore,
        )

    def _add_one_req(
        self,
        pending_req: PendingReq,
        cache_handle: BaseCacheHandle,
        table_idx: int,
        cached_len: int,
        linear_slot_idx: int | None = None,
        ping_pong: tuple | None = None,
        next_track_idx: int = 0,
        restore_src: int | None = None,
        swa_evicted_seqlen: int = 0,
        last_track_seqlen: int | None = None,
        restore_host: int | None = None,
        kv_restore=None,
        state_live: tuple = (),
    ) -> Req | None:
        remain_len = pending_req.input_len - cached_len
        chunk_size = min(self.token_budget, remain_len)
        if 0 < remain_len - chunk_size <= self.tail_tokens:
            # a forward of its own for the rest costs about a whole eager pass; the budget left is <= 0 after this, so
            # the pass holds at most tail_tokens past it (SchedulerConfig.max_forward_len counts them)
            chunk_size = remain_len
        if self.cache_manager.swa_paged:
            # Cap this chunk by the swa the pool can back this pass. swa is allocated per token in
            # allocate_paged, and token_budget (max_extend_tokens, default 8192) won't chunk a
            # shorter prompt -- so this cap is what forces a prompt whose swa footprint exceeds the
            # pool to chunk. Credit the slots THIS request's own extend-free (in _prepare_batch,
            # which runs AFTER this sizing) will release this batch, else a continuation sees a
            # drained pool and stalls at chunk_size 0.
            cm = self.cache_manager
            window, ps = cm.sliding_window_size, cm.page_size
            floor = cache_handle.cached_len
            new_evicted = align_down(cached_len - window - ps, ps)
            self_reclaim = max(0, new_evicted - max(swa_evicted_seqlen, floor))
            swa_budget = cm.swa_available_size + self_reclaim - self.reserved_swa
            # swa is charged per WHOLE page: cap the chunk so its PAGE-SPAN cost fits the budget
            # (the extend [cached_len, cached_len+chunk) pulls div_ceil(end,ps)-div_ceil(start,ps)
            # fresh pages -- the partial head page was charged by the previous chunk), and reserve
            # that cost, not the raw token count. Degenerates to the token math at page_size==1.
            max_end = (div_ceil(cached_len, ps) + max(swa_budget, 0) // ps) * ps
            chunk_size = min(chunk_size, max(max_end - cached_len, 0))
            # A continuation resumes the compressor carry at its boundary, which must be
            # page-aligned; the token_budget leftover (unlike max_end) is not. Align the end
            # down when the chunk mints a continuation; no whole page -> retry next pass.
            # 0 <: a chunk the swa cap collapsed to 0 must NOT bail (undersized pool --
            # bailing would livelock; the floor tests pin the loud failure).
            if 0 < chunk_size < remain_len:
                aligned = align_down(cached_len + chunk_size, ps) - cached_len
                if aligned <= 0:
                    return None
                chunk_size = aligned
        align = self.cache_manager.prefill_chunk_align
        if align > 1 and 0 < chunk_size < remain_len:
            # An unaligned chunk end is correct, it just loses this prompt's snapshot boundaries --
            # so keep it when the leftover budget cannot fill one whole unit instead of stalling
            # the request until it gets a bigger turn.
            aligned = align_down(cached_len + chunk_size, align) - cached_len
            chunk_size = aligned if aligned > 0 else chunk_size
        if self.cache_manager.structural:
            from freetoken.kernel.fla.chunk import CHUNK_SIZE

            # end the chunk at the next snapshot point's chunk end
            ends = pending_req.snapshot_ends
            cut = next(
                (
                    e
                    for e in ends
                    if cached_len + CHUNK_SIZE < e < cached_len + chunk_size
                ),
                None,
            )
            if cut is not None:
                chunk_size = cut - cached_len
            elif (
                0 < remain_len - chunk_size <= CHUNK_SIZE < chunk_size
                and cached_len + chunk_size not in ends
            ):
                # a final chunk of 64 tokens or less cannot track: leave it 65-128, so the prompt-end
                # snapshot is the deepest x64 boundary (the cut above can shift a prompt's chunk grid)
                chunk_size -= CHUNK_SIZE
        if self.keep_images_whole and pending_req.mm_items and chunk_size < remain_len:
            # a cut image would attend within only the part already in the cache: end the chunk before it, decided last because the caps above only move the end earlier and would undo it
            unit = math.lcm(
                self.cache_manager.page_size if self.cache_manager.swa_paged else 1,
                max(1, align),
            )
            end = mm_chunk_end(
                pending_req.mm_items, cached_len, cached_len + chunk_size, unit
            )
            cut = next(
                (
                    hi
                    for item in pending_req.mm_items
                    for lo, hi in item.offsets
                    if lo < end < hi
                ),
                None,
            )
            if (
                cut is not None
                and self.token_budget < self.pass_budget
                and cut - cached_len <= self.pass_budget
            ):
                # other requests took part of this pass; a pass of its own holds the image whole
                return None
            chunk_size = end - cached_len
        if self.cache_manager.swa_paged:
            ps = self.cache_manager.page_size
            self.reserved_swa += (
                div_ceil(cached_len + chunk_size, ps) - div_ceil(cached_len, ps)
            ) * ps
        is_chunked = chunk_size < remain_len
        CLS = ChunkedReq if is_chunked else Req
        self.token_budget -= chunk_size
        # CacheManager allocates each request independently in whole pages. Reserve the same
        # page span here; charging raw tokens can admit several short requests against one page
        # even though allocate_paged() needs a separate page for each request.
        self.reserved_size += self._kv_reservation_size(
            pending_req.input_len + pending_req.output_len + self.token_headroom,
            cached_len,
        )
        # NOTE: update the tokens ids only; new pages will be allocated in the scheduler
        _slice = slice(cached_len, cached_len + chunk_size)
        device_ids = self.table_manager.token_pool[table_idx, _slice]
        device_ids.copy_(
            _maybe_pinned(pending_req.input_ids[_slice]), non_blocking=True
        )
        req = CLS(
            input_ids=pending_req.input_ids[: cached_len + chunk_size],
            table_idx=table_idx,
            cached_len=cached_len,
            output_len=pending_req.output_len,
            uid=pending_req.uid,
            cache_handle=cache_handle,
            sampling_params=pending_req.sampling_params,
            prompt_len=pending_req.input_len,
        )
        req.mm_items = pending_req.mm_items
        req.mrope_positions_full = pending_req.mrope_positions_full
        req.mrope_delta = pending_req.mrope_delta
        # one ReqStats across all chunk Reqs of the request: the stamps the scheduler
        # takes on the final chunk's Req must survive the intermediate ones
        req.stats = pending_req.stats
        # Hybrid GDN per-request state slots (None for non-hybrid). On a fresh admit these are
        # freshly allocated; on a chunked continuation they are inherited from the prior chunk.
        req.linear_slot_idx = linear_slot_idx
        req.mamba_ping_pong = ping_pong
        req.mamba_next_track_idx = next_track_idx
        # A short continuation cannot make a new snapshot; retain the pending one
        # together with its ping-pong cursor until the final prefill commit.
        req.mamba_last_track_seqlen = last_track_seqlen
        if self.cache_manager.structural:
            from freetoken.kernel.fla.chunk import CHUNK_SIZE

            # track only at a snapshot point, at the prompt end, or in the last chunk that can
            # track when the final one is too short to (as "chunk" donates today)
            end, left = cached_len + chunk_size, remain_len - chunk_size
            req.gdn_track = (
                left == 0 or left <= CHUNK_SIZE or end in pending_req.snapshot_ends
            )
            req.snapshot_pin = pending_req.snapshot_pin
        req.mamba_restore_src = restore_src
        req.mamba_restore_host = restore_host
        req.kv_restore = kv_restore
        req.swa_evicted_seqlen = (
            swa_evicted_seqlen  # carry the extend-free watermark across chunks
        )
        req.state_live = state_live  # and the window-state rows the next chunk reads
        return req

    def try_add_one(self, pending_req: PendingReq) -> Req | None:
        if self.token_budget <= 0:
            return None

        if chunked_req := pending_req.chunked_req:
            chunked_req.next_chunk = self._add_one_req(
                pending_req=pending_req,
                cache_handle=chunked_req.cache_handle,
                table_idx=chunked_req.table_idx,
                cached_len=chunked_req.cached_len,
                linear_slot_idx=chunked_req.linear_slot_idx,
                ping_pong=chunked_req.mamba_ping_pong,
                next_track_idx=chunked_req.mamba_next_track_idx,
                last_track_seqlen=chunked_req.mamba_last_track_seqlen,
                restore_src=None,  # continuation chunk already has live state
                swa_evicted_seqlen=chunked_req.swa_evicted_seqlen,  # extend-free watermark so far
                state_live=chunked_req.state_live,
            )
            return chunked_req.next_chunk

        if resource := self._try_allocate_one(pending_req):
            (
                cache_handle,
                table_idx,
                linear_slot_idx,
                ping_pong,
                restore_src,
                restore_host,
                kv_restore,
            ) = resource
            req = self._add_one_req(
                pending_req=pending_req,
                cache_handle=cache_handle,
                table_idx=table_idx,
                cached_len=cache_handle.cached_len,
                linear_slot_idx=linear_slot_idx,
                ping_pong=ping_pong,
                next_track_idx=0,
                restore_src=restore_src,
                restore_host=restore_host,
                kv_restore=kv_restore,
            )
            if req is None:
                # no aligned chunk this pass: undo the admission (a continuation keeps its
                # resources -- they belong to the prior chunk's Req)
                if kv_restore is not None:
                    self.cache_manager.undo_host_kv(kv_restore)
                self.cache_manager.unlock(cache_handle)
                self.table_manager.free(table_idx)
                if linear_slot_idx is not None:
                    self.cache_manager.linear_state_pool.free(
                        [linear_slot_idx, *ping_pong]
                    )
            elif kv_restore is not None:
                self.restored_tokens += (
                    len(kv_restore.host_pages) * self.cache_manager.page_size
                )
            return req

        return None


@dataclass
class PrefillManager:
    cache_manager: CacheManager
    table_manager: TableManager
    decode_manager: DecodeManager
    encoder_cache: EncoderCache | None = None
    keep_images_whole: bool = False
    token_headroom: int = 0
    # PrefillAdder.tail_tokens, set by the scheduler
    tail_tokens: int = 0
    # a logprob read prefills in a pass of its own (see PrefillAdder for the cache side)
    isolate_logprob_reads: bool = False
    kv_host_restore_tokens: int = 131072
    max_priority_bypass: int = 4
    pending_list: list[PendingReq] = field(default_factory=list)
    _priority_bypass_streak: int = field(default=0, init=False, repr=False)

    @staticmethod
    def _is_priority_probe(pending_req: PendingReq) -> bool:
        """Short single-token logprob/decision probes (e.g. /v1/decisions) eligible for
        bounded FIFO bypass ahead of active multi-chunk or long prefills."""
        sp = pending_req.sampling_params
        return (
            pending_req.chunked_req is None
            and pending_req.input_len <= 2048
            and sp.max_tokens == 1
            and sp.logprob_token_ids is not None
        )

    def _maybe_promote_priority_probe(self) -> bool:
        """Promote the earliest waiting short decision probe ahead of a long/chunked head,
        bounded by ``max_priority_bypass`` so long prompts never starve. Returns True if promoted."""
        if (
            self.max_priority_bypass <= 0
            or len(self.pending_list) < 2
            or self._priority_bypass_streak >= self.max_priority_bypass
        ):
            return False
        head = self.pending_list[0]
        if self._is_priority_probe(head):
            return False
        head_is_heavy = head.chunked_req is not None or head.input_len > 2048
        if not head_is_heavy:
            return False
        for i in range(1, len(self.pending_list)):
            if self._is_priority_probe(self.pending_list[i]):
                probe = self.pending_list.pop(i)
                self.pending_list.insert(0, probe)
                return True
        return False

    def add_one_req(self, req: UserMsg) -> None:
        stats = ReqStats(enqueued_at=time.perf_counter())
        self.pending_list.append(
            PendingReq(
                req.uid,
                req.input_ids,
                req.sampling_params,
                mm_items=req.mm_items,
                mrope_positions_full=req.mrope_positions,
                mrope_delta=req.mrope_delta,
                stats=stats,
            )
        )

    def schedule_next_batch(self, prefill_budget: int) -> Batch | None:
        if len(self.pending_list) == 0:
            return None
        promoted_probe = self._maybe_promote_priority_probe()

        # estimated offset due to in-flight decode
        restore_budget = (
            self.kv_host_restore_tokens if self.decode_manager.runnable else 0
        )
        adder = PrefillAdder(
            token_budget=prefill_budget,
            reserved_size=self.decode_manager.inflight_tokens,
            cache_manager=self.cache_manager,
            table_manager=self.table_manager,
            encoder_cache=self.encoder_cache,
            keep_images_whole=self.keep_images_whole,
            token_headroom=self.token_headroom,
            tail_tokens=self.tail_tokens,
            isolate_logprob_reads=self.isolate_logprob_reads,
            restore_token_budget=restore_budget,
        )
        reqs: list[Req] = []
        chunked_list: list[PendingReq] = []
        prompt_admissions: list[tuple[int, int, int]] = []
        # Snapshot here, before the forward's complete_one() advances cached_len: the tokens
        # forwarded this batch (extend_len) and the prefix-cache hit. SGLang counts the hit
        # once at admission, so continuation chunks (already-chunked reqs) contribute 0.
        log_new_tokens = 0
        log_cached_tokens = 0
        deferred_list: list[PendingReq] = []
        for idx, pending_req in enumerate(self.pending_list):
            is_continuation = pending_req.chunked_req is not None
            read = pending_req.sampling_params.isolated(self.isolate_logprob_reads)
            if read and reqs:
                deferred_list.extend(self.pending_list[idx:])
                break  # a read never shares a pass
            if req := adder.try_add_one(pending_req):
                pending_req.chunked_req = None
                if isinstance(req, ChunkedReq):
                    pending_req.chunked_req = req
                    chunked_list.append(pending_req)
                reqs.append(req)
                if not is_continuation:
                    # Record the COMPLETE prompt length and the prefix-cache hit on the
                    # first chunk. The scheduler publishes them only after _prepare_batch
                    # succeeds; continuation chunks must never publish them again.
                    prompt_admissions.append(
                        (req.uid, pending_req.input_len, req.cache_handle.cached_len)
                    )
                    # The first prefill chunk is launching: queue time ends here and the
                    # prompt span starts (ReqStats carries both to the final chunk's Req).
                    pending_req.stats.first_chunk_at = time.perf_counter()
                    pending_req.stats.cache_n = req.cache_handle.cached_len
                    pending_req.stats.prompt_n = (
                        pending_req.input_len - req.cache_handle.cached_len
                    )
                    if pending_req.mm_items and self.encoder_cache is not None:
                        # claim the rows every chunk of this request will gather; the entry outlives the chunks
                        for item in pending_req.mm_items:
                            self.encoder_cache.register(
                                item.hash,
                                req.uid,
                                mm_rows_after(item, req.cache_handle.cached_len),
                            )
                log_new_tokens += req.extend_len
                if not is_continuation:
                    log_cached_tokens += req.cache_handle.cached_len
                if read:
                    deferred_list.extend(self.pending_list[idx + 1 :])
                    break  # nobody joins a read's pass
            elif not is_continuation and not read and adder.deferred_restore:
                # Host-KV restore budget for this pass is full, so keep this request queued
                # in order while allowing zero-restore requests behind it to share the pass.
                deferred_list.append(pending_req)
                continue
            else:
                deferred_list.extend(self.pending_list[idx:])
                break  # We cannot add more requests
        if len(reqs) == 0:
            return None
        if promoted_probe:
            self._priority_bypass_streak += 1
        else:
            self._priority_bypass_streak = 0
        self.pending_list = chunked_list + deferred_list
        batch = Batch(reqs=reqs, phase="prefill")
        batch.log_new_tokens = log_new_tokens
        batch.log_cached_tokens = log_cached_tokens
        batch.prompt_admissions = prompt_admissions
        return batch

    def abort_req(self, uid: int) -> Req | None:
        for i, req in enumerate(self.pending_list):
            if req.uid == uid:
                self.pending_list.pop(i)
                return req.chunked_req
        return None

    @property
    def runnable(self) -> bool:
        return len(self.pending_list) > 0
