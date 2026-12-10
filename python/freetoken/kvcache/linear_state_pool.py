from __future__ import annotations

import math

import torch

from freetoken.distributed import get_tp_info
from freetoken.models.config import (
    LinearGatedDeltaGroupConfig,
    SlotStateSpec,
    SlotVerify,
)
from freetoken.utils import div_even


def _linear_local_dims(
    group: LinearGatedDeltaGroupConfig, tp_size: int
) -> tuple[int, int, int, int]:
    """TP-local ``(n_layers, conv_dim, v_heads, k_heads)`` for the GDN state tensors -- the single
    source of the sharding math shared by the pool allocation and the byte estimate."""
    local_k_heads = div_even(group.num_key_heads, tp_size, allow_replicate=True)
    local_v_heads = div_even(group.num_value_heads, tp_size, allow_replicate=True)
    local_conv_dim = (
        2 * local_k_heads * group.key_head_dim + local_v_heads * group.value_head_dim
    )
    return len(group.layer_ids), local_conv_dim, local_v_heads, local_k_heads


class LinearStatePool:
    """Per-request recurrent state (conv + SSM) for GatedDeltaNet layers.

    Indexed by ``Req.table_idx`` (0..max_running_req), the same per-request slot the
    page table uses, so the scheduler's existing admit/free of ``table_idx`` covers the
    state's lifetime. One fixed slot per running request; no paging, no eviction.

    A model (``ModelConfig.slot_states``) or a proposer (``Proposer.slot_states``) can declare
    extra per-request tensors on the same slots; the pool gets both as ``EngineConfig.slot_states``
    (see ``SlotStateSpec``). ``copy_from``, ``reset`` and ``rebuild`` cover them with the GDN state; their owner writes their prefill track snapshot. They are read back through ``slot_state(name, layer_id)``.
    Consumers must re-read them each forward: ``rebuild`` replaces the tensors.
    """

    def __init__(
        self,
        group: LinearGatedDeltaGroupConfig,
        num_slots: int,
        dtype: torch.dtype,
        device: torch.device,
        tp_size: int | None = None,
        slot_states: tuple[SlotStateSpec, ...] = (),
        host_slots: int = 0,
        engine_stream: torch.cuda.Stream | None = None,
        ssm_dtype: torch.dtype = torch.float32,
    ) -> None:
        if tp_size is None:
            tp_size = get_tp_info().size

        self._group = group
        self._num_slots = num_slots
        self._device = device
        self._conv_dtype = dtype

        n_layers, local_conv_dim, local_v_heads, self._local_k_heads = (
            _linear_local_dims(group, tp_size)
        )

        # conv left-context: the last (kernel-1) timesteps of the conv input stream.
        self.conv_states = torch.zeros(
            (n_layers, num_slots, local_conv_dim, group.conv_kernel_dim - 1),
            dtype=dtype,
            device=device,
        )
        self.recurrent_states = torch.zeros(
            (
                n_layers,
                num_slots,
                local_v_heads,
                group.key_head_dim,
                group.value_head_dim,
            ),
            dtype=ssm_dtype,
            device=device,
        )
        self._local_index = {layer_id: i for i, layer_id in enumerate(group.layer_ids)}

        self._slot_specs = tuple(slot_states)
        names = [spec.name for spec in self._slot_specs]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate slot_state names: {names}")
        self._state_layer_index = {
            spec.name: {lid: i for i, lid in enumerate(spec.layer_ids)}
            for spec in self._slot_specs
        }
        self.slot_states: dict[str, torch.Tensor] = self._alloc_slot_states(num_slots)

        # Free-list allocator over slots 1..num_slots-1 (slot 0 reserved as a padding sink,
        # sglang MambaPool convention). Live working slots, ping-pong track slots, and
        # radix-tree-donated snapshots are all drawn from this single free-list, so memory
        # flows between them by demand. Unused by the op harness (which assigns slots by hand).
        self.padding_slot = 0
        # verify batches only read the live state; Engine attaches this when a decode step has more than one row
        self.verify_scratch: LinearVerifyScratch | None = None
        self._verify_handlers: dict[str, SlotVerify] = {}
        self._free_slots: list[int] = list(range(1, num_slots))
        self._alloc_host_bank(host_slots, engine_stream)

    def _slot_tensors(self) -> dict[str, torch.Tensor]:
        """Every tensor a slot holds, ``[layers, num_slots, ...]`` each (re-read: rebuild replaces them)."""
        return {
            "conv": self.conv_states,
            "recurrent": self.recurrent_states,
            **self.slot_states,
        }

    def _alloc_host_bank(
        self, host_slots: int, engine_stream: torch.cuda.Stream | None
    ) -> None:
        """--mamba-host-slots: one pinned host buffer per bank slot, so registration goes in pieces
        of one slot, holding each slot tensor's layer rows (KV host tier design 3.1, 3.7).
        When ``FREETOKEN_GDN_HOST_Q8=1``, ``recurrent_states`` (`fp32`) is stored on host in
        `WHT128-Q8_0` (`int8` + `bf16` scale per 32, `3.765x` smaller)."""
        from freetoken.kernel.triton.gdn_wht_q8 import (
            GROUPS_PER_WHT,
            WHT_DIM,
            can_wht128_q8,
            gdn_host_q8_enabled,
        )

        self._num_host_slots = max(0, int(host_slots))
        self._free_host_slots: list[int] = list(range(self._num_host_slots))
        self._host_views: list[dict[str, torch.Tensor]] = []
        self._host_wht_q8 = bool(
            self._num_host_slots > 0
            and gdn_host_q8_enabled()
            and can_wht128_q8(
                tuple(self.recurrent_states.shape), self.recurrent_states.dtype
            )
        )
        self._pack_staging: tuple[torch.Tensor, torch.Tensor] | None = None
        self._unpack_staging: tuple[torch.Tensor, torch.Tensor] | None = None
        self.host_copies: _HostCopies | None = None
        if not self._num_host_slots:
            return  # no bank: no side stream, and fence_host_copies does nothing
        from freetoken.moe.host_banks import HostBank

        self.host_copies = _HostCopies(self._device, engine_stream)
        layout, offset = {}, 0
        for name, t in self._slot_tensors().items():
            if name == "recurrent" and self._host_wht_q8:
                total_rows = (t.shape[0] * t[0, 0].numel()) // WHT_DIM
                q_shape = (total_rows, WHT_DIM)
                s_shape = (total_rows, GROUPS_PER_WHT)
                q_bytes = total_rows * WHT_DIM
                s_bytes = total_rows * GROUPS_PER_WHT * 2
                layout["recurrent_q"] = (offset, torch.int8, q_shape)
                offset += -(-q_bytes // 16) * 16
                layout["recurrent_s"] = (offset, torch.bfloat16, s_shape)
                offset += -(-s_bytes // 16) * 16
                if self._device.type == "cuda":
                    self._pack_staging = (
                        torch.empty(q_shape, dtype=torch.int8, device=self._device),
                        torch.empty(s_shape, dtype=torch.bfloat16, device=self._device),
                    )
                    self._unpack_staging = (
                        torch.empty(q_shape, dtype=torch.int8, device=self._device),
                        torch.empty(s_shape, dtype=torch.bfloat16, device=self._device),
                    )
                    from freetoken.kernel.triton.gdn_wht_q8 import (
                        pack_slot_wht128_q8,
                        unpack_slot_wht128_q8,
                    )

                    # Pre-compile and verify both WHT128-Q8_0 Triton kernels against the real
                    # pool strides/shapes (using slot 0, the padding sink) so no JIT happens live.
                    pack_slot_wht128_q8(
                        self.recurrent_states,
                        0,
                        self._pack_staging[0],
                        self._pack_staging[1],
                    )
                    unpack_slot_wht128_q8(
                        self._pack_staging[0],
                        self._pack_staging[1],
                        self.recurrent_states,
                        0,
                    )
                    self.recurrent_states[:, 0].zero_()
                continue
            nbytes = t[:, 0].numel() * t.element_size()
            layout[name] = (offset, t.dtype, (t.shape[0], *t.shape[2:]))
            offset += (
                -(-nbytes // 16) * 16
            )  # 16-byte aligned, so each dtype view is legal
        cuda = self._device.type == "cuda"
        for _ in range(self._num_host_slots):
            bank = HostBank((offset,), torch.uint8, backing=None if cuda else "mmap")
            if cuda:
                bank.pin()  # page-locked and device-mapped: the copies are async on the copy engine
            self._host_views.append(
                {
                    name: bank.tensor[
                        o : o
                        + math.prod(shape) * torch.empty((), dtype=dt).element_size()
                    ]
                    .view(dt)
                    .view(shape)
                    for name, (o, dt, shape) in layout.items()
                }
            )

    @property
    def num_host_slots(self) -> int:
        return self._num_host_slots

    @property
    def num_free_host_slots(self) -> int:
        return len(self._free_host_slots)

    def host_bytes_per_slot(self) -> int:
        if not self._host_views:
            return 0
        return sum(t.numel() * t.element_size() for t in self._host_views[0].values())

    def alloc_host(self, n: int = 1) -> list[int]:
        if n > len(self._free_host_slots):
            raise RuntimeError(
                f"GDN host bank exhausted: need {n}, have {len(self._free_host_slots)}"
            )
        return [self._free_host_slots.pop() for _ in range(n)]

    def free_host(self, slots) -> None:
        self._free_host_slots.extend(int(s) for s in slots)

    def reclaim_all_host_slots(self) -> None:
        """Idle-only, as ``reclaim_all_slots``: the caller discards the tree that owned the bank slots."""
        self._free_host_slots = list(range(self._num_host_slots))

    def to_host(self, src: int, dst: int) -> None:
        """Copy device slot ``src`` into bank slot ``dst`` (the caller then frees ``src``). Each layer row
        is contiguous on both sides, so every copy is a plain memcpy and no temporary is made."""
        self.flush_deferred([src])
        if not self._host_wht_q8:
            self.host_copies.to_host(
                [
                    (self._host_views[dst][name][li], t[li, src])
                    for name, t in self._slot_tensors().items()
                    for li in range(t.shape[0])
                ]
            )
            return
        from freetoken.kernel.triton.gdn_wht_q8 import pack_slot_wht128_q8

        pairs = [
            (self._host_views[dst][name][li], t[li, src])
            for name, t in self._slot_tensors().items()
            if name != "recurrent"
            for li in range(t.shape[0])
        ]
        hq = self._host_views[dst]["recurrent_q"]
        hs = self._host_views[dst]["recurrent_s"]
        if self._pack_staging is None:
            pack_slot_wht128_q8(self.recurrent_states, src, hq, hs)
            self.host_copies.to_host(pairs)
            return
        dq, ds = self._pack_staging
        self.host_copies.to_host(
            pairs + [(hq, dq), (hs, ds)],
            pre_fn=lambda: pack_slot_wht128_q8(self.recurrent_states, src, dq, ds),
        )

    def from_host(self, src: int, dst: int) -> None:
        """Copy bank slot ``src`` into device slot ``dst``, on the caller's (engine) stream after ``fence_host_copies``."""
        self.discard_deferred([dst])
        if not self._host_wht_q8:
            self.host_copies.from_host(
                [
                    (t[li, dst], self._host_views[src][name][li])
                    for name, t in self._slot_tensors().items()
                    for li in range(t.shape[0])
                ]
            )
            return
        from freetoken.kernel.triton.gdn_wht_q8 import unpack_slot_wht128_q8

        pairs = [
            (t[li, dst], self._host_views[src][name][li])
            for name, t in self._slot_tensors().items()
            if name != "recurrent"
            for li in range(t.shape[0])
        ]
        hq = self._host_views[src]["recurrent_q"]
        hs = self._host_views[src]["recurrent_s"]
        if self._unpack_staging is None:
            self.host_copies.from_host(pairs)
            unpack_slot_wht128_q8(hq, hs, self.recurrent_states, dst)
            return
        uq, us = self._unpack_staging
        self.host_copies.from_host(pairs + [(uq, hq), (us, hs)])
        unpack_slot_wht128_q8(uq, us, self.recurrent_states, dst)

    def fence_host_copies(self) -> None:
        """Make the caller's stream wait for every ``to_host`` so far. The scheduler calls it on the
        engine stream before each forward, so no slot a demotion freed is written before its copy."""
        if self.host_copies is not None:
            self.host_copies.fence()

    def _alloc_slot_states(self, num_slots: int) -> dict[str, torch.Tensor]:
        return {
            spec.name: torch.full(
                (max(1, len(spec.layer_ids)), num_slots, *spec.shape),
                spec.fill_value,
                dtype=self._state_dtype(spec),
                device=self._device,
            )
            for spec in self._slot_specs
        }

    def _state_dtype(self, spec: SlotStateSpec) -> torch.dtype:
        return spec.dtype if spec.dtype is not None else self._conv_dtype

    def has_slot_state(self, name: str) -> bool:
        return name in self.slot_states

    def slot_state(self, name: str, layer_id: int | None = None) -> torch.Tensor:
        """One declared sibling state, ``[num_slots, *shape]``; ``layer_id`` picks the layer row."""
        t = self.slot_states[name]
        if layer_id is None:
            assert not self._state_layer_index[name], (
                f"slot_state {name!r} is per-layer, pass layer_id"
            )
            return t[0]
        return t[self._state_layer_index[name][layer_id]]

    @property
    def num_free_slots(self) -> int:
        return len(self._free_slots)

    def alloc(self, n: int = 1) -> list[int]:
        """Pop ``n`` free slot ids (LIFO). Raises if the pool is exhausted."""
        if n > len(self._free_slots):
            raise RuntimeError(
                f"LinearStatePool exhausted: need {n}, have {len(self._free_slots)}"
            )
        return [self._free_slots.pop() for _ in range(n)]

    def reclaim_all_slots(self) -> None:
        """Restore the free-list to all non-padding slots. Idle-only: the caller (e.g. a
        CacheManager rebuild that discards the tree owning donated snapshots) must guarantee no
        running request holds a slot, otherwise live state would be handed out twice."""
        self.discard_deferred(None)
        self._free_slots = list(range(1, self._num_slots))

    def rebuild(self, num_slots: int) -> None:
        """Reallocate the conv + recurrent state tensors for ``num_slots`` slots IN PLACE.

        Geometry (layers, conv dim, head dims) and dtypes are taken from the existing
        tensors; only the slot count changes. Object identity is preserved so cached
        references (ctx.linear_state_pool) stay valid. Idle-only and destructive: every
        live/snapshot state is dropped, so the caller must guarantee no running request
        holds a slot and the radix tree owning donated snapshots is discarded too.
        """
        self.discard_deferred(None)
        n_layers, _, local_conv_dim, km1 = self.conv_states.shape
        _, _, local_v_heads, key_head_dim, value_head_dim = self.recurrent_states.shape
        conv_dtype, rec_dtype = self.conv_states.dtype, self.recurrent_states.dtype
        device = self._device
        self.conv_states = None
        self.recurrent_states = None
        self.slot_states = {}
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        self.conv_states = torch.zeros(
            (n_layers, num_slots, local_conv_dim, km1), dtype=conv_dtype, device=device
        )
        self.recurrent_states = torch.zeros(
            (n_layers, num_slots, local_v_heads, key_head_dim, value_head_dim),
            dtype=rec_dtype,
            device=device,
        )
        self.slot_states = self._alloc_slot_states(num_slots)
        self._num_slots = num_slots
        self._free_slots = list(range(1, num_slots))
        if self.verify_scratch is not None:
            self.verify_scratch.on_pool_rebuild(num_slots)
        self.reclaim_all_host_slots()  # the bank keeps its geometry; its tree is discarded too

    def free(self, slots) -> None:
        """Return slot ids to the free-list. Accepts an int, list, or 1-D tensor."""
        if isinstance(slots, torch.Tensor):
            slots = slots.flatten().tolist()
        elif isinstance(slots, int):
            slots = [slots]
        self.discard_deferred(slots)
        self._free_slots.extend(int(s) for s in slots)

    def clear_slots(self, slots) -> None:
        """Zero conv + recurrent state at ``slots`` across all linear layers (fresh sequence)."""
        self.discard_deferred(slots)
        if isinstance(slots, (list, tuple)):
            slots = torch.as_tensor(slots, dtype=torch.long, device=self._device)
        self.conv_states[:, slots] = 0
        self.recurrent_states[:, slots] = 0
        for spec in self._slot_specs:
            self.slot_states[spec.name][:, slots] = spec.fill_value

    def copy_from(self, src: int, dst: int) -> None:
        """Copy a whole-sequence snapshot (conv + recurrent, all layers) from slot ``src`` to
        ``dst``. Used for COW-on-restore (donated snapshot -> fresh live slot)."""
        self.flush_deferred([src])
        self.discard_deferred([dst])
        self.conv_states[:, dst].copy_(self.conv_states[:, src])
        self.recurrent_states[:, dst].copy_(self.recurrent_states[:, src])
        for t in self.slot_states.values():
            t[:, dst].copy_(t[:, src])

    def is_linear_layer(self, layer_id: int) -> bool:
        return layer_id in self._local_index

    def local_index(self, layer_id: int) -> int:
        return self._local_index[layer_id]

    def conv_state(self, layer_id: int, table_idx: int) -> torch.Tensor:
        return self.conv_states[self._local_index[layer_id], table_idx]

    def recurrent_state(self, layer_id: int, table_idx: int) -> torch.Tensor:
        self.flush_deferred([table_idx])
        return self.recurrent_states[self._local_index[layer_id], table_idx]

    def reset(self, table_idx: int) -> None:
        """Zero a slot across all linear layers (new request takes this table_idx)."""
        self.discard_deferred([table_idx])
        self.conv_states[:, table_idx].zero_()
        self.recurrent_states[:, table_idx].zero_()
        for spec in self._slot_specs:
            self.slot_states[spec.name][:, table_idx] = spec.fill_value

    def has_deferred(self) -> bool:
        """True if any slot has a deferred GDN spec-verify commit awaiting replay."""
        return self.verify_scratch is not None and self.verify_scratch.has_pending()

    def flush_deferred(self, slots=None) -> int:
        """Materialize pending deferred GDN commits into ``recurrent_states`` (all slots if ``slots`` is None)."""
        if self.verify_scratch is None or not self.verify_scratch.has_pending():
            return 0
        return self.verify_scratch.flush(self, slots)

    def discard_deferred(self, slots=None) -> int:
        """Drop pending deferred GDN commits without replaying (for slots being freed/reset/overwritten)."""
        if self.verify_scratch is None or not self.verify_scratch.has_pending():
            return 0
        return self.verify_scratch.discard(slots)

    @property
    def num_linear_layers(self) -> int:
        return len(self._local_index)

    @property
    def num_slots(self) -> int:
        return self._num_slots

    @property
    def device(self) -> torch.device:
        return self._device

    def attach_verify_scratch(self, max_bs: int, rows_per_req: int) -> None:
        """Build the scratch for verify batches of up to ``max_bs`` requests with ``rows_per_req`` rows each, and the verify handler of every slot state; build_fla_metadata hands the GDN scratch to the GDN layers."""
        self.verify_scratch = LinearVerifyScratch(self, max_bs, rows_per_req)
        self._verify_handlers = {
            spec.name: spec.verify(
                spec, max_bs, rows_per_req, self._device, self._state_dtype(spec)
            )
            for spec in self._slot_specs
            if spec.verify is not None
        }

    def verify_handler(self, name: str) -> SlotVerify:
        """The verify handler of slot state ``name``, for its owner's verify forward."""
        return self._verify_handlers[name]

    def commit_verify(self, slots: list[int], counts: list[int]) -> None:
        """Advance live slot slots[i] over verify row i's first counts[i] tokens."""
        self.verify_scratch.commit(self, slots, counts)
        if slots and self._verify_handlers:
            index = self.verify_scratch.stage_handler_index(slots, counts)
            for handler in self._verify_handlers.values():
                handler.commit(self, *index)

    def bytes_per_slot(self) -> int:
        """Total state bytes for one request (all linear layers)."""
        per = (
            self.conv_states[:, 0].numel() * self.conv_states.element_size()
            + self.recurrent_states[:, 0].numel() * self.recurrent_states.element_size()
        )
        for t in self.slot_states.values():
            per += t[:, 0].numel() * t.element_size()
        return int(per)


def _normalize_slots(slots) -> list[int]:
    if isinstance(slots, torch.Tensor):
        return [int(s) for s in slots.flatten().tolist()]
    if isinstance(slots, int):
        return [int(slots)]
    return [int(s) for s in slots]


class LinearVerifyScratch:
    """Per-row scratch of a GDN verify: each row's recurrence inputs and conv window, keyed by verify-batch row.

    The verify leaves the live recurrent state untouched and rolls the live conv window as if every row were
    accepted. Under ``FREETOKEN_GDN_DEFERRED_COMMIT=1`` (default), ``commit`` records the accepted
    ``(row, count, bank)`` per slot and folds the replay into the start of the NEXT verify step (1 state
    read + 1 write instead of 2 reads + 1 write, dropping the standalone ``gdn_state_replay`` launch),
    automatically flushing before prefill, plain decode, copy/checkpoint, host demotion, or slot read.
    All host->device commit metadata uses reusable double-buffered pinned staging (zero per-step
    ``pin_memory=True`` allocations).
    """

    def __init__(self, pool: LinearStatePool, max_bs: int, rows_per_req: int) -> None:
        from freetoken.kernel.fla.utils import gdn_deferred_commit_enabled

        num_layers, num_slots, hv, k_dim, v_dim = pool.recurrent_states.shape
        _, _, conv_dim, km1 = pool.conv_states.shape
        hk = pool._local_k_heads
        device = pool.recurrent_states.device
        self._device = device
        self._is_cuda = device.type == "cuda"
        self._max_bs = max(1, int(max_bs))
        self._rows_per_req = int(rows_per_req)
        self._deferred_capable = gdn_deferred_commit_enabled()
        num_banks = 2 if self._deferred_capable else 1
        stash_prefix = (
            (num_layers, num_banks, self._max_bs, rows_per_req)
            if self._deferred_capable
            else (num_layers, self._max_bs, rows_per_req)
        )
        f32 = dict(dtype=torch.float32, device=device)
        self.stash = (
            torch.zeros(*stash_prefix, hk, k_dim, **f32),
            torch.zeros(*stash_prefix, hv, v_dim, **f32),
            torch.zeros(*stash_prefix, hv, **f32),
            torch.zeros(*stash_prefix, hv, **f32),
        )
        self.conv_window = torch.zeros(
            (num_layers, self._max_bs, rows_per_req, conv_dim, km1),
            dtype=pool.conv_states.dtype,
            device=device,
        )

        # Reusable double-buffered pinned host + device staging for commit metadata
        self._meta_cap = self._max_bs
        self._meta_host = [
            torch.empty(3 * self._meta_cap, dtype=torch.int32, pin_memory=self._is_cuda)
            for _ in range(2)
        ]
        self._meta_dev = torch.empty(
            3 * self._meta_cap, dtype=torch.int32, device=device
        )
        self._meta_parity = 0

        self._handler_cap = self._max_bs
        self._handler_host = [
            torch.empty(
                2 * self._handler_cap, dtype=torch.int64, pin_memory=self._is_cuda
            )
            for _ in range(2)
        ]
        self._handler_dev = torch.empty(
            2 * self._handler_cap, dtype=torch.int64, device=device
        )
        self._handler_parity = 0

        # Deferred commit state: slot -> (row, count, bank)
        self._pending: dict[int, tuple[int, int, int]] = {}
        self._write_bank = 0
        self._ctrl_parity = 0
        self._alloc_deferred_ctrl(num_slots)

    def _alloc_deferred_ctrl(self, num_slots: int) -> None:
        if not self._deferred_capable:
            self._ctrl_master = None
            self._ctrl_host = None
            self._ctrl_dev = None
            self.deferred_meta = None
            self.write_bank = None
            return
        ctrl_len = num_slots * 3 + 1
        self._ctrl_master = torch.zeros(ctrl_len, dtype=torch.int32)
        self._ctrl_host = [
            torch.zeros(ctrl_len, dtype=torch.int32, pin_memory=self._is_cuda)
            for _ in range(2)
        ]
        self._ctrl_dev = torch.zeros(ctrl_len, dtype=torch.int32, device=self._device)
        self.deferred_meta = self._ctrl_dev[:-1].view(num_slots, 3)
        self.write_bank = self._ctrl_dev[-1:]

    def on_pool_rebuild(self, num_slots: int) -> None:
        self._pending.clear()
        self._write_bank = 0
        self._alloc_deferred_ctrl(num_slots)

    @property
    def deferred_active(self) -> bool:
        from freetoken.kernel.fla.utils import gdn_deferred_commit_enabled

        return self._deferred_capable and gdn_deferred_commit_enabled()

    def has_pending(self) -> bool:
        return bool(self._pending)

    def _sync_ctrl(self) -> None:
        if (
            self._ctrl_dev is None
            or self._ctrl_host is None
            or self._ctrl_master is None
        ):
            return
        p = self._ctrl_parity
        self._ctrl_parity ^= 1
        self._ctrl_host[p].copy_(self._ctrl_master)
        self._ctrl_dev.copy_(self._ctrl_host[p], non_blocking=self._is_cuda)

    def _ensure_meta_cap(self, n: int) -> None:
        if n <= self._meta_cap:
            return
        cap = max(n, self._meta_cap * 2)
        self._meta_cap = cap
        self._meta_host = [
            torch.empty(3 * cap, dtype=torch.int32, pin_memory=self._is_cuda)
            for _ in range(2)
        ]
        self._meta_dev = torch.empty(3 * cap, dtype=torch.int32, device=self._device)

    def _stage_meta(
        self, rows: list[int], slots: list[int], counts: list[int]
    ) -> torch.Tensor:
        """Stage int32 [3, n] commit metadata via double-buffered pinned host memory."""
        n = len(slots)
        self._ensure_meta_cap(n)
        p = self._meta_parity
        self._meta_parity ^= 1
        host_flat = self._meta_host[p][: 3 * n]
        h_np = host_flat.numpy()
        h_np[0:n] = rows
        h_np[n : 2 * n] = slots
        h_np[2 * n : 3 * n] = counts
        dev_flat = self._meta_dev[: 3 * n]
        dev_flat.copy_(host_flat, non_blocking=self._is_cuda)
        return dev_flat.view(3, n)

    def stage_handler_index(self, slots: list[int], counts: list[int]) -> torch.Tensor:
        """Stage int64 [2, n] verify-handler commit index via double-buffered pinned memory."""
        n = len(slots)
        if n > self._handler_cap:
            cap = max(n, self._handler_cap * 2)
            self._handler_cap = cap
            self._handler_host = [
                torch.empty(2 * cap, dtype=torch.int64, pin_memory=self._is_cuda)
                for _ in range(2)
            ]
            self._handler_dev = torch.empty(
                2 * cap, dtype=torch.int64, device=self._device
            )
        p = self._handler_parity
        self._handler_parity ^= 1
        host_flat = self._handler_host[p][: 2 * n]
        h_np = host_flat.numpy()
        h_np[0:n] = slots
        h_np[n : 2 * n] = counts
        dev_flat = self._handler_dev[: 2 * n]
        dev_flat.copy_(host_flat, non_blocking=self._is_cuda)
        return dev_flat.view(2, n)

    def input_stash(self, li: int) -> tuple:
        if self._deferred_capable and not self.deferred_active:
            return tuple(t[li, self._write_bank] for t in self.stash)
        return tuple(t[li] for t in self.stash)

    def flush(self, pool: LinearStatePool, slots=None) -> int:
        """Replay pending deferred GDN commits into ``pool.recurrent_states``."""
        if not self._pending:
            return 0
        from freetoken.kernel.fla import gdn_state_replay

        if slots is None:
            target = list(self._pending.keys())
        else:
            want = set(_normalize_slots(slots))
            target = [s for s in self._pending if s in want]
        if not target:
            return 0

        by_bank: dict[int, tuple[list[int], list[int], list[int]]] = {}
        ctrl_np = self._ctrl_master.numpy() if self._ctrl_master is not None else None
        for s in target:
            row, cnt, bank = self._pending.pop(s)
            rows_b, slots_b, counts_b = by_bank.setdefault(bank, ([], [], []))
            rows_b.append(row)
            slots_b.append(s)
            counts_b.append(cnt)
            if ctrl_np is not None:
                base = s * 3
                ctrl_np[base] = 0
                ctrl_np[base + 1] = 0
                ctrl_np[base + 2] = 0

        for bank, (rows_b, slots_b, counts_b) in by_bank.items():
            meta = self._stage_meta(rows_b, slots_b, counts_b)
            gdn_state_replay(pool.recurrent_states, self.stash, meta, bank=bank)
        self._sync_ctrl()
        return len(target)

    def discard(self, slots=None) -> int:
        """Clear pending deferred GDN entries without replaying (slot freed/reset/overwritten)."""
        if not self._pending:
            return 0
        if slots is None:
            dropped = len(self._pending)
            self._pending.clear()
            if self._ctrl_master is not None:
                self._ctrl_master[:-1].zero_()
                self._sync_ctrl()
            return dropped
        want = set(_normalize_slots(slots))
        dropped = 0
        ctrl_np = self._ctrl_master.numpy() if self._ctrl_master is not None else None
        for s in want:
            if s in self._pending:
                del self._pending[s]
                dropped += 1
                if ctrl_np is not None:
                    base = s * 3
                    ctrl_np[base] = 0
                    ctrl_np[base + 1] = 0
                    ctrl_np[base + 2] = 0
        if dropped:
            self._sync_ctrl()
        return dropped

    def commit(
        self, pool: LinearStatePool, slots: list[int], counts: list[int]
    ) -> None:
        """Advance live slot slots[i] over row i's first counts[i] verified tokens (count >= 1)."""
        from freetoken.kernel.fla import gdn_state_replay

        if not slots:
            return
        rows = list(range(len(slots)))
        meta = self._stage_meta(rows, slots, counts)
        row_idx, slot_idx, count = meta.long()
        pool.conv_states[:, slot_idx] = self.conv_window[:, row_idx, count - 1]

        if not self.deferred_active:
            if self._pending:
                self.flush(pool)
            bank = self._write_bank if self._deferred_capable else 0
            gdn_state_replay(pool.recurrent_states, self.stash, meta, bank=bank)
            return

        # Deferred commit: the verify forward that just finished wrote to cur_bank and
        # already replayed any prior pending commit for every slot in `slots`. Flush any
        # pending slot NOT in `slots` before cur_bank's opposite bank is reused next step.
        cur_bank = self._write_bank
        slot_set = set(slots)
        missed = [s for s in self._pending if s not in slot_set]
        if missed:
            self.flush(pool, missed)

        assert self._ctrl_master is not None
        ctrl_np = self._ctrl_master.numpy()
        for row_i, s, c in zip(rows, slots, counts):
            s_i = int(s)
            c_i = int(c)
            if s_i <= 0 or c_i <= 0:
                self._pending.pop(s_i, None)
                if s_i > 0:
                    base = s_i * 3
                    ctrl_np[base] = 0
                    ctrl_np[base + 1] = 0
                    ctrl_np[base + 2] = 0
                continue
            self._pending[s_i] = (row_i, c_i, cur_bank)
            base = s_i * 3
            ctrl_np[base] = row_i
            ctrl_np[base + 1] = c_i
            ctrl_np[base + 2] = cur_bank

        self._write_bank = 1 - cur_bank
        ctrl_np[-1] = self._write_bank
        self._sync_ctrl()


class _HostCopies:
    """The copies between device slots and the GDN host bank. CUDA: a device->host copy runs on a side
    stream (the copy engine) behind the caller's and the engine stream; ``fence`` makes the caller's
    stream wait for all of them. A host->device copy runs on the caller's stream. CPU: plain copies.
    No decision reads the state of a copy: the copies only order streams."""

    def __init__(
        self, device: torch.device, engine_stream: torch.cuda.Stream | None = None
    ) -> None:
        self.side = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.engine_stream = engine_stream
        self._pending = False

    def to_host(
        self, pairs: list[tuple[torch.Tensor, torch.Tensor]], *, pre_fn=None
    ) -> None:
        if self.side is None:
            if pre_fn is not None:
                pre_fn()
            for dst, src in pairs:
                dst.copy_(src)
            return
        cur = torch.cuda.current_stream()
        self.side.wait_stream(cur)
        if self.engine_stream is not None and self.engine_stream != cur:
            self.side.wait_stream(
                self.engine_stream
            )  # the forwards that wrote the snapshot
        with torch.cuda.stream(self.side):
            if pre_fn is not None:
                pre_fn()
            for dst, src in pairs:
                dst.copy_(src, non_blocking=True)
        self._pending = True

    def from_host(self, pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        for dst, src in pairs:
            dst.copy_(src, non_blocking=self.side is not None)

    def fence(self) -> None:
        if self._pending:
            torch.cuda.current_stream().wait_stream(self.side)
            self._pending = False


# KV host tier design 3.7: the host bank must leave this much MemAvailable
HOST_BANK_MIN_AVAILABLE = 32 * 2**30


def read_mem_available() -> int:
    """``MemAvailable`` of /proc/meminfo, in bytes."""
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("/proc/meminfo has no MemAvailable")


def check_host_bank_memory(
    nbytes: int, mem_available: int | None = None, kv_tier_bytes: int = 0
) -> None:
    """Refuse a GDN host bank of ``nbytes`` plus a KV host tier of ``kv_tier_bytes`` (each the sum over
    the local TP ranks) that would leave less than 32 GiB MemAvailable."""
    available = read_mem_available() if mem_available is None else mem_available
    total = nbytes + kv_tier_bytes
    if available - total < HOST_BANK_MIN_AVAILABLE:
        raise RuntimeError(
            f"--mamba-host-slots ({nbytes / 2**30:.1f} GiB) and --kv-host-tier-gb ({kv_tier_bytes / 2**30:.1f} GiB) "
            f"ask for {total / 2**30:.1f} GiB of pinned host memory with MemAvailable "
            f"{available / 2**30:.1f} GiB: less than {HOST_BANK_MIN_AVAILABLE // 2**30} GiB would remain"
        )


def linear_state_bytes_per_req(
    group: LinearGatedDeltaGroupConfig,
    tp_size: int,
    dtype: torch.dtype,
    slot_states: tuple[SlotStateSpec, ...] = (),
    ssm_dtype: torch.dtype = torch.float32,
) -> int:
    """Linear-state bytes for one request across all linear layers (TP-local), plus any
    declared slot_states."""
    n_layers, local_conv_dim, local_v_heads, _ = _linear_local_dims(group, tp_size)

    conv_elems = local_conv_dim * (group.conv_kernel_dim - 1)
    rec_elems = local_v_heads * group.key_head_dim * group.value_head_dim
    conv_bytes = conv_elems * dtype.itemsize  # conv state in model dtype
    rec_bytes = rec_elems * ssm_dtype.itemsize
    total = n_layers * (conv_bytes + rec_bytes)

    for spec in slot_states:
        item = (spec.dtype if spec.dtype is not None else dtype).itemsize
        total += max(1, len(spec.layer_ids)) * math.prod(spec.shape) * item
    return int(total)


def linear_state_host_bytes_per_req(
    group: LinearGatedDeltaGroupConfig,
    tp_size: int,
    dtype: torch.dtype,
    slot_states: tuple[SlotStateSpec, ...] = (),
    ssm_dtype: torch.dtype = torch.float32,
) -> int:
    """Host-bank bytes for one GDN snapshot slot (uses `WHT128-Q8_0` size when `FREETOKEN_GDN_HOST_Q8=1`)."""
    from freetoken.kernel.triton.gdn_wht_q8 import (
        can_wht128_q8,
        gdn_host_q8_enabled,
        wht128_q8_slot_bytes,
    )

    n_layers, local_conv_dim, local_v_heads, _ = _linear_local_dims(group, tp_size)
    conv_elems = local_conv_dim * (group.conv_kernel_dim - 1)
    rec_elems = local_v_heads * group.key_head_dim * group.value_head_dim
    conv_bytes = n_layers * conv_elems * dtype.itemsize
    rec_dtype = ssm_dtype
    if gdn_host_q8_enabled() and can_wht128_q8(
        (n_layers, local_v_heads, group.key_head_dim, group.value_head_dim), rec_dtype
    ):
        rec_bytes = wht128_q8_slot_bytes(n_layers * rec_elems)
    else:
        rec_bytes = n_layers * rec_elems * rec_dtype.itemsize
    total = conv_bytes + rec_bytes
    for spec in slot_states:
        item = (spec.dtype if spec.dtype is not None else dtype).itemsize
        total += max(1, len(spec.layer_ids)) * math.prod(spec.shape) * item
    return int(total)


__all__ = [
    "LinearStatePool",
    "check_host_bank_memory",
    "linear_state_bytes_per_req",
    "linear_state_host_bytes_per_req",
    "read_mem_available",
]


_GDN_CHUNK_SIZE = 64  # keep in lockstep with kernel/fla/chunk_delta_h.py CHUNK_SIZE


def gdn_prefill_workspace_bytes(config) -> int:
    """Bytes of the GDN chunked-prefill buffers that scale with the extend length.

    ``chunk_gated_delta_rule_fwd_h`` materializes the per-chunk recurrent states for
    the WHOLE extend at once -- ``[NT, H, V, K]`` with ``NT = ceil(extend / 64)`` --
    plus the ``v_new`` value buffer (288 MiB at an 8192-token extend for qwen4_exp).
    This is a lower bound on the GDN prefill peak, not the peak: w/u/A/o and the
    in_proj/conv activations still come out of the ``(1 - memory_ratio)`` headroom.
    0 for non-GDN models."""
    linear_group = config.model_config.linear_attention_group()
    if linear_group is None:
        return 0
    # EngineConfig has no max_extend_tokens (the served config is a SchedulerConfig subclass)
    extent = min(
        getattr(config, "max_forward_len", getattr(config, "max_extend_tokens", 8192)),
        config.max_seq_len,
    )
    tp_size = getattr(getattr(config, "tp_info", None), "size", 1)
    _, _, local_v_heads, _ = _linear_local_dims(linear_group, tp_size)
    nt = -(-extent // _GDN_CHUNK_SIZE)
    states = (
        nt * local_v_heads * linear_group.value_head_dim * linear_group.key_head_dim
    )
    v_new = extent * local_v_heads * linear_group.value_head_dim
    return (states + v_new) * config.dtype.itemsize


def state_pool_bytes(config, num_slots: int | None = None) -> int:
    """Total GDN state-pool bytes at ``num_slots`` PHYSICAL slots (default: the startup
    slot count). The engine adds this to the KV family's fixed cost when budgeting --
    the state pool is a sibling pool, not a KV tier."""
    linear_group = config.model_config.linear_attention_group()
    slot_states = getattr(config, "slot_states", ())
    if linear_group is None:
        if slot_states:
            raise ValueError(
                "slot_states ride the linear-state slots; model has no linear group"
            )
        return 0
    slots = num_slots if num_slots is not None else _linear_pool_num_slots(config)
    per_req = linear_state_bytes_per_req(
        linear_group,
        config.tp_info.size,
        config.dtype,
        slot_states,
        getattr(config, "ssm_state_dtype", torch.float32),
    )
    return per_req * slots + verify_scratch_bytes(
        config, getattr(config, "decode_rows_per_req", 1)
    )


def verify_scratch_bytes(config, rows_per_req: int) -> int:
    """Bytes of the LinearVerifyScratch the engine builds for verify batches of ``rows_per_req`` rows per request (0 when it is 1)."""
    from freetoken.kernel.fla.utils import gdn_deferred_commit_enabled

    group = config.model_config.linear_attention_group()
    if group is None or rows_per_req <= 1:
        return 0
    n_layers, conv_dim, hv, hk = _linear_local_dims(group, config.tp_info.size)
    rows = n_layers * config.max_running_req * rows_per_req
    num_banks = 2 if gdn_deferred_commit_enabled() else 1
    stash = (
        num_banks
        * rows
        * (hk * group.key_head_dim + hv * group.value_head_dim + 2 * hv)
        * 4
    )
    window = rows * conv_dim * (group.conv_kernel_dim - 1) * config.dtype.itemsize
    handlers = sum(
        spec.verify.nbytes(
            spec,
            config.max_running_req,
            rows_per_req,
            spec.dtype if spec.dtype is not None else config.dtype,
        )
        for spec in getattr(config, "slot_states", ())
        if spec.verify is not None
    )
    return stash + window + handlers


def _linear_pool_num_slots(config) -> int:
    """LinearStatePool slot count. Hybrid-radix non-evictable peak is 4 slots per running request
    (1 live + 2 ping-pong + 1 committed snapshot locked through decode), plus a cross-request
    snapshot cache and a padding sink; naive GDN keeps the old (max_running_req + 1)."""
    mr = config.max_running_req
    if config.cache_type != "hybrid_radix":
        return mr + 1  # live + dummy/padding
    ratio = config.linear_state_cache_ratio
    n_cache = max(4, int(ratio * mr))
    return (
        4 * mr + n_cache + 1
    )  # live + 2 ping-pong + locked committed snapshot + cache + padding


def _linear_pool_min_slots(config) -> int:
    """Floor on LinearStatePool slots that still runs: the non-evictable working set with a
    zero snapshot cache. Hybrid-radix needs 4 per running request (1 live + 2 ping-pong + 1
    committed snapshot locked through decode) + the padding sink; naive needs 1 per request +
    padding. Below this, a full max_running_req batch can't get its slots and admission
    deadlocks -- so a runtime rebuild rejects a smaller request."""
    mr = config.max_running_req
    if config.cache_type != "hybrid_radix":
        return mr + 1
    return 4 * mr + 1
