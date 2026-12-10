"""Comprehensive CPU unit tests for opt/gdn-ple-comm optimizations (P0 #7, #10, #11a, #11b, P1 #14).

Covers:
  - All 10 FREETOKEN_* env toggles and defaults
  - P0 #7: Reusable double-buffered pinned commit staging, deferred GDN spec-verify commit
    (bitwise parity vs eager replay, bank switching, auto-flush/discard invariants), SM89 FLA
    autotune toggle, and high-SM TILE_S=16 split heuristics
  - P0 #10 + #11b: Abort-safe PLE prefetch try/finally cleanup, THP sysfs defrag guard,
    O_DIRECT + buffered fallback read_ple_range, 2-in-flight staging, fused PLE decode/verify
    kernel reference parity & T=1..16 consistency, and last-chunk prefill crop before final-layer
    o_proj/MoE (disabled for kld / features / toggle=0)
  - P0 #11a: Live compiled C++ test of gpu_sync_cuda.cpp proving zero cudaEventCreate/Destroy
    during active host-gated flights, deferred destroy drain, explicit-stream 64 KiB pinned
    staging, and FREETOKEN_CUDA_EVENT_POOL=0 toggle
  - P1 #14: PcieAllReduce FP32 single-rounding accumulation, opt-in fused add+RMSNorm RX
    arena simulation & DistributedImpl dispatch, sm_89-only PTX & launch.h checks, and
    T=1 vs T=3..16 verify-window RMSNorm parity (PcieAllReduce + consistent_add_rmsnorm +
    fla layernorm_gated)
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from freetoken.distributed.impl import (
    DistributedImpl,
    PcieSysmemDistributedImpl,
    consistent_add_rmsnorm,
)
from freetoken.env import ENV
from freetoken.kernel.fla.chunk_delta_h import select_chunk_h_bv
from freetoken.kernel.fla.fused_sigmoid_gating_recurrent import (
    _gdn_state_replay_cpu,
    select_gdn_decode_bv,
)
from freetoken.kernel.fla.layernorm_gated import (
    VERIFY_PARITY_MAX_ROWS,
    calc_rows_per_block,
)
from freetoken.kernel.fla.utils import (
    fla_autotune_sm89_enabled,
    gdn_deferred_commit_enabled,
    gdn_high_sm_split_enabled,
)
from freetoken.kernel.pcie_allreduce import (
    DMA_THRESHOLD_BYTES,
    SIGNAL_BANK_FLAGS_BYTE_OFFSET,
    arena_layout,
    init_arena_signals,
    pcie_ar_fp32_acc_enabled,
    pcie_ar_fused_norm_enabled,
    simulate_tp2_arena_all_reduce,
    simulate_tp2_arena_all_reduce_add_rmsnorm,
    simulate_tp2_arena_all_reduce_fp32_to_out,
)
from freetoken.kernel.triton.ple_fused import (
    _ple_fused_conv_state_kernel,
    _ple_fused_gate_norm_kernel,
    can_use_ple_fused,
    ple_fused_decode_verify,
    ple_fused_reference,
)
from freetoken.kvcache.linear_state_pool import LinearStatePool
from freetoken.models.config import LinearGatedDeltaGroupConfig, SlotStateSpec
from freetoken.models.qwen4_exp.config import parse_config
from freetoken.models.qwen4_exp.model import (
    Qwen4ExpModel,
    last_chunk_crop_enabled,
)
from freetoken.models.qwen4_exp.ple import (
    GpuResidentTable,
    PinnedUVATable,
    PLELayer,
    PLEMetadata,
    advise_ple_hugepages,
    ple_fused_enabled,
    ple_thp_enabled,
    read_thp_policy,
    thp_advisable,
)
from freetoken.models.qwen4_exp.ple_disk import (
    open_ple_fd,
    ple_odirect_enabled,
    read_ple_range,
)

from .common import fresh_ctx, hash_constants, parsed_config, toy_hf_config

REPO_ROOT = Path(__file__).resolve().parents[3]


# ==============================================================================
# 0. FREETOKEN_* environment toggles and default values
# ==============================================================================


def test_env_toggles_and_defaults(monkeypatch):
    expected_defaults = {
        "GDN_DEFERRED_COMMIT": True,
        "FLA_AUTOTUNE_SM89": False,
        "GDN_HIGH_SM_SPLIT": True,
        "PLE_FUSED": False,
        "PLE_THP": True,
        "PLE_ODIRECT": True,
        "LAST_CHUNK_CROP": True,
        "CUDA_EVENT_POOL": True,
        "PCIE_AR_FP32_ACC": True,
        "PCIE_AR_FUSED_NORM": False,
    }
    for attr, default in expected_defaults.items():
        env_var = getattr(ENV, attr)
        assert env_var.value is default, f"ENV.{attr} default mismatch"
        monkeypatch.delenv(f"FREETOKEN_{attr}", raising=False)

    # Helpers respect defaults when env vars are unset
    assert gdn_deferred_commit_enabled() is True
    assert fla_autotune_sm89_enabled() is False
    assert gdn_high_sm_split_enabled() is True
    assert ple_fused_enabled() is False
    assert ple_thp_enabled() is True
    assert ple_odirect_enabled() is True
    assert last_chunk_crop_enabled() is True
    assert pcie_ar_fp32_acc_enabled() is True
    assert pcie_ar_fused_norm_enabled() is False

    # Dynamic override ON/OFF
    monkeypatch.setenv("FREETOKEN_GDN_DEFERRED_COMMIT", "0")
    monkeypatch.setenv("FREETOKEN_FLA_AUTOTUNE_SM89", "1")
    monkeypatch.setenv("FREETOKEN_GDN_HIGH_SM_SPLIT", "0")
    monkeypatch.setenv("FREETOKEN_PLE_FUSED", "1")
    monkeypatch.setenv("FREETOKEN_PLE_THP", "0")
    monkeypatch.setenv("FREETOKEN_PLE_ODIRECT", "0")
    monkeypatch.setenv("FREETOKEN_LAST_CHUNK_CROP", "0")
    monkeypatch.setenv("FREETOKEN_PCIE_AR_FP32_ACC", "0")
    monkeypatch.setenv("FREETOKEN_PCIE_AR_FUSED_NORM", "1")

    assert gdn_deferred_commit_enabled() is False
    assert fla_autotune_sm89_enabled() is True
    assert gdn_high_sm_split_enabled() is False
    assert ple_fused_enabled() is True
    assert ple_thp_enabled() is False
    assert ple_odirect_enabled() is False
    assert last_chunk_crop_enabled() is False
    assert pcie_ar_fp32_acc_enabled() is False
    assert pcie_ar_fused_norm_enabled() is True


# ==============================================================================
# 1. P0 #7 — GDN deferred verify commit, pinned staging, SM89 autotune & split
# ==============================================================================


def _make_gdn_pool(
    num_slots: int = 8,
    num_layers: int = 2,
    hk: int = 2,
    hv: int = 4,
    kd: int = 8,
    vd: int = 8,
    host_slots: int = 0,
) -> LinearStatePool:
    grp = LinearGatedDeltaGroupConfig(
        name="linear",
        layer_ids=tuple(range(num_layers)),
        num_key_heads=hk,
        num_value_heads=hv,
        key_head_dim=kd,
        value_head_dim=vd,
        conv_kernel_dim=4,
        output_gate="silu",
    )
    return LinearStatePool(
        group=grp,
        num_slots=num_slots,
        dtype=torch.float32,
        device=torch.device("cpu"),
        tp_size=1,
        slot_states=(SlotStateSpec(name="dummy_slot", shape=(4, 3), layer_ids=(0,)),),
        host_slots=host_slots,
    )


def _fill_verify_step_inputs(
    pool: LinearStatePool,
    slots: list[int],
    seed: int,
    rows_per_req: int,
) -> None:
    """Populate the current verify write bank (and conv window) for ``slots`` deterministically.

    Mirrors what ``fused_sigmoid_gating_delta_rule_update_kernel`` does at verify time:
    first fold any deferred replay into ``recurrent_states`` (when ``deferred_active``),
    then stash the current verify batch's ``(k, v, g, beta)`` into ``write_bank``.
    """
    scratch = pool.verify_scratch
    assert scratch is not None
    gen = torch.Generator().manual_seed(seed)
    n = len(slots)

    # Simulate in-kernel deferred replay at start of verify step when deferred_active
    if scratch.deferred_active and scratch.deferred_meta is not None:
        meta = scratch.deferred_meta
        by_bank: dict[int, tuple[list[int], list[int], list[int]]] = {}
        for s in slots:
            row, cnt, bank = (
                int(meta[s, 0].item()),
                int(meta[s, 1].item()),
                int(meta[s, 2].item()),
            )
            if cnt > 0:
                rb, sb, cb = by_bank.setdefault(bank, ([], [], []))
                rb.append(row)
                sb.append(s)
                cb.append(cnt)
        for bank, (rb, sb, cb) in by_bank.items():
            m = torch.tensor([rb, sb, cb], dtype=torch.int32)
            _gdn_state_replay_cpu(
                pool.recurrent_states,
                scratch.stash,
                m,
                bank=bank,
            )

    ks, vs, gs, bs = scratch.stash
    wb = scratch._write_bank if scratch._deferred_capable else None
    for row_idx in range(n):
        for li in range(pool.num_linear_layers):
            k_val = (
                torch.randn(rows_per_req, ks.shape[-2], ks.shape[-1], generator=gen)
                * 0.2
            )
            v_val = (
                torch.randn(rows_per_req, vs.shape[-2], vs.shape[-1], generator=gen)
                * 0.2
            )
            g_val = -torch.rand(rows_per_req, gs.shape[-1], generator=gen) * 0.5
            b_val = torch.rand(rows_per_req, bs.shape[-1], generator=gen) * 0.5
            if wb is not None:
                ks[li, wb, row_idx].copy_(k_val)
                vs[li, wb, row_idx].copy_(v_val)
                gs[li, wb, row_idx].copy_(g_val)
                bs[li, wb, row_idx].copy_(b_val)
            else:
                ks[li, row_idx].copy_(k_val)
                vs[li, row_idx].copy_(v_val)
                gs[li, row_idx].copy_(g_val)
                bs[li, row_idx].copy_(b_val)
            scratch.conv_window[li, row_idx].normal_(0.0, 0.1, generator=gen)


def test_gdn_reusable_pinned_staging_buffers(monkeypatch):
    monkeypatch.setenv("FREETOKEN_GDN_DEFERRED_COMMIT", "0")
    pool = _make_gdn_pool(num_slots=8)
    pool.attach_verify_scratch(max_bs=4, rows_per_req=4)
    scratch = pool.verify_scratch
    assert scratch is not None

    host0_ptr = scratch._meta_host[0].data_ptr()
    host1_ptr = scratch._meta_host[1].data_ptr()
    dev_ptr = scratch._meta_dev.data_ptr()
    h_host0_ptr = scratch._handler_host[0].data_ptr()
    h_host1_ptr = scratch._handler_host[1].data_ptr()

    # Repeated commits within max_bs reuse exact staging tensors with alternating parity
    for step in range(6):
        expected_parity = step % 2
        assert scratch._meta_parity == expected_parity
        meta_t = scratch._stage_meta([0, 1, 2], [1, 3, 2], [2, 4, 1])
        assert meta_t.shape == (3, 3)
        assert meta_t[0].tolist() == [0, 1, 2]
        assert meta_t[1].tolist() == [1, 3, 2]
        assert meta_t[2].tolist() == [2, 4, 1]
        assert scratch._meta_host[0].data_ptr() == host0_ptr
        assert scratch._meta_host[1].data_ptr() == host1_ptr
        assert scratch._meta_dev.data_ptr() == dev_ptr

        h_idx = scratch.stage_handler_index([1, 3, 2], [2, 4, 1])
        assert h_idx.shape == (2, 3)
        assert h_idx[0].tolist() == [1, 3, 2]
        assert h_idx[1].tolist() == [2, 4, 1]
        assert scratch._handler_host[0].data_ptr() == h_host0_ptr
        assert scratch._handler_host[1].data_ptr() == h_host1_ptr

    # Dynamic growth if a batch exceeds initial max_bs
    meta_big = scratch._stage_meta(
        [0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6], [1, 2, 3, 1, 2, 3]
    )
    assert scratch._meta_cap >= 6
    assert meta_big[0].tolist() == [0, 1, 2, 3, 4, 5]
    assert meta_big[1].tolist() == [1, 2, 3, 4, 5, 6]
    assert meta_big[2].tolist() == [1, 2, 3, 1, 2, 3]


def test_gdn_deferred_commit_matches_eager_bitwise(monkeypatch):
    # Build two identical pools: eager (toggle=0) and deferred (toggle=1)
    monkeypatch.setenv("FREETOKEN_GDN_DEFERRED_COMMIT", "0")
    eager_pool = _make_gdn_pool(num_slots=8)
    eager_pool.attach_verify_scratch(max_bs=4, rows_per_req=5)

    monkeypatch.setenv("FREETOKEN_GDN_DEFERRED_COMMIT", "1")
    def_pool = _make_gdn_pool(num_slots=8)
    def_pool.attach_verify_scratch(max_bs=4, rows_per_req=5)

    torch.manual_seed(42)
    init_r = torch.randn_like(eager_pool.recurrent_states) * 0.1
    init_c = torch.randn_like(eager_pool.conv_states) * 0.1
    eager_pool.recurrent_states.copy_(init_r)
    def_pool.recurrent_states.copy_(init_r)
    eager_pool.conv_states.copy_(init_c)
    def_pool.conv_states.copy_(init_c)

    # Sequence of steps including permutations and a slot skipped for 2 steps
    # (forces automatic bank-reuse flush on the skipped slot).
    schedule = [
        ([1, 2, 3], [3, 5, 1], 101),
        ([3, 1], [4, 2], 102),  # slot 2 skipped while bank toggles
        (
            [1, 4, 3],
            [1, 3, 5],
            103,
        ),  # bank wraps -> slot 2 auto-flushes before overwrite
        ([2, 4, 1], [2, 4, 3], 104),  # slot 2 rejoins cleanly
    ]

    for slots, counts, seed in schedule:
        monkeypatch.setenv("FREETOKEN_GDN_DEFERRED_COMMIT", "0")
        _fill_verify_step_inputs(eager_pool, slots, seed, rows_per_req=5)
        eager_pool.commit_verify(slots, counts)

        monkeypatch.setenv("FREETOKEN_GDN_DEFERRED_COMMIT", "1")
        _fill_verify_step_inputs(def_pool, slots, seed, rows_per_req=5)
        def_pool.commit_verify(slots, counts)

    assert def_pool.has_deferred()
    # Explicit flush materializes final deferred commits
    flushed = def_pool.flush_deferred()
    assert flushed == 3
    assert not def_pool.has_deferred()

    assert torch.equal(def_pool.recurrent_states, eager_pool.recurrent_states)
    assert torch.equal(def_pool.conv_states, eager_pool.conv_states)


def test_gdn_deferred_auto_flush_and_discard_invariants(monkeypatch):
    monkeypatch.setenv("FREETOKEN_GDN_DEFERRED_COMMIT", "0")
    eager_pool = _make_gdn_pool(num_slots=8, host_slots=4)
    eager_pool.attach_verify_scratch(max_bs=4, rows_per_req=4)

    monkeypatch.setenv("FREETOKEN_GDN_DEFERRED_COMMIT", "1")
    def_pool = _make_gdn_pool(num_slots=8, host_slots=4)
    def_pool.attach_verify_scratch(max_bs=4, rows_per_req=4)

    s1, s2, s3, s4 = eager_pool.alloc(4)
    d1, d2, d3, d4 = def_pool.alloc(4)
    assert (s1, s2, s3, s4) == (d1, d2, d3, d4)

    _fill_verify_step_inputs(eager_pool, [s1, s2, s3], seed=7, rows_per_req=4)
    monkeypatch.setenv("FREETOKEN_GDN_DEFERRED_COMMIT", "0")
    eager_pool.commit_verify([s1, s2, s3], [2, 4, 3])

    monkeypatch.setenv("FREETOKEN_GDN_DEFERRED_COMMIT", "1")
    _fill_verify_step_inputs(def_pool, [d1, d2, d3], seed=7, rows_per_req=4)
    def_pool.commit_verify([d1, d2, d3], [2, 4, 3])
    assert def_pool.has_deferred()

    # 1. recurrent_state() flushes ONLY requested slot
    st1 = def_pool.recurrent_state(0, d1)
    assert torch.equal(st1, eager_pool.recurrent_state(0, s1))
    assert def_pool.has_deferred()  # d2 and d3 still pending

    # 2. copy_from(src, dst) flushes src before snapshot and matches eager
    eager_pool.copy_from(s2, s4)
    def_pool.copy_from(d2, d4)
    assert torch.equal(
        def_pool.recurrent_states[:, d4], eager_pool.recurrent_states[:, s4]
    )
    assert torch.equal(def_pool.conv_states[:, d4], eager_pool.conv_states[:, s4])

    # 3. to_host() flushes remaining pending slot d3 before snapshot, and from_host() round-trips bit-exact
    h_eager = eager_pool.alloc_host(1)[0]
    h_def = def_pool.alloc_host(1)[0]
    eager_pool.to_host(s3, h_eager)
    def_pool.to_host(d3, h_def)
    assert not def_pool.has_deferred()
    eager_pool.clear_slots([s4])
    def_pool.clear_slots([d4])
    eager_pool.from_host(h_eager, s4)
    def_pool.from_host(h_def, d4)
    assert torch.equal(
        def_pool.recurrent_states[:, d4], eager_pool.recurrent_states[:, s4]
    )

    # 4. free() / reset() / clear_slots() discard pending commits cleanly
    _fill_verify_step_inputs(def_pool, [d1, d2, d3], seed=9, rows_per_req=4)
    def_pool.commit_verify([d1, d2, d3], [1, 2, 3])
    assert def_pool.has_deferred()
    def_pool.reset(d1)
    def_pool.clear_slots([d2])
    def_pool.free(d3)
    assert not def_pool.has_deferred()


def test_gdn_sm89_autotune_and_high_sm_tile_split(monkeypatch):
    from freetoken.kernel.fla import chunk_o, l2norm

    # Autotuned and baseline kernels exist on both modules
    assert hasattr(l2norm, "l2norm_fwd_kernel_autotuned")
    assert hasattr(l2norm, "l2norm_fwd_kernel1_autotuned")
    assert hasattr(chunk_o, "chunk_fwd_kernel_o_autotuned")

    # High-SM TILE_S=16 (BV=16) split on 142-SM Ada TP=2 halved Hv
    monkeypatch.setenv("FREETOKEN_GDN_HIGH_SM_SPLIT", "1")
    # 142 SMs, TP=2 Qwen3.8 Hv=24 (or Qwen4 Hv=16), N=1, V=128 -> BV=16
    assert select_chunk_h_bv(V=128, N=1, H=24, sm_count=142) == 16
    assert select_chunk_h_bv(V=128, N=1, H=16, sm_count=142) == 16
    assert select_gdn_decode_bv(V=128, N=1, HV=24, sm_count=142) == 16
    assert select_gdn_decode_bv(V=128, N=2, HV=16, sm_count=142) == 16

    # Saturated wide batch keeps default tile (BV=32)
    assert select_chunk_h_bv(V=128, N=16, H=24, sm_count=142) == 32
    assert select_gdn_decode_bv(V=128, N=16, HV=24, sm_count=142) == 32

    # Low-SM GPU (< 80 SMs) keeps default tile (BV=32)
    assert select_chunk_h_bv(V=128, N=1, H=24, sm_count=48) == 32
    assert select_gdn_decode_bv(V=128, N=1, HV=24, sm_count=48) == 32

    # Disabling toggle forces default tile (BV=32)
    monkeypatch.setenv("FREETOKEN_GDN_HIGH_SM_SPLIT", "0")
    assert select_chunk_h_bv(V=128, N=1, H=24, sm_count=142) == 32
    assert select_gdn_decode_bv(V=128, N=1, HV=24, sm_count=142) == 32


# ==============================================================================
# 2. P0 #10 + #11b — PLE abort safety, THP/O_DIRECT, fused decode, last-chunk crop
# ==============================================================================


def test_ple_thp_sysfs_policy_and_defrag_guard(monkeypatch):
    with tempfile.TemporaryDirectory(dir="/var/tmp") as td:
        root = Path(td)

        def _set_policy(enabled: str, defrag: str, shmem: str) -> None:
            (root / "enabled").write_text(enabled + "\n")
            (root / "defrag").write_text(defrag + "\n")
            (root / "shmem_enabled").write_text(shmem + "\n")

        _set_policy(
            "always [madvise] never",
            "always defer [defer+madvise] madvise never",
            "always within_size [advise] never deny force",
        )
        assert read_thp_policy(str(root)) == ("madvise", "defer+madvise", "advise")
        assert thp_advisable(str(root), is_shmem=False) is True
        assert thp_advisable(str(root), is_shmem=True) is True

        # enabled=[never] -> blocked
        _set_policy(
            "always madvise [never]", "always defer [madvise] never", "[advise] never"
        )
        assert thp_advisable(str(root), is_shmem=False) is False

        # defrag=[always] -> blocked (protects against direct-compaction stalls)
        _set_policy(
            "[always] madvise never", "[always] defer madvise never", "[advise] never"
        )
        assert thp_advisable(str(root), is_shmem=False) is False

        # shmem_enabled=[never|deny] -> anon ok, shmem blocked
        _set_policy(
            "[always] madvise never",
            "always defer [madvise] never",
            "always advise [never] deny",
        )
        assert thp_advisable(str(root), is_shmem=False) is True
        assert thp_advisable(str(root), is_shmem=True) is False

        # Toggle off disables advise_ple_hugepages cleanly
        buf = torch.empty(16384, dtype=torch.uint8)
        monkeypatch.setenv("FREETOKEN_PLE_THP", "0")
        assert advise_ple_hugepages(buf, sysfs_root=str(root)) is False


def test_ple_disk_odirect_and_buffered_fallback(monkeypatch):
    with tempfile.TemporaryDirectory(dir="/var/tmp") as td:
        p = Path(td) / "ple_table.bin"
        payload = bytes((i * 131 + 17) % 256 for i in range(65536 + 137))
        p.write_bytes(payload)

        for flag in ("1", "0"):
            monkeypatch.setenv("FREETOKEN_PLE_ODIRECT", flag)
            fd, direct = open_ple_fd(str(p))
            os.close(fd)
            if flag == "0":
                assert direct is False
            for off, length in ((0, 512), (37, 4111), (4096, 8192), (65500, 173)):
                dst = bytearray(length + 16)
                n_read, used_direct = read_ple_range(
                    str(p), off, length, dst, dest_offset=8
                )
                assert n_read == length
                if flag == "0":
                    assert used_direct is False
                assert bytes(dst[8 : 8 + length]) == payload[off : off + length]


def test_ple_fused_reference_parity_and_verify_window_consistency(monkeypatch):
    cfg = parse_config(toy_hf_config())
    args = cfg.qwen4_args

    # Eligibility guard checks (geometry + env toggle)
    monkeypatch.setenv("FREETOKEN_PLE_FUSED", "1")
    assert ple_fused_enabled() is True
    assert can_use_ple_fused(hidden_size=2560, rows=1) is True
    assert can_use_ple_fused(hidden_size=2560, rows=8) is True
    assert can_use_ple_fused(hidden_size=4096, rows=16) is True
    assert can_use_ple_fused(hidden_size=2560, rows=17) is False
    assert can_use_ple_fused(hidden_size=8192, rows=1) is False
    assert can_use_ple_fused(hidden_size=2560, rows=0) is False
    monkeypatch.setenv("FREETOKEN_PLE_FUSED", "0")
    assert ple_fused_enabled() is False

    # Build toy PLELayer and compare unfused forward vs ple_fused_reference on decode & verify
    torch.manual_seed(11)
    layer = PLELayer(cfg, args.ple_layer_ids[0])
    for t in layer.state_dict().values():
        if t.is_floating_point():
            t.normal_(0.0, 0.05)
    mult, sizes, offsets = hash_constants(args)
    layer.ple_embedding.layer_multipliers.copy_(mult)
    layer.ple_embedding.ngram_heads_vocab_sizes.copy_(sizes)
    layer.ple_embedding.ngram_heads_offsets.copy_(offsets)
    total_rows = int(offsets[-1] + sizes[-1])
    table_w = torch.randn(total_rows, args.ngram_head_dim) * 0.05
    layer.ple_embedding.attach_table(GpuResidentTable(table_w, dtype=torch.float32))

    bs = 2
    rows_verify = 4
    hc = args.hc_count
    hidden = cfg.hidden_size
    width = hc * hidden
    dilation = args.ngram_size
    k_size = args.ple_conv_kernel_size
    state_len = (k_size - 1) * dilation

    # 1) Decode (rows=1): unfused PLELayer.forward vs ple_fused_reference
    init_states = torch.randn(4, width, state_len) * 0.1
    slots = torch.tensor([1, 2], dtype=torch.int64)
    R_dec = torch.randn(bs, width) * 0.2
    tokens_dec = torch.tensor([5, 9], dtype=torch.int64)
    ctx_dec = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
    meta_dec = PLEMetadata(
        input_ids=tokens_dec,
        cu_seqlens=torch.tensor([0, 1, 2], dtype=torch.int64),
        seq_lens=(1, 1),
        ngram_context=ctx_dec,
        state_slots=slots,
        fresh_slots=torch.tensor([False, True], dtype=torch.bool),
        is_decode=True,
    )
    batch_dec = SimpleNamespace(is_prefill=False, is_verify=False)

    # Unfused path
    states_unfused = init_states.clone()
    pool_unfused = SimpleNamespace(
        has_slot_state=lambda _n: True,
        slot_state=lambda name, lid=0: states_unfused,
    )
    fresh_ctx(linear_state_pool=pool_unfused)
    emb_out = layer.ple_embedding.forward(meta_dec)
    out_unfused = layer.forward(R_dec, batch_dec, meta=meta_dec)

    # Fused reference path
    states_fused = init_states.clone()
    key_raw = layer.key_proj.forward(emb_out)
    value = layer.value_proj.forward(emb_out)
    out_fused = ple_fused_reference(
        key_raw,
        value,
        R_dec,
        layer.norm_key.weight,
        layer.norm_query.weight,
        layer.norm_conv.weight,
        layer.conv1d.weight,
        states_fused,
        slots,
        hc_count=hc,
        hidden_size=hidden,
        dilation=dilation,
        eps=layer.norm_key.eps,
        is_verify=False,
        fresh_slots=meta_dec.fresh_slots,
    )
    assert torch.allclose(out_fused, out_unfused, atol=1e-6, rtol=1e-5)
    assert torch.allclose(states_fused, states_unfused, atol=1e-6, rtol=1e-5)

    # 2) Verify window parity: verify(rows=4) produces the exact same 4 outputs as
    #    4 sequential T=1 decode steps!
    states_seq = init_states.clone()
    states_ver = init_states.clone()
    R_ver = torch.randn(bs * rows_verify, width) * 0.2
    key_ver = torch.randn(bs * rows_verify, width) * 0.2
    val_ver = torch.randn(bs * rows_verify, hidden) * 0.2

    seq_outs = []
    for t in range(rows_verify):
        idx = torch.tensor([b * rows_verify + t for b in range(bs)], dtype=torch.int64)
        o_t = ple_fused_reference(
            key_ver[idx],
            val_ver[idx],
            R_ver[idx],
            layer.norm_key.weight,
            layer.norm_query.weight,
            layer.norm_conv.weight,
            layer.conv1d.weight,
            states_seq,
            slots,
            hc_count=hc,
            hidden_size=hidden,
            dilation=dilation,
            eps=layer.norm_key.eps,
            is_verify=False,
        )
        seq_outs.append(o_t)
    expected_ver = torch.stack(seq_outs, dim=1).reshape(bs * rows_verify, width)

    ver_hist = torch.zeros(bs, width, state_len + rows_verify)
    actual_ver = ple_fused_reference(
        key_ver,
        val_ver,
        R_ver,
        layer.norm_key.weight,
        layer.norm_query.weight,
        layer.norm_conv.weight,
        layer.conv1d.weight,
        states_ver,
        slots,
        hc_count=hc,
        hidden_size=hidden,
        dilation=dilation,
        eps=layer.norm_key.eps,
        is_verify=True,
        verify_history=ver_hist,
    )
    # Live state untouched during verify, and outputs match sequential T=1 steps
    # (within 1 FP32 ULP on CPU; bit-exact in BF16)
    assert torch.equal(states_ver, init_states)
    assert torch.allclose(actual_ver, expected_ver, atol=1e-6, rtol=1e-6)

    # BF16 T=1 vs T=4 verify parity
    st_seq_bf = init_states.to(torch.bfloat16)
    st_ver_bf = st_seq_bf.clone()
    R_bf, K_bf, V_bf = (
        R_ver.to(torch.bfloat16),
        key_ver.to(torch.bfloat16),
        val_ver.to(torch.bfloat16),
    )
    wk_bf = layer.norm_key.weight.to(torch.bfloat16)
    wq_bf = layer.norm_query.weight.to(torch.bfloat16)
    wc_bf = layer.norm_conv.weight.to(torch.bfloat16)
    cw_bf = layer.conv1d.weight.to(torch.bfloat16)
    bf_seq = []
    for t in range(rows_verify):
        idx = torch.tensor([b * rows_verify + t for b in range(bs)], dtype=torch.int64)
        bf_seq.append(
            ple_fused_reference(
                K_bf[idx],
                V_bf[idx],
                R_bf[idx],
                wk_bf,
                wq_bf,
                wc_bf,
                cw_bf,
                st_seq_bf,
                slots,
                hc_count=hc,
                hidden_size=hidden,
                dilation=dilation,
                eps=layer.norm_key.eps,
                is_verify=False,
            )
        )
    bf_exp = torch.stack(bf_seq, dim=1).reshape(bs * rows_verify, width)
    bf_hist = torch.zeros(bs, width, state_len + rows_verify, dtype=torch.bfloat16)
    bf_act = ple_fused_reference(
        K_bf,
        V_bf,
        R_bf,
        wk_bf,
        wq_bf,
        wc_bf,
        cw_bf,
        st_ver_bf,
        slots,
        hc_count=hc,
        hidden_size=hidden,
        dilation=dilation,
        eps=layer.norm_key.eps,
        is_verify=True,
        verify_history=bf_hist,
    )
    assert torch.equal(bf_act, bf_exp)


def test_ple_fused_triton_sm89_compile():
    """Offline Triton sm_89 compile gate covering both two-stage PLE kernels."""
    import math

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", 89, 32)
    for verify_invariant in (False, True):
        sig1 = {
            "key_raw_ptr": "*bf16",
            "value_ptr": "*bf16",
            "r_ptr": "*bf16",
            "w_key_ptr": "*bf16",
            "w_query_ptr": "*bf16",
            "w_conv_ptr": "*bf16",
            "gated_ptr": "*bf16",
            "xc_ptr": "*bf16",
            "stride_k": "i32",
            "stride_v": "i32",
            "stride_r": "i32",
            "stride_g": "i32",
            "stride_xc": "i32",
        }
        consts1 = {
            "EPS": 1e-6,
            "SQRT_D": float(math.sqrt(64)),
            "D": 64,
            "BLOCK_D": 64,
            "VERIFY_INVARIANT": verify_invariant,
        }
        c1 = triton.compile(
            ASTSource(
                fn=_ple_fused_gate_norm_kernel,
                signature=sig1,
                constexprs=consts1,
            ),
            target=target,
            options={"num_warps": 2, "num_stages": 1},
        )
        assert c1.asm["ptx"]

    for is_verify in (False, True):
        for has_fresh in (False, True):
            sig2 = {
                "gated_ptr": "*bf16",
                "xc_ptr": "*bf16",
                "conv_w_ptr": "*bf16",
                "states_ptr": "*bf16",
                "hist_ptr": "*bf16",
                "state_slots_ptr": "*i64",
                "fresh_slots_ptr": "*i1" if has_fresh else "*i64",
                "out_ptr": "*bf16",
                "stride_g": "i32",
                "stride_xc": "i32",
                "stride_o": "i32",
                "stride_cw_c": "i32",
                "stride_cw_k": "i32",
                "stride_s_slot": "i32",
                "stride_s_c": "i32",
                "stride_s_t": "i32",
                "stride_h_b": "i32",
                "stride_h_c": "i32",
                "stride_h_t": "i32",
            }
            consts2 = {
                "WIDTH": 256,
                "BLOCK_C": 64,
                "K_SIZE": 4,
                "DILATION": 2,
                "STATE_LEN": 6,
                "ROWS": 4 if is_verify else 1,
                "IS_VERIFY": is_verify,
                "HAS_FRESH": has_fresh,
            }
            c2 = triton.compile(
                ASTSource(
                    fn=_ple_fused_conv_state_kernel,
                    signature=sig2,
                    constexprs=consts2,
                ),
                target=target,
                options={"num_warps": 2, "num_stages": 1},
            )
            assert c2.asm["ptx"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("is_verify", [False, True])
@pytest.mark.parametrize("use_fresh", [False, True])
def test_ple_fused_cuda_matches_reference(is_verify: bool, use_fresh: bool):
    """Live CUDA parity check of ple_fused_decode_verify vs ple_fused_reference."""
    torch.manual_seed(23)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    bs = 2
    rows = 4 if is_verify else 1
    hc, hidden, k_size, dilation = 4, 64, 4, 2
    width = hc * hidden
    state_len = (k_size - 1) * dilation

    key_raw = torch.randn(bs * rows, width, device=device, dtype=dtype) * 0.2
    value = torch.randn(bs * rows, hidden, device=device, dtype=dtype) * 0.2
    R = torch.randn(bs * rows, width, device=device, dtype=dtype) * 0.2
    w_key = torch.randn(width, device=device, dtype=dtype) * 0.1
    w_query = torch.randn(width, device=device, dtype=dtype) * 0.1
    w_conv = torch.randn(width, device=device, dtype=dtype) * 0.1
    conv_w = torch.randn(width, 1, k_size, device=device, dtype=dtype) * 0.1
    init_states = torch.randn(4, width, state_len, device=device, dtype=dtype) * 0.1
    slots = torch.tensor([1, 3], device=device, dtype=torch.int64)
    fresh = (
        torch.tensor([False, True], device=device, dtype=torch.bool)
        if use_fresh
        else None
    )

    states_ref = init_states.clone()
    states_tri = init_states.clone()
    hist_ref = (
        torch.zeros(bs, width, state_len + rows, device=device, dtype=dtype)
        if is_verify
        else None
    )
    hist_tri = torch.zeros_like(hist_ref) if hist_ref is not None else None

    out_ref = ple_fused_reference(
        key_raw,
        value,
        R,
        w_key,
        w_query,
        w_conv,
        conv_w,
        states_ref,
        slots,
        hc_count=hc,
        hidden_size=hidden,
        dilation=dilation,
        eps=1e-6,
        is_verify=is_verify,
        verify_history=hist_ref,
        fresh_slots=fresh,
    )
    out_tri = ple_fused_decode_verify(
        key_raw,
        value,
        R,
        w_key,
        w_query,
        w_conv,
        conv_w,
        states_tri,
        slots,
        hc_count=hc,
        hidden_size=hidden,
        dilation=dilation,
        eps=1e-6,
        is_verify=is_verify,
        verify_history=hist_tri,
        fresh_slots=fresh,
    )

    assert torch.allclose(out_tri.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(states_tri.float(), states_ref.float(), atol=2e-2, rtol=2e-2)
    if is_verify:
        assert torch.equal(states_tri, init_states)
        assert hist_tri is not None and hist_ref is not None
        assert torch.allclose(hist_tri.float(), hist_ref.float(), atol=2e-2, rtol=2e-2)


def test_ple_abort_safe_prefetch_cleanup_in_model_forward():
    cfg = parse_config(toy_hf_config())
    model = Qwen4ExpModel(cfg)
    model.embed_tokens.forward = lambda ids: torch.nn.functional.embedding(  # type: ignore[method-assign]
        ids, model.embed_tokens.weight
    )
    assert len(model.ple_layers) == 1
    ple = model.ple_layers[0]
    mult, sizes, offsets = hash_constants(ple.args)
    ple.ple_embedding.layer_multipliers.copy_(mult)
    ple.ple_embedding.ngram_heads_vocab_sizes.copy_(sizes)
    ple.ple_embedding.ngram_heads_offsets.copy_(offsets)
    total_rows = int(offsets[-1] + sizes[-1])
    table = PinnedUVATable(
        torch.zeros(total_rows, ple.args.ngram_head_dim, dtype=torch.bfloat16),
        1.0,
        device=torch.device("cpu"),
    )
    ple.ple_embedding.attach_table(table)

    # Force layer 0 to abort after start_prefetch has populated ple._pending
    started = {"called": False}
    orig_start = ple.start_prefetch

    def _spy_start(batch, meta):
        started["called"] = True
        orig_start(batch, meta)
        assert ple._pending is not None

    ple.start_prefetch = _spy_start  # type: ignore[method-assign]

    def _boom(*_a, **_kw):
        raise RuntimeError("simulated forward abort")

    model.layers.op_list[0].forward = _boom  # type: ignore[method-assign]

    batch = SimpleNamespace(
        is_prefill=True,
        is_decode=False,
        is_verify=False,
        features=None,
        kld=None,
        mm_embeds=None,
        reqs=[],
        size=1,
        attn_metadata=None,
        fla_metadata=None,
        input_ids=torch.tensor([5, 6, 7], dtype=torch.int64),
        padded_reqs=[
            SimpleNamespace(
                cached_len=0,
                extend_len=3,
                input_ids=torch.tensor([5, 6, 7], dtype=torch.int64),
                linear_slot_idx=1,
                table_idx=1,
            )
        ],
    )
    ngram_ctx = torch.zeros(1, 4, ple.args.ngram_size - 1, dtype=torch.int64)
    pool = SimpleNamespace(
        slot_states={"ple_ngram": ngram_ctx},
        has_slot_state=lambda _n: True,
        slot_state=lambda _n, _l=0: ngram_ctx[0],
    )

    fresh_ctx(linear_state_pool=pool)
    with pytest.raises(RuntimeError, match="simulated forward abort"):
        model.forward(batch.input_ids, batch)

    assert started["called"] is True
    assert ple._pending is None
    assert table._pending is None


def test_last_chunk_prefill_crop_matches_full_and_respects_guards(monkeypatch):
    # 2 layers: layer 0 linear, layer 1 QSA attention (no PLE on layer 1)
    cfg = parsed_config(
        num_layers=2,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[],
    )
    torch.manual_seed(17)
    model = Qwen4ExpModel(cfg)
    for t in model.state_dict().values():
        if t.is_floating_point():
            t.normal_(0.0, 0.05)
    model.embed_tokens.forward = lambda ids: torch.nn.functional.embedding(  # type: ignore[method-assign]
        ids, model.embed_tokens.weight
    )

    # Replace layer 0 forward with a lightweight deterministic transform (no CUDA GDN needed)
    def _layer0_fwd(hidden, _batch, _features=None, _pending=None):
        h = hidden * 0.9 + 0.01
        return h, (
            torch.zeros(h.shape[0], cfg.hidden_size),
            torch.ones(h.shape[0], cfg.qwen4_args.hc_count),
        )

    model.layers.op_list[0].forward = _layer0_fwd  # type: ignore[method-assign]

    # Provide CPU-runnable fake QSA backend & track rows reaching final-layer o_proj and mlp
    layer1 = model.layers.op_list[1]
    seen_rows = {"o_proj": [], "mlp": []}
    orig_o_proj = layer1.self_attn.o_proj.forward

    def _spy_o_proj(x):
        seen_rows["o_proj"].append(x.shape[0])
        return orig_o_proj(x)

    def _spy_mlp(x):
        seen_rows["mlp"].append(x.shape[0])
        # Simple deterministic projection matching hidden_size
        return x * 0.5

    layer1.self_attn.o_proj.forward = _spy_o_proj  # type: ignore[method-assign]
    layer1.mlp.forward_parts = _spy_mlp  # type: ignore[method-assign]
    # Also simplify layer1's self_attn indexer/qkv/backend for CPU execution
    layer1.self_attn._side_stream_and_events = lambda _dev: (None, (None, None))  # type: ignore[method-assign]

    class _FakeQSABackend:
        supports_fused_output_gate = False

        def qsa_plan(self, _lid, _batch):
            pass

        def qsa_prepare(self, attn, _index, _lid, _batch):
            total = attn.qkv.shape[0]
            qo_dim = layer1.self_attn._local_qo_dim
            q = attn.qkv[:, :qo_dim]
            gate = torch.linspace(-0.5, 0.5, total * qo_dim).view(total, qo_dim)
            return q, gate

        def qsa_select(self, _lid, _batch):
            return None

        def qsa_attend(self, q, _indices, _lid, _batch):
            return q * 0.25

    last_idx_tensor = torch.tensor([4, 11], dtype=torch.int64)
    attn_meta = SimpleNamespace(get_last_indices=lambda _bs: last_idx_tensor)

    def _make_batch(*, kld=None, features=None):
        return SimpleNamespace(
            is_prefill=True,
            is_verify=False,
            features=features,
            kld=kld,
            mm_embeds=None,
            reqs=[SimpleNamespace(), SimpleNamespace()],
            size=2,
            attn_metadata=attn_meta,
            fla_metadata=None,
        )

    input_ids = torch.arange(1, 13, dtype=torch.int64)
    backend = _FakeQSABackend()

    # 1. Baseline (FREETOKEN_LAST_CHUNK_CROP=0): computes all 12 rows
    monkeypatch.setenv("FREETOKEN_LAST_CHUNK_CROP", "0")
    seen_rows["o_proj"].clear()
    seen_rows["mlp"].clear()
    fresh_ctx(attn_backend=backend)
    out_full = model.forward(input_ids, _make_batch())
    assert seen_rows["o_proj"] == [12]
    assert seen_rows["mlp"] == [12]

    # 2. Cropped (FREETOKEN_LAST_CHUNK_CROP=1): runs o_proj & mlp ONLY on 2 last-token rows
    monkeypatch.setenv("FREETOKEN_LAST_CHUNK_CROP", "1")
    seen_rows["o_proj"].clear()
    seen_rows["mlp"].clear()
    fresh_ctx(attn_backend=backend)
    out_cropped = model.forward(input_ids, _make_batch())
    assert seen_rows["o_proj"] == [2]
    assert seen_rows["mlp"] == [2]
    assert out_cropped.shape == out_full.shape
    assert torch.allclose(
        out_cropped.index_select(0, last_idx_tensor),
        out_full.index_select(0, last_idx_tensor),
        atol=1e-6,
        rtol=1e-6,
    )

    # 3. Guard: kld active disables cropping cleanly
    seen_rows["o_proj"].clear()
    seen_rows["mlp"].clear()
    fresh_ctx(attn_backend=backend)
    out_kld = model.forward(input_ids, _make_batch(kld=object()))
    assert seen_rows["o_proj"] == [12]
    assert seen_rows["mlp"] == [12]
    assert torch.equal(out_kld, out_full)

    # 4. Guard: features active disables cropping cleanly
    feats = SimpleNamespace(
        wanted_layers=(),
        needs_final_hidden=True,
        final_hidden=lambda _h: None,
        layer_output=lambda *_a, **_kw: None,
    )
    seen_rows["o_proj"].clear()
    seen_rows["mlp"].clear()
    fresh_ctx(attn_backend=backend)
    _ = model.forward(input_ids, _make_batch(features=feats))
    assert seen_rows["o_proj"] == [12]
    assert seen_rows["mlp"] == [12]


# ==============================================================================
# 3. P0 #11a — gpu_sync_cuda.cpp live compiled runtime test with mock CUDA API
# ==============================================================================


def test_gpu_sync_cuda_event_pool_and_deferred_destroy_runtime():
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")
    cpp_path = REPO_ROOT / "python/freetoken/kernel/csrc/cpu_moe/gpu_sync_cuda.cpp"
    inc_cpu_moe = cpp_path.parent
    # Find cuda_runtime_api.h from triton or system
    import triton

    triton_cuda_inc = Path(triton.__file__).parent / "backends/nvidia/include"
    if not (triton_cuda_inc / "cuda_runtime_api.h").exists():
        pytest.skip("cuda_runtime_api.h not available for C++ compile test")

    mock_stub = r"""
#include <cuda_runtime_api.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

struct MockStats {
  int create_calls;
  int destroy_calls;
  int create_during_flight;
  int destroy_during_flight;
  int memcpy_async_calls;
  uintptr_t last_memcpy_stream;
  int sync_calls;
};

static MockStats g_stats{};
static std::atomic<uintptr_t> g_next_ev{0x1000};
static int g_next_query_err = 0;

extern "C" {
uint32_t freetoken_cuda_active_host_gated_flights();

void mock_reset() {
  std::memset(&g_stats, 0, sizeof(g_stats));
  g_next_query_err = 0;
}
void mock_set_query_err(int e) { g_next_query_err = e; }
void mock_get_stats(MockStats* out) { *out = g_stats; }

cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned int) {
  g_stats.create_calls++;
  if (freetoken_cuda_active_host_gated_flights() > 0) g_stats.create_during_flight++;
  *ev = reinterpret_cast<cudaEvent_t>(g_next_ev.fetch_add(8));
  return cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t) {
  g_stats.destroy_calls++;
  if (freetoken_cuda_active_host_gated_flights() > 0) g_stats.destroy_during_flight++;
  return cudaSuccess;
}
cudaError_t cudaEventQuery(cudaEvent_t) {
  return static_cast<cudaError_t>(g_next_query_err);
}
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaEventSynchronize(cudaEvent_t) {
  g_stats.sync_calls++;
  return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t) {
  g_stats.sync_calls++;
  return cudaSuccess;
}
cudaError_t cudaGetLastError(void) { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "mock"; }
cudaError_t cudaHostAlloc(void** p, size_t sz, unsigned int) {
  *p = std::malloc(sz);
  return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
cudaError_t cudaHostGetDevicePointer(void** dp, void* hp, unsigned int) {
  *dp = hp;
  return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t s) {
  g_stats.memcpy_async_calls++;
  g_stats.last_memcpy_stream = reinterpret_cast<uintptr_t>(s);
  std::memcpy(dst, src, n);
  return cudaSuccess;
}
}
"""

    with tempfile.TemporaryDirectory(dir="/var/tmp") as td:
        stub_cpp = Path(td) / "mock_cuda.cpp"
        so_path = Path(td) / "test_gpu_sync.so"
        stub_cpp.write_text(mock_stub)
        cmd = [
            gxx,
            "-std=c++20",
            "-shared",
            "-fPIC",
            "-O2",
            "-Wall",
            "-Wextra",
            f"-I{triton_cuda_inc}",
            f"-I{inc_cpu_moe}",
            str(cpp_path),
            str(stub_cpp),
            "-ldl",
            "-o",
            str(so_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"g++ compile failed:\n{res.stderr}"

        # Run assertions inside a clean subprocess so singleton state is isolated
        probe_py = f"""
import ctypes, os
os.environ["FREETOKEN_CUDA_EVENT_POOL"] = "1"
lib = ctypes.CDLL({str(so_path)!r})
class MockStats(ctypes.Structure):
    _fields_ = [
        ("create_calls", ctypes.c_int),
        ("destroy_calls", ctypes.c_int),
        ("create_during_flight", ctypes.c_int),
        ("destroy_during_flight", ctypes.c_int),
        ("memcpy_async_calls", ctypes.c_int),
        ("last_memcpy_stream", ctypes.c_uint64),
        ("sync_calls", ctypes.c_int),
    ]
lib.freetoken_cuda_event_pool_acquire.argtypes = [ctypes.c_int]
lib.freetoken_cuda_event_pool_acquire.restype = ctypes.c_void_p
lib.freetoken_cuda_event_pool_release.argtypes = [ctypes.c_void_p, ctypes.c_int]
lib.freetoken_cuda_small_upload.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
lib.freetoken_cuda_small_upload.restype = ctypes.c_int
lib.freetoken_cuda_small_download.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
lib.freetoken_cuda_small_download.restype = ctypes.c_int
lib.mock_get_stats.argtypes = [ctypes.POINTER(MockStats)]
lib.mock_set_query_err.argtypes = [ctypes.c_int]

assert lib.freetoken_cuda_event_pool_enabled() == 1

# Warm pool outside flight by acquiring & releasing a few events
warm = [lib.freetoken_cuda_event_pool_acquire(0) for _ in range(4)]
for ev in warm:
    lib.freetoken_cuda_event_pool_release(ev, 0)
ev_blk = lib.freetoken_cuda_event_pool_acquire(1)
lib.freetoken_cuda_event_pool_release(ev_blk, 1)

# Pre-warm small staging outside flight
src = (ctypes.c_uint8 * 128)(*range(128))
dst = (ctypes.c_uint8 * 128)()
assert lib.freetoken_cuda_small_upload(0xBEEF, dst, src, 128) == 0
assert bytes(dst) == bytes(src)

lib.mock_reset()

# Begin host-gated cuStreamWaitValue64 flight
lib.freetoken_cuda_host_gated_flight_begin()
assert lib.freetoken_cuda_active_host_gated_flights() == 1

# 1) Normal acquire/release recycles pooled events with ZERO create/destroy
e1 = lib.freetoken_cuda_event_pool_acquire(0)
assert e1 is not None
lib.freetoken_cuda_event_pool_release(e1, 0)

# 2) Explicit-stream small upload uses stream 0xCAFE (never stream 0) and zero create/destroy
dst2 = (ctypes.c_uint8 * 128)()
assert lib.freetoken_cuda_small_upload(0xCAFE, dst2, src, 128) == 0
assert bytes(dst2) == bytes(src)

# 3) Exhaust pool during flight -> returns NULL rather than calling cudaEventCreateWithFlags
drained = []
for _ in range(16):
    ev = lib.freetoken_cuda_event_pool_acquire(0)
    if ev is None:
        break
    drained.append(ev)
assert lib.freetoken_cuda_event_pool_acquire(0) is None

# 4) Release with error status during flight -> defers cudaEventDestroy!
lib.mock_set_query_err(1)  # non-cudaSuccess, non-NotReady
lib.freetoken_cuda_event_pool_release(drained[0], 0)
lib.mock_set_query_err(0)
for ev in drained[1:]:
    lib.freetoken_cuda_event_pool_release(ev, 0)

st = MockStats()
lib.mock_get_stats(ctypes.byref(st))
assert st.create_during_flight == 0, f"create during flight: {{st.create_during_flight}}"
assert st.destroy_during_flight == 0, f"destroy during flight: {{st.destroy_during_flight}}"
assert st.destroy_calls == 0
assert st.last_memcpy_stream == 0xCAFE

# 5) End host-gated flight -> deferred destroy drains safely!
lib.freetoken_cuda_host_gated_flight_end()
assert lib.freetoken_cuda_active_host_gated_flights() == 0
lib.mock_get_stats(ctypes.byref(st))
assert st.destroy_calls == 1
assert st.destroy_during_flight == 0

# 6) Toggle OFF disables pooling and calls create/destroy directly
os.environ["FREETOKEN_CUDA_EVENT_POOL"] = "0"
assert lib.freetoken_cuda_event_pool_enabled() == 0
lib.mock_reset()
ev_raw = lib.freetoken_cuda_event_pool_acquire(0)
lib.freetoken_cuda_event_pool_release(ev_raw, 0)
lib.mock_get_stats(ctypes.byref(st))
assert st.create_calls == 1 and st.destroy_calls == 1
print("OK")
"""
        run_res = subprocess.run(
            ["python3", "-c", probe_py], capture_output=True, text=True
        )
        assert run_res.returncode == 0, (
            f"gpu_sync_cuda runtime probe failed:\nSTDOUT:\n{run_res.stdout}\nSTDERR:\n{run_res.stderr}"
        )


# ==============================================================================
# 4. P1 #14 — PcieAllReduce FP32 single-rounding, fused add+RMSNorm, norm parity
# ==============================================================================


def test_pcie_allreduce_cu_abi_and_sm89_only_ptx():
    cu_src = (
        REPO_ROOT / "python/freetoken/kernel/csrc/src/pcie_allreduce.cu"
    ).read_text()
    assert "#include <freetoken/launch.h>" in cu_src
    assert "static_assert(sizeof(Signal) == 19072" in cu_src
    assert "tp2_pcie_all_reduce_f32_to_low_kernel" in cu_src
    assert "tp2_pcie_all_reduce_add_rmsnorm_kernel" in cu_src
    assert "all_reduce_fp32_to_out" in cu_src
    assert "all_reduce_add_rmsnorm" in cu_src
    # Strictly sm_89 compatible: zero Hopper/Blackwell-only PTX
    for forbidden in (
        "cp.async.bulk",
        "griddepcontrol",
        "tcgen05",
        "mxf8f6f4",
        "m16n8k64",
        "L2::256B",
        "red.relaxed.gpu.global.add.v4",
    ):
        assert forbidden not in cu_src


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
def test_pcie_ar_fp32_single_rounding_reduces_drift_and_matches_ranks(
    out_dtype: torch.dtype,
):
    torch.manual_seed(23)
    cap = 262144
    total, _, _, _, _ = arena_layout(cap)
    arena = bytearray(total)
    init_arena_signals(arena, cap)

    # Tier 1 (< 64 KiB): 4 tokens x 2560 fp32 = 40960 B
    x0 = torch.randn(4, 2560, dtype=torch.float32) * 0.5 + 1.0
    x1 = torch.randn(4, 2560, dtype=torch.float32) * 0.5 - 1.0
    o0, o1, meta1 = simulate_tp2_arena_all_reduce_fp32_to_out(
        arena, cap, x0, x1, out_dtype=out_dtype
    )
    assert meta1["dma_tx"] == 0 and meta1["slot"] == 2
    assert torch.equal(o0, o1)  # Bit-exact across Rank 0 and Rank 1
    assert torch.equal(o0, (x0 + x1).to(out_dtype))

    # Strictly lower L1 error vs FP32 truth than pre-rounded double-rounding AllReduce
    truth = x0 + x1
    double_rounded = (x0.to(out_dtype).float() + x1.to(out_dtype).float()).to(out_dtype)
    err_single = (o0.float() - truth).abs().mean().item()
    err_double = (double_rounded.float() - truth).abs().mean().item()
    assert err_single < err_double

    # Tier 2 (>= 64 KiB): 10 tokens x 2560 fp32 = 102400 B
    y0 = torch.randn(10, 2560, dtype=torch.float32)
    y1 = torch.randn(10, 2560, dtype=torch.float32)
    assert y0.nbytes >= DMA_THRESHOLD_BYTES
    oy0, oy1, meta2 = simulate_tp2_arena_all_reduce_fp32_to_out(
        arena, cap, y0, y1, out_dtype=out_dtype
    )
    assert meta2["dma_tx"] == 1 and meta2["slot"] == 0
    assert torch.equal(oy0, oy1)
    assert torch.equal(oy0, (y0 + y1).to(out_dtype))


@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("gemma", [False, True])
def test_pcie_ar_fused_add_rmsnorm_parity_across_t1_and_verify_windows(
    in_dtype: torch.dtype, gemma: bool
):
    torch.manual_seed(31)
    cap = 262144
    total, sig0, sig1, _, _ = arena_layout(cap)
    arena = bytearray(total)
    init_arena_signals(arena, cap)

    hidden = 2560
    # 16 rows crosses the 64 KiB boundary (16 * 2560 * 2 = 81920 B >= 65536 B)
    x0_all = torch.randn(16, hidden, dtype=in_dtype) * 0.25
    x1_all = torch.randn(16, hidden, dtype=in_dtype) * 0.25
    res_all = torch.randn(16, hidden, dtype=torch.bfloat16) * 0.5
    w = torch.randn(hidden, dtype=torch.bfloat16) * 0.1 + 1.0

    # Compute T=1 decode ground truth row by row
    t1_norms = []
    t1_res = []
    for r in range(16):
        (n0, r0), (n1, r1), meta = simulate_tp2_arena_all_reduce_add_rmsnorm(
            arena,
            cap,
            x0_all[r : r + 1].contiguous(),
            x1_all[r : r + 1].contiguous(),
            res_all[r : r + 1].contiguous(),
            res_all[r : r + 1].contiguous(),
            w,
            eps=1e-6,
            gemma=gemma,
        )
        assert meta["dma_tx"] == 0
        assert torch.equal(n0, n1)
        assert torch.equal(r0, r1)
        t1_norms.append(n0)
        t1_res.append(r0)
    expected_norm = torch.cat(t1_norms, dim=0)
    expected_res = torch.cat(t1_res, dim=0)

    # Interleave a standard all_reduce to confirm shared bank_flags remain synchronized
    a0 = torch.randn(1, hidden, dtype=torch.bfloat16)
    a1 = torch.randn(1, hidden, dtype=torch.bfloat16)
    oa0, oa1, _ = simulate_tp2_arena_all_reduce(arena, cap, a0, a1)
    assert torch.equal(oa0, oa1)
    f0 = struct.unpack_from("<144I", arena, sig0 + SIGNAL_BANK_FLAGS_BYTE_OFFSET)
    f1 = struct.unpack_from("<144I", arena, sig1 + SIGNAL_BANK_FLAGS_BYTE_OFFSET)
    assert len(set(f0)) == 1 and f0 == f1

    # Verify windows T=3, T=8 (Tier 1) and T=16 (Tier 2 >= 64 KiB) match T=1 BIT-FOR-BIT!
    for T in (3, 8, 16):
        (nv0, rv0), (nv1, rv1), meta_v = simulate_tp2_arena_all_reduce_add_rmsnorm(
            arena,
            cap,
            x0_all[:T].contiguous(),
            x1_all[:T].contiguous(),
            res_all[:T].contiguous(),
            res_all[:T].contiguous(),
            w,
            eps=1e-6,
            gemma=gemma,
        )
        assert torch.equal(nv0, nv1)
        assert torch.equal(rv0, rv1)
        assert torch.equal(nv0, expected_norm[:T])
        assert torch.equal(rv0, expected_res[:T])
        if T == 16:
            assert meta_v["dma_tx"] == 1


def test_distributed_impl_fp32_acc_and_fused_norm_dispatch_and_parity(monkeypatch):
    class _MockPcieComm:
        def __init__(self):
            self.ar_calls = 0
            self.fp32_calls = 0
            self.fused_norm_calls = 0

        def all_reduce(self, x: torch.Tensor) -> None:
            self.ar_calls += 1
            x.mul_(2)

        def all_reduce_fp32_to_out(
            self, in_f32: torch.Tensor, out_low: torch.Tensor
        ) -> None:
            self.fp32_calls += 1
            out_low.copy_((in_f32 * 2.0).to(out_low.dtype))

        def all_reduce_add_rmsnorm(
            self,
            x: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor,
            norm_out: torch.Tensor,
            eps: float = 1e-6,
            gemma: bool = False,
        ) -> None:
            self.fused_norm_calls += 1
            z = (x.float() * 2.0) + residual.float()
            residual.copy_(z.to(residual.dtype))
            inv = torch.rsqrt((z * z).mean(dim=-1, keepdim=True) + eps)
            w = weight.float() + 1.0 if gemma else weight.float()
            norm_out.copy_((z * inv * w).to(norm_out.dtype))

    class _MockFallback(DistributedImpl):
        def __init__(self):
            self.ar_calls = 0

        def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
            self.ar_calls += 1
            return x * 2

        def all_gather(self, x: torch.Tensor) -> torch.Tensor:
            return x

    pcie = _MockPcieComm()
    fb = _MockFallback()
    impl = PcieSysmemDistributedImpl(pcie_comm=pcie, fallback=fb, max_bytes=65536)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _s: True))

    torch.manual_seed(5)
    x_f32 = torch.randn(4, 64, dtype=torch.float32, device=dev)

    # 1. FREETOKEN_PCIE_AR_FP32_ACC=1 -> uses all_reduce_fp32_to_out
    monkeypatch.setenv("FREETOKEN_PCIE_AR_FP32_ACC", "1")
    out_acc = impl.all_reduce_fp32_to_dtype(x_f32, torch.bfloat16)
    assert pcie.fp32_calls == 1 and pcie.ar_calls == 0
    assert out_acc.dtype == torch.bfloat16
    assert torch.equal(out_acc, (x_f32 * 2.0).to(torch.bfloat16))

    # 2. FREETOKEN_PCIE_AR_FP32_ACC=0 -> pre-rounds to bf16 before standard all_reduce
    monkeypatch.setenv("FREETOKEN_PCIE_AR_FP32_ACC", "0")
    out_pre = impl.all_reduce_fp32_to_dtype(x_f32, torch.bfloat16)
    assert pcie.fp32_calls == 1 and pcie.ar_calls == 1
    assert torch.equal(out_pre, x_f32.to(torch.bfloat16) * 2)

    # 3. FREETOKEN_PCIE_AR_FUSED_NORM=0 (default) -> unfused path (all_reduce + consistent_add_rmsnorm)
    monkeypatch.setenv("FREETOKEN_PCIE_AR_FP32_ACC", "1")
    monkeypatch.setenv("FREETOKEN_PCIE_AR_FUSED_NORM", "0")
    x_bf = torch.randn(8, 64, dtype=torch.bfloat16, device=dev)
    res_unfused = torch.randn(8, 64, dtype=torch.bfloat16, device=dev)
    w = torch.randn(64, dtype=torch.bfloat16, device=dev) + 1.0
    # Use CPU path for consistent_add_rmsnorm when no GPU is present
    if dev.type != "cuda":
        monkeypatch.undo()
    norm_u, res_u = impl.all_reduce_add_rmsnorm(
        x_bf.clone(), res_unfused.clone(), w, eps=1e-6, gemma=True
    )
    assert pcie.fused_norm_calls == 0

    # Verify consistent_add_rmsnorm T=1 vs T=8 bitwise parity
    t1_n = []
    for r in range(8):
        nr, _ = consistent_add_rmsnorm(
            (x_bf[r : r + 1] * 2).clone(),
            res_unfused[r : r + 1].clone(),
            w,
            eps=1e-6,
            gemma=True,
        )
        t1_n.append(nr)
    assert torch.equal(norm_u, torch.cat(t1_n, dim=0))

    # 4. FREETOKEN_PCIE_AR_FUSED_NORM=1 -> routes to fused pcie_comm.all_reduce_add_rmsnorm
    if dev.type != "cuda":
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _s: True))
    monkeypatch.setenv("FREETOKEN_PCIE_AR_FUSED_NORM", "1")
    norm_f, res_f = impl.all_reduce_add_rmsnorm(
        x_bf.clone(), res_unfused.clone(), w, eps=1e-6, gemma=True
    )
    assert pcie.fused_norm_calls == 1
    torch.testing.assert_close(norm_f.float(), norm_u.float(), rtol=1e-2, atol=1e-2)
    assert torch.equal(res_f, res_u)


def test_fla_gated_rmsnorm_verify_window_rows_per_block_parity(monkeypatch):
    # Ensure layernorm_gated.calc_rows_per_block stays constant (=1) across ALL decode
    # (T=1) and spec-verify (T=3..16) batch/head counts on 142-SM Ada so T=1 and T=3..16
    # always execute the identical Triton reduction tree.
    monkeypatch.setattr(
        "freetoken.kernel.fla.layernorm_gated._get_sm_count", lambda _dev: 142
    )
    dummy_dev = torch.device("cpu")
    for hv in (16, 24, 32, 48):
        for T in (1, 3, 4, 8, 12, 16):
            M = T * hv
            assert M <= VERIFY_PARITY_MAX_ROWS
            assert calc_rows_per_block(M, dummy_dev) == 1
    # Wide prefill still scales up to keep CTA grid compact
    assert calc_rows_per_block(4096, dummy_dev) == 4
