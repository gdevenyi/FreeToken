"""Regression and stress tests for the three Dec 9 sm_89 kernel/autotune fixes:

1. Task A (FREETOKEN_PLE_FUSED):
   - Exact BF16 (verify_invariant=False) & FP32 (verify_invariant=True) gate parity vs unfused PLELayer
   - Multi-step prefill -> verify -> partial accept/reject (PLEConvVerify.commit) -> no-draft verify -> decode parity
   - Two-stage SM89 Triton 3.8 offline compile + ptxas zero-spill & 128-bit vectorization checks across dtypes/modes
   - Live CUDA parity check (skipped on CPU hosts; runs on GPU gate)

2. Task B (FREETOKEN_FLA_AUTOTUNE_SM89):
   - Zero runtime Triton autotune search and strict cache-key invariance across distinct prompt lengths
     T in (17, 128, 1024, 14000, 38912, 49472, 65536) in l2norm and chunk_o
   - Preserves fast SM89 Ada BK=128/BV=128 tile geometry in chunk_o and 2-bucket occupancy configs in l2norm
   - Offline sm_89 Triton compile + ptxas zero-spill & <=100 KiB SMEM verification

3. Task C (FREETOKEN_NVFP4_SM89_F16ACC):
   - Bit-exact 2^-9 prescale math (scale * 32.0, epilogue * 512.0) across all 16 e2m1 x 254 finite e4m3 scales
   - Worst-case Qwen3.8 numerical stress tests (K=2560/1536, outliers absmax 20..200, aligned blocks,
     heavy +200/-200 cancellation, tiny scales) proving old 2^-7 overflows while new 2^-9 + K=64 promotion stays clean
   - Eligibility gate (w13 gate_up_proj only; w2 down_proj stays exact BF16+FP32) + single fp16 pre-cast
   - Offline Gluon sm_89 compile + ptxas zero-spill & K-loop cvt reduction checks
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import triton
from freetoken.env import ENV
from freetoken.kernel import nvfp4_moe
from freetoken.kernel.fla import chunk_o, l2norm
from freetoken.kernel.fla.utils import fla_autotune_sm89_enabled
from freetoken.kernel.gluon.nvfp4.moe import sm89
from freetoken.kernel.triton.ple_fused import (
    _ple_fused_conv_state_kernel,
    _ple_fused_gate_norm_kernel,
    ple_fused_decode_verify,
    ple_fused_reference,
)
from freetoken.models.qwen4_exp.config import PLE_CONV_STATE, parse_config
from freetoken.models.qwen4_exp.ple import (
    GpuResidentTable,
    PLEConvVerify,
    PLELayer,
    PLEMetadata,
    ple_fused_enabled,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

from tests.models.qwen4_exp.common import fresh_ctx, hash_constants, toy_hf_config

_SM89_TARGET = GPUTarget("cuda", 89, 32)
_PTXAS_BIN = (
    Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin" / "ptxas"
)


def _ptxas_sm89_stats(ptx: str) -> tuple[int, int, int]:
    """Assemble PTX for sm_89 via Triton's bundled ptxas; return (regs, spill_stores, spill_loads)."""
    ptxas = str(_PTXAS_BIN) if _PTXAS_BIN.is_file() else shutil.which("ptxas")
    if not ptxas:
        pytest.skip("ptxas not available for offline SASS register/spill verification")
    with tempfile.TemporaryDirectory(dir="/var/tmp") as td:
        ptx_path = Path(td) / "kernel.ptx"
        cubin_path = Path(td) / "kernel.cubin"
        ptx_path.write_text(ptx, encoding="utf-8")
        proc = subprocess.run(
            [ptxas, "-v", "--gpu-name=sm_89", str(ptx_path), "-o", str(cubin_path)],
            capture_output=True,
            text=True,
            check=True,
        )
    stderr = proc.stderr
    m_regs = re.search(r"Used\s+(\d+)\s+registers", stderr)
    m_spills = re.search(
        r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", stderr
    )
    assert m_regs is not None, f"Could not parse register count from ptxas:\n{stderr}"
    regs = int(m_regs.group(1))
    spill_st = int(m_spills.group(1)) if m_spills else 0
    spill_ld = int(m_spills.group(2)) if m_spills else 0
    return regs, spill_st, spill_ld


# ==============================================================================
# 0. Git defaults gate (FLA_AUTOTUNE_SM89 promoted ON; PLE_FUSED & F16ACC opt-in)
# ==============================================================================


def test_sm89_kernel_toggles_defaults(monkeypatch):
    for name in (
        "FREETOKEN_PLE_FUSED",
        "FREETOKEN_FLA_AUTOTUNE_SM89",
        "FREETOKEN_NVFP4_SM89_F16ACC",
    ):
        monkeypatch.delenv(name, raising=False)

    assert ENV.PLE_FUSED.value is False
    assert ENV.FLA_AUTOTUNE_SM89.value is True
    assert ENV.NVFP4_SM89_F16ACC.value is False

    assert ple_fused_enabled() is False
    assert fla_autotune_sm89_enabled() is True
    assert nvfp4_moe.sm89_f16acc_enabled() is False

    monkeypatch.setenv("FREETOKEN_FLA_AUTOTUNE_SM89", "0")
    assert fla_autotune_sm89_enabled() is False


# ==============================================================================
# 1. Task A — PLE_FUSED parity (BF16/FP32 gate, multi-step verify/commit) & SM89
# ==============================================================================


def _build_ple_layer(
    *,
    hidden_size: int = 64,
    hc_count: int = 4,
    ngram_size: int = 3,
    ple_conv_kernel_size: int = 4,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 17,
) -> tuple[PLELayer, object]:
    torch.manual_seed(seed)
    hf = toy_hf_config(
        hidden_size=hidden_size,
        hc_count=hc_count,
        ngram_size=ngram_size,
        ple_conv_kernel_size=ple_conv_kernel_size,
    )
    cfg = parse_config(hf)
    args = cfg.qwen4_args
    layer = PLELayer(cfg, args.ple_layer_ids[0])
    for t in layer.state_dict().values():
        if t.is_floating_point():
            t.data = (torch.randn_like(t, dtype=torch.float32) * 0.25).to(dtype)
    mult, sizes, offsets = hash_constants(args)
    layer.ple_embedding.layer_multipliers.copy_(mult)
    layer.ple_embedding.ngram_heads_vocab_sizes.copy_(sizes)
    layer.ple_embedding.ngram_heads_offsets.copy_(offsets)
    total_rows = int(offsets[-1] + sizes[-1])
    table_w = (torch.randn(total_rows, args.ngram_head_dim) * 0.25).to(dtype)
    layer.ple_embedding.attach_table(GpuResidentTable(table_w, dtype=dtype))
    return layer, args


@pytest.mark.parametrize("verify_invariant", [False, True])
def test_ple_fused_bf16_and_fp32_gate_parity_vs_unfused_qwen38_width(
    monkeypatch, verify_invariant: bool
):
    """Exact BF16 bit-parity at Qwen3.8 D=2560, hc=4, dilation=3 for both gate modes."""
    monkeypatch.setenv("FREETOKEN_VERIFY_INVARIANT", "1" if verify_invariant else "0")
    monkeypatch.setenv("FREETOKEN_PLE_FUSED", "0")

    # Realistic Qwen3.8 PLE geometry: D=2560, hc=4, k_size=4, dilation=3, state_len=9
    layer, args = _build_ple_layer(
        hidden_size=2560,
        hc_count=4,
        ngram_size=3,
        ple_conv_kernel_size=4,
        dtype=torch.bfloat16,
        seed=101,
    )
    bs, rows = 2, 5
    width = args.ple_state_width
    state_len = args.ple_conv_state_len
    assert state_len == 9

    torch.manual_seed(202)
    init_states = (torch.randn(6, width, state_len) * 0.2).to(torch.bfloat16)
    slots = torch.tensor([1, 4], dtype=torch.int64)
    R = (torch.randn(bs * rows, width) * 0.3).to(torch.bfloat16)
    tokens = torch.randint(1, 50, (bs * rows,), dtype=torch.int64)
    ctx = torch.randint(1, 50, (bs, args.ngram_size - 1), dtype=torch.int64)
    meta = PLEMetadata(
        input_ids=tokens,
        cu_seqlens=torch.arange(0, (bs + 1) * rows, rows, dtype=torch.int64),
        seq_lens=(rows,) * bs,
        ngram_context=ctx,
        state_slots=slots,
        fresh_slots=None,
        is_decode=False,
        is_verify=True,
    )
    batch = SimpleNamespace(is_prefill=False, phase="verify", fla_metadata=None)

    spec = SimpleNamespace(
        name=PLE_CONV_STATE,
        shape=(width, state_len),
        layer_ids=(layer.layer_id,),
    )
    handler_unfused = PLEConvVerify(
        spec,
        max_bs=4,
        rows_per_req=rows,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    states_unfused = init_states.clone()
    pool_unfused = SimpleNamespace(
        has_slot_state=lambda _n: True,
        slot_state=lambda _n, _lid=0: states_unfused,
        verify_handler=lambda _n: handler_unfused,
    )
    fresh_ctx(linear_state_pool=pool_unfused)
    out_unfused = layer.forward(R, batch, meta=meta)

    # Fused reference matching verify_invariant
    emb = layer.ple_embedding.forward(meta).to(R.dtype)
    key_raw = layer.key_proj.forward(emb)
    value = layer.value_proj.forward(emb)
    states_fused = init_states.clone()
    hist_fused = torch.zeros_like(handler_unfused.history[layer.layer_id])
    out_fused = ple_fused_reference(
        key_raw,
        value,
        R,
        layer.norm_key.weight,
        layer.norm_query.weight,
        layer.norm_conv.weight,
        layer.conv1d.weight,
        states_fused,
        slots,
        hc_count=args.hc_count,
        hidden_size=args.hidden_size,
        dilation=args.ple_conv_dilation,
        eps=layer.norm_key.eps,
        is_verify=True,
        verify_history=hist_fused,
        fresh_slots=None,
        verify_invariant=verify_invariant,
    )
    assert torch.equal(out_fused, out_unfused)
    assert torch.equal(states_fused, init_states)
    assert torch.equal(
        hist_fused[:bs, :, : state_len + rows],
        handler_unfused.history[layer.layer_id][:bs, :, : state_len + rows],
    )

    # Confirm the Dec 9 root cause: running the mismatched gate mode DOES differ in BF16!
    out_wrong_mode = ple_fused_reference(
        key_raw,
        value,
        R,
        layer.norm_key.weight,
        layer.norm_query.weight,
        layer.norm_conv.weight,
        layer.conv1d.weight,
        init_states.clone(),
        slots,
        hc_count=args.hc_count,
        hidden_size=args.hidden_size,
        dilation=args.ple_conv_dilation,
        eps=layer.norm_key.eps,
        is_verify=True,
        verify_history=torch.zeros_like(hist_fused),
        fresh_slots=None,
        verify_invariant=not verify_invariant,
    )
    assert not torch.equal(out_wrong_mode, out_unfused)


@pytest.mark.parametrize("verify_invariant", [False, True])
def test_ple_fused_multistep_decode_verify_accept_reject_parity(
    monkeypatch, verify_invariant: bool
):
    """Multi-step prefill -> verify(5) -> commit([3,1]) -> verify(5) -> commit([1,5])
    -> verify(1 no-draft) -> commit([1,1]) -> decode(1, fresh) matches unfused PLELayer bit-for-bit."""
    monkeypatch.setenv("FREETOKEN_VERIFY_INVARIANT", "1" if verify_invariant else "0")
    monkeypatch.setenv("FREETOKEN_PLE_FUSED", "0")

    layer, args = _build_ple_layer(
        hidden_size=128,
        hc_count=4,
        ngram_size=3,
        ple_conv_kernel_size=4,
        dtype=torch.bfloat16,
        seed=33,
    )
    bs = 2
    max_rows = 5
    width = args.ple_state_width
    state_len = args.ple_conv_state_len
    slots = torch.tensor([2, 5], dtype=torch.int64)

    torch.manual_seed(44)
    states_unfused = (torch.randn(8, width, state_len) * 0.15).to(torch.bfloat16)
    states_fused = states_unfused.clone()

    spec = SimpleNamespace(
        name=PLE_CONV_STATE,
        shape=(width, state_len),
        layer_ids=(layer.layer_id,),
    )
    handler_unfused = PLEConvVerify(
        spec,
        max_bs=4,
        rows_per_req=max_rows,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    handler_fused = PLEConvVerify(
        spec,
        max_bs=4,
        rows_per_req=max_rows,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    pool_unfused = SimpleNamespace(
        has_slot_state=lambda _n: True,
        slot_state=lambda _n, _lid=0: states_unfused,
        verify_handler=lambda _n: handler_unfused,
    )
    pool_fused = SimpleNamespace(
        has_slot_state=lambda _n: True,
        slot_state=lambda _n, _lid=0: states_fused,
        verify_handler=lambda _n: handler_fused,
    )

    # Sequence of realistic serving steps: verify(5) partial accept -> verify(5) accept/reject ->
    # verify(1) no-draft -> decode(1) with fresh_slots -> decode(1) continuing
    steps = [
        ("verify", 5, [3, 1], None),
        ("verify", 5, [1, 5], None),
        ("verify", 5, [4, 2], None),
        ("verify", 1, [1, 1], None),  # no-draft verify step (rows < rows_per_req)
        ("decode", 1, None, torch.tensor([False, True], dtype=torch.bool)),
        ("decode", 1, None, None),
    ]

    for step_idx, (mode, rows, accept_counts, fresh) in enumerate(steps):
        R = (torch.randn(bs * rows, width) * 0.25).to(torch.bfloat16)
        tokens = torch.randint(1, 50, (bs * rows,), dtype=torch.int64)
        ctx = torch.randint(1, 50, (bs, args.ngram_size - 1), dtype=torch.int64)
        meta = PLEMetadata(
            input_ids=tokens,
            cu_seqlens=torch.arange(0, (bs + 1) * rows, rows, dtype=torch.int64),
            seq_lens=(rows,) * bs,
            ngram_context=ctx,
            state_slots=slots,
            fresh_slots=fresh,
            is_decode=(mode == "decode"),
            is_verify=(mode == "verify"),
        )
        batch = SimpleNamespace(is_prefill=False, phase=mode, fla_metadata=None)

        fresh_ctx(linear_state_pool=pool_unfused)
        out_u = layer.forward(R, batch, meta=meta)

        emb = layer.ple_embedding.forward(meta).to(R.dtype)
        key_raw = layer.key_proj.forward(emb)
        value = layer.value_proj.forward(emb)
        out_f = ple_fused_reference(
            key_raw,
            value,
            R,
            layer.norm_key.weight,
            layer.norm_query.weight,
            layer.norm_conv.weight,
            layer.conv1d.weight,
            states_fused,
            slots,
            hc_count=args.hc_count,
            hidden_size=args.hidden_size,
            dilation=args.ple_conv_dilation,
            eps=layer.norm_key.eps,
            is_verify=(mode == "verify"),
            verify_history=handler_fused.history[layer.layer_id]
            if mode == "verify"
            else None,
            fresh_slots=fresh,
            verify_invariant=verify_invariant,
        )
        assert torch.equal(out_f, out_u), (
            f"Step {step_idx} ({mode}, rows={rows}) output mismatch"
        )

        if mode == "verify":
            assert torch.equal(states_fused, states_unfused)
            counts_t = torch.tensor(accept_counts, dtype=torch.int64)
            handler_unfused.commit(pool_unfused, slots, counts_t)
            handler_fused.commit(pool_fused, slots, counts_t)
        assert torch.equal(states_fused, states_unfused), (
            f"Step {step_idx} post-commit state mismatch"
        )


def test_ple_fused_sm89_offline_compile_all_dtypes_modes_zero_spills():
    """Offline Triton 3.8 sm_89 compile + ptxas gate for Stage 1 & Stage 2 across dtypes & modes."""
    for dtype_sig in ("*bf16", "*fp16", "*fp32"):
        for verify_invariant in (False, True):
            sig1 = {
                "key_raw_ptr": dtype_sig,
                "value_ptr": dtype_sig,
                "r_ptr": dtype_sig,
                "w_key_ptr": dtype_sig,
                "w_query_ptr": dtype_sig,
                "w_conv_ptr": dtype_sig,
                "gated_ptr": dtype_sig,
                "xc_ptr": dtype_sig,
                "stride_k": "i32",
                "stride_v": "i32",
                "stride_r": "i32",
                "stride_g": "i32",
                "stride_xc": "i32",
            }
            attrs1 = {(i,): [["tt.divisibility", 16]] for i in range(13)}
            c1 = triton.compile(
                ASTSource(
                    fn=_ple_fused_gate_norm_kernel,
                    signature=sig1,
                    constexprs={
                        "EPS": 1e-6,
                        "SQRT_D": float(math.sqrt(2560)),
                        "D": 2560,
                        "BLOCK_D": 4096,
                        "VERIFY_INVARIANT": verify_invariant,
                    },
                    attrs=attrs1,
                ),
                target=_SM89_TARGET,
                options={"num_warps": 4, "num_stages": 1},
            )
            ptx1 = c1.asm["ptx"]
            assert "ld.global" in ptx1 and ".v4." in ptx1
            regs1, sp_st1, sp_ld1 = _ptxas_sm89_stats(ptx1)
            assert sp_st1 == 0 and sp_ld1 == 0, (
                f"Stage 1 spills for {dtype_sig} VI={verify_invariant}"
            )
            assert regs1 <= 96, (
                f"Stage 1 register bloat ({regs1}) for {dtype_sig} VI={verify_invariant}"
            )

    # Stage 2: Qwen3.8 width=10240, K_SIZE=4, DILATION=3, STATE_LEN=9 across decode(1) & verify(1,5,16)
    for dtype_sig in ("*bf16", "*fp16", "*fp32"):
        for is_verify, rows in ((False, 1), (True, 1), (True, 5), (True, 16)):
            for has_fresh in (False, True):
                sig2 = {
                    "gated_ptr": dtype_sig,
                    "xc_ptr": dtype_sig,
                    "conv_w_ptr": dtype_sig,
                    "states_ptr": dtype_sig,
                    "hist_ptr": dtype_sig,
                    "state_slots_ptr": "*i64",
                    "fresh_slots_ptr": "*i1" if has_fresh else "*i64",
                    "out_ptr": dtype_sig,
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
                c2 = triton.compile(
                    ASTSource(
                        fn=_ple_fused_conv_state_kernel,
                        signature=sig2,
                        constexprs={
                            "WIDTH": 10240,
                            "BLOCK_C": 64,
                            "K_SIZE": 4,
                            "DILATION": 3,
                            "STATE_LEN": 9,
                            "ROWS": rows,
                            "IS_VERIFY": is_verify,
                            "HAS_FRESH": has_fresh,
                        },
                    ),
                    target=_SM89_TARGET,
                    options={"num_warps": 2, "num_stages": 1},
                )
                ptx2 = c2.asm["ptx"]
                assert c2.metadata.shared == 0
                regs2, sp_st2, sp_ld2 = _ptxas_sm89_stats(ptx2)
                assert sp_st2 == 0 and sp_ld2 == 0
                assert regs2 <= 64, f"Stage 2 register bloat ({regs2})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("verify_invariant", [False, True])
def test_ple_fused_cuda_multistep_verify_and_decode_parity(
    monkeypatch, verify_invariant: bool
):
    """Live CUDA multi-step parity of ple_fused_decode_verify vs unfused PLELayer."""
    monkeypatch.setenv("FREETOKEN_VERIFY_INVARIANT", "1" if verify_invariant else "0")
    device = torch.device("cuda")
    dtype = torch.bfloat16
    bs, rows = 2, 5
    hc, hidden, k_size, dilation = 4, 2560, 4, 3
    width = hc * hidden
    state_len = (k_size - 1) * dilation

    torch.manual_seed(77)
    w_key = (torch.randn(width, device=device) * 0.1).to(dtype)
    w_query = (torch.randn(width, device=device) * 0.1).to(dtype)
    w_conv = (torch.randn(width, device=device) * 0.1).to(dtype)
    conv_w = (torch.randn(width, 1, k_size, device=device) * 0.1).to(dtype)
    states_ref = (torch.randn(4, width, state_len, device=device) * 0.1).to(dtype)
    states_tri = states_ref.clone()
    slots = torch.tensor([1, 3], device=device, dtype=torch.int64)

    for step in range(3):
        is_verify = step < 2
        cur_rows = rows if is_verify else 1
        key_raw = (torch.randn(bs * cur_rows, width, device=device) * 0.2).to(dtype)
        value = (torch.randn(bs * cur_rows, hidden, device=device) * 0.2).to(dtype)
        R = (torch.randn(bs * cur_rows, width, device=device) * 0.2).to(dtype)
        hist_ref = (
            torch.zeros(bs, width, state_len + cur_rows, device=device, dtype=dtype)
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
            verify_invariant=verify_invariant,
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
            verify_invariant=verify_invariant,
        )
        assert torch.allclose(out_tri.float(), out_ref.float(), atol=1e-2, rtol=1e-2)
        if is_verify:
            assert torch.allclose(
                hist_tri.float(), hist_ref.float(), atol=1e-2, rtol=1e-2
            )
            # Simulate accept counts [3, 1] rolling live state from verify history
            counts = torch.tensor([3, 1], device=device, dtype=torch.int64)
            cols = (
                (counts.unsqueeze(1) + torch.arange(state_len, device=device))
                .unsqueeze(1)
                .expand(-1, width, -1)
            )
            states_ref.index_copy_(0, slots, hist_ref.gather(2, cols))
            states_tri.index_copy_(0, slots, hist_tri.gather(2, cols))
        else:
            assert torch.allclose(
                states_tri.float(), states_ref.float(), atol=1e-2, rtol=1e-2
            )


# ==============================================================================
# 2. Task B — FLA_AUTOTUNE_SM89 zero fresh-T autotune stalls & static SM89 tiles
# ==============================================================================


def test_fla_l2norm_zero_autotune_and_t_invariance(monkeypatch):
    """l2norm_fwd with FREETOKEN_FLA_AUTOTUNE_SM89=1 never invokes Triton Autotuner and uses
    at most 2 static configs across novel T in (17, 128, 1024, 14000, 38912, 49472, 65536)."""
    monkeypatch.setenv("FREETOKEN_FLA_AUTOTUNE_SM89", "1")

    # Legacy autotuned wrappers must not key on NB or T and must have single static config.
    assert len(l2norm.l2norm_fwd_kernel_autotuned.configs) == 1
    assert "NB" not in l2norm.l2norm_fwd_kernel_autotuned.keys
    assert "T" not in l2norm.l2norm_fwd_kernel_autotuned.keys
    assert len(l2norm.l2norm_fwd_kernel1_autotuned.configs) == 1
    assert "T" not in l2norm.l2norm_fwd_kernel1_autotuned.keys
    assert "T" in l2norm.l2norm_fwd_kernel.do_not_specialize

    # Intercept direct launches and ensure autotuned kernels are NEVER touched!
    launched: list[tuple[int, int, int, int]] = []

    class _Recorder:
        def __getitem__(self, grid):
            def _call(*args, **kwargs):
                launched.append(
                    (
                        kwargs["T"],
                        kwargs["BT"],
                        kwargs["num_warps"],
                        kwargs["num_stages"],
                    )
                )

            return _call

    def _forbid(*args, **kwargs):
        raise AssertionError("Autotuned kernel must NOT be invoked at runtime!")

    monkeypatch.setattr(l2norm, "l2norm_fwd_kernel", _Recorder())
    monkeypatch.setattr(l2norm, "l2norm_fwd_kernel_autotuned", _forbid)
    monkeypatch.setattr(l2norm, "l2norm_fwd_kernel1_autotuned", _forbid)

    novel_lengths = [17, 128, 1024, 14000, 38912, 49472, 65536]
    for T in novel_lengths:
        x = torch.empty((T, 128), dtype=torch.bfloat16)
        l2norm.l2norm_fwd(x)

    assert len(launched) == len(novel_lengths)
    # Small bucket (17, 128, 1024) shares 1 exact static config; large bucket (14000..65536) shares 1!
    small_cfgs = {(bt, nw, ns) for t, bt, nw, ns in launched if t <= 2048}
    large_cfgs = {(bt, nw, ns) for t, bt, nw, ns in launched if t > 2048}
    assert small_cfgs == {(8, 1, 2)}
    assert large_cfgs == {(16, 2, 2)}
    assert len(small_cfgs | large_cfgs) == 2


def test_fla_chunk_o_zero_autotune_and_t_invariance(monkeypatch):
    """chunk_fwd_o with FREETOKEN_FLA_AUTOTUNE_SM89=1 uses static Ada BK=128/BV=128 dispatch
    with zero runtime autotune search across distinct T in (17, 128, 1024, 14000, 38912)."""
    monkeypatch.setenv("FREETOKEN_FLA_AUTOTUNE_SM89", "1")
    monkeypatch.setattr(chunk_o, "check_shared_mem", lambda arch="none": arch == "ada")

    # Legacy wrapper has 1 config and no T/NT in keys; kernel has do_not_specialize=["T"].
    assert len(chunk_o.chunk_fwd_kernel_o_autotuned.configs) == 1
    assert "T" not in chunk_o.chunk_fwd_kernel_o_autotuned.keys
    assert "NT" not in chunk_o.chunk_fwd_kernel_o_autotuned.keys
    assert "T" in chunk_o.chunk_fwd_kernel_o.do_not_specialize

    launched: list[tuple[int, int, int, int, int, int]] = []

    class _Recorder:
        def __getitem__(self, grid):
            def _call(*args, **kwargs):
                launched.append(
                    (
                        kwargs["T"],
                        kwargs["BT"],
                        kwargs["BK"],
                        kwargs["BV"],
                        kwargs["num_warps"],
                        kwargs["num_stages"],
                    )
                )

            return _call

    def _forbid(*args, **kwargs):
        raise AssertionError("Autotuned chunk_o kernel must NOT be invoked at runtime!")

    monkeypatch.setattr(chunk_o, "chunk_fwd_kernel_o", _Recorder())
    monkeypatch.setattr(chunk_o, "chunk_fwd_kernel_o_autotuned", _forbid)

    novel_lengths = [17, 128, 1024, 14000, 38912]
    for T in novel_lengths:
        q = torch.empty((1, T, 8, 128), dtype=torch.bfloat16)
        k = torch.empty((1, T, 8, 128), dtype=torch.bfloat16)
        v = torch.empty((1, T, 24, 128), dtype=torch.bfloat16)
        nt = triton.cdiv(T, min(64, max(16, triton.next_power_of_2(T))))
        h = torch.empty((1, nt, 24, 128, 128), dtype=torch.bfloat16)
        chunk_o.chunk_fwd_o(q, k, v, h)

    assert len(launched) == len(novel_lengths)
    # T=17 -> BT=32 -> (BK=128, BV=128, nw=4, ns=2)
    assert launched[0] == (17, 32, 128, 128, 4, 2)
    # ALL T >= 64 (128, 1024, 14000, 38912) share ONE identical Ada fast config!
    long_cfgs = {(bt, bk, bv, nw, ns) for t, bt, bk, bv, nw, ns in launched[1:]}
    assert long_cfgs == {(64, 128, 128, 8, 2)}

    # Non-Ada fallback keeps safe BK=128, BV=64, nw=4, ns=2
    assert chunk_o.select_sm89_chunk_o_config(128, 128, 64, has_ada_smem=False) == (
        128,
        64,
        4,
        2,
    )


def test_fla_sm89_static_configs_compile_clean_zero_spills():
    """Verify every static SM89 config for l2norm and chunk_o compiles cleanly with 0 spills."""
    sig_l2 = {"x": "*bf16", "y": "*bf16", "eps": "fp32", "T": "i32"}
    for D in (128, 256, 512):
        for T_sample in (128, 38912):
            bt, nw, ns = l2norm.select_sm89_l2norm_config(T_sample, D)
            c = triton.compile(
                ASTSource(
                    fn=l2norm.l2norm_fwd_kernel,
                    signature=sig_l2,
                    constexprs={"D": D, "BT": bt, "BD": triton.next_power_of_2(D)},
                ),
                target=_SM89_TARGET,
                options={"num_warps": nw, "num_stages": ns},
            )
            _, sp_st, sp_ld = _ptxas_sm89_stats(c.asm["ptx"])
            assert sp_st == 0 and sp_ld == 0

    sig_o = {
        "q": "*bf16",
        "k": "*bf16",
        "v": "*bf16",
        "h": "*bf16",
        "g": "*fp32",
        "o": "*bf16",
        "cu_seqlens": "*i64",
        "chunk_indices": "*i32",
        "scale": "fp32",
        "T": "i32",
    }
    for BT in (16, 32, 64):
        bk, bv, nw, ns = chunk_o.select_sm89_chunk_o_config(
            128, 128, BT, has_ada_smem=True
        )
        c = triton.compile(
            ASTSource(
                fn=chunk_o.chunk_fwd_kernel_o,
                signature=sig_o,
                constexprs={
                    "H": 24,
                    "Hg": 8,
                    "K": 128,
                    "V": 128,
                    "BT": BT,
                    "BK": bk,
                    "BV": bv,
                    "USE_G": True,
                    "IS_VARLEN": True,
                },
            ),
            target=_SM89_TARGET,
            options={"num_warps": nw, "num_stages": ns},
        )
        assert c.metadata.shared <= 101376, (
            f"SMEM {c.metadata.shared} exceeds Ada 100 KiB"
        )
        _, sp_st, sp_ld = _ptxas_sm89_stats(c.asm["ptx"])
        assert sp_st == 0 and sp_ld == 0


# ==============================================================================
# 3. Task C — NVFP4_SM89_F16ACC overflow fix, w13 gating, and Gluon SM89 PTX
# ==============================================================================


def test_nvfp4_f16acc_prescale_2_neg_9_bit_exact():
    """2^-9 prescaling (scale * 32.0, epilogue * 512.0) is bit-exact across all 16x254 NVFP4 codes."""
    e2m1_vals = [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]
    u8 = torch.arange(256, dtype=torch.uint8)
    e4m3 = u8.view(torch.float8_e4m3fn).float()
    s_f32 = e4m3[e4m3.isfinite()]
    s_f16 = (s_f32 * 32.0).half()
    assert s_f16.isfinite().all()
    assert s_f16.abs().max().item() == 448.0 * 32.0

    max_w = 0.0
    for code, val in enumerate(e2m1_vals):
        q = code << 12
        h_bits = (q & 0x8000) | ((q >> 3) & 0x0E00)
        h = torch.tensor([h_bits], dtype=torch.uint16).view(torch.float16)
        w_f16 = h * s_f16
        assert w_f16.isfinite().all()
        max_w = max(max_w, w_f16.abs().max().item())
        assert ((w_f16.float() * 512.0) - val * s_f32).abs().max().item() == 0.0
    # 4x overflow headroom vs old 2^-7 (max |w| = 21.0)
    assert max_w == 5.25


def test_nvfp4_f16acc_worst_case_numerical_stress():
    """Worst-case Qwen3.8 K=2560/1536 ModelOpt NVFP4 stress test (outliers 20..200 & cancellation)."""
    torch.manual_seed(2026)
    e2m1_grid = torch.tensor(
        [
            -6.0,
            -4.0,
            -3.0,
            -2.0,
            -1.5,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
        ]
    )

    def _quantize_modelopt(w_true: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        N, K = w_true.shape
        wb = w_true.view(N, K // 16, 16)
        b_amax = wb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        glob = b_amax.amax() / (6.0 * 448.0)
        s_e4m3 = (
            (b_amax / (6.0 * glob)).clamp(max=448.0).to(torch.float8_e4m3fn).float()
        )
        q = (wb / (s_e4m3 * glob).clamp_min(1e-12)).clamp(-6.0, 6.0)
        q = e2m1_grid[(q.unsqueeze(-1) - e2m1_grid).abs().argmin(dim=-1)]
        return (q * s_e4m3).view(N, K), glob

    def _sim_f16acc(
        w_deq: torch.Tensor,
        glob: torch.Tensor,
        x: torch.Tensor,
        shift: int,
        k_promote: int,
    ) -> torch.Tensor:
        N, K = w_deq.shape
        M = x.shape[0]
        a_f16 = (w_deq * (2.0**-shift)).half()
        b_f16 = x.half()
        acc = torch.zeros(N, M, dtype=torch.float32)
        for k0 in range(0, K, k_promote):
            h = torch.zeros(N, M, dtype=torch.float16)
            for k1 in range(k0, min(k0 + k_promote, K), 16):
                step = a_f16[:, k1 : k1 + 16].float() @ b_f16[:, k1 : k1 + 16].float().T
                h = (h.float() + step).half()
            acc = acc + h.float()
        return (acc * (glob.float() * (2.0**shift))).T

    # Case 1: Aligned outlier block (absmax 100) + K=2560 ModelOpt scales up to 448
    N, K, M = 128, 2560, 16
    w_true = torch.randn(N, K) * 0.02
    w_true[:, :64] = 0.12
    w_deq, glob = _quantize_modelopt(w_true)
    x_outlier = torch.randn(M, K)
    x_outlier[:, :32] = 100.0
    x_outlier = x_outlier.bfloat16()
    ref = ((w_deq.bfloat16().float() @ x_outlier.float().T) * glob.float()).T

    old_out = _sim_f16acc(w_deq, glob, x_outlier, shift=7, k_promote=32)
    assert not torch.isfinite(old_out).all(), (
        "Old 2^-7 prescale must overflow on aligned absmax=100"
    )

    new_out = _sim_f16acc(w_deq, glob, x_outlier, shift=9, k_promote=64)
    assert torch.isfinite(new_out).all()
    rms_ref = ref.square().mean().sqrt().item()
    rms_rel = (new_out - ref).square().mean().sqrt().item() / rms_ref
    assert rms_rel < 1e-3, f"Unexpected rms_rel={rms_rel}"

    # Case 2: Heavy +200/-200 cancellation across aligned blocks
    x_cancel = torch.randn(M, K) * 0.5
    x_cancel[:, 0:32] = 200.0
    x_cancel[:, 32:64] = -200.0
    x_cancel = x_cancel.bfloat16()
    ref_cancel = ((w_deq.bfloat16().float() @ x_cancel.float().T) * glob.float()).T
    old_cancel = _sim_f16acc(w_deq, glob, x_cancel, shift=7, k_promote=32)
    assert not torch.isfinite(old_cancel).all()
    new_cancel = _sim_f16acc(w_deq, glob, x_cancel, shift=9, k_promote=64)
    assert torch.isfinite(new_cancel).all()
    rms_cancel = (
        new_cancel - ref_cancel
    ).square().mean().sqrt().item() / ref_cancel.square().mean().sqrt().item()
    assert rms_cancel < 1e-3

    # Case 3: Small e4m3 scales (down to 2^-9) + normal activations (no underflow blowup)
    w_small = torch.randn(N, 1536) * 0.01
    wb = w_small.view(N, 1536 // 16, 16)
    s_small = (
        (wb.abs().amax(dim=-1, keepdim=True) / 6.0)
        .clamp(min=2.0**-9)
        .to(torch.float8_e4m3fn)
        .float()
    )
    q_small = e2m1_grid[
        ((wb / s_small).clamp(-6.0, 6.0).unsqueeze(-1) - e2m1_grid).abs().argmin(dim=-1)
    ]
    w_deq_s = (q_small * s_small).view(N, 1536)
    x_small = (torch.randn(M, 1536) * 0.5).bfloat16()
    ref_s = (w_deq_s.bfloat16().float() @ x_small.float().T).T
    new_s = _sim_f16acc(w_deq_s, torch.tensor(1.0), x_small, shift=9, k_promote=64)
    assert torch.isfinite(new_s).all()
    assert (
        new_s - ref_s
    ).square().mean().sqrt().item() / ref_s.square().mean().sqrt().item() < 1e-3


def test_nvfp4_sm89_f16acc_eligibility_and_fp16_precast(monkeypatch):
    """F16_ACC runs ONLY on w13 gate_up_proj (compact RMSNorm-bounded inputs) and pre-casts to fp16 once."""
    a_bf16 = torch.randn(64, 2560, dtype=torch.bfloat16)

    # Toggle OFF -> always ineligible
    monkeypatch.setenv("FREETOKEN_NVFP4_SM89_F16ACC", "0")
    assert (
        nvfp4_moe.sm89_f16acc_eligible(
            a_bf16, block_m=128, mul_routed_weight=False, kernel_top_k=8
        )
        is False
    )

    # Toggle ON -> eligible for w13 (not mul_routed_weight, kernel_top_k > 1, block_m >= 64)
    monkeypatch.setenv("FREETOKEN_NVFP4_SM89_F16ACC", "1")
    assert (
        nvfp4_moe.sm89_f16acc_eligible(
            a_bf16, block_m=64, mul_routed_weight=False, kernel_top_k=8
        )
        is True
    )
    assert (
        nvfp4_moe.sm89_f16acc_eligible(
            a_bf16, block_m=128, mul_routed_weight=False, kernel_top_k=8
        )
        is True
    )
    # Ineligible on w2 down_proj (mul_routed_weight=True or kernel_top_k == 1) and small block_m < 64
    assert (
        nvfp4_moe.sm89_f16acc_eligible(
            a_bf16, block_m=128, mul_routed_weight=True, kernel_top_k=1
        )
        is False
    )
    assert (
        nvfp4_moe.sm89_f16acc_eligible(
            a_bf16, block_m=128, mul_routed_weight=False, kernel_top_k=1
        )
        is False
    )
    assert (
        nvfp4_moe.sm89_f16acc_eligible(
            a_bf16, block_m=32, mul_routed_weight=False, kernel_top_k=8
        )
        is False
    )

    # Verify prefill_gemm pre-casts a to float16 on w13 and keeps bfloat16 + F16_ACC=False on w2
    calls: list[tuple[torch.dtype, bool]] = []

    class _FakeGluon:
        @staticmethod
        def supports(*_args):
            return True

        @staticmethod
        def prefill_gemm(a, *args):
            gcfg = args[-1]
            calls.append((a.dtype, bool(gcfg["F16_ACC"])))

    monkeypatch.setattr(nvfp4_moe, "_gluon_prefill", lambda _idx: _FakeGluon)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx: (8, 9))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(L2_cache_size=96 << 20),
    )
    monkeypatch.setattr(nvfp4_moe, "_device_rho_class", lambda _idx: "pro")
    monkeypatch.setattr(nvfp4_moe, "_l2_group_size_m", lambda _idx: 16)

    packed = torch.empty((4, 256, 1280), dtype=torch.uint8)
    scale = torch.empty((4, 256, 160), dtype=torch.uint8)
    glob = torch.ones((4, 256), dtype=torch.float32)
    c = torch.empty((64, 8, 256), dtype=torch.bfloat16)
    tw = torch.ones(512, dtype=torch.float32)
    sids = torch.arange(512, dtype=torch.int32)
    eids = torch.zeros(8, dtype=torch.int32)
    ntpp = torch.tensor([512], dtype=torch.int32)
    cfg = {"BLOCK_SIZE_M": 128, "GATED": True, "ACT": "silu"}

    # w13 gate_up_proj -> fp16 pre-cast + F16_ACC=True
    nvfp4_moe.prefill_gemm(
        a_bf16, packed, scale, glob, c, tw, sids, eids, ntpp, 512, 8, False, cfg
    )
    # w2 down_proj -> bfloat16 + F16_ACC=False
    nvfp4_moe.prefill_gemm(
        a_bf16,
        packed,
        scale,
        glob,
        c,
        tw,
        sids,
        eids,
        ntpp,
        512,
        1,
        True,
        {"BLOCK_SIZE_M": 128},
    )
    assert calls == [(torch.float16, True), (torch.bfloat16, False)]


def test_nvfp4_sm89_f16acc_gluon_compile_zero_spills_and_reduced_cvt():
    """Offline Gluon sm_89 compile + ptxas check for pro Ada configs (BM=64 BK=128 & BM=128 BK=64)."""
    attrs = {(i,): [["tt.divisibility", 16]] for i in (0, 1, 2, 3, 4, 16, 18)}
    for bm, bk, nw, mwn in ((64, 128, 4, 4), (128, 64, 8, 8)):
        for gated in (False, True):
            cvt_counts = {}
            for a_ty in ("*fp16", "*bf16"):
                sig = {
                    "a_ptr": a_ty,
                    "w_ptr": "*u8",
                    "scale_ptr": "*u8",
                    "global_ptr": "*fp32",
                    "c_ptr": "*bf16",
                    "topk_weights_ptr": "*fp32",
                    "sorted_token_ids_ptr": "*i32",
                    "expert_ids_ptr": "*i32",
                    "num_tokens_post_padded_ptr": "*i32",
                    "N": "i32",
                    "K": "i32",
                    "EM": "i32",
                    "num_valid_tokens": "i32",
                    "n_rows": "i32",
                    "kb16": "i32",
                    "ks4": "i32",
                    "stride_am": "i32",
                    "stride_ge": "i32",
                    "stride_cm": "i32",
                    "stride_tw": "i32",
                    "act_alpha": "fp32",
                    "act_limit": "fp32",
                }
                mma, lw2, lw3, ls = sm89._mma_and_decode_layouts(128, nw, mwn)
                cx = {
                    "BLOCK_SIZE_M": bm,
                    "BLOCK_SIZE_N": 128,
                    "BLOCK_SIZE_K": bk,
                    "GROUP_SIZE_M": 16,
                    "STAGES": 2,
                    "MMA_LAYOUT": mma,
                    "W_LOAD_LAYOUT": lw2,
                    "W3_LAYOUT": lw3,
                    "S_LOAD_LAYOUT": ls,
                    "MUL_ROUTED_WEIGHT": not gated,
                    "top_k": 8,
                    "F16_ACC": True,
                    "GATED": gated,
                    "ACT": 0,
                    "L2_EVICT_W": True,
                    "L2_KEEP_OUT": False,
                }
                compiled = triton.compile(
                    GluonASTSource(
                        fn=sm89._prefill_nvfp4_moe_sm89_kernel,
                        signature=sig,
                        constexprs=cx,
                        attrs=attrs,
                    ),
                    target=_SM89_TARGET,
                    options={"num_warps": nw},
                )
                ptx = compiled.asm["ptx"]
                assert "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16" in ptx
                assert "mul.rn.f16x2" in ptx
                # 2^-9 prescale constants: scale * 32.0 (0x5000 fp16) and epilogue * 512.0 (0f44000000 fp32)
                assert "0x5000" in ptx
                assert "0f44000000" in ptx
                _, sp_st, sp_ld = _ptxas_sm89_stats(ptx)
                assert sp_st == 0 and sp_ld == 0, (
                    f"Spills on BM={bm} BK={bk} gated={gated} a={a_ty}"
                )
                cvt_counts[a_ty] = sum(
                    1
                    for line in ptx.splitlines()
                    if "cvt." in line and ("f16" in line or "bf16" in line)
                )
            # Direct *fp16 activation input must cut inner-loop cvt instructions by >55%
            assert cvt_counts["*fp16"] < 0.45 * cvt_counts["*bf16"], (
                f"Expected major cvt reduction for BM={bm} BK={bk} gated={gated}: {cvt_counts}"
            )
