"""Tests for MXFP8 MoE TP>1 and EP>1 support (mph/Qwen4-35B-A3B-MXFP8)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import freetoken.distributed.info as dist_info
import pytest
import safetensors.torch
import torch
import triton
from freetoken.distributed import ParallelGroup, ParallelState, set_tp_info
from freetoken.distributed.plan import set_parallel_state
from freetoken.kernel.triton.mxfp8_moe import (
    _decode_mxfp8_moe_kernel,
    _prefill_mxfp8_moe_kernel,
    fused_experts_decode_mxfp8,
    fused_experts_mxfp8,
)
from freetoken.layers.quantization import (
    ModelOptConfig,
    QuantKind,
    set_quant_config,
)
from freetoken.layers.quantization.method import KernelSelectionError
from freetoken.layers.quantization.moe import Interval, MoEConfig
from freetoken.layers.quantization.moe.mxfp8 import (
    Mxfp8MoEMethod,
    TritonMxfp8MoEKernel,
)
from freetoken.models.qwen3_5_moe.weight import iter_expert_pieces
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def _set_tp(rank: int, size: int) -> None:
    dist_info._TP_INFO = None
    set_tp_info(rank=rank, size=size)
    set_parallel_state(ParallelState(tp=ParallelGroup(rank, size)))


def test_mxfp8_moe_kernel_accepts_tp_and_ep_and_shards_layout():
    # EP=2 (each rank keeps full intermediate=512, half num_experts=128)
    cfg_ep = MoEConfig(
        num_experts=128,
        hidden=2048,
        intermediate=512,
        top_k=8,
        tp_rank=0,
        tp_size=2,
        ep_size=2,
        strategy="resident",
        dtype=torch.bfloat16,
    )
    m_ep = Mxfp8MoEMethod(cfg_ep)
    assert isinstance(m_ep.kernel, TritonMxfp8MoEKernel)
    lay_ep = m_ep.layout()
    assert lay_ep["gate_up"].shape == (1024, 2048)
    assert lay_ep["gate_up_scale"].shape == (1024, 64)
    assert lay_ep["down"].shape == (2048, 512)
    assert lay_ep["down_scale"].shape == (2048, 16)

    # Plain TP=2 (intermediate split 512 -> 256/rank)
    cfg_tp = MoEConfig(
        num_experts=256,
        hidden=2048,
        intermediate=512,
        top_k=8,
        tp_rank=1,
        tp_size=2,
        ep_size=1,
        strategy="resident",
        dtype=torch.bfloat16,
    )
    m_tp = Mxfp8MoEMethod(cfg_tp)
    lay_tp = m_tp.layout()
    assert lay_tp["gate_up"].shape == (512, 2048)
    assert lay_tp["gate_up_scale"].shape == (512, 64)
    assert lay_tp["down"].shape == (2048, 256)
    assert lay_tp["down_scale"].shape == (2048, 8)

    # Misaligned local_intermediate (e.g. 96 / 2 = 48, not divisible by 32) rejected cleanly
    cfg_bad = MoEConfig(
        num_experts=8,
        hidden=256,
        intermediate=96,
        top_k=2,
        tp_rank=0,
        tp_size=2,
        ep_size=1,
        strategy="resident",
        dtype=torch.bfloat16,
    )
    with pytest.raises(KernelSelectionError, match="divisible by 32"):
        Mxfp8MoEMethod(cfg_bad)


def test_mxfp8_expert_slicing_bank_runs_match_piece_slicing():
    E, H, I = 4, 256, 256
    cfg = MoEConfig(
        num_experts=E,
        hidden=H,
        intermediate=I,
        top_k=2,
        strategy="resident",
        dtype=torch.bfloat16,
    )
    slicing = Mxfp8MoEMethod(cfg).expert_slicing()
    assert slicing.alignment == 32

    g = torch.Generator().manual_seed(5)
    pieces = {}
    for proj in ("gate", "up"):
        pieces[proj] = (torch.randn(E, I, H, generator=g) * 0.5).to(torch.float8_e4m3fn)
        pieces[f"{proj}_scale"] = torch.randint(
            122, 130, (E, I, H // 32), dtype=torch.uint8, generator=g
        )
    pieces["down"] = (torch.randn(E, H, I, generator=g) * 0.5).to(torch.float8_e4m3fn)
    pieces["down_scale"] = torch.randint(
        122, 130, (E, H, I // 32), dtype=torch.uint8, generator=g
    )

    def pack(p, width):
        lay = slicing.layout_at(width)
        banks = {
            r: torch.zeros((E, *s.shape), dtype=s.dtype)
            for r, s in lay.items()
            if not s.resident
        }
        slicing.kernel.pack(p, slicing.config_at(width), banks)
        return banks

    stored, view = Interval(0, I), Interval(I // 2, I)
    wide = pack(slicing.slice_pieces(pieces, stored), stored.width)
    narrow = pack(slicing.slice_pieces(pieces, view), view.width)
    for role, runs in slicing.bank_runs(stored, view).items():
        rows = wide[role].reshape(E, -1).view(torch.uint8)
        fetched = torch.stack([runs.gather(rows[e]) for e in range(E)])
        assert torch.equal(fetched, narrow[role].reshape(E, -1).view(torch.uint8)), role


@pytest.mark.parametrize("scale_name", ["weight_scale", "weight_scale_inv"])
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("mode", ["ep2", "tp2"])
def test_qwen35_iter_expert_pieces_mxfp8_ep_and_tp(
    tmp_path: Path, scale_name: str, parallel: bool, mode: str
):
    L, E, H, I = 1, 4, 64, 64
    g = torch.Generator().manual_seed(17)
    tensors: dict[str, torch.Tensor] = {}
    for e in range(E):
        base = f"model.language_model.layers.0.mlp.experts.{e}"
        for proj, (r, c) in (
            ("gate", (I, H)),
            ("up", (I, H)),
            ("down", (H, I)),
        ):
            tensors[f"{base}.{proj}_proj.weight"] = (
                torch.randn(r, c, generator=g) * 0.5
            ).to(torch.float8_e4m3fn)
            tensors[f"{base}.{proj}_proj.{scale_name}"] = torch.randint(
                122, 130, (r, c // 32), dtype=torch.uint8, generator=g
            )
    safetensors.torch.save_file(tensors, str(tmp_path / "model.safetensors"))

    qcfg = ModelOptConfig(
        {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.language_model.layers.0.mlp.experts.0.gate_proj": {
                    "quant_algo": "MXFP8",
                    "group_size": 32,
                }
            },
        }
    )
    set_quant_config(qcfg)
    cfg = SimpleNamespace(
        num_layers=L,
        num_moe_layers=L,
        num_experts=E,
        hidden_size=H,
        moe_intermediate_size=I,
        moe_ep=(mode == "ep2"),
    )

    try:
        for rank in (0, 1):
            _set_tp(rank, 2)
            pieces = list(
                iter_expert_pieces(
                    str(tmp_path),
                    cfg,
                    QuantKind.MXFP8,
                    parallel=parallel,
                    workers=2,
                )
            )
            if mode == "ep2":
                assert len(pieces) == E // 2
                seen = {e0: p for _, e0, _, p in pieces}
                assert set(seen) == {0, 1}
                for local_e, p in seen.items():
                    orig_e = rank * (E // 2) + local_e
                    base = f"model.language_model.layers.0.mlp.experts.{orig_e}"
                    assert torch.equal(
                        p["gate"][0], tensors[f"{base}.gate_proj.weight"]
                    )
                    assert torch.equal(
                        p["down_scale"][0],
                        tensors[f"{base}.down_proj.{scale_name}"],
                    )
            else:
                assert len(pieces) == E
                seen = {e0: p for _, e0, _, p in pieces}
                assert set(seen) == {0, 1, 2, 3}
                lo, hi = rank * (I // 2), (rank + 1) * (I // 2)
                for e, p in seen.items():
                    base = f"model.language_model.layers.0.mlp.experts.{e}"
                    assert torch.equal(
                        p["gate"][0], tensors[f"{base}.gate_proj.weight"][lo:hi]
                    )
                    assert torch.equal(
                        p["gate_scale"][0],
                        tensors[f"{base}.gate_proj.{scale_name}"][lo:hi],
                    )
                    assert torch.equal(
                        p["down"][0], tensors[f"{base}.down_proj.weight"][:, lo:hi]
                    )
                    assert torch.equal(
                        p["down_scale"][0],
                        tensors[f"{base}.down_proj.{scale_name}"][
                            :, lo // 32 : hi // 32
                        ],
                    )
    finally:
        _set_tp(0, 1)


def test_mxfp8_moe_triton_sm89_offline_compile():
    target = GPUTarget("cuda", 89, 32)
    dec_sig = {
        "a_ptr": "*bf16",
        "w_ptr": "*u8",
        "s_ptr": "*u8",
        "c_ptr": "*bf16",
        "topk_weights_ptr": "*fp32",
        "topk_ids_ptr": "*i32",
        "total_routes": "i32",
        "N": "i32",
        "K": "i32",
        "stride_am": "i32",
        "stride_ak": "i32",
        "stride_we": "i32",
        "stride_wn": "i32",
        "stride_wk": "i32",
        "stride_se": "i32",
        "stride_sn": "i32",
        "stride_sk": "i32",
        "stride_cm": "i32",
        "stride_ck": "i32",
        "stride_cn": "i32",
        "stride_twm": "i32",
        "stride_twk": "i32",
        "stride_tidm": "i32",
        "stride_tidk": "i32",
    }
    src_d = ASTSource(
        fn=_decode_mxfp8_moe_kernel,
        signature=dec_sig,
        constexprs={
            "BLOCK_N": 16,
            "BLOCK_K": 128,
            "TOP_K": 8,
            "A_ROW_IS_ROUTE": True,
            "MUL_ROUTED_WEIGHT": True,
            "compute_type": triton.language.bfloat16,
        },
    )
    assert triton.compile(src_d, target=target, options={"num_warps": 4}).asm["ptx"]

    pref_sig = {
        "a_ptr": "*bf16",
        "w_ptr": "*u8",
        "s_ptr": "*u8",
        "c_ptr": "*bf16",
        "topk_weights_ptr": "*fp32",
        "sorted_token_ids_ptr": "*i32",
        "expert_ids_ptr": "*i32",
        "num_tokens_post_padded_ptr": "*i32",
        "N": "i32",
        "K": "i32",
        "EM": "i32",
        "num_valid_tokens": "i32",
        "stride_am": "i32",
        "stride_ak": "i32",
        "stride_we": "i32",
        "stride_wn": "i32",
        "stride_wk": "i32",
        "stride_se": "i32",
        "stride_sn": "i32",
        "stride_sk": "i32",
        "stride_cm": "i32",
        "stride_cn": "i32",
        "stride_tw": "i32",
    }
    src_p = ASTSource(
        fn=_prefill_mxfp8_moe_kernel,
        signature=pref_sig,
        constexprs={
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8,
            "MUL_ROUTED_WEIGHT": True,
            "top_k": 1,
            "compute_type": triton.language.bfloat16,
        },
    )
    assert triton.compile(
        src_p, target=target, options={"num_warps": 4, "num_stages": 3}
    ).asm["ptx"]


@pytest.mark.skipif(
    not Path("/var/tmp/dec10_ckpt_meta/mph_q4_mxfp8/config.json").exists(),
    reason="local mph/Qwen4-35B-A3B-MXFP8 metadata not staged",
)
@pytest.mark.parametrize("moe_ep", [True, False])
def test_real_mph_qwen4_mxfp8_builds_at_tp2(moe_ep: bool):
    from freetoken.models.qwen4_exp.config import parse_config
    from freetoken.models.qwen4_exp.model import Qwen4ExpForConditionalGeneration
    from freetoken.models.register import checkpoint_quant_config, get_model_spec
    from freetoken.utils.hf import cached_load_hf_config

    meta_dir = "/var/tmp/dec10_ckpt_meta/mph_q4_mxfp8"
    hf_cfg = cached_load_hf_config(meta_dir)
    spec = get_model_spec(hf_cfg.architectures[0])
    qcfg = checkpoint_quant_config(meta_dir, hf_cfg, spec)
    set_quant_config(qcfg)
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        _set_tp(0, 2)
        cfg = dataclasses.replace(
            parse_config(hf_cfg), moe_strategy="fused", moe_ep=moe_ep, quant=qcfg
        )
        with torch.device("meta"):
            model = Qwen4ExpForConditionalGeneration(cfg)
        ex = model.model.layers.op_list[0].mlp.experts
        assert isinstance(ex.quant_method, Mxfp8MoEMethod)
        assert isinstance(ex.quant_method.kernel, TritonMxfp8MoEKernel)
        assert ex.ep_size == (2 if moe_ep else 1)
        assert ex.num_experts == (128 if moe_ep else 256)
    finally:
        torch.set_default_dtype(prev_dtype)
        _set_tp(0, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("is_prefill", [False, True])
def test_mxfp8_moe_cuda_ep2_inactive_routes_parity(is_prefill: bool):
    """Live CUDA check: EP=2 partial sums with -1 inactive routes match full TP=1 output."""
    torch.manual_seed(31)
    dev = torch.device("cuda")
    M, E, H, I, top_k = (24 if is_prefill else 3), 8, 256, 128, 2
    x = torch.randn(M, H, device=dev, dtype=torch.bfloat16) * 0.2
    gu = (torch.randn(E, 2 * I, H, device=dev) * 0.25).to(torch.float8_e4m3fn)
    gus = torch.randint(124, 129, (E, 2 * I, H // 32), device=dev, dtype=torch.uint8)
    dn = (torch.randn(E, H, I, device=dev) * 0.25).to(torch.float8_e4m3fn)
    dns = torch.randint(124, 129, (E, H, I // 32), device=dev, dtype=torch.uint8)
    ids = torch.randint(0, E, (M, top_k), device=dev, dtype=torch.int32)
    w = torch.softmax(torch.randn(M, top_k, device=dev, dtype=torch.float32), dim=-1)

    if is_prefill:
        ref = fused_experts_mxfp8(x, gu, gus, dn, dns, w, ids, E)
    else:
        ref = fused_experts_decode_mxfp8(x, gu, gus, dn, dns, w, ids)

    partials = []
    half = E // 2
    for rank in (0, 1):
        lo, hi = rank * half, (rank + 1) * half
        local_mask = (ids >= lo) & (ids < hi)
        local_ids = torch.where(local_mask, ids - lo, -1)
        local_w = torch.where(local_mask, w, 0.0)
        if is_prefill:
            p = fused_experts_mxfp8(
                x,
                gu[lo:hi],
                gus[lo:hi],
                dn[lo:hi],
                dns[lo:hi],
                local_w,
                local_ids,
                half,
                has_inactive=True,
            )
        else:
            p = fused_experts_decode_mxfp8(
                x,
                gu[lo:hi],
                gus[lo:hi],
                dn[lo:hi],
                dns[lo:hi],
                local_w,
                local_ids,
            )
        partials.append(p)

    ep_out = partials[0] + partials[1]
    torch.testing.assert_close(ep_out.float(), ref.float(), rtol=2e-2, atol=2e-2)
