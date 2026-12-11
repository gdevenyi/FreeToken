"""TP > 1 sharding and forward parity for checkpoint-quantized GDN, QSA, shared expert,
LM head, and quantized vision projections.

Covers the Dec 9–10 multi-GPU quantized checkpoints:
- ModelOpt MIXED_PRECISION MXFP8 dense (including quantized ``in_proj_a/b``, ``index_qk_proj``,
  ``shared_expert``, ``lm_head``, and quantized ViT blocks with non-16-aligned NVFP4 MLP) + NVFP4
  experts + ``--ple-table`` override over NVFP4 PLE shards
  (``local-inference-lab/Qwen3.8-Flash-Next-NVFP4``, ``local-inference-lab/Qwen4-35B-A3B-NVFP4``).
- compressed-tensors 128x128 block-FP8 dense + NVFP4 experts
  (``kenwaylabs/Qwen4-35B-A3B-NVFP4-FP8-Attn``, ``Qwen/Qwen3.8-Flash-Next-FP8``).
- compressed-tensors per-channel FP8 dense + NVFP4 experts
  (``primitive-ai/Qwen3.8-Flash-Next-mixed-NVFP4-FP8``).
- Static per-tensor FP8 (with ``input_scale``), NVFP4 dense, and BF16 / load-time FP8 regression.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re
from types import SimpleNamespace

import freetoken.distributed.info as dist_info
import pytest
import torch
from freetoken.distributed import ParallelGroup, ParallelState, set_tp_info
from freetoken.distributed.plan import set_parallel_state, shard_weights
from freetoken.kernel.triton.mxfp8_linear import mxfp8_dequant
from freetoken.layers import rotary, set_rope_device
from freetoken.layers.linear_attn.gdn import GatedDeltaNet
from freetoken.layers.quantization import (
    Fp8BlockLinearMethod,
    Fp8TensorLinearMethod,
    Mxfp8LinearMethod,
    Nvfp4LinearMethod,
    QuantConfig,
    UnquantizedLinearMethod,
    set_quant_config,
)
from freetoken.layers.quantization.names import NameMap
from freetoken.models.qwen3_vl.vision import VisionMLP, vision_mlp_can_shard
from freetoken.models.qwen4_exp.config import parse_config
from freetoken.models.qwen4_exp.model import (
    Qwen4ExpForCausalLM,
    Qwen4ExpForConditionalGeneration,
)
from freetoken.models.qwen4_exp.weight import (
    _EXPERT_RE,
    _DenseReader,
    _dequant_emitted,
    _dequant_fp8_block,
    _rename,
    _shard,
    dense_emitter,
)
from freetoken.models.register import checkpoint_quant_config, get_model_spec
from freetoken.utils.hf import merged_quantization_config

_LM = "model.language_model"
_META_ROOT = pathlib.Path("/var/tmp/dec10_ckpt_meta")

_ST_DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "I64": torch.int64,
    "I32": torch.int32,
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
}


@pytest.fixture(autouse=True)
def _restore_dist_and_dtype():
    prev_info = dist_info._TP_INFO
    prev_dtype = torch.get_default_dtype()
    prev_rope = rotary._ROPE_DEVICE
    set_rope_device(torch.device("cpu"))
    try:
        yield
    finally:
        dist_info._TP_INFO = prev_info
        set_parallel_state(None)
        set_quant_config(None)
        torch.set_default_dtype(prev_dtype)
        rotary.get_rope.cache_clear()
        set_rope_device(prev_rope)


def _enter_tp(rank: int, world: int, *, uses_shard_specs: bool = False) -> None:
    dist_info._TP_INFO = None
    set_tp_info(rank=rank, size=world)
    set_parallel_state(
        ParallelState(tp=ParallelGroup(rank, world), uses_shard_specs=uses_shard_specs)
    )


def _qwen4_name_map() -> NameMap:
    spec = get_model_spec("Qwen4ExpForConditionalGeneration")
    return NameMap(
        roots=spec.checkpoint_roots,
        segments=spec.checkpoint_segments,
        packed=spec.packed_modules_mapping,
    )


def _qwen4_packed() -> tuple[tuple[str, tuple[str, ...]], ...]:
    return get_model_spec("Qwen4ExpForConditionalGeneration").packed_modules_mapping


def _make_mxfp8_quant(
    quantize_ba: bool = True, quantize_lm_head: bool = False
) -> QuantConfig:
    ql: dict[str, dict] = {
        f"{_LM}.layers.0.linear_attn.in_proj_qkv": {
            "quant_algo": "MXFP8",
            "group_size": 32,
        },
        f"{_LM}.layers.0.linear_attn.in_proj_z": {
            "quant_algo": "MXFP8",
            "group_size": 32,
        },
        f"{_LM}.layers.0.linear_attn.out_proj": {
            "quant_algo": "MXFP8",
            "group_size": 32,
        },
        f"{_LM}.layers.0.mlp.shared_expert.gate_proj": {
            "quant_algo": "MXFP8",
            "group_size": 32,
        },
        f"{_LM}.layers.0.mlp.shared_expert.up_proj": {
            "quant_algo": "MXFP8",
            "group_size": 32,
        },
        f"{_LM}.layers.0.mlp.shared_expert.down_proj": {
            "quant_algo": "MXFP8",
            "group_size": 32,
        },
        f"{_LM}.layers.3.self_attn.q_proj": {"quant_algo": "MXFP8", "group_size": 32},
        f"{_LM}.layers.3.self_attn.k_proj": {"quant_algo": "MXFP8", "group_size": 32},
        f"{_LM}.layers.3.self_attn.v_proj": {"quant_algo": "MXFP8", "group_size": 32},
        f"{_LM}.layers.3.self_attn.o_proj": {"quant_algo": "MXFP8", "group_size": 32},
        f"{_LM}.layers.3.self_attn.indexer.index_qk_proj": {
            "quant_algo": "MXFP8",
            "group_size": 32,
        },
    }
    if quantize_ba:
        ql[f"{_LM}.layers.0.linear_attn.in_proj_a"] = {
            "quant_algo": "MXFP8",
            "group_size": 32,
        }
        ql[f"{_LM}.layers.0.linear_attn.in_proj_b"] = {
            "quant_algo": "MXFP8",
            "group_size": 32,
        }
    if quantize_lm_head:
        ql["lm_head"] = {"quant_algo": "MXFP8", "group_size": 32}
    hf = SimpleNamespace(
        quantization_config={
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "ignore": [] if quantize_lm_head else ["lm_head"],
            "quantized_layers": ql,
        }
    )
    return QuantConfig.from_hf(hf, name_map=_qwen4_name_map())


def _make_block_fp8_quant() -> QuantConfig:
    hf = SimpleNamespace(
        quantization_config={
            "quant_method": "compressed-tensors",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "block",
                        "block_structure": [128, 128],
                        "symmetric": True,
                        "dynamic": False,
                    },
                    "input_activations": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "group",
                        "group_size": 128,
                        "symmetric": True,
                        "dynamic": True,
                    },
                }
            },
            "ignore": [
                "lm_head",
                "re:.*in_proj_a$",
                "re:.*in_proj_b$",
                "re:.*indexer.*",
            ],
        }
    )
    return QuantConfig.from_hf(hf, name_map=_qwen4_name_map())


def _make_channel_fp8_quant(*, static_input: bool = False) -> QuantConfig:
    act = (
        {
            "num_bits": 8,
            "type": "float",
            "strategy": "tensor",
            "symmetric": True,
            "dynamic": False,
        }
        if static_input
        else {
            "num_bits": 8,
            "type": "float",
            "strategy": "token",
            "symmetric": True,
            "dynamic": True,
        }
    )
    hf = SimpleNamespace(
        quantization_config={
            "quant_method": "compressed-tensors",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "channel",
                        "symmetric": True,
                        "dynamic": False,
                    },
                    "input_activations": act,
                }
            },
            "ignore": ["re:.*in_proj_a$", "re:.*in_proj_b$"],
        }
    )
    return QuantConfig.from_hf(hf, name_map=_qwen4_name_map())


def _make_nvfp4_quant() -> QuantConfig:
    ql = {
        f"{_LM}.layers.0.linear_attn.{p}": {
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
        }
        for p in ("in_proj_qkv", "in_proj_z", "out_proj")
    }
    hf = SimpleNamespace(
        quantization_config={
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "ignore": ["lm_head"],
            "quantized_layers": ql,
        }
    )
    return QuantConfig.from_hf(hf, name_map=_qwen4_name_map())


def _toy_shard_cfg(
    *,
    num_qo_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 128,
    num_key_heads: int = 4,
    key_head_dim: int = 128,
    num_value_heads: int = 8,
    value_head_dim: int = 128,
):
    g = SimpleNamespace(
        num_key_heads=num_key_heads,
        key_head_dim=key_head_dim,
        num_value_heads=num_value_heads,
        value_head_dim=value_head_dim,
    )
    return SimpleNamespace(
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        linear_attention_group=lambda: g,
    )


def _dequant_nvfp4_cpu(
    weight: torch.Tensor, scale: torch.Tensor, w_global: torch.Tensor
) -> torch.Tensor:
    lut = torch.tensor(
        [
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
        ],
        dtype=torch.float32,
    )
    lo = lut[(weight & 0x0F).long()]
    hi = lut[((weight >> 4) & 0x0F).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(weight.shape[0], weight.shape[1] * 2)
    s = scale.to(torch.float32).repeat_interleave(16, dim=1)
    g = w_global.to(torch.float32).unsqueeze(1)
    return vals * s * g


def _rand_fp8(rows: int, cols: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, cols, generator=g) * 0.5).to(torch.float8_e4m3fn)


# --------------------------------------------------------------------------- #
# 1. GDN TP > 1 construction across every checkpoint quantization scheme
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "kind,qcfg_fn,expect_qkvz,expect_ba,expect_out",
    [
        (
            "mxfp8_with_ba",
            lambda: _make_mxfp8_quant(True),
            Mxfp8LinearMethod,
            Mxfp8LinearMethod,
            Mxfp8LinearMethod,
        ),
        (
            "mxfp8_bf16_ba",
            lambda: _make_mxfp8_quant(False),
            Mxfp8LinearMethod,
            UnquantizedLinearMethod,
            Mxfp8LinearMethod,
        ),
        (
            "block_fp8",
            _make_block_fp8_quant,
            Fp8BlockLinearMethod,
            UnquantizedLinearMethod,
            Fp8BlockLinearMethod,
        ),
        (
            "channel_fp8",
            lambda: _make_channel_fp8_quant(static_input=False),
            Fp8TensorLinearMethod,
            UnquantizedLinearMethod,
            Fp8TensorLinearMethod,
        ),
        (
            "static_fp8",
            lambda: _make_channel_fp8_quant(static_input=True),
            Fp8TensorLinearMethod,
            UnquantizedLinearMethod,
            Fp8TensorLinearMethod,
        ),
        (
            "nvfp4",
            _make_nvfp4_quant,
            Nvfp4LinearMethod,
            UnquantizedLinearMethod,
            Nvfp4LinearMethod,
        ),
    ],
)
def test_gdn_constructs_at_tp2_for_all_quant_schemes(
    kind, qcfg_fn, expect_qkvz, expect_ba, expect_out
):
    qcfg = qcfg_fn()
    for rank in (0, 1):
        _enter_tp(rank, 2, uses_shard_specs=False)
        with torch.device("meta"):
            gdn = GatedDeltaNet(
                hidden_size=256,
                num_k_heads=4,
                num_v_heads=8,
                head_k_dim=128,
                head_v_dim=128,
                conv_kernel_size=4,
                rms_norm_eps=1e-6,
                layer_id=0,
                quant_config=qcfg,
                prefix="model.layers.0.linear_attn",
            )
        assert gdn._split_in_proj is True
        assert isinstance(gdn.in_proj_qkvz.quant_method, expect_qkvz)
        assert isinstance(gdn.in_proj_ba.quant_method, expect_ba)
        assert isinstance(gdn.out_proj.quant_method, expect_out)
        # Local dimensions at TP=2: 2 k-heads (256), 4 v-heads (512) -> conv_dim=1024, value_dim=512
        assert tuple(gdn.in_proj_qkvz.weight.shape) == (
            1536,
            128 if kind == "nvfp4" else 256,
        )
        assert tuple(gdn.in_proj_ba.weight.shape) == (8, 256)
        assert tuple(gdn.out_proj.weight.shape) == (
            256,
            256 if kind == "nvfp4" else 512,
        )
        assert tuple(gdn.conv1d.weight.shape) == (1024, 1, 4)
        assert tuple(gdn.A_log.shape) == (4,)
        assert tuple(gdn.dt_bias.shape) == (4,)
        # When in_proj_ba is quantized (MXFP8), the BF16 in-kernel fold must be disabled cleanly
        if expect_ba is not UnquantizedLinearMethod:
            assert (
                gdn._ba_weight_off(
                    torch.empty(1, 256, dtype=torch.bfloat16, device="meta")
                )
                is not None
            )


def test_gdn_ba_only_quantized_agrees_between_layer_and_dense_reader():
    """If only in_proj_a/b is quantized while in_proj_qkv/z is bf16, both GatedDeltaNet and
    _DenseReader must split into in_proj_qkvz + in_proj_ba."""
    hf = SimpleNamespace(
        quantization_config={
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "ignore": ["lm_head"],
            "quantized_layers": {
                f"{_LM}.layers.0.linear_attn.in_proj_a": {
                    "quant_algo": "MXFP8",
                    "group_size": 32,
                },
                f"{_LM}.layers.0.linear_attn.in_proj_b": {
                    "quant_algo": "MXFP8",
                    "group_size": 32,
                },
            },
        }
    )
    qcfg = QuantConfig.from_hf(hf, name_map=_qwen4_name_map())
    _enter_tp(0, 2, uses_shard_specs=False)
    with torch.device("meta"):
        gdn = GatedDeltaNet(
            hidden_size=256,
            num_k_heads=4,
            num_v_heads=8,
            head_k_dim=64,
            head_v_dim=64,
            conv_kernel_size=4,
            rms_norm_eps=1e-6,
            layer_id=0,
            quant_config=qcfg,
            prefix="model.layers.0.linear_attn",
        )
    assert gdn._split_in_proj is True
    assert isinstance(gdn.in_proj_qkvz.quant_method, UnquantizedLinearMethod)
    assert isinstance(gdn.in_proj_ba.quant_method, Mxfp8LinearMethod)

    reader = _DenseReader(qcfg, _qwen4_packed())
    assert reader.target("model.layers.0.linear_attn.in_proj_qkv")[0].endswith(
        ".in_proj_qkvz"
    )
    assert reader.target("model.layers.0.linear_attn.in_proj_a")[0].endswith(
        ".in_proj_ba"
    )


def test_gdn_bf16_and_load_time_fp8_regression_at_tp2():
    """Unquantized BF16 and load-time dynamic_fp8 / int8_dense paths keep exact TP=2 shapes."""
    _enter_tp(1, 2, uses_shard_specs=False)
    with torch.device("meta"):
        gdn_bf16 = GatedDeltaNet(
            hidden_size=256,
            num_k_heads=4,
            num_v_heads=8,
            head_k_dim=64,
            head_v_dim=64,
            conv_kernel_size=4,
            rms_norm_eps=1e-6,
            layer_id=0,
            quant_config=None,
            prefix="model.layers.0.linear_attn",
        )
        gdn_dyn = GatedDeltaNet(
            hidden_size=256,
            num_k_heads=4,
            num_v_heads=8,
            head_k_dim=64,
            head_v_dim=64,
            conv_kernel_size=4,
            rms_norm_eps=1e-6,
            layer_id=0,
            quant_config=None,
            prefix="model.layers.0.linear_attn",
            dynamic_fp8=True,
            fp8_channel=True,
        )
    assert gdn_bf16._split_in_proj is False
    assert tuple(gdn_bf16.in_proj.weight.shape) == (2 * 128 + 2 * 256 + 8, 256)
    assert tuple(gdn_dyn.in_proj_qkvz.weight.shape) == (2 * 128 + 2 * 256, 256)
    assert tuple(gdn_dyn.in_proj_qkvz.weight_scale.shape) == (2 * 128 + 2 * 256,)
    assert tuple(gdn_dyn.in_proj_ba.weight.shape) == (8, 256)


# --------------------------------------------------------------------------- #
# 2. Exact TP=2 vs TP=1 numerical parity for MXFP8, Block-FP8, Per-Channel FP8,
#    Static Per-Tensor FP8, and NVFP4 projections
# --------------------------------------------------------------------------- #
def test_mxfp8_gdn_qsa_shared_expert_and_lm_head_tp2_numerical_parity():
    torch.manual_seed(7)
    H = 256
    cfg = _toy_shard_cfg(
        num_qo_heads=4,
        num_kv_heads=2,
        head_dim=64,
        num_key_heads=4,
        key_head_dim=64,
        num_value_heads=8,
        value_head_dim=64,
    )
    kd, vd, nv = 4 * 64, 8 * 64, 8
    conv_dim = 2 * kd + vd
    qcfg = _make_mxfp8_quant(quantize_ba=True, quantize_lm_head=True)
    reader = _DenseReader(qcfg, _qwen4_packed())

    def mxfp8_pair(rows: int, cols: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        w = _rand_fp8(rows, cols, seed)
        s = torch.randint(120, 134, (rows, cols // 32), dtype=torch.uint8, generator=g)
        return w, s

    # Build raw checkpoint tensors for GDN (in_proj_{qkv,z,b,a}, out_proj), QSA, shared_expert, lm_head
    raw = {}
    for key, r, c, seed in [
        ("model.layers.0.linear_attn.in_proj_qkv", conv_dim, H, 1),
        ("model.layers.0.linear_attn.in_proj_z", vd, H, 2),
        ("model.layers.0.linear_attn.in_proj_b", nv, H, 3),
        ("model.layers.0.linear_attn.in_proj_a", nv, H, 4),
        ("model.layers.0.linear_attn.out_proj", H, vd, 5),
        ("model.layers.0.mlp.shared_expert.gate_proj", 128, H, 6),
        ("model.layers.0.mlp.shared_expert.up_proj", 128, H, 7),
        ("model.layers.0.mlp.shared_expert.down_proj", H, 128, 8),
        ("model.layers.3.self_attn.q_proj", 4 * 2 * 64, H, 9),
        ("model.layers.3.self_attn.k_proj", 2 * 64, H, 10),
        ("model.layers.3.self_attn.v_proj", 2 * 64, H, 11),
        ("model.layers.3.self_attn.o_proj", H, 4 * 64, 12),
        ("lm_head", 64, H, 13),
    ]:
        w, s = mxfp8_pair(r, c, seed)
        raw[f"{key}.weight"] = w
        raw[f"{key}.weight_scale"] = (
            s  # ModelOpt MXFP8 uses weight_scale -> aliased to weight_scale_inv
        )

    fused = {}
    for name, tensor in raw.items():
        emitted = reader.add(name, tensor)
        assert emitted is not None
        for k, v in emitted:
            fused[k] = v
    assert not reader.pending

    sharded = [
        {k: _shard(k, v, cfg, rank, 2) for k, v in fused.items()} for rank in (0, 1)
    ]

    x = torch.randn(3, H, dtype=torch.float32)

    # GDN in_proj_qkvz: head-sliced [q, k, v, z] matches unsharded TP=1 exactly
    w_qkvz_full = mxfp8_dequant(
        fused["model.layers.0.linear_attn.in_proj_qkvz.weight"],
        fused["model.layers.0.linear_attn.in_proj_qkvz.weight_scale_inv"],
        dtype=torch.float32,
    )
    q_f, k_f, v_f, z_f = (x @ w_qkvz_full.T).split([kd, kd, vd, vd], dim=-1)
    for rank in (0, 1):
        w_r = mxfp8_dequant(
            sharded[rank]["model.layers.0.linear_attn.in_proj_qkvz.weight"],
            sharded[rank]["model.layers.0.linear_attn.in_proj_qkvz.weight_scale_inv"],
            dtype=torch.float32,
        )
        q_r, k_r, v_r, z_r = (x @ w_r.T).split(
            [kd // 2, kd // 2, vd // 2, vd // 2], dim=-1
        )
        torch.testing.assert_close(q_r, q_f.chunk(2, dim=-1)[rank])
        torch.testing.assert_close(k_r, k_f.chunk(2, dim=-1)[rank])
        torch.testing.assert_close(v_r, v_f.chunk(2, dim=-1)[rank])
        torch.testing.assert_close(z_r, z_f.chunk(2, dim=-1)[rank])

    # GDN in_proj_ba (MXFP8)
    w_ba_full = mxfp8_dequant(
        fused["model.layers.0.linear_attn.in_proj_ba.weight"],
        fused["model.layers.0.linear_attn.in_proj_ba.weight_scale_inv"],
        dtype=torch.float32,
    )
    b_f, a_f = (x @ w_ba_full.T).split([nv, nv], dim=-1)
    for rank in (0, 1):
        w_r = mxfp8_dequant(
            sharded[rank]["model.layers.0.linear_attn.in_proj_ba.weight"],
            sharded[rank]["model.layers.0.linear_attn.in_proj_ba.weight_scale_inv"],
            dtype=torch.float32,
        )
        b_r, a_r = (x @ w_r.T).split([nv // 2, nv // 2], dim=-1)
        torch.testing.assert_close(b_r, b_f.chunk(2, dim=-1)[rank])
        torch.testing.assert_close(a_r, a_f.chunk(2, dim=-1)[rank])

    # GDN out_proj (row-parallel all_reduce sum)
    v_in = torch.randn(3, vd, dtype=torch.float32)
    w_out_full = mxfp8_dequant(
        fused["model.layers.0.linear_attn.out_proj.weight"],
        fused["model.layers.0.linear_attn.out_proj.weight_scale_inv"],
        dtype=torch.float32,
    )
    w_out_shards = [
        mxfp8_dequant(
            sharded[r]["model.layers.0.linear_attn.out_proj.weight"],
            sharded[r]["model.layers.0.linear_attn.out_proj.weight_scale_inv"],
            dtype=torch.float32,
        )
        for r in (0, 1)
    ]
    assert torch.equal(torch.cat(w_out_shards, dim=1), w_out_full)
    out_tp2 = sum(v_in.chunk(2, dim=-1)[r] @ w_out_shards[r].T for r in (0, 1))
    torch.testing.assert_close(out_tp2, v_in @ w_out_full.T, rtol=1e-4, atol=1e-4)

    # Shared expert SwiGLU (MXFP8)
    w_gu_full = mxfp8_dequant(
        fused["model.layers.0.mlp.shared_expert.gate_up_proj.weight"],
        fused["model.layers.0.mlp.shared_expert.gate_up_proj.weight_scale_inv"],
        dtype=torch.float32,
    )
    w_dn_full = mxfp8_dequant(
        fused["model.layers.0.mlp.shared_expert.down_proj.weight"],
        fused["model.layers.0.mlp.shared_expert.down_proj.weight_scale_inv"],
        dtype=torch.float32,
    )
    g_f, u_f = (x @ w_gu_full.T).chunk(2, dim=-1)
    se_full = (torch.nn.functional.silu(g_f) * u_f) @ w_dn_full.T
    se_tp2 = sum(
        (
            torch.nn.functional.silu(
                (
                    x
                    @ mxfp8_dequant(
                        sharded[r][
                            "model.layers.0.mlp.shared_expert.gate_up_proj.weight"
                        ],
                        sharded[r][
                            "model.layers.0.mlp.shared_expert.gate_up_proj.weight_scale_inv"
                        ],
                        dtype=torch.float32,
                    ).T
                ).chunk(2, dim=-1)[0]
            )
            * (
                x
                @ mxfp8_dequant(
                    sharded[r]["model.layers.0.mlp.shared_expert.gate_up_proj.weight"],
                    sharded[r][
                        "model.layers.0.mlp.shared_expert.gate_up_proj.weight_scale_inv"
                    ],
                    dtype=torch.float32,
                ).T
            ).chunk(2, dim=-1)[1]
        )
        @ mxfp8_dequant(
            sharded[r]["model.layers.0.mlp.shared_expert.down_proj.weight"],
            sharded[r]["model.layers.0.mlp.shared_expert.down_proj.weight_scale_inv"],
            dtype=torch.float32,
        ).T
        for r in (0, 1)
    )
    torch.testing.assert_close(se_tp2, se_full, rtol=1e-4, atol=1e-2)

    # MXFP8 lm_head (vocab-parallel all_gather)
    w_lm_full = mxfp8_dequant(
        fused["lm_head.weight"], fused["lm_head.weight_scale_inv"], dtype=torch.float32
    )
    logits_tp2 = torch.cat(
        [
            x
            @ mxfp8_dequant(
                sharded[r]["lm_head.weight"],
                sharded[r]["lm_head.weight_scale_inv"],
                dtype=torch.float32,
            ).T
            for r in (0, 1)
        ],
        dim=-1,
    )
    torch.testing.assert_close(logits_tp2, x @ w_lm_full.T, rtol=1e-5, atol=1e-5)


def test_block_fp8_gdn_qsa_shared_expert_tp2_numerical_parity():
    """128x128 block-FP8 (kenwaylabs / Qwen-FP8 layout): block-aligned head sharding."""
    torch.manual_seed(11)
    H = 256
    # All parts have per-rank rows divisible by 128:
    # k = 2*128 = 256 (128/rank), v = 4*128 = 512 (256/rank), q = 4*2*128 = 1024 (512/rank),
    # kv = 2*128 = 256 (128/rank), shared_expert inter = 256 (128/rank)
    cfg = _toy_shard_cfg(
        num_qo_heads=4,
        num_kv_heads=2,
        head_dim=128,
        num_key_heads=2,
        key_head_dim=128,
        num_value_heads=4,
        value_head_dim=128,
    )
    kd, vd = 2 * 128, 4 * 128
    qcfg = _make_block_fp8_quant()
    reader = _DenseReader(qcfg, _qwen4_packed())

    def blk_pair(rows: int, cols: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        w = _rand_fp8(rows, cols, seed)
        s = (torch.rand(rows // 128, cols // 128, generator=g) + 0.25).to(
            torch.bfloat16
        )
        return w, s

    raw = {}
    for key, r, c, seed in [
        ("model.layers.0.linear_attn.in_proj_qkv", 2 * kd + vd, H, 21),
        ("model.layers.0.linear_attn.in_proj_z", vd, H, 22),
        ("model.layers.0.linear_attn.out_proj", H, vd, 23),
        ("model.layers.0.mlp.shared_expert.gate_proj", 256, H, 24),
        ("model.layers.0.mlp.shared_expert.up_proj", 256, H, 25),
        ("model.layers.0.mlp.shared_expert.down_proj", H, 256, 26),
        ("model.layers.3.self_attn.q_proj", 4 * 2 * 128, H, 27),
        ("model.layers.3.self_attn.k_proj", 2 * 128, H, 28),
        ("model.layers.3.self_attn.v_proj", 2 * 128, H, 29),
        ("model.layers.3.self_attn.o_proj", H, 4 * 128, 30),
    ]:
        w, s = blk_pair(r, c, seed)
        raw[f"{key}.weight"] = w
        raw[f"{key}.weight_scale"] = (
            s  # compressed-tensors block-FP8 uses weight_scale -> weight_scale_inv
        )

    fused = {}
    for name, tensor in raw.items():
        emitted = reader.add(name, tensor)
        assert emitted is not None
        for k, v in emitted:
            fused[k] = v
    assert not reader.pending

    sharded = [{k: _shard(k, v, cfg, r, 2) for k, v in fused.items()} for r in (0, 1)]
    x = torch.randn(2, H, dtype=torch.bfloat16)

    # in_proj_qkvz: block-scale shape [8, 2] -> [4, 2] per rank; head outputs match TP=1
    assert sharded[0][
        "model.layers.0.linear_attn.in_proj_qkvz.weight_scale_inv"
    ].shape == (6, 2)
    w_full = _dequant_fp8_block(
        fused["model.layers.0.linear_attn.in_proj_qkvz.weight"],
        fused["model.layers.0.linear_attn.in_proj_qkvz.weight_scale_inv"],
    ).float()
    q_f, k_f, v_f, z_f = (x.float() @ w_full.T).split([kd, kd, vd, vd], dim=-1)
    for r in (0, 1):
        w_r = _dequant_fp8_block(
            sharded[r]["model.layers.0.linear_attn.in_proj_qkvz.weight"],
            sharded[r]["model.layers.0.linear_attn.in_proj_qkvz.weight_scale_inv"],
        ).float()
        q_r, k_r, v_r, z_r = (x.float() @ w_r.T).split(
            [kd // 2, kd // 2, vd // 2, vd // 2], dim=-1
        )
        torch.testing.assert_close(q_r, q_f.chunk(2, dim=-1)[r])
        torch.testing.assert_close(k_r, k_f.chunk(2, dim=-1)[r])
        torch.testing.assert_close(v_r, v_f.chunk(2, dim=-1)[r])
        torch.testing.assert_close(z_r, z_f.chunk(2, dim=-1)[r])

    # out_proj + o_proj partial sums
    for key, in_dim in [
        ("model.layers.0.linear_attn.out_proj", vd),
        ("model.layers.3.self_attn.o_proj", 4 * 128),
    ]:
        inp = torch.randn(2, in_dim, dtype=torch.float32)
        wf = _dequant_fp8_block(
            fused[f"{key}.weight"], fused[f"{key}.weight_scale_inv"]
        ).float()
        tp2 = sum(
            inp.chunk(2, dim=-1)[r]
            @ _dequant_fp8_block(
                sharded[r][f"{key}.weight"], sharded[r][f"{key}.weight_scale_inv"]
            )
            .float()
            .T
            for r in (0, 1)
        )
        torch.testing.assert_close(tp2, inp @ wf.T, rtol=1e-4, atol=1e-4)


def test_per_channel_and_static_fp8_tp2_sharding_and_replicated_1d_row_scales():
    """Per-channel FP8 (primitive-ai) and static per-tensor FP8 (with scalar input_scale):
    1D per-row scales on row-parallel linears stay replicated, column-parallel scales split by head,
    and scalar input_scale stays replicated."""
    torch.manual_seed(19)
    H = 128
    cfg = _toy_shard_cfg(
        num_qo_heads=4,
        num_kv_heads=2,
        head_dim=32,
        num_key_heads=4,
        key_head_dim=32,
        num_value_heads=8,
        value_head_dim=32,
    )
    kd, vd = 4 * 32, 8 * 32
    qcfg = _make_channel_fp8_quant(static_input=True)
    reader = _DenseReader(qcfg, _qwen4_packed())

    raw = {}
    for key, r, c, seed in [
        ("model.layers.0.linear_attn.in_proj_qkv", 2 * kd + vd, H, 31),
        ("model.layers.0.linear_attn.in_proj_z", vd, H, 32),
        ("model.layers.0.linear_attn.out_proj", H, vd, 33),
        ("model.layers.3.self_attn.o_proj", H, 4 * 32, 34),
        ("lm_head", 32, H, 35),
    ]:
        g = torch.Generator().manual_seed(seed)
        raw[f"{key}.weight"] = _rand_fp8(r, c, seed)
        raw[f"{key}.weight_scale"] = torch.rand(r, 1, generator=g) + 0.1
        raw[f"{key}.input_scale"] = torch.tensor(0.5 + 0.01 * seed)

    fused = {}
    for name, tensor in raw.items():
        emitted = reader.add(name, tensor)
        assert emitted is not None
        for k, v in emitted:
            fused[k] = v
    assert not reader.pending

    sharded = [{k: _shard(k, v, cfg, r, 2) for k, v in fused.items()} for r in (0, 1)]

    # Row-parallel 1D weight_scale must stay replicated [H], NOT crash with dim=1 chunk
    for key in (
        "model.layers.0.linear_attn.out_proj",
        "model.layers.3.self_attn.o_proj",
    ):
        for r in (0, 1):
            assert sharded[r][f"{key}.weight_scale"].shape == (H,)
            assert sharded[r][f"{key}.weight_scale"].equal(fused[f"{key}.weight_scale"])
            assert sharded[r][f"{key}.input_scale"].ndim == 0
            assert sharded[r][f"{key}.input_scale"].equal(fused[f"{key}.input_scale"])

    # lm_head 1D weight_scale shards along vocab dim 0, scalar input_scale stays replicated
    assert sharded[0]["lm_head.weight_scale"].shape == (16,)
    assert sharded[1]["lm_head.weight_scale"].shape == (16,)
    assert sharded[0]["lm_head.input_scale"].ndim == 0

    # Numerical check on out_proj with per-row scales
    v_in = torch.randn(2, vd, dtype=torch.float32)
    wf = (
        fused["model.layers.0.linear_attn.out_proj.weight"].float()
        * fused["model.layers.0.linear_attn.out_proj.weight_scale"][:, None]
    )
    tp2 = sum(
        v_in.chunk(2, dim=-1)[r]
        @ (
            sharded[r]["model.layers.0.linear_attn.out_proj.weight"].float()
            * sharded[r]["model.layers.0.linear_attn.out_proj.weight_scale"][:, None]
        ).T
        for r in (0, 1)
    )
    torch.testing.assert_close(tp2, v_in @ wf.T, rtol=1e-5, atol=1e-5)


def test_nvfp4_gdn_tp2_numerical_parity():
    """NVFP4 GDN in_proj_qkvz and out_proj shard weight, weight_scale, and weight_global cleanly."""
    torch.manual_seed(29)
    H = 128
    cfg = _toy_shard_cfg(
        num_key_heads=4, key_head_dim=32, num_value_heads=8, value_head_dim=32
    )
    kd, vd = 4 * 32, 8 * 32
    qcfg = _make_nvfp4_quant()
    reader = _DenseReader(qcfg, _qwen4_packed())

    def nv4_part(rows: int, cols: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        return (
            torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g),
            (torch.rand(rows, cols // 16, generator=g) + 0.2).to(torch.float8_e4m3fn),
            torch.tensor(0.3 + 0.05 * seed, dtype=torch.float32),
        )

    raw = {}
    for key, r, c, seed in [
        ("model.layers.0.linear_attn.in_proj_qkv", 2 * kd + vd, H, 1),
        ("model.layers.0.linear_attn.in_proj_z", vd, H, 2),
        ("model.layers.0.linear_attn.out_proj", H, vd, 3),
    ]:
        w, s, g2 = nv4_part(r, c, seed)
        raw[f"{key}.weight"] = w
        raw[f"{key}.weight_scale"] = s
        raw[f"{key}.weight_scale_2"] = g2

    fused = {}
    for name, tensor in raw.items():
        emitted = reader.add(name, tensor)
        assert emitted is not None
        for k, v in emitted:
            fused[k] = v
    assert not reader.pending

    sharded = [{k: _shard(k, v, cfg, r, 2) for k, v in fused.items()} for r in (0, 1)]
    v_in = torch.randn(2, vd)
    wf = _dequant_nvfp4_cpu(
        fused["model.layers.0.linear_attn.out_proj.weight"],
        fused["model.layers.0.linear_attn.out_proj.weight_scale"],
        fused["model.layers.0.linear_attn.out_proj.weight_global"],
    )
    tp2 = sum(
        v_in.chunk(2, dim=-1)[r]
        @ _dequant_nvfp4_cpu(
            sharded[r]["model.layers.0.linear_attn.out_proj.weight"],
            sharded[r]["model.layers.0.linear_attn.out_proj.weight_scale"],
            sharded[r]["model.layers.0.linear_attn.out_proj.weight_global"],
        ).T
        for r in (0, 1)
    )
    torch.testing.assert_close(tp2, v_in @ wf.T, rtol=1e-4, atol=1e-4)


def test_misaligned_block_fp8_raises_clean_value_error():
    """Unaligned 128-row block-FP8 TP slices must raise ValueError instead of silently corrupting."""
    cfg = _toy_shard_cfg(
        num_key_heads=2, key_head_dim=64, num_value_heads=4, value_head_dim=64
    )
    # key_dim = 128 (64/rank -> NOT a multiple of 128!)
    bad_scale = torch.ones(6, 2, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="does not align"):
        _shard(
            "model.layers.0.linear_attn.in_proj_qkvz.weight_scale_inv",
            bad_scale,
            cfg,
            0,
            2,
        )

    # shared_expert gate_up_proj with odd block count (5 blocks per half = 10 total) at TP=2
    odd_se = torch.ones(10, 2, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="not divisible by TP=2"):
        _shard(
            "model.layers.0.mlp.shared_expert.gate_up_proj.weight_scale_inv",
            odd_se,
            cfg,
            0,
            2,
        )


# --------------------------------------------------------------------------- #
# 3. ShardSpec path (uses_shard_specs=True) agrees with qwen4_exp's _shard
# --------------------------------------------------------------------------- #
def test_gdn_shard_specs_match_qwen4_shard_for_mxfp8_and_block_fp8():
    H = 256
    cfg = _toy_shard_cfg(
        num_key_heads=2, key_head_dim=128, num_value_heads=4, value_head_dim=128
    )
    kd, vd, nv = 256, 512, 4
    conv_dim = 2 * kd + vd

    for qcfg, scale_shape_qkvz, scale_shape_out, scale_dtype in [
        (_make_mxfp8_quant(True), (conv_dim + vd, H // 32), (H, vd // 32), torch.uint8),
        (
            _make_block_fp8_quant(),
            ((conv_dim + vd) // 128, H // 128),
            (H // 128, vd // 128),
            torch.bfloat16,
        ),
    ]:
        full = {
            "in_proj_qkvz.weight": _rand_fp8(conv_dim + vd, H, 41),
            "in_proj_qkvz.weight_scale_inv": (
                torch.randint(120, 134, scale_shape_qkvz, dtype=torch.uint8)
                if scale_dtype is torch.uint8
                else torch.rand(scale_shape_qkvz, dtype=torch.bfloat16)
            ),
            "in_proj_ba.weight": (
                _rand_fp8(2 * nv, H, 42)
                if scale_dtype is torch.uint8
                else torch.randn(2 * nv, H, dtype=torch.bfloat16)
            ),
            "out_proj.weight": _rand_fp8(H, vd, 43),
            "out_proj.weight_scale_inv": (
                torch.randint(120, 134, scale_shape_out, dtype=torch.uint8)
                if scale_dtype is torch.uint8
                else torch.rand(scale_shape_out, dtype=torch.bfloat16)
            ),
            "conv1d.weight": torch.randn(conv_dim, 1, 4, dtype=torch.bfloat16),
            "dt_bias": torch.randn(nv, dtype=torch.float32),
            "A_log": torch.randn(nv, dtype=torch.float32),
            "norm.weight": torch.randn(128, dtype=torch.bfloat16),
        }
        if scale_dtype is torch.uint8:
            full["in_proj_ba.weight_scale_inv"] = torch.randint(
                120, 134, (2 * nv, H // 32), dtype=torch.uint8
            )

        for rank in (0, 1):
            _enter_tp(rank, 2, uses_shard_specs=True)
            with torch.device("meta"):
                gdn = GatedDeltaNet(
                    hidden_size=H,
                    num_k_heads=2,
                    num_v_heads=4,
                    head_k_dim=128,
                    head_v_dim=128,
                    conv_kernel_size=4,
                    rms_norm_eps=1e-6,
                    layer_id=0,
                    quant_config=qcfg,
                    prefix="model.layers.0.linear_attn",
                )
            via_spec = dict(shard_weights(gdn, full.items(), ParallelGroup(rank, 2)))
            for k, v in full.items():
                via_q4 = _shard(f"model.layers.0.linear_attn.{k}", v, cfg, rank, 2)
                assert via_spec[k].shape == via_q4.shape, (
                    k,
                    via_spec[k].shape,
                    via_q4.shape,
                )
                assert torch.equal(
                    via_spec[k].view(torch.uint8), via_q4.view(torch.uint8)
                ), k


# --------------------------------------------------------------------------- #
# 4. Quantized Vision Tower (local-inference-lab/Qwen4-35B-A3B-NVFP4 pattern)
# --------------------------------------------------------------------------- #
def test_quantized_vision_mlp_replicates_when_nvfp4_group_indivisible_at_tp2():
    """VisionMLP with intermediate_size=4304 (W4A16_NVFP4, group=16) cannot split 4304/2=2152;
    it cleanly falls back to LinearReplicated while MXFP8 attn.{qkv,proj} and 4608-wide NVFP4
    merger stay TP-sharded."""
    hf = SimpleNamespace(
        quantization_config={
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "ignore": ["lm_head"],
            "quantized_layers": {
                "model.visual.blocks.0.attn.qkv": {
                    "quant_algo": "MXFP8",
                    "group_size": 32,
                },
                "model.visual.blocks.0.attn.proj": {
                    "quant_algo": "MXFP8",
                    "group_size": 32,
                },
                "model.visual.blocks.0.mlp.linear_fc1": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                },
                "model.visual.blocks.0.mlp.linear_fc2": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                },
                "model.visual.merger.linear_fc1": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                },
                "model.visual.merger.linear_fc2": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                },
            },
        }
    )
    qcfg = QuantConfig.from_hf(hf, name_map=_qwen4_name_map())
    assert not vision_mlp_can_shard(
        4304,
        qcfg,
        "visual.blocks.0.mlp.linear_fc1",
        "visual.blocks.0.mlp.linear_fc2",
        2,
    )
    assert vision_mlp_can_shard(
        4608, qcfg, "visual.merger.linear_fc1", "visual.merger.linear_fc2", 2
    )

    vc = SimpleNamespace(
        num_heads=16, hidden_size=1152, intermediate_size=4304, spatial_merge_size=2
    )
    cfg = SimpleNamespace(vision_config=vc, quant=qcfg)

    _enter_tp(0, 2, uses_shard_specs=False)
    with torch.device("meta"):
        mlp = VisionMLP(vc, quant_config=qcfg, prefix="visual.blocks.0.mlp")
    assert mlp.linear_fc1.weight.shape == (4304, 576)
    assert mlp.linear_fc2.weight.shape == (1152, 2152)
    assert mlp.linear_fc2.weight_scale.shape == (1152, 269)

    reader = _DenseReader(qcfg, _qwen4_packed())
    raw = {
        "visual.patch_embed.proj.weight": torch.empty(
            1152, 3, 2, 16, 16, dtype=torch.bfloat16
        ),
        "visual.blocks.0.attn.qkv.weight": _rand_fp8(3456, 1152, 51),
        "visual.blocks.0.attn.qkv.weight_scale": torch.full(
            (3456, 36), 127, dtype=torch.uint8
        ),
        "visual.blocks.0.attn.qkv.bias": torch.randn(3456, dtype=torch.bfloat16),
        "visual.blocks.0.attn.proj.weight": _rand_fp8(1152, 1152, 52),
        "visual.blocks.0.attn.proj.weight_scale": torch.full(
            (1152, 36), 127, dtype=torch.uint8
        ),
        "visual.blocks.0.attn.proj.bias": torch.randn(1152, dtype=torch.bfloat16),
        "visual.blocks.0.mlp.linear_fc2.weight": torch.zeros(
            1152, 2152, dtype=torch.uint8
        ),
        "visual.blocks.0.mlp.linear_fc2.weight_scale": torch.ones(
            1152, 269, dtype=torch.float8_e4m3fn
        ),
        "visual.blocks.0.mlp.linear_fc2.weight_scale_2": torch.tensor(
            0.5, dtype=torch.float32
        ),
        "visual.blocks.0.mlp.linear_fc2.bias": torch.ones(1152, dtype=torch.bfloat16),
        "visual.merger.linear_fc2.weight": torch.zeros(2048, 2304, dtype=torch.uint8),
        "visual.merger.linear_fc2.weight_scale": torch.ones(
            2048, 288, dtype=torch.float8_e4m3fn
        ),
        "visual.merger.linear_fc2.weight_scale_2": torch.tensor(
            0.5, dtype=torch.float32
        ),
        "visual.merger.linear_fc2.bias": torch.ones(2048, dtype=torch.bfloat16),
    }
    fused = {}
    for k, v in raw.items():
        em = reader.add(k, v)
        for ek, ev in [(k, v)] if em is None else em:
            fused[ek] = ev
    assert not reader.pending

    r0 = {k: _shard(k, v, cfg, 0, 2) for k, v in fused.items()}
    r1 = {k: _shard(k, v, cfg, 1, 2) for k, v in fused.items()}
    # Sharded MXFP8 attn
    assert r0["visual.blocks.0.attn.qkv.weight_scale_inv"].shape == (1728, 36)
    assert r0["visual.blocks.0.attn.proj.weight_scale_inv"].shape == (1152, 18)
    assert torch.equal(
        r1["visual.blocks.0.attn.proj.bias"],
        torch.zeros_like(r0["visual.blocks.0.attn.proj.bias"]),
    )
    # Replicated NVFP4 block MLP (including bias on BOTH ranks)
    assert r0["visual.blocks.0.mlp.linear_fc2.weight"].shape == (1152, 2152)
    assert r1["visual.blocks.0.mlp.linear_fc2.weight_scale"].shape == (1152, 269)
    assert torch.equal(
        r1["visual.blocks.0.mlp.linear_fc2.bias"],
        r0["visual.blocks.0.mlp.linear_fc2.bias"],
    )
    # Sharded NVFP4 merger
    assert r0["visual.merger.linear_fc2.weight"].shape == (2048, 1152)
    assert r0["visual.merger.linear_fc2.weight_scale"].shape == (2048, 144)
    assert r1["visual.merger.linear_fc2.weight_global"].shape == (2048,)
    assert torch.equal(
        r1["visual.merger.linear_fc2.bias"],
        torch.zeros_like(r0["visual.merger.linear_fc2.bias"]),
    )


# --------------------------------------------------------------------------- #
# 5. --ple-table override with NVFP4 PLE shards + MTP MXFP8 dequant
# --------------------------------------------------------------------------- #
def test_nvfp4_ple_shards_dropped_by_rename_and_ple_table_override_bypasses_them(
    monkeypatch,
):
    """Checkpoints storing NVFP4 PLE shards (local-inference-lab) drop all shard_* tensors
    during dense loading and load cleanly when --ple-table supplies a BF16 GGUF override."""
    for suffix in ("weight", "weight_scale", "weight_scale_2"):
        key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.{suffix}"
        assert _rename(key) is None

    # Verify load_host_tables dispatches directly to load_ple_table_gguf (never load_ple_table)
    called = {}

    class _FakeBank:
        def __init__(self):
            self.tensor = torch.zeros(16, 8, dtype=torch.bfloat16)
            self.nbytes = 256

        def pin(self):
            pass

    class _FakeTable:
        def __init__(self):
            self.bank = _FakeBank()
            self.weight_scale = torch.tensor(1.0, dtype=torch.bfloat16)
            self.weight_lut = None
            self.group_size = 32
            self.head_dim = 8

    monkeypatch.setattr(
        "freetoken.models.qwen4_exp.model._check_ple_override",
        lambda path, layer: called.setdefault("checked", path),
    )
    monkeypatch.setattr(
        "freetoken.models.qwen4_exp.weight.is_lut4_ple_path", lambda path: False
    )
    monkeypatch.setattr(
        "freetoken.models.qwen4_exp.weight.load_ple_table_gguf",
        lambda path, args, **kw: (called.setdefault("gguf", path), _FakeTable())[1],
    )
    monkeypatch.setattr(
        "freetoken.models.qwen4_exp.weight.load_ple_table",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("checkpoint NVFP4 PLE must not be read")
        ),
    )
    monkeypatch.setattr(
        "freetoken.models.qwen4_exp.ple.advise_ple_hugepages", lambda *a, **kw: None
    )

    attached = []
    fake_ple = SimpleNamespace(
        ple_embedding=SimpleNamespace(
            layer_multipliers=torch.zeros(3, dtype=torch.int64),
            attach_table=lambda tbl: attached.append(tbl),
        ),
        args=SimpleNamespace(ngram_head_dim=8),
    )
    fake_self = SimpleNamespace(
        model=SimpleNamespace(ple_layers=[fake_ple]),
        _config=SimpleNamespace(qwen4_args=SimpleNamespace(ngram_head_dim=8)),
    )
    engine_cfg = SimpleNamespace(
        use_dummy_weight=False,
        ple_table="/fake/unsloth-ple-bf16.gguf",
        ple_backend="pinned",
        model_path="/fake/local-inference-lab-nvfp4",
        tp_cpu_group=None,
    )
    nbytes = Qwen4ExpForCausalLM.load_host_tables(fake_self, engine_cfg)
    assert nbytes == 256
    assert called == {
        "checked": "/fake/unsloth-ple-bf16.gguf",
        "gguf": "/fake/unsloth-ple-bf16.gguf",
    }
    assert len(attached) == 1


def test_dequant_emitted_handles_mxfp8_mtp_weights():
    w = _rand_fp8(64, 128, 77)
    s = torch.randint(122, 132, (64, 4), dtype=torch.uint8)
    out = _dequant_emitted(
        [("mtp.fc_hidden.weight", w), ("mtp.fc_hidden.weight_scale_inv", s)]
    )
    assert len(out) == 1 and out[0][0] == "mtp.fc_hidden.weight"
    torch.testing.assert_close(out[0][1], mxfp8_dequant(w, s, dtype=torch.bfloat16))


# --------------------------------------------------------------------------- #
# 6. Full TP=2 dry-run against real Dec 10 checkpoint headers (when present)
# --------------------------------------------------------------------------- #
def _to_ns(obj):
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_ns(x) for x in obj]
    return obj


@pytest.mark.parametrize(
    "ckpt_dir_name",
    [
        "local_inference_lab_q38_nvfp4",
        "kenwaylabs_q4_nvfp4_fp8attn",
        "primitive_ai_q38_mixed_nvfp4_fp8",
    ],
)
def test_real_dec10_checkpoints_tp2_dense_state_dict_parity(ckpt_dir_name):
    cdir = _META_ROOT / ckpt_dir_name
    if not (cdir / "safetensors_summary.json").is_file():
        pytest.skip(f"Dec 10 metadata not present at {cdir}")

    torch.set_default_dtype(torch.bfloat16)
    cfg_raw = json.loads((cdir / "config.json").read_text())
    summary = json.loads((cdir / "safetensors_summary.json").read_text())
    raw_qcfg = merged_quantization_config(cfg_raw.get("quantization_config"), str(cdir))
    spec = get_model_spec(cfg_raw["architectures"][0])

    cfg_small = json.loads(json.dumps(cfg_raw))
    tc = cfg_small.get("text_config", cfg_small)
    tc["num_hidden_layers"] = 4
    tc["layer_types"] = tc["layer_types"][:4]
    hf_ns = _to_ns(cfg_small)
    if hasattr(hf_ns, "text_config"):
        if "rope_parameters" in tc:
            hf_ns.text_config.rope_parameters = tc["rope_parameters"]
        if "rope_scaling" in tc:
            hf_ns.text_config.rope_scaling = tc["rope_scaling"]
    hf_ns.quantization_config = raw_qcfg
    qcfg = checkpoint_quant_config(str(cdir), hf_ns, spec)

    layer_map = {
        "".join(ch for ch in str(sk) if ch.isdigit()): sv["non_expert_tensors"]
        for sk, sv in summary["sample_layers"].items()
    }
    layer_prefix = summary["layer_prefixes"][0].rstrip(".")
    vis_other = re.compile(r"^visual\.blocks\.(?!0\.)\d+\.")

    for rank in (0, 1):
        _enter_tp(rank, 2, uses_shard_specs=False)
        set_quant_config(qcfg)
        mcfg = dataclasses.replace(parse_config(hf_ns), quant=qcfg)
        cls = (
            Qwen4ExpForConditionalGeneration
            if mcfg.is_multimodal
            else Qwen4ExpForCausalLM
        )
        with torch.device("meta"):
            model = cls(mcfg)
        expected_sd = {
            k: (tuple(v.shape), v.dtype)
            for k, v in model.state_dict().items()
            if ".mlp.experts." not in k and not vis_other.match(k)
        }

        reader = _DenseReader(qcfg, spec.packed_modules_mapping)
        emit, _, _ = dense_emitter(mcfg, rank=rank, world=2)
        produced = {}

        all_raw = [
            (k, meta)
            for k, meta in summary["non_layer_tensors"].items()
            if not k.startswith("mtp.")
        ]
        for target_l in (0, 1, 2, 3):
            src_key = str(target_l) if str(target_l) in layer_map else "0"
            for k, meta in layer_map[src_key].items():
                full_k = (
                    k
                    if k.startswith(layer_prefix + ".")
                    else f"{layer_prefix}.{target_l}.{k}"
                )
                all_raw.append((full_k, meta))

        for raw_name, meta in all_raw:
            name = _rename(raw_name)
            if name is None or _EXPERT_RE.search(name):
                continue
            t = torch.empty(
                tuple(meta["shape"]), dtype=_ST_DTYPE_MAP[meta["dtype"]], device="meta"
            )
            emitted = reader.add(name, t)
            for ename, et in [(name, t)] if emitted is None else emitted:
                for out_name, out_t in emit(ename, et):
                    produced[out_name] = (tuple(out_t.shape), out_t.dtype)

        assert not reader.pending, reader.missing()
        assert set(produced) == set(expected_sd)
        for k, (esh, edt) in expected_sd.items():
            psh, pdt = produced[k]
            assert psh == esh, (ckpt_dir_name, rank, k, psh, esh)
            if edt != pdt:
                assert {edt, pdt} == {torch.bfloat16, torch.float32}, (k, edt, pdt)


def test_real_dec10_local_inference_lab_qwen4_mxfp8_lm_head_and_vision_tp2():
    """Verify local-inference-lab/Qwen4-35B-A3B-NVFP4 real config at TP=2 (MXFP8 lm_head +
    MXFP8 dense GDN/QSA/shared_expert + MXFP8 vision attn + replicated W4A16_NVFP4 vision MLP
    + sharded W4A16_NVFP4 vision merger)."""
    cdir = _META_ROOT / "local_inference_lab_q4_nvfp4"
    if not (cdir / "config.json").is_file():
        pytest.skip(f"Dec 10 Qwen4 QAD metadata not present at {cdir}")

    torch.set_default_dtype(torch.bfloat16)
    cfg_raw = json.loads((cdir / "config.json").read_text())
    cfg_small = json.loads(json.dumps(cfg_raw))
    tc = cfg_small["text_config"]
    tc["num_hidden_layers"] = 4
    tc["layer_types"] = tc["layer_types"][:4]
    cfg_small["vision_config"]["depth"] = 2
    hf_ns = _to_ns(cfg_small)
    hf_ns.text_config.rope_parameters = tc["rope_parameters"]
    hf_ns.quantization_config = merged_quantization_config(
        cfg_raw.get("quantization_config"), str(cdir)
    )
    spec = get_model_spec(cfg_raw["architectures"][0])
    qcfg = checkpoint_quant_config(str(cdir), hf_ns, spec)

    for rank in (0, 1):
        _enter_tp(rank, 2, uses_shard_specs=False)
        set_quant_config(qcfg)
        mcfg = dataclasses.replace(parse_config(hf_ns), quant=qcfg)
        with torch.device("meta"):
            model = Qwen4ExpForConditionalGeneration(mcfg)
        sd = model.state_dict()
        assert isinstance(model.lm_head.quant_method, Mxfp8LinearMethod)
        assert tuple(sd["lm_head.weight"].shape) == (124160, 2048)
        assert tuple(sd["lm_head.weight_scale_inv"].shape) == (124160, 64)
        assert tuple(sd["visual.blocks.0.attn.qkv.weight_scale_inv"].shape) == (
            1728,
            36,
        )
        assert tuple(sd["visual.blocks.0.mlp.linear_fc2.weight_scale"].shape) == (
            1152,
            269,
        )
        assert tuple(sd["visual.merger.linear_fc2.weight_scale"].shape) == (2048, 144)


def test_iter_weights_include_vision_normalizes_quantized_vision_at_tp2(
    tmp_path, monkeypatch
):
    """Regression test for #151: iter_weights(include_vision=True) must run quantized
    visual.* tensors (MXFP8 attn + W4A16_NVFP4 mlp/merger with scalar weight_scale_2)
    through _DenseReader before _shard_vision at TP=2."""
    import safetensors.torch
    from freetoken.layers.quantization import without_online
    from freetoken.models.qwen3_vl.vision import Qwen3VLVisionModel
    from freetoken.models.qwen4_exp.weight import iter_weights

    # Minimal Qwen4Exp VL config matching local-inference-lab/Qwen4-35B-A3B-NVFP4 vision geometry
    # scaled down cleanly while keeping odd/indivisible NVFP4 group on blocks.0.mlp (144/2=72 not /16)
    # and divisible NVFP4 group on merger (256/2=128 /16).
    H_vis, N_heads, I_vis, merge = 64, 4, 144, 2
    merged = H_vis * merge * merge  # 256 -> 128/rank (divisible by 16)
    H_out = 64
    cfg_dict = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": H_out,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "layer_types": ["indexed_attention"],
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "vocab_size": 64,
            "hc_count": 4,
            "hc_lowrank": 16,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_compress_ratio": 2,
            "indexer_budget": 16,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_head_dim": 16,
            "ple_embed_dim": 16,
            "ple_conv_kernel_size": 4,
            "ngram_vocab_size_base": 64,
            "make_ngram_vocab_size_divisible_by": 16,
            "split_ngram_parts": 1,
            "eos_token_id": 2,
            "bos_token_id": 1,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 1024,
            "ple_layer_ids": [],
            "rope_parameters": {
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25,
            },
        },
        "vision_config": {
            "depth": 1,
            "hidden_size": H_vis,
            "num_heads": N_heads,
            "intermediate_size": I_vis,
            "out_hidden_size": H_out,
            "in_channels": 3,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": merge,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        },
    }
    quant_dict = {
        "producer": {"name": "modelopt", "version": "0.35.0"},
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.visual.blocks.0.attn.qkv": {
                    "quant_algo": "MXFP8",
                    "group_size": 32,
                },
                "model.visual.blocks.0.attn.proj": {
                    "quant_algo": "MXFP8",
                    "group_size": 32,
                },
                "model.visual.blocks.0.mlp.linear_fc1": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                },
                "model.visual.blocks.0.mlp.linear_fc2": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                },
                "model.visual.merger.linear_fc1": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                },
                "model.visual.merger.linear_fc2": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                },
            },
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg_dict))
    (tmp_path / "hf_quant_config.json").write_text(json.dumps(quant_dict))

    tensors = {
        "model.visual.patch_embed.proj.weight": torch.zeros(
            H_vis, 3, 2, 2, 2, dtype=torch.bfloat16
        ),
        "model.visual.patch_embed.proj.bias": torch.zeros(H_vis, dtype=torch.bfloat16),
        "model.visual.pos_embed.weight": torch.zeros(16, H_vis, dtype=torch.bfloat16),
        "model.visual.blocks.0.norm1.weight": torch.ones(H_vis, dtype=torch.bfloat16),
        "model.visual.blocks.0.norm1.bias": torch.zeros(H_vis, dtype=torch.bfloat16),
        "model.visual.blocks.0.norm2.weight": torch.ones(H_vis, dtype=torch.bfloat16),
        "model.visual.blocks.0.norm2.bias": torch.zeros(H_vis, dtype=torch.bfloat16),
        "model.visual.blocks.0.attn.qkv.weight": torch.zeros(
            3 * H_vis, H_vis, dtype=torch.float8_e4m3fn
        ),
        "model.visual.blocks.0.attn.qkv.weight_scale": torch.full(
            (3 * H_vis, H_vis // 32), 127, dtype=torch.uint8
        ),
        "model.visual.blocks.0.attn.qkv.bias": torch.zeros(
            3 * H_vis, dtype=torch.bfloat16
        ),
        "model.visual.blocks.0.attn.proj.weight": torch.zeros(
            H_vis, H_vis, dtype=torch.float8_e4m3fn
        ),
        "model.visual.blocks.0.attn.proj.weight_scale": torch.full(
            (H_vis, H_vis // 32), 127, dtype=torch.uint8
        ),
        "model.visual.blocks.0.attn.proj.bias": torch.zeros(
            H_vis, dtype=torch.bfloat16
        ),
        "model.visual.blocks.0.mlp.linear_fc1.weight": torch.zeros(
            I_vis, H_vis // 2, dtype=torch.uint8
        ),
        "model.visual.blocks.0.mlp.linear_fc1.weight_scale": torch.ones(
            I_vis, H_vis // 16, dtype=torch.float8_e4m3fn
        ),
        "model.visual.blocks.0.mlp.linear_fc1.weight_scale_2": torch.tensor(
            0.25, dtype=torch.float32
        ),
        "model.visual.blocks.0.mlp.linear_fc1.bias": torch.zeros(
            I_vis, dtype=torch.bfloat16
        ),
        "model.visual.blocks.0.mlp.linear_fc2.weight": torch.zeros(
            H_vis, I_vis // 2, dtype=torch.uint8
        ),
        "model.visual.blocks.0.mlp.linear_fc2.weight_scale": torch.ones(
            H_vis, I_vis // 16, dtype=torch.float8_e4m3fn
        ),
        "model.visual.blocks.0.mlp.linear_fc2.weight_scale_2": torch.tensor(
            0.25, dtype=torch.float32
        ),
        "model.visual.blocks.0.mlp.linear_fc2.bias": torch.zeros(
            H_vis, dtype=torch.bfloat16
        ),
        "model.visual.merger.norm.weight": torch.ones(H_vis, dtype=torch.bfloat16),
        "model.visual.merger.norm.bias": torch.zeros(H_vis, dtype=torch.bfloat16),
        "model.visual.merger.linear_fc1.weight": torch.zeros(
            merged, merged // 2, dtype=torch.uint8
        ),
        "model.visual.merger.linear_fc1.weight_scale": torch.ones(
            merged, merged // 16, dtype=torch.float8_e4m3fn
        ),
        "model.visual.merger.linear_fc1.weight_scale_2": torch.tensor(
            0.5, dtype=torch.float32
        ),
        "model.visual.merger.linear_fc1.bias": torch.zeros(
            merged, dtype=torch.bfloat16
        ),
        "model.visual.merger.linear_fc2.weight": torch.zeros(
            H_out, merged // 2, dtype=torch.uint8
        ),
        "model.visual.merger.linear_fc2.weight_scale": torch.ones(
            H_out, merged // 16, dtype=torch.float8_e4m3fn
        ),
        "model.visual.merger.linear_fc2.weight_scale_2": torch.tensor(
            0.5, dtype=torch.float32
        ),
        "model.visual.merger.linear_fc2.bias": torch.zeros(H_out, dtype=torch.bfloat16),
    }
    safetensors.torch.save_file(tensors, str(tmp_path / "model.safetensors"))

    monkeypatch.setenv("FREETOKEN_FP8_DENSE", "0")
    monkeypatch.setenv("FREETOKEN_INT8_DENSE", "0")
    monkeypatch.setenv("FREETOKEN_HC_INT8", "0")
    monkeypatch.setenv("FREETOKEN_FP8_LMHEAD", "0")

    from freetoken.utils.hf import cached_load_hf_config

    hf_cfg = cached_load_hf_config(str(tmp_path))
    spec = get_model_spec(hf_cfg.architectures[0])
    qcfg = checkpoint_quant_config(str(tmp_path), hf_cfg, spec)
    vis_quant = without_online(qcfg)
    vc = parse_config(hf_cfg).vision_config
    assert vc is not None

    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        for rank in (0, 1):
            _enter_tp(rank, 2, uses_shard_specs=False)
            set_quant_config(qcfg)
            loaded = dict(
                iter_weights(
                    str(tmp_path),
                    torch.device("cpu"),
                    include_moe_experts=False,
                    include_non_moe=True,
                    include_vision=True,
                )
            )
            with torch.device("meta"):
                vis_model = Qwen3VLVisionModel(vc, quant_config=vis_quant)
            expected = {f"visual.{k}": v for k, v in vis_model.state_dict().items()}
            assert set(loaded) == set(expected)
            for k, exp_t in expected.items():
                got_t = loaded[k]
                assert got_t.shape == exp_t.shape, (rank, k, got_t.shape, exp_t.shape)
                assert got_t.dtype == exp_t.dtype, (rank, k, got_t.dtype, exp_t.dtype)
            # Merger NVFP4 global scale normalized from scalar () -> [local_rows] and [H_out]
            assert loaded["visual.merger.linear_fc1.weight_global"].shape == (
                merged // 2,
            )
            assert loaded["visual.merger.linear_fc2.weight_global"].shape == (H_out,)
            # Odd-group ViT MLP (144/2=72 not div by 16) stays replicated
            assert loaded["visual.blocks.0.mlp.linear_fc1.weight_global"].shape == (
                I_vis,
            )
            assert loaded["visual.blocks.0.mlp.linear_fc2.weight_scale"].shape == (
                H_vis,
                I_vis // 16,
            )
    finally:
        torch.set_default_dtype(prev_dtype)
        _enter_tp(0, 1, uses_shard_specs=False)
