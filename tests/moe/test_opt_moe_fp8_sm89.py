"""Unit tests and offline sm_89 PTX/cubin checks for opt/moe-fp8-sm89 optimizations.

Covers all 5 assigned optimizations and their FREETOKEN_* A/B toggles:
1. P0 #3  — W8A16 Marlin MoE for 128x128 Block-FP8 experts (FREETOKEN_FP8_MOE_MARLIN)
2. HF     — Per-Channel / Per-Tensor FP8 MoE loader & mixed-NVFP4-FP8 config wiring
3. P0 #8  — sm_89 NVFP4 MoE prefill F16-acc MMA, fused SwiGLU epilogue, L2 discard
            (FREETOKEN_NVFP4_SM89_F16ACC, FREETOKEN_NVFP4_FUSED_SWIGLU, FREETOKEN_NVFP4_L2_DISCARD)
4. P1 #12 — 142-SM / 96 MiB L2 Ada micro-tuning (FREETOKEN_SM89_WAVE_TUNE)
5. P1 #13 — 1D-stream hc_combine_norm + fused router/top-k/EP-remap/shared-gate
            (FREETOKEN_FUSED_ROUTER)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl
from freetoken.env import ENV, EnvClassSingleton, env_bool
from freetoken.kernel import nvfp4_moe
from freetoken.kernel.gluon.nvfp4.moe import sm89
from freetoken.kernel.triton import (
    activation,
    bf16_linear,
    fp8_tensor_moe,
    hc,
    moe_shared_gate,
    nvfp4_linear,
)
from freetoken.layers.quantization.configs.compressed_tensors import (
    CompressedTensorsConfig,
)
from freetoken.layers.quantization.moe import (
    Fp8BlockMoEMethod,
    Fp8TensorMoEMethod,
    MoEConfig,
    fp8_block,
    fp8_tensor,
    nvfp4,
)
from freetoken.layers.quantization.scheme import (
    QuantKind,
    fp8_block_scheme,
    fp8_tensor_scheme,
)
from freetoken.moe import legacy_format, offload_cache
from freetoken.moe.fused import _torch_fused_topk

# ---------------------------------------------------------------------------
# 1. Environment toggles and defaults
# ---------------------------------------------------------------------------


class TestEnvToggles:
    def test_default_toggle_values(self, monkeypatch):
        for var in (
            "FREETOKEN_FP8_MOE_MARLIN",
            "FREETOKEN_NVFP4_SM89_F16ACC",
            "FREETOKEN_NVFP4_FUSED_SWIGLU",
            "FREETOKEN_NVFP4_L2_DISCARD",
            "FREETOKEN_SM89_WAVE_TUNE",
            "FREETOKEN_FUSED_ROUTER",
        ):
            monkeypatch.delenv(var, raising=False)

        assert hasattr(ENV, "FP8_MOE_MARLIN")
        assert hasattr(ENV, "NVFP4_SM89_F16ACC")
        assert hasattr(ENV, "NVFP4_FUSED_SWIGLU")
        assert hasattr(ENV, "NVFP4_L2_DISCARD")
        assert hasattr(ENV, "SM89_WAVE_TUNE")
        assert hasattr(ENV, "FUSED_ROUTER")

        assert fp8_block.fp8_moe_marlin_enabled() is True
        assert nvfp4_moe.sm89_f16acc_enabled() is False
        assert nvfp4_moe.nvfp4_fused_swiglu_enabled() is True
        assert nvfp4_moe.nvfp4_l2_discard_enabled() is True
        assert nvfp4_moe.sm89_wave_tune_enabled() is True
        assert nvfp4_linear.sm89_wave_tune_enabled() is True
        assert bf16_linear.sm89_wave_tune_enabled() is True
        assert moe_shared_gate.fused_router_enabled() is True
        assert hc._hc_1d_combine_norm_enabled() is True

    def test_runtime_toggle_overrides(self, monkeypatch):
        monkeypatch.setenv("FREETOKEN_FP8_MOE_MARLIN", "0")
        monkeypatch.setenv("FREETOKEN_NVFP4_SM89_F16ACC", "1")
        monkeypatch.setenv("FREETOKEN_NVFP4_FUSED_SWIGLU", "0")
        monkeypatch.setenv("FREETOKEN_NVFP4_L2_DISCARD", "0")
        monkeypatch.setenv("FREETOKEN_SM89_WAVE_TUNE", "0")
        monkeypatch.setenv("FREETOKEN_FUSED_ROUTER", "0")

        assert fp8_block.fp8_moe_marlin_enabled() is False
        assert nvfp4_moe.sm89_f16acc_enabled() is True
        assert nvfp4_moe.nvfp4_fused_swiglu_enabled() is False
        assert nvfp4_moe.nvfp4_l2_discard_enabled() is False
        assert nvfp4_moe.sm89_wave_tune_enabled() is False
        assert nvfp4_linear.sm89_wave_tune_enabled() is False
        assert bf16_linear.sm89_wave_tune_enabled() is False
        assert moe_shared_gate.fused_router_enabled() is False
        assert hc._hc_1d_combine_norm_enabled() is False
        assert env_bool("FREETOKEN_UNKNOWN_FLAG", True) is True

    def test_env_singleton_init_invariants(self):
        # EnvClassSingleton.__init__ asserts all public attrs are BaseEnv instances.
        assert isinstance(ENV, EnvClassSingleton)
        ENV.__init__()


# ---------------------------------------------------------------------------
# 2. P0 #3 — W8A16 Marlin MoE for 128x128 Block-FP8 Experts
# ---------------------------------------------------------------------------


class TestFp8BlockMarlin:
    def test_fp8_exponent_bias_folding_preserves_tiny_scales(self):
        # Tiny FP32 scales (e.g. 2^-130) would flush to 0 if cast to BF16 before multiplying by 2^120.
        tiny = torch.tensor([2.0**-130, 1.0e-4, 0.25], dtype=torch.float32)
        folded_bf16 = fp8_block._fp8_fold_exponent_bias(tiny, torch.bfloat16)
        assert folded_bf16.dtype == torch.bfloat16
        assert (folded_bf16 > 0).all()
        torch.testing.assert_close(
            folded_bf16.float() / (2.0**120), tiny, rtol=2e-2, atol=0.0
        )

        scales_fp16 = torch.tensor([2.0**-16, 1.0e-3, 1.0], dtype=torch.float32)
        folded_fp16 = fp8_block._fp8_fold_exponent_bias(scales_fp16, torch.float16)
        assert folded_fp16.dtype == torch.float16
        torch.testing.assert_close(
            folded_fp16.float() / (2.0**8), scales_fp16, rtol=1e-2, atol=0.0
        )

        with pytest.raises(ValueError, match="overflow"):
            fp8_block._fp8_fold_exponent_bias(
                torch.tensor([1e30], dtype=torch.float32), torch.bfloat16
            )

    def test_marlin_block_fp8_selection_and_graceful_fallback(self, monkeypatch):
        cfg_tp1 = MoEConfig(
            num_experts=64,
            hidden=2048,
            intermediate=512,
            top_k=8,
            scheme=fp8_block_scheme("f32", 128),
        )
        cfg_ep2 = MoEConfig(
            num_experts=32,
            hidden=2048,
            intermediate=512,
            top_k=8,
            tp_size=2,
            ep_size=2,
            scheme=fp8_block_scheme("f32", 128),
        )
        kernel = fp8_block.MarlinFp8BlockMoEKernel()

        # Mock healthy sm_89 + vLLM symbols
        monkeypatch.setattr(fp8_block.backend, "is_rocm", lambda: False)
        monkeypatch.setattr(fp8_block.backend, "is_vllm_installed", lambda: True)
        monkeypatch.setattr(fp8_block.backend, "device_capability", lambda: (8, 9))
        monkeypatch.setattr(fp8_block, "_fp8_marlin_symbols_ok", lambda: True)
        monkeypatch.setattr(
            fp8_block,
            "_marlin_fused_params",
            lambda: frozenset(
                {"topk_weights", "topk_ids", "expert_map", "blocks_per_sm"}
            ),
        )

        monkeypatch.setenv("FREETOKEN_FP8_MOE_MARLIN", "1")
        assert kernel.unusable_reason(cfg_tp1) is None
        assert kernel.unusable_reason(cfg_ep2) is None
        assert kernel.worth_it(cfg_tp1) is True

        # Toggle off -> rejects Marlin and method falls back to Triton
        monkeypatch.setenv("FREETOKEN_FP8_MOE_MARLIN", "0")
        assert "FREETOKEN_FP8_MOE_MARLIN=0" in (kernel.unusable_reason(cfg_tp1) or "")
        selected = Fp8BlockMoEMethod(cfg_tp1).kernel
        assert isinstance(selected, fp8_block.TritonFp8BlockMoEKernel)

        # Toggle on, vLLM absent -> graceful fallback to Triton
        monkeypatch.setenv("FREETOKEN_FP8_MOE_MARLIN", "1")
        monkeypatch.setattr(fp8_block.backend, "is_vllm_installed", lambda: False)
        selected_no_vllm = Fp8BlockMoEMethod(cfg_tp1).kernel
        assert isinstance(selected_no_vllm, fp8_block.TritonFp8BlockMoEKernel)

        # Rejects non-128-multiple or too-small K
        monkeypatch.setattr(fp8_block.backend, "is_vllm_installed", lambda: True)
        cfg_bad_i = MoEConfig(
            num_experts=64,
            hidden=2048,
            intermediate=128,
            top_k=8,
            scheme=fp8_block_scheme("f32", 128),
        )
        assert kernel.unusable_reason(cfg_bad_i) is not None

        # worth_it is True only for sm_80..sm_99
        monkeypatch.setattr(fp8_block.backend, "device_capability", lambda: (12, 0))
        assert kernel.worth_it(cfg_tp1) is False
        monkeypatch.setattr(fp8_block.backend, "device_capability", lambda: (7, 5))
        assert kernel.worth_it(cfg_tp1) is False

    def test_marlin_block_fp8_layout_and_registry(self):
        cfg = MoEConfig(num_experts=32, hidden=2048, intermediate=512, top_k=8)
        layout = fp8_block.MarlinFp8BlockMoEKernel().layout(cfg)
        assert layout["gate_up"].shape == (2048 // 16, 8 * 512)
        assert layout["gate_up"].dtype == torch.int32
        assert layout["gate_up_scale"].shape == (2048 // 128, 2 * 512)
        assert layout["gate_up_scale"].dtype == torch.bfloat16
        assert layout["down"].shape == (512 // 16, 4 * 2048)
        assert layout["down_scale"].shape == (512 // 128, 2048)

        assert (
            legacy_format.legacy_format_for(QuantKind.FP8_BLOCK, "marlin")
            == "fp8_block_marlin"
        )
        assert legacy_format.kind_kernel_for("fp8_block_marlin") == (
            QuantKind.FP8_BLOCK,
            "marlin",
        )
        assert "fp8_block_marlin" in offload_cache._BANK_SCHEMAS

    def test_marlin_fused_experts_fp8_ep2_call(self, monkeypatch):
        captured = {}

        def fake_fused_marlin_moe(hidden_states, w1, w2, b1, b2, s1, s2, **kwargs):
            captured["hidden_shape"] = tuple(hidden_states.shape)
            captured["kwargs"] = kwargs
            return torch.zeros_like(hidden_states)

        fake_scalar_mod = ModuleType("vllm.scalar_type")
        fake_scalar_mod.scalar_types = SimpleNamespace(
            float8_e4m3fn=SimpleNamespace(id=777)
        )
        monkeypatch.setitem(sys.modules, "vllm.scalar_type", fake_scalar_mod)
        monkeypatch.setattr(
            fp8_block, "_import_fused_marlin_moe", lambda: fake_fused_marlin_moe
        )
        monkeypatch.setattr(
            fp8_block,
            "_marlin_fused_params",
            lambda: frozenset(
                {"topk_weights", "topk_ids", "expert_map", "gating_output"}
            ),
        )
        # Patch EP identity map to return a CPU tensor so this runs without CUDA.
        monkeypatch.setattr(
            fp8_block,
            "_marlin_ep_identity_map",
            lambda dev_idx, local_e, ep_size: torch.cat(
                [
                    torch.arange(local_e, dtype=torch.int32),
                    torch.full((local_e * (ep_size - 1),), -1, dtype=torch.int32),
                ]
            ),
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

        local_e = 4
        x = torch.randn(3, 256, dtype=torch.bfloat16)
        gu_q = torch.zeros(local_e, 16, 2048, dtype=torch.int32)
        gu_s = torch.ones(local_e, 2, 512, dtype=torch.bfloat16)
        dn_q = torch.zeros(local_e, 16, 1024, dtype=torch.int32)
        dn_s = torch.ones(local_e, 2, 256, dtype=torch.bfloat16)
        tw = torch.tensor([[0.6, 0.0], [0.0, 0.0], [0.4, 0.6]], dtype=torch.float32)
        tids = torch.tensor([[1, -1], [-1, -1], [0, 3]], dtype=torch.int32)

        out = fp8_block.marlin_fused_experts_fp8(
            x, gu_q, gu_s, dn_q, dn_s, tw, tids, "silu", False, ep_size=2
        )
        assert out.shape == x.shape
        kw = captured["kwargs"]
        assert kw["quant_type_id"] == 777
        assert kw["global_num_experts"] == 8
        assert kw["global_scale1"] is None and kw["global_scale2"] is None
        # Inactive -1 slots are remapped to sentinel index local_e (=4) which expert_map maps to -1.
        assert kw["topk_ids"][0, 1].item() == local_e
        assert kw["expert_map"][local_e].item() == -1
        assert kw["expert_map"][1].item() == 1


# ---------------------------------------------------------------------------
# 3. HF Quant Enabler — Per-Channel / Per-Tensor FP8 MoE & mixed-NVFP4-FP8
# ---------------------------------------------------------------------------


class TestFp8TensorMixedMoE:
    def test_compressed_tensors_mixed_nvfp4_fp8_precedence(self):
        # Mirrors primitive-ai/Qwen4-35B-A3B-mixed-NVFP4-FP8:
        # layers 0-9 & 30-39 NVFP4 W4A16, layers 10-29 per-channel FP8 experts.
        raw_cfg = {
            "quant_method": "compressed-tensors",
            "format": "mixed-precision",
            "ignore": ["lm_head", "re:.*mlp\\.gate$"],
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "type": "float",
                        "num_bits": 4,
                        "strategy": "tensor_group",
                        "group_size": 16,
                        "dynamic": False,
                        "symmetric": True,
                    },
                    "input_activations": None,
                },
                "group_1": {
                    "targets": [
                        r"re:.*layers\.(1[0-9]|2[0-9])\.mlp\.experts\..*",
                    ],
                    "weights": {
                        "type": "float",
                        "num_bits": 8,
                        "strategy": "channel",
                        "dynamic": False,
                        "symmetric": True,
                    },
                    "input_activations": None,
                },
            },
        }
        qc = CompressedTensorsConfig(raw_cfg)

        # Layer 0 and layer 35 experts -> NVFP4 W4A16
        s_l0 = qc.scheme_for("model.layers.0.mlp.experts.0.gate_proj")
        s_l35 = qc.scheme_for("model.layers.35.mlp.experts.7.down_proj")
        assert s_l0 is not None and s_l0.kind is QuantKind.NVFP4
        assert s_l35 is not None and s_l35.kind is QuantKind.NVFP4

        # Layers 10..29 experts -> FP8_TENSOR (specific regex overrides catch-all "Linear")
        s_l10 = qc.scheme_for("model.layers.10.mlp.experts.0.gate_proj")
        s_l29 = qc.scheme_for("model.layers.29.mlp.experts.3.down_proj")
        assert s_l10 is not None and s_l10.kind is QuantKind.FP8_TENSOR
        assert s_l29 is not None and s_l29.kind is QuantKind.FP8_TENSOR

        # Non-expert linear in layer 15 still hits catch-all NVFP4
        s_attn = qc.scheme_for("model.layers.15.self_attn.q_proj")
        assert s_attn is not None and s_attn.kind is QuantKind.NVFP4

        # Ignored router gate stays unquantized (None)
        assert qc.scheme_for("model.layers.15.mlp.gate") is None

    def test_fp8_tensor_moe_method_selection_and_pack(self, monkeypatch):
        cfg = MoEConfig(
            num_experts=8,
            hidden=256,
            intermediate=256,
            top_k=2,
            scheme=fp8_tensor_scheme("f32", per_row=True),
        )
        monkeypatch.setattr(fp8_block.backend, "is_rocm", lambda: False)
        monkeypatch.setattr(fp8_block.backend, "is_vllm_installed", lambda: False)
        kernel = Fp8TensorMoEMethod(cfg).kernel
        assert isinstance(kernel, fp8_tensor.TritonFp8TensorMoEKernel)

        # Pack with per-tensor scalar scale (broadcast to per-row) and separate gate/up
        E, H, I = 4, 32, 16
        cfg_small = MoEConfig(num_experts=E, hidden=H, intermediate=I, top_k=2)
        layout = kernel.layout(cfg_small)
        banks = {
            role: torch.empty((E, *spec.shape), dtype=spec.dtype)
            for role, spec in layout.items()
        }
        pieces = {
            "gate": torch.randn(E, I, H).to(torch.float8_e4m3fn),
            "up": torch.randn(E, I, H).to(torch.float8_e4m3fn),
            "gate_scale": torch.full((E, 1), 0.25, dtype=torch.float32),
            "up_scale": torch.full((E, I), 0.5, dtype=torch.float32),
            "down": torch.randn(E, H, I).to(torch.float8_e4m3fn),
            "down_scale": torch.full((E, 1), 0.125, dtype=torch.float32),
        }
        extra = kernel.pack(pieces, cfg_small, banks)
        assert extra == {}
        assert banks["gate_up"].shape == (E, 2 * I, H)
        assert banks["gate_up_scale"].shape == (E, 2 * I)
        assert torch.all(banks["gate_up_scale"][:, :I] == 0.25)
        assert torch.all(banks["gate_up_scale"][:, I:] == 0.5)
        assert torch.all(banks["down_scale"] == 0.125)

        assert (
            legacy_format.legacy_format_for(QuantKind.FP8_TENSOR, "triton")
            == "fp8_tensor"
        )
        assert (
            legacy_format.legacy_format_for(QuantKind.FP8_TENSOR, "marlin")
            == "fp8_tensor_marlin"
        )
        assert "fp8_tensor" in offload_cache._BANK_SCHEMAS
        assert "fp8_tensor_marlin" in offload_cache._BANK_SCHEMAS

    @pytest.mark.parametrize(
        "activation_name", ["silu", "gelu_tanh", "swigluoai", "swiglu_clamp"]
    )
    @pytest.mark.parametrize("has_inactive", [False, True])
    def test_fp8_tensor_cpu_forward_parity_tp1_and_ep2(
        self, activation_name: str, has_inactive: bool
    ):
        g = torch.Generator().manual_seed(123)
        M, H, I, E, top_k = 4, 32, 16, 6, 2
        x = (torch.randn(M, H, generator=g) * 0.5).to(torch.bfloat16)
        gu = (torch.randn(E, 2 * I, H, generator=g) * 0.5).to(torch.float8_e4m3fn)
        gu_s = torch.rand(E, 2 * I, generator=g) * 0.2 + 0.05
        dn = (torch.randn(E, H, I, generator=g) * 0.5).to(torch.float8_e4m3fn)
        dn_s = torch.rand(E, H, generator=g) * 0.2 + 0.05
        topk_ids = torch.randint(0, E, (M, top_k), generator=g, dtype=torch.int32)
        topk_weights = torch.softmax(torch.randn(M, top_k, generator=g), dim=-1)
        if has_inactive:
            topk_ids[0, 1] = -1
            topk_weights[0, 1] = 0.0
            topk_ids[2, :] = -1
            topk_weights[2, :] = 0.0

        out_pre = fp8_tensor_moe.fused_experts_fp8_tensor(
            x,
            gu,
            gu_s,
            dn,
            dn_s,
            topk_weights,
            topk_ids,
            E,
            activation=activation_name,
            act_alpha=1.702,
            act_limit=7.0,
            has_inactive=has_inactive,
        )
        out_dec = fp8_tensor_moe.fused_experts_decode_fp8_tensor(
            x,
            gu,
            gu_s,
            dn,
            dn_s,
            topk_weights,
            topk_ids,
            activation=activation_name,
            act_alpha=1.702,
            act_limit=7.0,
        )
        assert torch.equal(out_pre, out_dec)
        if has_inactive:
            assert torch.all(out_pre[2] == 0.0)

        # Compare against dense fp32 reference
        ref = torch.zeros(M, H, dtype=torch.float32)
        for m in range(M):
            for k in range(top_k):
                e = int(topk_ids[m, k].item())
                if e < 0:
                    continue
                w13 = gu[e].float() * gu_s[e].unsqueeze(1)
                h = (w13 @ x[m].float()).to(torch.bfloat16).float()
                act = (
                    fp8_tensor_moe._apply_gated_cpu(h, activation_name, I, 1.702, 7.0)
                    .to(torch.bfloat16)
                    .float()
                )
                w2 = dn[e].float() * dn_s[e].unsqueeze(1)
                ref[m] += topk_weights[m, k].item() * (w2 @ act)
        torch.testing.assert_close(
            out_pre, ref.to(torch.bfloat16), rtol=1e-2, atol=1e-2
        )

    def test_iter_expert_pieces_reads_fp8_tensor_tp1_and_ep2(
        self, tmp_path: Path, monkeypatch
    ):
        import freetoken.distributed.info as dist_info
        import freetoken.layers.quantization.configs as quant_configs
        from freetoken.distributed import DistributedInfo
        from freetoken.models.qwen3_5_moe.weight import iter_expert_pieces
        from safetensors.torch import save_file

        qc = CompressedTensorsConfig(
            {
                "quant_method": "compressed-tensors",
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": {
                            "type": "float",
                            "num_bits": 8,
                            "strategy": "channel",
                            "dynamic": False,
                            "symmetric": True,
                        },
                        "input_activations": None,
                    }
                },
            }
        )
        monkeypatch.setattr(quant_configs, "_QUANT_CONFIG", qc)

        E, H, I = 4, 32, 16
        tensors = {}
        for e in range(E):
            base = f"model.language_model.layers.0.mlp.experts.{e}"
            for proj, rows, cols in (("gate", I, H), ("up", I, H), ("down", H, I)):
                tensors[f"{base}.{proj}_proj.weight"] = torch.ones(
                    (rows, cols), dtype=torch.float8_e4m3fn
                )
                tensors[f"{base}.{proj}_proj.weight_scale"] = torch.full(
                    (rows, 1), float(e + 1), dtype=torch.float32
                )
        st_path = tmp_path / "model.safetensors"
        save_file(tensors, str(st_path))
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: st_path.name for k in tensors}})
        )

        cfg = SimpleNamespace(
            num_layers=1,
            num_moe_layers=1,
            num_experts=E,
            hidden_size=H,
            moe_intermediate_size=I,
            first_k_dense_replace=0,
            moe_ep=True,
            quant=None,
        )

        # TP=1 yields 4 single-expert batches (li, e0, e1, pieces) with local indices 0..3
        monkeypatch.setattr(dist_info, "_TP_INFO", DistributedInfo(0, 1))
        batches_tp1 = list(iter_expert_pieces(tmp_path, cfg, kind=QuantKind.FP8_TENSOR))
        assert len(batches_tp1) == E
        assert [(li, e0, e1) for li, e0, e1, _ in batches_tp1] == [
            (0, e, e + 1) for e in range(E)
        ]
        assert batches_tp1[0][3]["gate"].shape == (1, I, H)
        assert batches_tp1[0][3]["down_scale"].shape == (1, H, 1)

        # EP=2 rank 1 yields local experts [0, 1] reading checkpoint experts [2, 3]
        monkeypatch.setattr(dist_info, "_TP_INFO", DistributedInfo(1, 2))
        batches_ep2 = list(iter_expert_pieces(tmp_path, cfg, kind=QuantKind.FP8_TENSOR))
        assert len(batches_ep2) == 2
        assert [(li, e0, e1) for li, e0, e1, _ in batches_ep2] == [(0, 0, 1), (0, 1, 2)]
        assert torch.all(batches_ep2[0][3]["gate_scale"] == 3.0)
        assert torch.all(batches_ep2[1][3]["gate_scale"] == 4.0)


# ---------------------------------------------------------------------------
# 4. P0 #8 — sm_89 NVFP4 MoE Prefill Upgrades
# ---------------------------------------------------------------------------


class TestSm89Nvfp4Prefill:
    def test_f16acc_e2m1_prescale_math_bit_exact(self):
        # Verify e2m1 -> fp16 (* 2^-14) times scale*32 -> e2m1 * scale * 2^-9 has 0.0 error
        # across all 16 e2m1 codes x all 254 finite e4m3 scales (4x overflow headroom vs 2^-7).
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
        all_u8 = torch.arange(256, dtype=torch.uint8)
        e4m3_f32 = all_u8.view(torch.float8_e4m3fn).float()
        s_f32 = e4m3_f32[e4m3_f32.isfinite()]
        s_f16 = (s_f32 * 32.0).half()
        assert s_f16.isfinite().all()
        for code, val in enumerate(e2m1_vals):
            q = code << 12
            h_bits = (q & 0x8000) | ((q >> 3) & 0x0E00)
            h = torch.tensor([h_bits], dtype=torch.uint16).view(torch.float16)
            assert h.item() == val * (2.0**-14)
            prod = (h * s_f16).float() * 512.0
            assert (prod - val * s_f32).abs().max().item() == 0.0

    def test_gluon_sm89_config_and_fused_swiglu_eligibility(self, monkeypatch):
        cfg = nvfp4_moe._gluon_prefill_config_sm89(
            2048,
            64,
            "pro",
            group_size_m=16,
            f16_acc=True,
            l2_evict_w=True,
            l2_keep_out=True,
            gated=True,
            act="silu",
        )
        assert cfg["BLOCK_SIZE_K"] == 128
        assert cfg["GROUP_SIZE_M"] == 16
        assert cfg["F16_ACC"] is True
        assert cfg["L2_EVICT_W"] is True
        assert cfg["L2_KEEP_OUT"] is True
        assert cfg["GATED"] is True
        assert cfg["ACT"] == "silu"

        # Eligibility guard with mocked CUDA/sm89 properties
        fake_t = SimpleNamespace(
            is_cuda=True,
            device=SimpleNamespace(index=0),
            shape=(64, 2048),
        )
        fake_packed_ok = SimpleNamespace(
            shape=(8, 1024, 1024)
        )  # inter = 512 (% 64 == 0)
        fake_packed_bad = SimpleNamespace(
            shape=(8, 100, 1024)
        )  # inter = 50 (% 64 != 0)
        fake_scale = SimpleNamespace()
        fake_ic2 = SimpleNamespace()
        fake_gluon = SimpleNamespace(
            ACTIVATIONS=sm89.ACTIVATIONS,
            supports=lambda *args: True,
        )
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx: (8, 9))
        monkeypatch.setattr(nvfp4_moe, "_gluon_prefill", lambda idx: fake_gluon)

        monkeypatch.setenv("FREETOKEN_NVFP4_FUSED_SWIGLU", "1")
        assert (
            nvfp4_moe.sm89_fused_swiglu_eligible(
                fake_t,
                fake_packed_ok,
                fake_scale,
                fake_ic2,
                "silu",
                False,
                {"BLOCK_SIZE_M": 64},
            )
            is True
        )
        assert (
            nvfp4_moe.sm89_fused_swiglu_eligible(
                fake_t,
                fake_packed_ok,
                fake_scale,
                fake_ic2,
                "swigluoai",
                False,
                {"BLOCK_SIZE_M": 128},
            )
            is True
        )
        # Rejects apply_router_weight_on_input=True, BM<64, inter%64!=0, unsupported act, toggle=0
        assert (
            nvfp4_moe.sm89_fused_swiglu_eligible(
                fake_t,
                fake_packed_ok,
                fake_scale,
                fake_ic2,
                "silu",
                True,
                {"BLOCK_SIZE_M": 64},
            )
            is False
        )
        assert (
            nvfp4_moe.sm89_fused_swiglu_eligible(
                fake_t,
                fake_packed_ok,
                fake_scale,
                fake_ic2,
                "silu",
                False,
                {"BLOCK_SIZE_M": 32},
            )
            is False
        )
        assert (
            nvfp4_moe.sm89_fused_swiglu_eligible(
                fake_t,
                fake_packed_bad,
                fake_scale,
                fake_ic2,
                "silu",
                False,
                {"BLOCK_SIZE_M": 64},
            )
            is False
        )
        assert (
            nvfp4_moe.sm89_fused_swiglu_eligible(
                fake_t,
                fake_packed_ok,
                fake_scale,
                fake_ic2,
                "gelu",
                False,
                {"BLOCK_SIZE_M": 64},
            )
            is False
        )
        monkeypatch.setenv("FREETOKEN_NVFP4_FUSED_SWIGLU", "0")
        assert (
            nvfp4_moe.sm89_fused_swiglu_eligible(
                fake_t,
                fake_packed_ok,
                fake_scale,
                fake_ic2,
                "silu",
                False,
                {"BLOCK_SIZE_M": 64},
            )
            is False
        )

    def test_l2_discard_sum_reduce_guards(self, monkeypatch):
        fake_ic3 = SimpleNamespace(
            is_cuda=True,
            device=torch.device("cpu"),
            is_contiguous=lambda: True,
            element_size=lambda: 2,
            data_ptr=lambda: 4096,
            shape=(64, 8, 2048),
            stride=lambda d: (8 * 2048, 2048, 1)[d],
        )
        fake_out = SimpleNamespace(is_contiguous=lambda: True)
        monkeypatch.setattr(nvfp4_moe, "is_rocm", lambda: False)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 9))

        monkeypatch.setenv("FREETOKEN_NVFP4_L2_DISCARD", "1")
        assert nvfp4_moe._can_l2_discard_sum_reduce(fake_ic3, fake_out) is True

        # Rejects misaligned data_ptr
        misaligned = SimpleNamespace(**{**fake_ic3.__dict__, "data_ptr": lambda: 4098})
        assert nvfp4_moe._can_l2_discard_sum_reduce(misaligned, fake_out) is False

        # Rejects H not divisible by 64 (128B / 2B)
        bad_h = SimpleNamespace(**{**fake_ic3.__dict__, "shape": (64, 8, 2000)})
        assert nvfp4_moe._can_l2_discard_sum_reduce(bad_h, fake_out) is False

        # Rejects toggle=0
        monkeypatch.setenv("FREETOKEN_NVFP4_L2_DISCARD", "0")
        assert nvfp4_moe._can_l2_discard_sum_reduce(fake_ic3, fake_out) is False


# ---------------------------------------------------------------------------
# 5. P1 #12 — 142-SM / 96 MiB L2 Ada Micro-Tuning
# ---------------------------------------------------------------------------


class TestSm89WaveTuning:
    def test_nvfp4_split_k_wave_floor_on_142_sms(self):
        # 142 SMs x 2 blocks/SM = 284 wave (GEMM), x 4 blocks/SM = 568 wave (GEMV)
        for num_mn, num_tiles, wave in [
            (16, 32, 284),
            (32, 16, 568),
            (64, 16, 568),
            (160, 32, 284),
            (300, 32, 284),
        ]:
            sk = nvfp4_linear.pick_split_k_wave_floor(num_mn, num_tiles, wave)
            assert sk >= 1
            if num_mn < wave:
                # Never overflows into a tiny partial wave-2 straggler!
                assert num_mn * sk <= wave
            else:
                assert sk == 1

    def test_bf16_linear_split_k_rescues_45pct_sm_idle_on_142_sms(self):
        # n=2048, k=2048, nb=1 on 142-SM Ada:
        # without wave_tune: bn=32 -> 64 tiles -> 142//64=2 (<3) -> falls back to split=1 (64 blocks = 45% util)
        # with wave_tune: unlocks split=2 -> 128 blocks = 90.1% SM util in 1 wave!
        cfg_off = bf16_linear.split_k_config(1, 2048, 2048, 142, 32, wave_tune=False)
        cfg_on = bf16_linear.split_k_config(1, 2048, 2048, 142, 32, wave_tune=True)
        assert cfg_off.split == 1
        assert cfg_on.split == 2
        assert cfg_on.bn == 32
        assert (2048 // cfg_on.bn) * cfg_on.split == 128 <= 142

    def test_l2_swizzle_group_size_m(self):
        assert nvfp4_moe.l2_group_size_m_for_bytes(96 << 20, wave_tune=True) == 16
        assert nvfp4_moe.l2_group_size_m_for_bytes(48 << 20, wave_tune=True) == 16
        assert nvfp4_moe.l2_group_size_m_for_bytes(24 << 20, wave_tune=True) == 8
        assert nvfp4_moe.l2_group_size_m_for_bytes(6 << 20, wave_tune=True) == 4
        assert nvfp4_moe.l2_group_size_m_for_bytes(96 << 20, wave_tune=False) == 8

    def test_sm89_marlin_persistent_blocks_heuristic(self):
        # 142 SMs, 99 KB SMEM/SM, 48 KB/CTA -> max 2 CTAs/SM -> wave-2 when work >= 2*142
        assert nvfp4.sm89_marlin_persistent_blocks(32, 16, 142, 48 << 10, 99 << 10) == 2
        # Low work (< 2 waves) -> 1 block/SM
        assert nvfp4.sm89_marlin_persistent_blocks(4, 8, 142, 48 << 10, 99 << 10) == 1
        # SMEM too tight for 2 CTAs/SM -> 1 block/SM
        assert nvfp4.sm89_marlin_persistent_blocks(32, 16, 142, 64 << 10, 99 << 10) == 1
        # Toggle off -> 1 block/SM
        assert (
            nvfp4.sm89_marlin_persistent_blocks(
                32, 16, 142, 48 << 10, 99 << 10, wave_tune=False
            )
            == 1
        )


# ---------------------------------------------------------------------------
# 6. P1 #13 — 1D-Stream hc_combine_norm + Fused Router/Shared-Gate/EP-Remap
# ---------------------------------------------------------------------------


class TestFusedRouterAndHc:
    def test_fused_topk_ep_shared_gate_parity_and_ep2_reconstruction(self):
        g = torch.Generator().manual_seed(77)
        M, H, E, K = 8, 64, 16, 4
        x = torch.randn(M, H, generator=g, dtype=torch.bfloat16)
        gate_w = torch.randn(H, generator=g, dtype=torch.bfloat16)
        logits = torch.randn(M, E, generator=g, dtype=torch.float32)
        # Inject exact tie and NaN to verify tie-breaking + NaN safety
        logits[0, 3] = 5.0
        logits[0, 1] = 5.0
        logits[1, 0] = float("nan")

        # TP=1 parity against reference _torch_fused_topk + sigmoid(x @ w)
        w_tp1, ids_tp1, gate_tp1 = moe_shared_gate.fused_topk_ep_shared_gate(
            x, gate_w, logits, topk=K, renormalize=True, ep_size=1
        )
        # Lowest expert id (1) beats tied expert id (3)
        assert ids_tp1[0, 0].item() == 1
        assert ids_tp1[0, 1].item() == 3
        ref_gate = torch.sigmoid((x.float() * gate_w.float().unsqueeze(0)).sum(dim=-1))
        torch.testing.assert_close(gate_tp1, ref_gate, rtol=1e-6, atol=1e-6)
        # Non-NaN row matches _torch_fused_topk exactly
        ref_w, ref_ids = _torch_fused_topk(logits[2:], K, True, None)
        assert torch.equal(ids_tp1[2:], ref_ids)
        torch.testing.assert_close(w_tp1[2:], ref_w, rtol=1e-6, atol=1e-6)

        # EP=2 rank 0 [0..7] and rank 1 [8..15]: local weights sum to 1.0 across the two ranks!
        w_r0, ids_r0, gate_r0 = moe_shared_gate.fused_topk_ep_shared_gate(
            x,
            gate_w,
            logits,
            topk=K,
            renormalize=True,
            ep_size=2,
            ep_offset=0,
            ep_local=8,
        )
        w_r1, ids_r1, gate_r1 = moe_shared_gate.fused_topk_ep_shared_gate(
            x,
            gate_w,
            logits,
            topk=K,
            renormalize=True,
            ep_size=2,
            ep_offset=8,
            ep_local=8,
        )
        assert torch.equal(gate_r0, gate_tp1) and torch.equal(gate_r1, gate_tp1)
        # Every route is active on exactly one rank and -1 (weight 0.0) on the other
        assert ((ids_r0 >= 0) ^ (ids_r1 >= 0)).all()
        assert torch.all(w_r0[ids_r0 < 0] == 0.0)
        assert torch.all(w_r1[ids_r1 < 0] == 0.0)
        combined_sum = w_r0.sum(dim=-1) + w_r1.sum(dim=-1)
        torch.testing.assert_close(
            combined_sum[2:],
            torch.ones(M - 2, dtype=torch.float32),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_qwen4_exp_moe_fused_router_guards_and_single_allreduce(self, monkeypatch):
        from freetoken.layers import LinearRowParallel
        from freetoken.layers.moe import MoELayer
        from freetoken.models.qwen4_exp.moe import Qwen4ExpMoE

        moe = Qwen4ExpMoE.__new__(Qwen4ExpMoE)
        moe._tp_size = 2
        ar_calls = []
        moe._comm = SimpleNamespace(
            all_reduce=lambda t: (ar_calls.append(tuple(t.shape)), t * 2.0)[1]
        )
        se_down = LinearRowParallel.__new__(LinearRowParallel)
        se_down.bias = None
        se_down.quant_method = SimpleNamespace(
            apply=lambda layer, t: torch.ones((t.shape[0], 8), dtype=t.dtype)
        )
        moe.shared_expert = SimpleNamespace(
            gate_up_proj=SimpleNamespace(
                forward=lambda t: torch.ones((t.shape[0], 16), dtype=t.dtype)
            ),
            down_proj=se_down,
        )
        moe.shared_expert_gate = SimpleNamespace(
            weight=torch.zeros((1, 8), dtype=torch.bfloat16), bias=None
        )
        moe._compute_router_logits = lambda t: torch.arange(
            4, dtype=torch.float32
        ).repeat(t.shape[0], 1)

        ex = MoELayer.__new__(MoELayer)
        ex.top_k = 2
        ex.renormalize = True
        ex.ep_size = 2
        ex.ep_offset = 2
        ex.num_experts = 2
        ex.expert_shard = None
        gemm_seen = []

        def fake_resident_gemm(h, tw, tids):
            gemm_seen.append((tw.clone(), tids.clone()))
            return torch.ones_like(h)

        ex._resident_gemm = fake_resident_gemm
        # Make sure _remap_ep_routes is NEVER called twice on the fused path!
        ex._remap_ep_routes = lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("double EP remap!")
        )
        moe.experts = ex

        # Guard checks on CPU tensor (False) and biased gate (False)
        x_cpu = torch.zeros((3, 8), dtype=torch.bfloat16)
        assert moe._can_use_fused_router(x_cpu) is False

        # Force fused path in unit test while keeping tensors on CPU
        monkeypatch.setattr(moe, "_can_use_fused_router", lambda t: True)
        monkeypatch.setattr(
            "freetoken.models.qwen4_exp.moe.get_global_ctx",
            lambda: SimpleNamespace(batch=SimpleNamespace(is_prefill=False)),
        )
        monkeypatch.setattr(
            "freetoken.models.qwen4_exp.moe.silu_and_mul",
            lambda t: torch.ones((t.shape[0], 8), dtype=t.dtype),
        )
        monkeypatch.setattr(
            "freetoken.models.qwen4_exp.moe.shared_gate_mul_add",
            lambda r, s, g: r + s * g.unsqueeze(-1).to(r.dtype),
        )

        out = moe.forward_parts(x_cpu)
        assert isinstance(out, torch.Tensor)
        # Exactly ONE combined all-reduce!
        assert ar_calls == [(3, 8)]
        # Fused kernel produced pre-remapped local EP IDs [1, 0] for logits [0, 1, 2, 3] with ep_offset=2
        assert len(gemm_seen) == 1
        assert torch.equal(
            gemm_seen[0][1], torch.tensor([[1, 0]] * 3, dtype=torch.int32)
        )
        # sigmoid(0) = 0.5 -> (routed=1.0 + 0.5 * shared=1.0) * 2.0 = 3.0
        torch.testing.assert_close(out, torch.full((3, 8), 3.0, dtype=torch.bfloat16))


# ---------------------------------------------------------------------------
# 7. Offline sm_89 PTX & cubin Compilation Gate (Zero sm_90+ Opcodes, Zero Spills)
# ---------------------------------------------------------------------------


_SM89_FORBIDDEN_PTX = (
    "cp.async.bulk",
    "tcgen05",
    "mxf8f6f4",
    "wgmma",
    "griddepcontrol",
)


class _Sm89Driver:
    def __init__(self, target):
        self._target = target

    def get_current_target(self):
        return self._target

    def get_current_device(self):
        return 0


class TestOfflineSm89Ptx:
    @pytest.fixture(autouse=True)
    def _sm89_target(self):
        from triton.backends.compiler import GPUTarget

        prev_active = triton.runtime.driver._active
        self.target = GPUTarget("cuda", 89, 32)
        triton.runtime.driver.set_active(_Sm89Driver(self.target))
        try:
            yield
        finally:
            triton.runtime.driver._active = prev_active

    def _assert_sm89_clean(
        self, compiled, label: str, *, check_no_spills: bool = False
    ):
        ptx = compiled.asm["ptx"]
        cubin = compiled.asm["cubin"]
        assert len(cubin) > 0, f"{label}: empty cubin"
        bad = [op for op in _SM89_FORBIDDEN_PTX if op in ptx]
        assert not bad, f"{label}: forbidden Hopper/Blackwell PTX ops: {bad}"
        if check_no_spills:
            spills = [l.strip() for l in ptx.splitlines() if ".local .align" in l]
            assert not spills, f"{label}: unexpected register spills: {spills}"
        return ptx

    def test_fp8_tensor_moe_sm89_ptx(self):
        from triton.compiler.compiler import ASTSource

        for w_ty in ("*fp8e4nv", "*u8"):
            c_dec = triton.compile(
                ASTSource(
                    fn=fp8_tensor_moe._decode_fp8_tensor_moe_kernel,
                    signature={
                        "a_ptr": "*bf16",
                        "w_ptr": w_ty,
                        "s_ptr": "*fp32",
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
                        "stride_cm": "i32",
                        "stride_ck": "i32",
                        "stride_cn": "i32",
                        "stride_twm": "i32",
                        "stride_twk": "i32",
                        "stride_tidm": "i32",
                        "stride_tidk": "i32",
                    },
                    constexprs={
                        "BLOCK_N": 16,
                        "BLOCK_K": 128,
                        "TOP_K": 8,
                        "A_ROW_IS_ROUTE": False,
                        "MUL_ROUTED_WEIGHT": True,
                        "compute_type": tl.bfloat16,
                        "EVEN_K": True,
                    },
                ),
                target=self.target,
                options={"num_warps": 4},
            )
            self._assert_sm89_clean(c_dec, f"fp8_tensor_decode({w_ty})")

            c_pre = triton.compile(
                ASTSource(
                    fn=fp8_tensor_moe._prefill_fp8_tensor_moe_kernel,
                    signature={
                        "a_ptr": "*bf16",
                        "w_ptr": w_ty,
                        "s_ptr": "*fp32",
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
                        "stride_cm": "i32",
                        "stride_cn": "i32",
                        "stride_tw": "i32",
                    },
                    constexprs={
                        "BLOCK_SIZE_M": 64,
                        "BLOCK_SIZE_N": 128,
                        "BLOCK_SIZE_K": 64,
                        "GROUP_SIZE_M": 16,
                        "MUL_ROUTED_WEIGHT": True,
                        "top_k": 8,
                        "compute_type": tl.bfloat16,
                    },
                ),
                target=self.target,
                options={"num_warps": 8, "num_stages": 3},
            )
            ptx_pre = self._assert_sm89_clean(c_pre, f"fp8_tensor_prefill({w_ty})")
            assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in ptx_pre

    def test_sm89_gluon_nvfp4_prefill_variants_and_l2_discard_ptx(self):
        from triton.compiler.compiler import ASTSource
        from triton.experimental.gluon._runtime import GluonASTSource

        sig = {
            "a_ptr": "*bf16",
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
        attrs = {
            (0,): [["tt.divisibility", 16]],
            (1,): [["tt.divisibility", 16]],
            (2,): [["tt.divisibility", 16]],
            (3,): [["tt.divisibility", 16]],
            (4,): [["tt.divisibility", 16]],
            (16,): [["tt.divisibility", 16]],
            (18,): [["tt.divisibility", 16]],
        }
        for name, bm, bk, nw, mwn, f16_acc, gated, act in [
            ("bf16_baseline", 64, 64, 4, 4, False, False, 0),
            ("f16acc", 64, 64, 4, 4, True, False, 0),
            ("gated_silu", 64, 128, 4, 4, False, True, 0),
            ("gated_swigluoai_f16acc", 64, 64, 4, 4, True, True, 2),
            ("gated_bm128", 128, 64, 8, 8, False, True, 0),
        ]:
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
                "F16_ACC": f16_acc,
                "GATED": gated,
                "ACT": act,
                "L2_EVICT_W": True,
                "L2_KEEP_OUT": True,
            }
            c = triton.compile(
                GluonASTSource(
                    fn=sm89._prefill_nvfp4_moe_sm89_kernel,
                    signature=sig,
                    constexprs=cx,
                    attrs=attrs,
                ),
                target=self.target,
                options={"num_warps": nw},
            )
            ptx = self._assert_sm89_clean(c, f"sm89_gluon_{name}", check_no_spills=True)
            if f16_acc:
                assert "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16" in ptx
                assert "mul.rn.f16x2" in ptx
            else:
                assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in ptx

        c_disc = triton.compile(
            ASTSource(
                fn=nvfp4_moe._moe_sum_reduce_l2_discard_kernel,
                signature={
                    "in_ptr": "*bf16",
                    "stride_im": "i32",
                    "stride_ik": "i32",
                    "stride_id": "i32",
                    "out_ptr": "*bf16",
                    "stride_om": "i32",
                    "stride_od": "i32",
                    "token_num": "i32",
                    "topk_num": "i32",
                    "hidden_dim": "i32",
                },
                constexprs={"BLOCK_DIM": 1024, "LINE_ELEMS": 64, "DISCARD_L2": True},
            ),
            target=self.target,
            options={"num_warps": 4},
        )
        ptx_disc = self._assert_sm89_clean(c_disc, "moe_sum_reduce_l2_discard")
        assert "discard.global.L2" in ptx_disc
        assert "bar.sync" in ptx_disc

    def test_hc_1d_and_fused_router_and_streaming_kernels_sm89_ptx(self):
        from triton.compiler.compiler import ASTSource

        # 1D-stream hc_combine_norm (ungated & gated)
        for gated in (False, True):
            c_hc = triton.compile(
                ASTSource(
                    fn=hc._hc_combine_norm_1d_kernel,
                    signature={
                        "block_ptr": "*bf16",
                        "res_ptr": "*bf16",
                        "inj_ptr": "*bf16",
                        "w_ptr": "*bf16",
                        "out_ptr": "*bf16",
                        "y_ptr": "*bf16",
                        "shared_ptr": "*bf16",
                        "gate_ptr": "*fp32",
                        "stride_block": "i32",
                        "stride_res": "i32",
                        "stride_inj": "i32",
                        "stride_out": "i32",
                        "stride_y": "i32",
                        "stride_shared": "i32",
                    },
                    constexprs={
                        "HC_DIM": 2560,
                        "HC": 4,
                        "W_SHARED": False,
                        "EPS": 1e-6,
                        "BLOCK_SIZE": 4096,
                        "GATED": gated,
                        "STREAM_IN": True,
                        "launch_pdl": False,
                    },
                ),
                target=self.target,
                options={"num_warps": 4},
            )
            self._assert_sm89_clean(c_hc, f"hc_1d(gated={gated})", check_no_spills=True)

        # Fused router + EP remap + shared-gate sigmoid (Qwen4-35B-A3B & Qwen3.8-Flash-Next)
        for H, BH, N, BN, K, BK in (
            (2048, 2048, 256, 256, 8, 8),
            (2560, 4096, 512, 512, 10, 16),
        ):
            c_rt = triton.compile(
                ASTSource(
                    fn=moe_shared_gate._fused_topk_ep_shared_gate_kernel,
                    signature={
                        "hidden_ptr": "*bf16",
                        "gate_w_ptr": "*bf16",
                        "logits_ptr": "*fp32",
                        "out_weights_ptr": "*fp32",
                        "out_indices_ptr": "*i32",
                        "out_gate_ptr": "*fp32",
                        "stride_h": "i32",
                        "stride_lm": "i32",
                        "stride_ln": "i32",
                        "stride_wm": "i32",
                        "stride_wk": "i32",
                        "stride_im": "i32",
                        "stride_ik": "i32",
                        "ep_offset": "i32",
                        "ep_local": "i32",
                    },
                    constexprs={
                        "HIDDEN": H,
                        "BLOCK_H": BH,
                        "N_EXPERTS": N,
                        "BLOCK_N": BN,
                        "TOP_K": K,
                        "BLOCK_K": BK,
                        "RENORMALIZE": True,
                        "EP_REMAP": True,
                        "STREAM_IN": True,
                        "launch_pdl": False,
                    },
                ),
                target=self.target,
                options={"num_warps": 4},
            )
            self._assert_sm89_clean(
                c_rt, f"fused_router(H={H},N={N})", check_no_spills=True
            )

        # Streaming activation kernel
        c_act = triton.compile(
            ASTSource(
                fn=activation._act_and_mul_kernel,
                signature={
                    "out_ptr": "*bf16",
                    "x_ptr": "*bf16",
                    "d": "i32",
                    "alpha": "fp32",
                    "limit": "fp32",
                },
                constexprs={
                    "ACT": 0,
                    "ENABLE_PDL": False,
                    "BLOCK_D": 512,
                    "STREAM_IN": True,
                },
            ),
            target=self.target,
            options={"num_warps": 4, "num_stages": 3},
        )
        self._assert_sm89_clean(c_act, "act_and_mul_stream")
