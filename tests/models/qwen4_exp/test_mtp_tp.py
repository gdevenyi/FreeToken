"""TP=2 support for Qwen3.8-Flash-Next MTP speculative decoding, draft weight sharding, keep_rows, and cross-rank lockstep."""

from __future__ import annotations

import contextlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import freetoken.distributed.info as dist_info
import freetoken.distributed.plan as dist_plan
import pytest
import torch
from freetoken.core import Batch
from freetoken.distributed import DistributedInfo, ParallelGroup, ParallelState
from freetoken.kvcache.format import NONE
from freetoken.layers import ParallelLMHead, rotary, set_rope_device
from freetoken.layers.fp8_dynamic import E4M3_MAX, FP8, Fp8ParallelLMHead
from freetoken.layers.quantization import NameMap, QuantConfig, set_quant_config
from freetoken.models.loader import shard_tensor
from freetoken.models.qwen4_exp.config import parse_config
from freetoken.models.qwen4_exp.mtp import Qwen4ExpMTPDraft
from freetoken.models.register import get_model_spec
from freetoken.spec.mtp.proposer import MTPProposer, with_resident_moe
from freetoken.spec.proposer import SpecProposal
from freetoken.spec.runner import SpecRunner
from freetoken.utils import cached_load_hf_config, torch_dtype
from safetensors.torch import save_file

from .common import NVIDIA_NVFP4, QWEN_FP8, hf_config


def _set_tp(monkeypatch, rank: int, size: int) -> None:
    monkeypatch.setattr(dist_info, "_TP_INFO", DistributedInfo(rank, size))
    monkeypatch.setattr(
        dist_plan,
        "_PARALLEL_STATE",
        ParallelState(tp=ParallelGroup(rank, size), uses_shard_specs=False),
    )


def _hf_dict(quant_cfg: dict | None = None, **overrides) -> dict:
    defaults = dict(
        num_layers=4,
        head_dim=64,
        num_q=4,
        num_kv=2,
        index_head_dim=64,
        index_heads=2,
        budget=16,
        hidden=128,
        max_position=4096,
        rope_theta=10000.0,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
    )
    defaults.update(overrides)
    cfg = hf_config(**defaults)
    text = vars(cfg.text_config).copy()
    out = {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "text_config": text,
    }
    if quant_cfg is not None:
        out["quantization_config"] = quant_cfg
    return out


def _quantize_fp8_block(
    w: torch.Tensor, block: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = w.shape
    assert rows % block == 0 and cols % block == 0, (rows, cols, block)
    blocks = w.float().view(rows // block, block, cols // block, block)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-6)
    scale = amax / E4M3_MAX
    s_full = scale.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)
    q = (w.float() / s_full).clamp(-E4M3_MAX, E4M3_MAX).to(FP8)
    return q, scale.to(torch.float32)


def _quantize_nvfp4(
    w: torch.Tensor,
    *,
    effective_global: float = 0.25,
    reciprocal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``w [rows, cols]`` to NVFP4 (uint8 codes, e4m3 per-16 scales, fp32 global).

    ``effective_global`` is the dequant-side multiplier (``fp4 * scale * effective_global``).
    Compressed-tensors stores ``1 / effective_global`` (``reciprocal=True``);
    ModelOpt stores ``effective_global`` directly (``reciprocal=False``).
    """
    from freetoken.models.qwen4_exp.weight import _E2M1_LUT

    rows, cols = w.shape
    assert cols % 16 == 0, (rows, cols)
    blocks = w.float().view(rows, cols // 16, 16)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-4)
    block_scale = (amax / (6.0 * effective_global)).clamp(1e-4, E4M3_MAX).to(FP8)
    scaled = blocks / (block_scale.float().unsqueeze(-1) * effective_global)
    diffs = (scaled.unsqueeze(-1) - _E2M1_LUT.view(1, 1, 1, 16)).abs()
    codes = diffs.argmin(dim=-1).to(torch.uint8).view(rows, cols // 2, 2)
    packed = (codes[..., 0] | (codes[..., 1] << 4)).contiguous()
    stored_global = torch.tensor(
        [1.0 / effective_global if reciprocal else effective_global],
        dtype=torch.float32,
    )
    return packed, block_scale.contiguous(), stored_global


def _write_mtp_checkpoint(
    folder: Path,
    hf_dict: dict,
    *,
    expert_mode: str = "stacked_bf16",
    dense_fp8_block: bool = False,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(hf_dict), encoding="utf-8")

    text = hf_dict["text_config"]
    H = text["hidden_size"]
    hq = text["num_attention_heads"]
    hkv = text["num_key_value_heads"]
    hd = text["head_dim"]
    idx_h = text["indexer_n_heads"]
    idx_hd = text["indexer_head_dim"]
    E = text["num_experts"]
    I = text["moe_intermediate_size"]
    SI = text["shared_expert_intermediate_size"]
    hc = text["hc_count"]
    lr = text["hc_lowrank"]
    W = hc * H

    g = torch.Generator().manual_seed(1234)

    def bf16(*shape):
        return (torch.randn(*shape, generator=g, dtype=torch.float32) * 0.05).to(
            torch.bfloat16
        )

    tensors: dict[str, torch.Tensor] = {}

    def put_linear(name: str, rows: int, cols: int, *, allow_fp8_block: bool = True):
        w = bf16(rows, cols)
        if dense_fp8_block and allow_fp8_block:
            q, s = _quantize_fp8_block(w, 128)
            tensors[f"{name}.weight"] = q
            tensors[f"{name}.weight_scale_inv"] = s
        else:
            tensors[f"{name}.weight"] = w

    sa = "mtp.layers.0.self_attn"
    mlp = "mtp.layers.0.mlp"
    tensors["mtp.pre_fc_norm_embedding.weight"] = bf16(H)
    tensors["mtp.pre_fc_norm_hidden.weight"] = bf16(W)
    put_linear("mtp.fc_embedding", H, H)
    put_linear("mtp.fc_hidden", H, H)

    tensors[f"{sa}.q_norm.weight"] = bf16(hd)
    tensors[f"{sa}.k_norm.weight"] = bf16(hd)
    tensors[f"{sa}.indexer.q_layernorm.weight"] = bf16(idx_hd)
    tensors[f"{sa}.indexer.k_layernorm.weight"] = bf16(idx_hd)
    put_linear(f"{sa}.q_proj", hq * 2 * hd, H)
    put_linear(f"{sa}.k_proj", hkv * hd, H)
    put_linear(f"{sa}.v_proj", hkv * hd, H)
    put_linear(f"{sa}.o_proj", H, hq * hd)
    put_linear(f"{sa}.indexer.index_qk_proj", (idx_h + 1) * idx_hd, H)

    tensors[f"{mlp}.gate.weight"] = bf16(E, H)
    tensors[f"{mlp}.shared_expert_gate.weight"] = bf16(1, H)
    put_linear(f"{mlp}.shared_expert.gate_proj", SI, H)
    put_linear(f"{mlp}.shared_expert.up_proj", SI, H)
    put_linear(f"{mlp}.shared_expert.down_proj", H, SI)

    for hc_name in (
        "mtp.layers.0.attn_hyper_connection",
        "mtp.layers.0.mlp_hyper_connection",
    ):
        tensors[f"{hc_name}.hc_norm.weight"] = bf16(W)
        put_linear(f"{hc_name}.input_mix_weight_down", lr, W, allow_fp8_block=False)
        put_linear(f"{hc_name}.block_inject_weight", hc, W, allow_fp8_block=False)
        put_linear(f"{hc_name}.input_mix_weight_up", W, lr, allow_fp8_block=False)

    tensors["mtp.hyper_connection_mixer.hc_norm.weight"] = bf16(W)
    put_linear(
        "mtp.hyper_connection_mixer.input_mix_weight_down", lr, W, allow_fp8_block=False
    )
    put_linear(
        "mtp.hyper_connection_mixer.input_mix_weight_up", W, lr, allow_fp8_block=False
    )

    if expert_mode == "stacked_bf16":
        tensors[f"{mlp}.experts.gate_up_proj"] = bf16(E, 2 * I, H)
        tensors[f"{mlp}.experts.down_proj"] = bf16(E, H, I)
    elif expert_mode == "per_expert_fp8":
        for e in range(E):
            for proj, r, c in (
                ("gate_proj", I, H),
                ("up_proj", I, H),
                ("down_proj", H, I),
            ):
                q, s = _quantize_fp8_block(bf16(r, c), 128)
                tensors[f"{mlp}.experts.{e}.{proj}.weight"] = q
                tensors[f"{mlp}.experts.{e}.{proj}.weight_scale_inv"] = s
    elif expert_mode == "per_expert_nvfp4_ct":
        for e in range(E):
            for proj, r, c, g_eff in (
                ("gate_proj", I, H, 0.25),
                ("up_proj", I, H, 0.5),
                ("down_proj", H, I, 0.125),
            ):
                p, s, gs = _quantize_nvfp4(
                    bf16(r, c), effective_global=g_eff, reciprocal=True
                )
                tensors[f"{mlp}.experts.{e}.{proj}.weight_packed"] = p
                tensors[f"{mlp}.experts.{e}.{proj}.weight_scale"] = s
                tensors[f"{mlp}.experts.{e}.{proj}.weight_global_scale"] = gs
    elif expert_mode == "per_expert_nvfp4_modelopt":
        for e in range(E):
            for proj, r, c, g_eff in (
                ("gate_proj", I, H, 0.25),
                ("up_proj", I, H, 0.5),
                ("down_proj", H, I, 0.125),
            ):
                p, s, gs = _quantize_nvfp4(
                    bf16(r, c), effective_global=g_eff, reciprocal=False
                )
                tensors[f"{mlp}.experts.{e}.{proj}.weight"] = p
                tensors[f"{mlp}.experts.{e}.{proj}.weight_scale"] = s
                tensors[f"{mlp}.experts.{e}.{proj}.weight_scale_2"] = gs
                tensors[f"{mlp}.experts.{e}.{proj}.input_scale"] = torch.tensor(
                    [0.75], dtype=torch.float32
                )
    else:
        raise ValueError(expert_mode)

    save_file(tensors, str(folder / "model.safetensors"))


@pytest.fixture
def cpu_rope():
    prev = rotary._ROPE_DEVICE
    set_rope_device(torch.device("cpu"))
    try:
        yield
    finally:
        rotary.get_rope.cache_clear()
        set_rope_device(prev)


def _dummy_target():
    return SimpleNamespace(model=SimpleNamespace(embed_tokens=object()))


def _write_gguf(path, tensors: dict[str, torch.Tensor]) -> None:
    """A minimal valid GGUF v3 file of F32 tensors (general.architecture qwen4exp)."""
    import struct

    def s(x: str) -> bytes:
        return struct.pack("<Q", len(x.encode())) + x.encode()

    head = (
        struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 1)
        + s("general.architecture")
        + struct.pack("<I", 8)
        + s("qwen4exp")
    )
    data, off = b"", 0
    for name, t in tensors.items():
        raw = t.float().contiguous().numpy().tobytes()
        head += (
            s(name)
            + struct.pack("<I", t.dim())
            + b"".join(struct.pack("<Q", n) for n in reversed(t.shape))
            + struct.pack("<IQ", 0, off)
        )
        data += raw + b"\0" * (-len(raw) % 32)
        off = len(data)
    path.write_bytes(head + b"\0" * (-len(head) % 32) + data)


def test_mtp_adjust_config_and_budget_tp_gating(tmp_path):
    ckpt = tmp_path / "qwen4_mtp"
    hf = _hf_dict()
    _write_mtp_checkpoint(ckpt, hf)

    hf_obj = cached_load_hf_config(str(ckpt))
    mc = parse_config(hf_obj)
    cfg = SimpleNamespace(
        tp_info=DistributedInfo(0, 2),
        hf_config=hf_obj,
        model_spec=get_model_spec("Qwen4ExpForConditionalGeneration"),
        model_config=mc,
        use_dummy_weight=False,
        model_path=str(ckpt),
        speculative_draft_model_path=None,
        speculative_token_map=None,
        speculative_num_steps=3,
        max_running_req=8,
        dtype=torch.bfloat16,
        page_size=64,
        kv_format=NONE,
    )
    # Qwen4ExpMTPDraft declares supports_tp=True -> TP=2 accepted and budget computed cleanly
    MTPProposer.adjust_config(cfg, lambda k, v: setattr(cfg, k, v))
    fixed, per_tok = MTPProposer.budget(cfg)
    assert fixed > 0 and per_tok > 0

    # GGUF Strata MTP pack must still reject TP > 1 at config validation time
    gguf_pack = tmp_path / "draft.gguf"
    _write_gguf(gguf_pack, {"mtp.fc_embedding.weight": torch.zeros(4, 4)})
    cfg_gguf = replace_ns(cfg, speculative_draft_model_path=str(gguf_pack))
    with pytest.raises(ValueError, match="Strata GGUF MTP packs require --tp 1"):
        MTPProposer.adjust_config(cfg_gguf, lambda k, v: None)

    # Families without supports_tp (e.g. Qwen3_5MoeForConditionalGeneration) still reject TP > 1
    cfg_q35 = replace_ns(
        cfg,
        hf_config=SimpleNamespace(architectures=["Qwen3_5MoeForConditionalGeneration"]),
        model_spec=get_model_spec("Qwen3_5MoeForConditionalGeneration"),
    )
    with pytest.raises(ValueError, match="speculative decoding needs --tp 1"):
        MTPProposer.adjust_config(cfg_q35, lambda k, v: None)


def replace_ns(ns: SimpleNamespace, **updates) -> SimpleNamespace:
    d = vars(ns).copy()
    d.update(updates)
    return SimpleNamespace(**d)


@pytest.mark.parametrize("fp8_dense", ["0", "1"])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_nvidia_nvfp4_mtp_loads_across_tp_and_fp8_dense(
    tmp_path, monkeypatch, cpu_rope, fp8_dense, tp_size
):
    """NVIDIA_NVFP4 ships bf16 mtp.* dense linears + 128x128 FP8_PB_WO mtp experts (whose local_intermediate=64 at TP=2 is not 128-divisible)."""
    monkeypatch.setenv("FREETOKEN_FP8_DENSE", fp8_dense)
    ckpt = tmp_path / f"nvfp4_tp{tp_size}_fp8{fp8_dense}"
    hf = _hf_dict(quant_cfg=NVIDIA_NVFP4)
    _write_mtp_checkpoint(ckpt, hf, expert_mode="per_expert_fp8", dense_fp8_block=False)

    hf_obj = cached_load_hf_config(str(ckpt))
    packed = get_model_spec("Qwen4ExpForConditionalGeneration").packed_modules_mapping
    quant = QuantConfig.from_hf(hf_obj, name_map=NameMap(packed=packed))
    set_quant_config(quant)
    mc = with_resident_moe(replace(parse_config(hf_obj), quant=quant))

    if tp_size == 1 and not torch.cuda.is_available():
        # At TP=1, FP8_PB_WO experts select TritonFp8BlockMoEKernel; verify TP=2 CPU load and TP=1 iter_mtp_weights
        _set_tp(monkeypatch, 0, 1)
        from freetoken.models.qwen4_exp.weight import iter_mtp_weights

        with torch.device("meta"), torch_dtype(torch.bfloat16):
            meta_draft = Qwen4ExpMTPDraft(mc, _dummy_target())
        emitted = dict(iter_mtp_weights(str(ckpt), torch.device("cpu")))
        assert set(emitted) == set(meta_draft.state_dict())
        return

    for rank in range(tp_size):
        _set_tp(monkeypatch, rank, tp_size)
        draft = Qwen4ExpMTPDraft.load(
            mc, _dummy_target(), str(ckpt), torch.device("cpu"), torch.bfloat16
        )
        moe = draft.layers.op_list[0].mlp.experts
        if tp_size > 1:
            # 128 // 2 = 64 local_intermediate -> dequantized to BF16 FusedMoEKernel per rank
            assert moe._expert_banks["gate_up"].shape == (8, 2 * (128 // tp_size), 128)
            assert moe._expert_banks["down"].shape == (8, 128, 128 // tp_size)
        attn = draft.layers.op_list[0].self_attn
        if fp8_dense == "1":
            assert attn.qkv_proj.weight.dtype is FP8
            assert attn.o_proj.weight.dtype is FP8


def test_qwen_fp8_mtp_dequantizes_and_shards_at_tp2(tmp_path, monkeypatch, cpu_rope):
    """QWEN_FP8 ships 128x128 block-fp8 for both mtp.* dense projections and mtp routed experts."""
    monkeypatch.setenv("FREETOKEN_FP8_DENSE", "0")
    qwen_fp8 = dict(QWEN_FP8)
    qwen_fp8["modules_to_not_convert"] = [
        *QWEN_FP8["modules_to_not_convert"],
        "*hyper_connection*",
    ]
    ckpt = tmp_path / "qwen_fp8_tp2"
    hf = _hf_dict(
        quant_cfg=qwen_fp8, hidden=128, head_dim=64, index_head_dim=64, index_heads=3
    )
    _write_mtp_checkpoint(ckpt, hf, expert_mode="per_expert_fp8", dense_fp8_block=True)

    hf_obj = cached_load_hf_config(str(ckpt))
    packed = get_model_spec("Qwen4ExpForConditionalGeneration").packed_modules_mapping
    quant = QuantConfig.from_hf(hf_obj, name_map=NameMap(packed=packed))
    set_quant_config(quant)
    mc = with_resident_moe(replace(parse_config(hf_obj), quant=quant))

    shards = []
    for rank in range(2):
        _set_tp(monkeypatch, rank, 2)
        draft = Qwen4ExpMTPDraft.load(
            mc, _dummy_target(), str(ckpt), torch.device("cpu"), torch.bfloat16
        )
        shards.append(draft)

    # Replicated projections match bit-for-bit across ranks; sharded ones split cleanly in half
    assert torch.equal(shards[0].fc_embedding.weight, shards[1].fc_embedding.weight)
    assert shards[0].layers.op_list[0].self_attn.o_proj.weight.shape == (128, 128)
    assert shards[0].layers.op_list[0].mlp.shared_expert.down_proj.weight.shape == (
        128,
        64,
    )
    assert shards[0].layers.op_list[0].mlp.experts._expert_banks["gate_up"].shape == (
        8,
        128,
        128,
    )


def test_tp2_mtp_mlp_and_head_input_numerical_equivalence(
    tmp_path, monkeypatch, cpu_rope
):
    """TP=2 sharded MTP MLP + HC mixer + fc_embedding/fc_hidden produces the same output as TP=1."""
    monkeypatch.setenv("FREETOKEN_FP8_DENSE", "0")
    ckpt = tmp_path / "bf16_mtp"
    hf = _hf_dict()
    _write_mtp_checkpoint(ckpt, hf, expert_mode="stacked_bf16", dense_fp8_block=False)

    hf_obj = cached_load_hf_config(str(ckpt))
    set_quant_config(None)
    mc = with_resident_moe(parse_config(hf_obj))

    _set_tp(monkeypatch, 0, 1)
    draft_tp1 = Qwen4ExpMTPDraft.load(
        mc, _dummy_target(), str(ckpt), torch.device("cpu"), torch.bfloat16
    )

    ranks = []
    for rank in range(2):
        _set_tp(monkeypatch, rank, 2)
        ranks.append(
            Qwen4ExpMTPDraft.load(
                mc, _dummy_target(), str(ckpt), torch.device("cpu"), torch.bfloat16
            )
        )

    from freetoken.models.qwen4_exp.hc import grouped_plus_one_rms_norm

    # Compare fc_embedding + fc_hidden + shared_expert + routed expert weights + head_input
    torch.manual_seed(7)
    x = torch.randn(3, 128, dtype=torch.bfloat16)
    prev = torch.randn(3, 4 * 128, dtype=torch.bfloat16)

    def pre_layer(d):
        en = grouped_plus_one_rms_norm(
            x, d.pre_fc_norm_embedding.weight, d.pre_fc_norm_embedding.eps, 1
        )
        hn = grouped_plus_one_rms_norm(
            prev, d.pre_fc_norm_hidden.weight, d.pre_fc_norm_hidden.eps, 1
        )
        e = d.fc_embedding.forward(en)
        r = d.fc_hidden.forward(hn.view(3 * 4, 128)).view(3, 4, 128) + e.unsqueeze(1)
        return r.view(3, -1)

    r1 = pre_layer(draft_tp1)
    assert torch.equal(r1, pre_layer(ranks[0]))
    assert torch.equal(r1, pre_layer(ranks[1]))

    # Shared expert TP=2 sum matches TP=1 shared expert
    se_tp1 = draft_tp1.layers.op_list[0].mlp.shared_expert
    se_r0 = ranks[0].layers.op_list[0].mlp.shared_expert
    se_r1 = ranks[1].layers.op_list[0].mlp.shared_expert

    def run_shared(se, inp):
        gu = inp.float() @ se.gate_up_proj.weight.float().T
        g_part, u_part = gu.chunk(2, dim=-1)
        act = torch.nn.functional.silu(g_part) * u_part
        return act @ se.down_proj.weight.float().T

    torch.testing.assert_close(
        run_shared(se_r0, x) + run_shared(se_r1, x),
        run_shared(se_tp1, x),
        rtol=1e-2,
        atol=1e-2,
    )

    # Routed expert banks: concatenating TP=2 shards reproduces TP=1 expert banks bit-for-bit
    v_tp1 = draft_tp1.layers.op_list[0].mlp.experts._expert_banks
    v0 = ranks[0].layers.op_list[0].mlp.experts._expert_banks
    v1 = ranks[1].layers.op_list[0].mlp.experts._expert_banks
    g0, u0 = v0["gate_up"].chunk(2, dim=1)
    g1, u1 = v1["gate_up"].chunk(2, dim=1)
    assert torch.equal(torch.cat([g0, g1], dim=1), v_tp1["gate_up"][:, :128, :])
    assert torch.equal(torch.cat([u0, u1], dim=1), v_tp1["gate_up"][:, 128:, :])
    assert torch.equal(torch.cat([v0["down"], v1["down"]], dim=2), v_tp1["down"])

    # head_input matches identically across ranks
    assert torch.equal(draft_tp1.head_input(r1), ranks[0].head_input(r1))


def test_parallel_lm_head_keep_rows_tp2_even_and_odd_vocab(monkeypatch):
    """ParallelLMHead.keep_rows at TP=2 builds a replicated (tp_size=1) draft head matching full logits[:, ids]."""
    torch.manual_seed(99)
    vocab, hidden = 301, 32  # intentionally odd vocab size
    full_weight = torch.randn(vocab, hidden, dtype=torch.bfloat16)
    ids = torch.tensor([0, 5, 150, 151, 300, 42, 299], dtype=torch.int64)

    heads = []
    for rank in range(2):
        _set_tp(monkeypatch, rank, 2)
        h = ParallelLMHead(vocab, hidden, prefix="lm_head")
        shard = shard_tensor(
            "lm_head.weight", full_weight, rank=rank, world_size=2, num_kv_heads=None
        )
        h.weight = shard
        heads.append(h)

    # Simulate synchronous two-rank all_reduce across the two shards
    recorded = []

    class _SyncComm:
        def __init__(self, idx):
            self.idx = idx

        def all_reduce(self, x):
            recorded.append(x.clone())
            return x

        def all_gather(self, x):
            raise AssertionError("replicated kept_rows head must never call all_gather")

    # Run pass 1 to collect per-rank local buffers, then pass 2 returning their sum
    for idx, h in enumerate(heads):
        h._group = _SyncComm(idx)
        h.keep_rows(ids, None)
    summed = recorded[0] + recorded[1]
    for h in heads:
        h._group = SimpleNamespace(
            all_reduce=lambda _x, s=summed: s.clone(),
            all_gather=lambda _x: (_ for _ in ()).throw(
                AssertionError("unexpected all_gather")
            ),
        )
        h.keep_rows(ids, None)

    x = torch.randn(4, hidden, dtype=torch.bfloat16)
    ref_full = x @ full_weight.T
    for h in heads:
        kept_head, padded_ids = h.kept_rows
        assert kept_head.tp_size == 1
        assert padded_ids.numel() == 128
        got = kept_head.logits(x)
        torch.testing.assert_close(got, ref_full[:, padded_ids], rtol=0, atol=0)


def test_fp8_parallel_lm_head_keep_rows_tp1_and_tp2(monkeypatch):
    """Fp8ParallelLMHead.keep_rows handles distinct per-rank weight_scales at TP=2 and produces a replicated FP8 head."""
    torch.manual_seed(11)
    vocab, hidden = 260, 32
    # Give the second half a 10x larger dynamic range so rank 0 and rank 1 have very different weight_scales
    w0 = torch.randn(130, hidden, dtype=torch.float32) * 0.2
    w1 = torch.randn(130, hidden, dtype=torch.float32) * 2.0
    full_w = torch.cat([w0, w1], dim=0).to(torch.bfloat16)
    ids = torch.tensor([3, 129, 130, 200, 259], dtype=torch.int64)

    def quant_per_tensor_cpu(w: torch.Tensor):
        wf = w.float()
        s = (wf.abs().amax() / E4M3_MAX).clamp_min(1e-12)
        return (wf / s).clamp(-E4M3_MAX, E4M3_MAX).to(FP8), s.reshape(())

    # TP=1 check
    _set_tp(monkeypatch, 0, 1)
    h1 = Fp8ParallelLMHead(vocab, hidden)
    h1.weight, h1.weight_scale = quant_per_tensor_cpu(full_w)
    h1.keep_rows(ids, None)
    kept1, padded1 = h1.kept_rows
    assert kept1.tp_size == 1
    assert kept1.weight.shape == (128, hidden)
    assert kept1.weight.dtype is FP8

    # TP=2 check with distinct shard scales
    heads = []
    partials = []
    for rank, shard_bf16 in enumerate((full_w[:130], full_w[130:])):
        _set_tp(monkeypatch, rank, 2)
        h = Fp8ParallelLMHead(vocab, hidden)
        h.weight, h.weight_scale = quant_per_tensor_cpu(shard_bf16)
        h._group = SimpleNamespace(
            all_reduce=lambda x, p=partials: (p.append(x.clone()), x)[1]
        )
        h.keep_rows(ids, None)
        heads.append(h)

    assert not torch.allclose(heads[0].weight_scale, heads[1].weight_scale)
    summed_bf16 = partials[0] + partials[1]
    for h in heads:
        h._group = SimpleNamespace(all_reduce=lambda _x, s=summed_bf16: s.clone())
        h.keep_rows(ids, None)

    for h in heads:
        kept, padded = h.kept_rows
        assert kept.tp_size == 1
        deq = kept.weight.float() * kept.weight_scale
        expected = full_w[padded].float()
        torch.testing.assert_close(deq, expected, rtol=0.1, atol=0.15)


def test_cross_rank_lockstep_in_draft_token_and_verify_step(monkeypatch):
    """Rank 0's draft tokens and verify [out, emitted] decisions override rank 1 via all_reduce."""

    # 1. MTPProposer._draft_token lockstep
    def make_proposer(rank: int, local_logits: torch.Tensor, comm):
        p = object.__new__(MTPProposer)
        p.draft = SimpleNamespace(head_input=lambda h: h)
        p.lm_head = SimpleNamespace(logits=lambda h: local_logits)
        p.hot_ids = torch.tensor([10, 20, 30, 40], dtype=torch.int64)
        p._tp_info = DistributedInfo(rank, 2)
        p._comm = comm
        return p

    # Rank 0 argmax -> index 1 (token 20), index 3 (token 40); Rank 1 argmax -> index 2 (token 30), index 0 (token 10)
    logits_r0 = torch.tensor([[0.1, 1.0, 0.99, 0.0], [0.0, 0.2, 0.99, 1.0]])
    logits_r1 = torch.tensor([[0.1, 0.99, 1.0, 0.0], [1.0, 0.2, 0.99, 0.0]])
    sent = []
    rec_comm = SimpleNamespace(all_reduce=lambda t: (sent.append(t.clone()), t)[1])
    make_proposer(0, logits_r0, rec_comm)._draft_token(torch.zeros(2, 4))
    make_proposer(1, logits_r1, rec_comm)._draft_token(torch.zeros(2, 4))
    reduced = sent[0] + sent[1]
    assert reduced.tolist() == [20, 40]
    sync_comm = SimpleNamespace(all_reduce=lambda _t: reduced.clone())
    assert make_proposer(0, logits_r0, sync_comm)._draft_token(
        torch.zeros(2, 4)
    ).tolist() == [20, 40]
    assert make_proposer(1, logits_r1, sync_comm)._draft_token(
        torch.zeros(2, 4)
    ).tolist() == [20, 40]

    # 2. SpecRunner.verify_step lockstep (even when stochastic reject differs across ranks)
    import freetoken.spec.runner as runner_mod

    monkeypatch.setattr(
        runner_mod.torch.cuda, "Event", lambda: SimpleNamespace(record=lambda _s: None)
    )

    decisions = [
        (
            torch.tensor([[101, 102, 103]], dtype=torch.int64),
            torch.tensor([2], dtype=torch.int64),
        ),  # rank 0: accept 2
        (
            torch.tensor([[101, 999, 0]], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int64),
        ),  # rank 1: reject first!
    ]
    post_seen = []
    sent_verify = []

    def run_verify(rank: int, comm):
        monkeypatch.setattr(runner_mod, "reject", lambda *_a, r=rank: decisions[r])
        sr = object.__new__(SpecRunner)
        sr.k = 2
        sr._tp_info = DistributedInfo(rank, 2)
        sr._comm = comm
        sr._host = torch.zeros(2, 4, dtype=torch.int64)
        sr._proposal = SpecProposal(torch.tensor([[101, 102]], dtype=torch.int64))
        sr.feature_sink = lambda _b: None
        sr.proposer = SimpleNamespace(
            post_verify=lambda _b, out, em: post_seen.append(
                (rank, out.tolist(), em.tolist())
            )
        )
        sr.engine = SimpleNamespace(
            forward_logits=lambda _b: torch.zeros(3, 16),
            sampler=SimpleNamespace(
                attach_verify_grammar=lambda *_a: None,
                compute_verify_logprobs=lambda *_a: None,
            ),
            stream=None,
        )
        batch = SimpleNamespace(
            size=1,
            rows_per_req=3,
            input_ids=torch.tensor([50, 101, 102], dtype=torch.int64),
            features=None,
        )
        return sr.verify_step(batch, None)

    rec_v = SimpleNamespace(all_reduce=lambda t: (sent_verify.append(t.clone()), t)[1])
    run_verify(0, rec_v)
    run_verify(1, rec_v)
    v_reduced = sent_verify[0] + sent_verify[1]
    post_seen.clear()

    sync_v = SimpleNamespace(all_reduce=lambda _t: v_reduced.clone())
    out0 = run_verify(0, sync_v)
    out1 = run_verify(1, sync_v)

    assert out0.next_tokens_cpu.tolist() == [[101, 102, 103]]
    assert out1.next_tokens_cpu.tolist() == [[101, 102, 103]]
    assert out0.emitted_cpu.tolist() == [2]
    assert out1.emitted_cpu.tolist() == [2]
    assert post_seen == [(0, [[101, 102, 103]], [2]), (1, [[101, 102, 103]], [2])]


def test_sidecar_names_map_to_the_nextn_block():
    # llama.cpp stores fc_embedding | fc_hidden as one eh_proj and the draft's final mixer as hc_head_*
    from freetoken.models.qwen4_exp.gguf import sidecar_to_gguf

    tensors = {"blk.48.nextn.eh_proj.weight": 8, "blk.48.attn_q.weight": 8}
    assert sidecar_to_gguf("mtp.fc_embedding", tensors) == ("blk.48.nextn.eh_proj",)
    assert sidecar_to_gguf("mtp.fc_hidden", tensors) == ("blk.48.nextn.eh_proj",)
    assert sidecar_to_gguf(
        "mtp.hyper_connection_mixer.input_mix_weight_down", tensors
    ) == ("blk.48.nextn.hc_head_down",)
    assert sidecar_to_gguf(
        "mtp.hyper_connection_mixer.input_mix_weight_up", tensors
    ) == ("blk.48.nextn.hc_head_up",)
    assert sidecar_to_gguf("mtp.layers.0.self_attn.q_proj", tensors) == (
        "blk.48.attn_q",
    )
    assert sidecar_to_gguf("mtp.layers.0.mlp.experts.0.down_proj", tensors) == (
        "blk.48.ffn_down_exps",
    )


def test_sidecar_weights_split_eh_proj_embedding_first_and_unshift_norms(monkeypatch):
    # every tensor holds a distinct constant, so a swapped split or a missed "- 1" shows as a wrong value
    from types import SimpleNamespace as NS

    from freetoken.models.gguf.reader import GgufTensorInfo
    from freetoken.models.qwen4_exp import gguf as g

    hidden, hc, low, inter = 4, 2, 2, 4
    shapes = {
        "nextn.eh_proj": (hidden, 2 * hidden),
        "nextn.enorm": (hidden,),
        "nextn.hnorm": (hc * hidden,),
        "nextn.hc_head_down": (hc * hidden, low),
        "nextn.hc_head_up": (low, hc * hidden),
        "nextn.hc_head_norm": (hc * hidden,),
        "attn_q": (2 * hidden, hidden),
        "attn_k": (hidden, hidden),
        "attn_v": (hidden, hidden),
        "attn_output": (hidden, 2 * hidden),
        "attn_q_norm": (hidden,),
        "attn_k_norm": (hidden,),
        "indexer.q_proj": (hidden, hidden),
        "indexer.k_proj": (hidden, hidden),
        "indexer.q_norm": (hidden,),
        "indexer.k_norm": (hidden,),
        "ffn_gate_inp": (8, hidden),
        "ffn_gate_inp_shexp": (hidden,),
        "ffn_gate_shexp": (inter, hidden),
        "ffn_up_shexp": (inter, hidden),
        "ffn_down_shexp": (hidden, inter),
        "hc_attn_down": (hc * hidden, low),
        "hc_attn_inject": (hc * hidden, hc),
        "hc_attn_up": (low, hc * hidden),
        "hc_attn_norm": (hc * hidden,),
        "hc_ffn_down": (hc * hidden, low),
        "hc_ffn_inject": (hc * hidden, hc),
        "hc_ffn_up": (low, hc * hidden),
        "hc_ffn_norm": (hc * hidden,),
    }
    data = {}
    for i, (leaf, shape) in enumerate(shapes.items()):
        t = torch.full(shape, float(i + 2))
        if leaf == "nextn.eh_proj":
            t[:, hidden:] = -1.0  # the hidden half
        data[f"blk.48.{leaf}.weight"] = t
    index = {
        n: GgufTensorInfo(n, "x", 0, t.numel() * 4, 0, tuple(reversed(t.shape)))
        for n, t in data.items()
    }
    monkeypatch.setattr(g, "gguf_tensor_index", lambda path: index)
    monkeypatch.setattr(g, "float_tensor", lambda info: data[info.name])
    monkeypatch.setattr(g, "matrix", lambda info: data[info.name])
    cfg = NS(
        hidden_size=hidden,
        shared_expert_intermediate_size=inter,
        qwen4_args=NS(hc_count=hc, hc_lowrank=low),
    )
    out = dict(g.iter_sidecar_weights("x", cfg))
    eh = data["blk.48.nextn.eh_proj.weight"]
    assert torch.equal(out["mtp.fc_embedding.weight"], eh[:, :hidden]) and torch.equal(
        out["mtp.fc_hidden.weight"], eh[:, hidden:]
    )
    assert torch.equal(
        out["mtp.pre_fc_norm_embedding.weight"], data["blk.48.nextn.enorm.weight"] - 1
    )
    assert torch.equal(
        out["mtp.pre_fc_norm_hidden.weight"], data["blk.48.nextn.hnorm.weight"] - 1
    )
    assert torch.equal(
        out["mtp.hyper_connection_mixer.hc_norm.weight"],
        data["blk.48.nextn.hc_head_norm.weight"] - 1,
    )
    assert torch.equal(
        out["mtp.hyper_connection_mixer.input_mix_weight_down.weight"],
        data["blk.48.nextn.hc_head_down.weight"],
    )
    assert torch.equal(
        out["mtp.layers.0.self_attn.q_norm.weight"],
        data["blk.48.attn_q_norm.weight"] - 1,
    )


def test_sidecar_float_globs_cover_the_dense_draft_but_not_its_experts():
    # a dense module left out of the globs would build as ggml while the reader hands it floats
    from freetoken.layers.quantization.names import name_set
    from freetoken.models.qwen4_exp.gguf import _LAYER_LEAVES, _SIDECAR_FLOAT_MODULES

    hit = name_set(_SIDECAR_FLOAT_MODULES)
    dense = [
        f"mtp.layers.0.{leaf}"
        for leaf in _LAYER_LEAVES
        if not leaf.startswith(("linear_attn.", "ple.", "mlp.experts."))
    ]
    dense += [
        "mtp.fc_embedding",
        "mtp.fc_hidden",
        "mtp.hyper_connection_mixer.input_mix_weight_down",
    ]
    assert [n for n in dense if not hit(n)] == []
    assert not any(
        hit(f"mtp.layers.0.mlp.experts.0.{p}_proj") for p in ("gate", "up", "down")
    )


def test_speculative_max_batch_size_picks_the_width_and_validates():
    from freetoken.engine.config import EngineConfig
    from freetoken.spec.runner import SpecRunner

    # one rule for every rank's scheduler: k + 1 rows up to the limit, one row (no drafts) above it
    cfg = SimpleNamespace(speculative_max_batch_size=2, decode_rows_per_req=4)
    assert [EngineConfig.verify_rows_for(cfg, bs) for bs in (1, 2, 3, 8)] == [
        4,
        4,
        1,
        1,
    ]
    cfg.speculative_max_batch_size = None
    assert EngineConfig.verify_rows_for(cfg, 8) == 4

    import freetoken.spec.runner as runner_mod
    from freetoken.spec.mtp.shared_proposer import SharedKVMTPProposer

    # the mtp name can resolve to SharedKVMTPProposer, whose post_verify and capture_graphs assume k + 1 rows
    assert MTPProposer.one_row_verify and not getattr(
        SharedKVMTPProposer, "one_row_verify", False
    )
    stub = SimpleNamespace(
        adjust_config=lambda c, o: None, num_steps=lambda c: (3, 8), one_row_verify=True
    )
    orig = runner_mod.proposer_class
    runner_mod.proposer_class = lambda c: stub
    try:

        def make(gate, algo="mtp"):
            return SimpleNamespace(
                speculative_algorithm=algo,
                speculative_num_steps=2,
                max_running_req=8,
                speculative_max_batch_size=gate,
            )

        c = make(2)
        SpecRunner.adjust_config(c, lambda k, v: setattr(c, k, v))
        assert c.speculative_max_batch_size == 2
        c = make(8)  # >= max_running_req: never fires, so it is switched off
        SpecRunner.adjust_config(c, lambda k, v: setattr(c, k, v))
        assert c.speculative_max_batch_size is None
        with pytest.raises(ValueError, match=">= 1"):
            c = make(0)
            SpecRunner.adjust_config(c, lambda k, v: setattr(c, k, v))
        stub.one_row_verify, stub.__name__ = False, "SharedKVMTPProposer"
        with pytest.raises(ValueError, match="one row per request"):
            c = make(2)
            SpecRunner.adjust_config(c, lambda k, v: setattr(c, k, v))
    finally:
        runner_mod.proposer_class = orig


def test_verify_step_of_a_no_draft_step(monkeypatch):
    # past --speculative-max-batch-size: one row per request, no proposal, a [bs, 1] result through the narrower host
    # slice, and post_verify still runs so the draft extends over the emitted token
    import freetoken.spec.runner as runner_mod
    from freetoken.spec.runner import SpecRunner

    monkeypatch.setattr(
        runner_mod.torch.cuda, "Event", lambda: SimpleNamespace(record=lambda _s: None)
    )
    seen = {}

    def fake_reject(logits, drafts, args, sampler):
        seen["drafts"] = tuple(drafts.shape)
        return torch.tensor([[7], [9]], dtype=torch.int64), torch.zeros(
            2, dtype=torch.int64
        )

    monkeypatch.setattr(runner_mod, "reject", fake_reject)
    sr = object.__new__(SpecRunner)
    sr.k, sr._comm, sr._proposal = 3, None, None
    sr._tp_info = DistributedInfo(0, 1)
    sr._host = torch.zeros(4, sr.k + 2, dtype=torch.int64)
    sr.feature_sink = lambda _b: None
    posted = []
    sr.proposer = SimpleNamespace(
        post_verify=lambda b, out, em: posted.append(
            (b.rows_per_req, out.tolist(), em.tolist())
        )
    )
    sr.engine = SimpleNamespace(
        forward_logits=lambda _b: torch.zeros(2, 16),
        sampler=SimpleNamespace(
            attach_verify_grammar=lambda *_a: None,
            compute_verify_logprobs=lambda *_a: None,
        ),
        stream=None,
    )
    batch = SimpleNamespace(
        size=2,
        rows_per_req=1,
        input_ids=torch.tensor([5, 6], dtype=torch.int64),
        features=None,
    )

    out = sr.verify_step(batch, None)

    assert seen["drafts"] == (2, 0)
    assert out.next_tokens_cpu.tolist() == [[7], [9]] and out.emitted_cpu.tolist() == [
        0,
        0,
    ]
    assert posted == [(1, [[7], [9]], [0, 0])]
    # the D2H destination is one contiguous block of the pinned buffer: a strided slice of it would make the
    # non-blocking copy go through a pageable temporary, which blocks the host until the step is done
    assert out.emitted_cpu.stride() == (2,)
    assert (
        out.emitted_cpu.untyped_storage().data_ptr()
        == sr._host.untyped_storage().data_ptr()
    )


def test_reject_with_no_drafts_takes_the_target_token():
    from freetoken.engine.sample import BatchSamplingArgs, Sampler
    from freetoken.spec.rejection import reject

    logits = torch.zeros(2, 16)
    logits[0, 7] = logits[1, 9] = 5.0
    out, emitted = reject(
        logits,
        torch.zeros(2, 0, dtype=torch.int64),
        BatchSamplingArgs(temperatures=None),
        Sampler(torch.device("cpu"), 16),
    )
    assert out.tolist() == [[7], [9]] and emitted.tolist() == [0, 0]


class _FakeForwardCtx:
    batch = None

    @contextlib.contextmanager
    def forward_batch(self, batch, **_):
        self.batch = batch
        yield


def _one_row_proposer(monkeypatch, k=3, rows=9, width=4):
    # an MTPProposer as attach() leaves it, with a draft whose hidden row is its input token: picked rows read back as tokens
    import freetoken.spec.mtp.proposer as prop

    fctx = _FakeForwardCtx()
    monkeypatch.setattr(prop, "get_global_ctx", lambda: fctx)
    p = object.__new__(MTPProposer)
    p.k, p.device, p.kv, p.mrope = k, torch.device("cpu"), None, False
    p.extend_backend = p.extend_backend_narrow = SimpleNamespace(
        prepare_metadata=lambda _b: None
    )
    p.extend_graphs = p.extend_graphs_narrow = None
    p.picked_rows = torch.arange(rows, dtype=torch.int64) * (k + 1)
    p.verify_hidden = torch.zeros(rows * (k + 1), width)
    p.relay = SimpleNamespace(
        hidden=torch.zeros(rows, width), d1=torch.zeros(rows, dtype=torch.int64)
    )
    p.draft = SimpleNamespace(
        embed_tokens=SimpleNamespace(
            forward=lambda ids: ids.float().unsqueeze(1).expand(-1, width)
        ),
        forward_hidden=lambda embeds, _hidden: embeds,
    )
    p._draft_token = lambda picked: picked[:, 0].long()
    return p, fctx


def test_one_row_post_verify_gathers_inside_a_padded_batch(monkeypatch):
    # a no-draft step of 3 requests padded to 4 has 4 draft hidden rows, while attach() (and any k + 1-row step) leaves
    # k + 1 strides in picked_rows, which index past them. Red if the one-row extend gathers through picked_rows.
    p, _ = _one_row_proposer(monkeypatch)
    reqs = [
        SimpleNamespace(cached_len=10 + i, device_len=11 + i, table_idx=t)
        for i, t in enumerate([5, 2, 7])
    ]
    batch = Batch(reqs=reqs, phase="verify", rows_per_req=1)
    batch.padded_reqs = reqs + [
        SimpleNamespace(cached_len=0, device_len=1, table_idx=8)
    ]
    batch.positions, batch.out_loc = torch.zeros(4, dtype=torch.int64), None

    p.post_verify(
        batch, torch.tensor([[21], [22], [23]]), torch.zeros(3, dtype=torch.int64)
    )

    assert p.relay.d1[[5, 2, 7]].tolist() == [21, 22, 23]
    assert p.relay.hidden[[5, 2, 7], 0].tolist() == [21.0, 22.0, 23.0]


def test_one_row_draft_graph_capture_gathers_inside_its_batch(monkeypatch):
    # capturing the one-row extend graph of bs requests forwards bs rows; attach() left picked_rows at arange * (k + 1),
    # which indexes past them. Red if the one-row extend gathers through picked_rows.
    import freetoken.engine.graph as graph_mod

    p, fctx = _one_row_proposer(monkeypatch)
    p.ctx = SimpleNamespace(
        stream=None,
        device=p.device,
        page_table=torch.zeros(9, 64),
        dummy_req=None,
        dummy_req_narrow=None,
    )
    captured = []

    class _CapturingRunner:
        def __init__(self, *, forward, cuda_graph_bs, rows_per_req, **_):
            for bs in cuda_graph_bs:
                fctx.batch = SimpleNamespace(
                    input_ids=torch.arange(bs * rows_per_req, dtype=torch.int64)
                )
                captured.append((bs, forward()[1].tolist()))

    monkeypatch.setattr(graph_mod, "GraphRunner", _CapturingRunner)
    p.capture_graphs([4, 8], pool=None, rows_per_req=1)

    assert captured == [(4, [0, 1, 2, 3]), (8, list(range(8)))]


@pytest.mark.parametrize(
    ("max_bs", "gate", "main", "narrow"),
    [
        (8, 1, [1], [2, 4, 8]),
        (8, 3, [1, 2, 3], [4, 8]),
        (8, 4, [1, 2, 4], [8]),
        (8, 6, [1, 2, 4, 6], [8]),
        (8, 8, [1, 2, 4, 8], None),
        (0, 2, [], None),
    ],
)
def test_verify_graph_sizes_split_at_the_limit_and_keep_a_graph_for_it(
    monkeypatch, max_bs, gate, main, narrow
):
    # --cuda-graph-max-bs 8 captures 1, 2, 4, 8. Under a limit of 3 a batch of 3 still verifies k + 1 rows; without a
    # size-3 graph it would run eagerly (max_graph_bs 2). Red if the limit is not added to the k + 1-row sizes.
    # With graphs off (max 0, or the CPU-MoE safety switch) the limit must not capture any graph.
    import freetoken.engine.engine as engine_mod

    made = {}

    class _Runner:
        def __init__(self, *, cuda_graph_bs, rows_per_req, **_):
            made["narrow"], made["narrow_rows"] = list(cuda_graph_bs), rows_per_req
            self.graph_bs_list, self.graph_pool = sorted(cuda_graph_bs), None

    monkeypatch.setattr(engine_mod, "GraphRunner", _Runner)
    eng = object.__new__(engine_mod.Engine)
    eng.config = SimpleNamespace(
        speculative_max_batch_size=gate,
        cuda_graph_max_bs=max_bs,
        max_running_req=16,
        model_config=SimpleNamespace(model_is_mrope=False),
    )
    eng.spec = SimpleNamespace(
        capture_graphs=lambda bs, pool, rows_per_req=None: made.setdefault(
            "draft", (bs, rows_per_req)
        )
    )
    eng.stream = eng.device = eng.model = eng.attn_backend_narrow = (
        eng.linear_backend_narrow
    ) = None
    eng.dummy_req_narrow = eng.moe_offload_cache = eng._prepare_verify_batch = None
    eng.model = SimpleNamespace(forward=None)
    eng._make_graph_runner = lambda bs, _free, _len: (
        made.setdefault("main", list(bs)) and SimpleNamespace(graph_pool=None)
    )

    _, narrow_runner = eng._make_graph_runners(None, 0, 4096)

    assert made["main"] == main
    if narrow is None:
        assert narrow_runner is None and "narrow" not in made
    else:
        assert (
            made["narrow"] == narrow
            and made["narrow_rows"] == 1
            and made["draft"] == (narrow, 1)
        )


_THINKINGCAP_NVFP4 = {
    "quant_method": "compressed-tensors",
    "format": "nvfp4-pack-quantized",
    "quantization_status": "compressed",
    "config_groups": {
        "group_0": {
            "targets": [r"re:.*mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$"],
            "weights": {
                "num_bits": 4,
                "type": "float",
                "strategy": "tensor_group",
                "group_size": 16,
                "symmetric": True,
                "dynamic": False,
                "scale_dtype": "torch.float8_e4m3fn",
            },
            "input_activations": None,
            "output_activations": None,
            "format": "nvfp4-pack-quantized",
        }
    },
    "ignore": [],
}


def test_dequant_nvfp4_nibble_order_and_emitted():
    """Verify NVFP4 dequant matches low-nibble-first E2M1 LUT, 16-wide e4m3 scales, and scalar/per-row globals."""
    from freetoken.models.qwen4_exp.weight import (
        _E2M1_LUT,
        _dequant_emitted,
        _dequant_nvfp4,
    )

    # Row 0 covers codes 0..15 (group 0) and 15..0 (group 1); row 1 alternates negative/positive codes.
    codes = torch.tensor(
        [
            list(range(16)) + list(reversed(range(16))),
            [(i * 7 + 3) % 16 for i in range(32)],
        ],
        dtype=torch.uint8,
    )
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    scale = torch.tensor([[1.5, 0.5], [2.0, 0.25]], dtype=FP8)

    # Scalar global scale
    g_scalar = torch.tensor([0.25], dtype=torch.float32)
    got_scalar = _dequant_nvfp4(packed, scale, g_scalar)
    expected_scalar = (
        _E2M1_LUT[codes.long()] * scale.float().repeat_interleave(16, dim=-1) * 0.25
    ).to(torch.bfloat16)
    assert torch.equal(got_scalar, expected_scalar)

    # Per-row global scale
    g_row = torch.tensor([0.25, 0.5], dtype=torch.float32)
    got_row = _dequant_nvfp4(packed, scale, g_row)
    expected_row = (
        _E2M1_LUT[codes.long()]
        * scale.float().repeat_interleave(16, dim=-1)
        * g_row.view(2, 1)
    ).to(torch.bfloat16)
    assert torch.equal(got_row, expected_row)

    # _dequant_emitted also dequantizes NVFP4 dense MTP weights using _dequant_nvfp4
    emitted = _dequant_emitted(
        [
            ("mtp.fc_embedding.weight", packed),
            ("mtp.fc_embedding.weight_scale", scale),
            ("mtp.fc_embedding.weight_global", g_row),
        ]
    )
    assert len(emitted) == 1
    assert emitted[0][0] == "mtp.fc_embedding.weight"
    assert torch.equal(emitted[0][1], expected_row)


@pytest.mark.parametrize("moe_inter", [128, 48])
@pytest.mark.parametrize("fp8_dense", ["0", "1"])
def test_compressed_tensors_nvfp4_mtp_loads_and_matches_tp2_parity(
    tmp_path, monkeypatch, cpu_rope, moe_inter, fp8_dense
):
    """ThinkingCap-NVFP4 uses compressed-tensors W4A16 NVFP4 (weight_packed/weight_scale/weight_global_scale)
    on mtp.layers.0.mlp.experts.* with reciprocal weight_global_scale and bf16 dense mtp.* tensors."""
    from freetoken.models.qwen4_exp.weight import (
        _dequant_nvfp4,
        iter_mtp_expert_pieces,
    )

    monkeypatch.setenv("FREETOKEN_FP8_DENSE", fp8_dense)
    ckpt = tmp_path / f"thinkingcap_nvfp4_i{moe_inter}_fp8{fp8_dense}"
    hf = _hf_dict(quant_cfg=_THINKINGCAP_NVFP4, moe_intermediate_size=moe_inter)
    _write_mtp_checkpoint(
        ckpt, hf, expert_mode="per_expert_nvfp4_ct", dense_fp8_block=False
    )

    hf_obj = cached_load_hf_config(str(ckpt))
    packed_map = get_model_spec(
        "Qwen4ExpForConditionalGeneration"
    ).packed_modules_mapping
    quant = QuantConfig.from_hf(hf_obj, name_map=NameMap(packed=packed_map))
    set_quant_config(quant)
    mc = with_resident_moe(replace(parse_config(hf_obj), quant=quant))

    # TP=1 pieces: weight_global_scale must be inverted (reciprocal -> dequant-side fp32)
    _set_tp(monkeypatch, 0, 1)
    tp1_pieces = {}
    for bank_layer, e0, e1, piece in iter_mtp_expert_pieces(str(ckpt)):
        assert bank_layer == 0 and e1 == e0 + 1
        assert piece["gate"].dtype is torch.uint8
        assert piece["gate_scale"].dtype is FP8
        assert piece["gate_global"].dtype is torch.float32
        assert torch.allclose(piece["gate_global"], torch.tensor([[0.25]]))
        assert torch.allclose(piece["up_global"], torch.tensor([[0.5]]))
        assert torch.allclose(piece["down_global"], torch.tensor([[0.125]]))
        tp1_pieces[e0] = piece
    assert len(tp1_pieces) == 8

    # TP=2 full draft load on CPU: dequantized & sharded into resident bf16 banks per rank
    drafts = []
    for rank in range(2):
        _set_tp(monkeypatch, rank, 2)
        draft = Qwen4ExpMTPDraft.load(
            mc, _dummy_target(), str(ckpt), torch.device("cpu"), torch.bfloat16
        )
        moe = draft.layers.op_list[0].mlp.experts
        assert moe._expert_banks["gate_up"].dtype is torch.bfloat16
        assert moe._expert_banks["down"].dtype is torch.bfloat16
        assert moe._expert_banks["gate_up"].shape == (8, 2 * (moe_inter // 2), 128)
        assert moe._expert_banks["down"].shape == (8, 128, moe_inter // 2)
        drafts.append(draft)

    # Sharded bf16 banks recombine bit-for-bit to the full NVFP4 dequantized weights,
    # and the TP=2 partial MLP sums match the full expert forward.
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    g0, u0 = (
        drafts[0].layers.op_list[0].mlp.experts._expert_banks["gate_up"].chunk(2, dim=1)
    )
    g1, u1 = (
        drafts[1].layers.op_list[0].mlp.experts._expert_banks["gate_up"].chunk(2, dim=1)
    )
    d0 = drafts[0].layers.op_list[0].mlp.experts._expert_banks["down"]
    d1 = drafts[1].layers.op_list[0].mlp.experts._expert_banks["down"]
    for e, p in tp1_pieces.items():
        ref_gate = _dequant_nvfp4(p["gate"][0], p["gate_scale"][0], p["gate_global"][0])
        ref_up = _dequant_nvfp4(p["up"][0], p["up_scale"][0], p["up_global"][0])
        ref_down = _dequant_nvfp4(p["down"][0], p["down_scale"][0], p["down_global"][0])
        assert torch.equal(torch.cat([g0[e], g1[e]], dim=0), ref_gate)
        assert torch.equal(torch.cat([u0[e], u1[e]], dim=0), ref_up)
        assert torch.equal(torch.cat([d0[e], d1[e]], dim=1), ref_down)

        y_ref = (torch.nn.functional.silu(x @ ref_gate.T) * (x @ ref_up.T)) @ ref_down.T
        y_tp = (torch.nn.functional.silu(x @ g0[e].T) * (x @ u0[e].T)) @ d0[e].T + (
            torch.nn.functional.silu(x @ g1[e].T) * (x @ u1[e].T)
        ) @ d1[e].T
        torch.testing.assert_close(y_tp, y_ref, rtol=1e-2, atol=2e-2)


def test_modelopt_nvfp4_mtp_preserves_non_reciprocal_globals_and_shards_at_tp2(
    tmp_path, monkeypatch, cpu_rope
):
    """ModelOpt NVFP4 (weight/weight_scale/weight_scale_2/input_scale) stores non-reciprocal globals."""
    from freetoken.models.qwen4_exp.weight import (
        _dequant_nvfp4,
        iter_mtp_expert_pieces,
    )

    monkeypatch.setenv("FREETOKEN_FP8_DENSE", "0")
    ckpt = tmp_path / "modelopt_nvfp4_mtp"
    hf = _hf_dict(quant_cfg=NVIDIA_NVFP4, moe_intermediate_size=128)
    _write_mtp_checkpoint(
        ckpt, hf, expert_mode="per_expert_nvfp4_modelopt", dense_fp8_block=False
    )

    hf_obj = cached_load_hf_config(str(ckpt))
    packed_map = get_model_spec(
        "Qwen4ExpForConditionalGeneration"
    ).packed_modules_mapping
    quant = QuantConfig.from_hf(hf_obj, name_map=NameMap(packed=packed_map))
    set_quant_config(quant)
    mc = with_resident_moe(replace(parse_config(hf_obj), quant=quant))

    _set_tp(monkeypatch, 0, 1)
    tp1_pieces = {}
    for bank_layer, e0, e1, piece in iter_mtp_expert_pieces(str(ckpt)):
        assert bank_layer == 0 and e1 == e0 + 1
        assert torch.allclose(piece["gate_global"], torch.tensor([[0.25]]))
        assert torch.allclose(piece["up_global"], torch.tensor([[0.5]]))
        assert torch.allclose(piece["down_global"], torch.tensor([[0.125]]))
        assert torch.allclose(piece["gate_input"], torch.tensor([[0.75]]))
        tp1_pieces[e0] = piece
    assert len(tp1_pieces) == 8

    drafts = []
    for rank in range(2):
        _set_tp(monkeypatch, rank, 2)
        drafts.append(
            Qwen4ExpMTPDraft.load(
                mc, _dummy_target(), str(ckpt), torch.device("cpu"), torch.bfloat16
            )
        )
    g0, u0 = (
        drafts[0].layers.op_list[0].mlp.experts._expert_banks["gate_up"].chunk(2, dim=1)
    )
    g1, u1 = (
        drafts[1].layers.op_list[0].mlp.experts._expert_banks["gate_up"].chunk(2, dim=1)
    )
    d0 = drafts[0].layers.op_list[0].mlp.experts._expert_banks["down"]
    d1 = drafts[1].layers.op_list[0].mlp.experts._expert_banks["down"]
    for e, p in tp1_pieces.items():
        assert torch.equal(
            torch.cat([g0[e], g1[e]], dim=0),
            _dequant_nvfp4(p["gate"][0], p["gate_scale"][0], p["gate_global"][0]),
        )
        assert torch.equal(
            torch.cat([u0[e], u1[e]], dim=0),
            _dequant_nvfp4(p["up"][0], p["up_scale"][0], p["up_global"][0]),
        )
        assert torch.equal(
            torch.cat([d0[e], d1[e]], dim=1),
            _dequant_nvfp4(p["down"][0], p["down_scale"][0], p["down_global"][0]),
        )
