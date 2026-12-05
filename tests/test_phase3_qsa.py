"""Phase 3 GPU parity and CUDA-graph tests for QSA expand count, verify row-tiling, and FlashInfer CUDA attend."""

from __future__ import annotations

import pytest
import torch

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _has_fi_qsa() -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    cap = torch.cuda.get_device_capability(0)
    if not ((8, 0) <= cap <= (9, 0)):
        return False
    try:
        from flashinfer.sparse import qsa_sparse_paged_attention  # noqa: F401
    except (ImportError, RuntimeError):
        return False
    return True


@requires_cuda
def test_expand_qsa_block_indices_write_count_matches_valid_entries():
    from freetoken.kernel.triton.qsa import expand_qsa_block_indices

    device = torch.device("cuda")
    ratio, token_topk = 4, 2048
    block_topk = token_topk // ratio
    out_w = token_topk + ratio - 1
    rows = 5

    # Row 0: long sequence (>2048 tokens) with 3-token tail
    # Row 1: short sequence (10 tokens = 2 blocks + 2 tail)
    # Row 2: exact block boundary (16 tokens = 4 blocks + 0 tail)
    # Row 3: zero-length dummy/padded sequence -> count 0
    # Row 4: negative token_to_req padding -> count 0
    seq_lens = torch.tensor([10000, 10, 16, 0], dtype=torch.int32, device=device)
    t2r = torch.tensor([0, 1, 2, 3, -1], dtype=torch.int32, device=device)
    qpos = torch.tensor([9998, 9, 15, 0, 0], dtype=torch.int32, device=device)
    blocks = torch.full((rows, block_topk), -1, dtype=torch.int32, device=device)
    blocks[0] = torch.arange(block_topk, dtype=torch.int32, device=device) * 3
    blocks[1, :2] = torch.tensor([0, 1], dtype=torch.int32, device=device)
    blocks[2, :4] = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)

    out_plain = torch.empty((rows, out_w), dtype=torch.int32, device=device)
    out_counted = torch.empty((rows, out_w + 1), dtype=torch.int32, device=device)
    expand_qsa_block_indices(blocks, qpos, seq_lens, t2r, ratio, token_topk, out_plain)
    expand_qsa_block_indices(
        blocks, qpos, seq_lens, t2r, ratio, token_topk, out_counted
    )

    assert torch.equal(out_plain, out_counted[:, :out_w])
    expected_counts = (out_plain >= 0).sum(dim=1).to(torch.int32)
    assert torch.equal(out_counted[:, out_w], expected_counts), (
        out_counted[:, out_w].tolist(),
        expected_counts.tolist(),
    )
    assert out_counted[:, out_w].tolist() == [2051, 10, 16, 0, 0]


@pytest.mark.skipif(
    not _has_fi_qsa(), reason="needs SM80-SM90 CUDA + flashinfer.sparse"
)
@pytest.mark.parametrize("kv_fmt_name", ["nvfp4", "none"])
@pytest.mark.parametrize(
    "rows,bs,with_empty_pad", [(1, 1, False), (20, 4, True), (512, 1, False)]
)
def test_flashinfer_qsa_attend_parity_and_cuda_graph(
    kv_fmt_name, rows, bs, with_empty_pad
):
    from flashinfer.sparse import qsa_sparse_paged_attention as fi_qsa
    from freetoken.kernel.triton.kv_rows import store_kv_rows
    from freetoken.kernel.triton.qsa import (
        expand_qsa_block_indices,
    )
    from freetoken.kernel.triton.qsa import (
        qsa_sparse_paged_attention as triton_qsa,
    )
    from freetoken.kvcache.format import FP4_E4M3_B16, NONE

    device = torch.device("cuda")
    torch.manual_seed(123 + rows)
    pages, page_size, kv_heads, q_heads, head_dim = 128, 64, 1, 12, 256
    slots = pages * page_size
    k_raw = (
        torch.randn(slots, kv_heads * head_dim, device=device, dtype=torch.bfloat16)
        * 0.4
    )
    v_raw = (
        torch.randn(slots, kv_heads * head_dim, device=device, dtype=torch.bfloat16)
        * 0.4
    )
    out_loc = torch.arange(slots, device=device, dtype=torch.int32)

    if kv_fmt_name == "nvfp4":
        kv_fmt = FP4_E4M3_B16
        k_cache = torch.zeros(
            pages, page_size, kv_heads, head_dim // 2, device=device, dtype=torch.uint8
        )
        v_cache = torch.zeros_like(k_cache)
        k_sc = torch.zeros(
            slots, kv_heads, head_dim // 16, device=device, dtype=torch.uint8
        )
        v_sc = torch.zeros_like(k_sc)
        store_kv_rows(
            kv_fmt,
            k_raw,
            v_raw,
            out_loc,
            k_cache.view(slots, kv_heads, head_dim // 2),
            v_cache.view(slots, kv_heads, head_dim // 2),
            k_sc,
            v_sc,
        )
        k_sf = k_sc.view(pages, page_size, kv_heads, head_dim // 16).view(
            torch.float8_e4m3fn
        )
        v_sf = v_sc.view(pages, page_size, kv_heads, head_dim // 16).view(
            torch.float8_e4m3fn
        )
    else:
        kv_fmt = NONE
        k_cache = k_raw.view(pages, page_size, kv_heads, head_dim).contiguous()
        v_cache = v_raw.view(pages, page_size, kv_heads, head_dim).contiguous()
        k_sc = v_sc = k_sf = v_sf = None

    pages_per_req = 24
    block_table = torch.randperm(pages, device=device, dtype=torch.int32)[
        : bs * pages_per_req
    ].view(bs, pages_per_req)
    rows_per_req = rows // bs
    t2r = torch.arange(bs, device=device, dtype=torch.int32).repeat_interleave(
        rows_per_req
    )
    seq_lens = torch.full(
        (bs,), pages_per_req * page_size, device=device, dtype=torch.int32
    )
    if with_empty_pad and bs >= 2:
        # Simulate a padded CUDA-graph request with zero sequence length
        seq_lens[-1] = 0
    qpos = torch.cat(
        [
            torch.arange(
                max(0, int(sl) - rows_per_req),
                max(0, int(sl) - rows_per_req) + rows_per_req,
                device=device,
                dtype=torch.int32,
            )
            for sl in seq_lens.tolist()
        ]
    )
    blocks = (
        torch.arange(512, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    idx_fi = torch.empty((rows, 2052), dtype=torch.int32, device=device)
    expand_qsa_block_indices(blocks, qpos, seq_lens, t2r, 4, 2048, idx_fi)

    q = torch.randn(rows, q_heads, head_dim, device=device, dtype=torch.bfloat16)
    gate = torch.randn(rows, q_heads, head_dim, device=device, dtype=torch.bfloat16)

    o_tr = triton_qsa(
        q,
        k_cache,
        v_cache,
        idx_fi[:, :2051],
        block_table,
        t2r,
        kv_format=kv_fmt,
        k_scale=k_sc,
        v_scale=v_sc,
    )
    o_ref = (o_tr.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)

    fi_kwargs = {"output_gate": gate, "backend": "default"}
    if kv_fmt_name == "nvfp4":
        fi_kwargs.update(k_scale=1.0, v_scale=1.0, k_sf=k_sf, v_sf=v_sf)
    o_fi = fi_qsa(
        q, k_cache, v_cache, idx_fi, block_table, t2r, rows >= 64, **fi_kwargs
    )

    assert not torch.isnan(o_fi).any() and not torch.isinf(o_fi).any()
    diff = (o_ref.float() - o_fi.float()).abs()
    assert diff.max().item() <= 5e-3, f"max diff {diff.max().item()}"
    assert diff.mean().item() <= 2e-4, f"mean diff {diff.mean().item()}"
    if with_empty_pad and bs >= 2:
        # Zero-length padded rows must output exact zeros
        assert torch.count_nonzero(o_fi[-rows_per_req:]) == 0

    if rows <= 40:
        out_g = torch.empty_like(q)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fi_qsa(
                q,
                k_cache,
                v_cache,
                idx_fi,
                block_table,
                t2r,
                False,
                out=out_g,
                **fi_kwargs,
            )
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_g, o_fi)
