"""Phase 5 unit tests: burst8late decode interleaving, bounded FIFO priority bypass for
/v1/decisions probes, image_url detail='low' 512 px cap, output_pause_max_ms, and
Responses API min_tokens + empty-reasoning retention."""

from __future__ import annotations

import asyncio
import base64
import io

import torch
from freetoken.core import ReqStats, SamplingParams
from freetoken.mm.media import _downscale_low_detail, fetch_image_bytes
from freetoken.scheduler.interleave import DecodeInterleavePolicy
from freetoken.scheduler.prefill import PrefillManager
from freetoken.scheduler.utils import PendingReq
from freetoken.server.generation import _flatten_text_parts
from freetoken.server.responses_api import (
    ResponsesRequest,
    _merge_assistant_run,
    convert_responses_prompt,
    convert_responses_to_genspec,
)


def test_decode_interleave_burst_grants_n_steps_and_ends_early_when_idle():
    p = DecodeInterleavePolicy(every=1, burst=4)
    assert not p.wants_decode()
    p.note_prefill()
    assert p.wants_decode()
    # Grants 4 consecutive decode steps: 1st opens burst (3 left), then 2, 1, 0.
    for _ in range(4):
        assert p.wants_decode()
        p.note_decode()
    assert not p.wants_decode()

    # Early termination when decode queue drains mid-burst.
    p.note_prefill()
    assert p.wants_decode()
    p.note_decode()
    assert p.wants_decode()
    p.note_no_decode()
    assert not p.wants_decode()


def test_prefill_manager_priority_probe_bounded_fifo_bypass():
    pm = PrefillManager(
        cache_manager=None,  # type: ignore[arg-type]
        table_manager=None,  # type: ignore[arg-type]
        decode_manager=None,  # type: ignore[arg-type]
        max_priority_bypass=2,
    )
    heavy = PendingReq(
        uid=1,
        input_ids=torch.zeros(4096, dtype=torch.int32),
        sampling_params=SamplingParams(max_tokens=128),
    )
    probe1 = PendingReq(
        uid=2,
        input_ids=torch.zeros(128, dtype=torch.int32),
        sampling_params=SamplingParams(max_tokens=1, logprob_token_ids=[10, 20]),
    )
    probe2 = PendingReq(
        uid=3,
        input_ids=torch.zeros(128, dtype=torch.int32),
        sampling_params=SamplingParams(max_tokens=1, logprob_token_ids=[10, 20]),
    )
    probe3 = PendingReq(
        uid=4,
        input_ids=torch.zeros(128, dtype=torch.int32),
        sampling_params=SamplingParams(max_tokens=1, logprob_token_ids=[10, 20]),
    )
    pm.pending_list = [heavy, probe1, probe2, probe3]

    # 1st bypass promotes probe1 ahead of heavy.
    assert pm._maybe_promote_priority_probe()
    assert pm.pending_list[0].uid == 2
    pm.pending_list.pop(0)
    pm._priority_bypass_streak += 1

    # 2nd bypass promotes probe2 ahead of heavy.
    assert pm._maybe_promote_priority_probe()
    assert pm.pending_list[0].uid == 3
    pm.pending_list.pop(0)
    pm._priority_bypass_streak += 1

    # 3rd attempt blocked by max_priority_bypass=2 so heavy cannot starve!
    assert not pm._maybe_promote_priority_probe()
    assert pm.pending_list[0].uid == 1


def test_req_stats_output_pause_max_ms():
    st = ReqStats(enqueued_at=1.0, first_chunk_at=1.1, cache_n=0, prompt_n=10)
    st.stamp_token(1.200)
    st.stamp_token(1.220)  # 20 ms
    st.stamp_token(1.295)  # 75 ms
    st.stamp_token(1.310)  # 15 ms
    out = st.finish(4)
    assert out is not None
    assert abs(out["output_pause_max_ms"] - 75.0) < 1e-3


def test_image_url_detail_low_downscales_to_512px():
    from PIL import Image

    img = Image.new("RGB", (1024, 768), color=(12, 34, 56))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")

    # Chat completions _flatten_text_parts preserves detail="low"
    parts = _flatten_text_parts(
        [
            {"type": "text", "text": "describe"},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "low"},
            },
        ]
    )
    assert isinstance(parts, list)
    ref = parts[1]["freetoken_ref"]
    assert ref["detail"] == "low"

    # Direct helper + fetch_image_bytes downscale to <= 512px max edge
    small = _downscale_low_detail(raw, max_edge=512)
    with Image.open(io.BytesIO(small)) as out_img:
        assert max(out_img.size) == 512
        assert out_img.size == (512, 384)

    fetched = asyncio.run(fetch_image_bytes([ref], None))  # type: ignore[arg-type]
    with Image.open(io.BytesIO(fetched[0])) as out_img2:
        assert out_img2.size == (512, 384)


def test_responses_min_tokens_and_empty_reasoning_retention():
    req = ResponsesRequest(
        model="Qwen3.8-Flash-Next",
        input=[
            {"role": "user", "content": "hi"},
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": ""}],
            },
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "ping",
                "arguments": "{}",
            },
        ],
        min_tokens=16,
    )
    messages, _, _, _ = convert_responses_prompt(req)
    asst = [m for m in messages if m.get("role") == "assistant"]
    assert len(asst) == 1
    assert asst[0]["reasoning_content"] == ""
    assert len(asst[0]["tool_calls"]) == 1

    # Verify _merge_assistant_run does not collapse a second assistant turn starting with empty reasoning_content
    merged = _merge_assistant_run(
        [
            {"role": "assistant", "content": "first"},
            {"role": "assistant", "reasoning_content": ""},
            {"role": "assistant", "content": "second"},
        ]
    )
    assert len(merged) == 2
    assert merged[1]["reasoning_content"] == ""
    assert merged[1]["content"] == "second"

    parsed = convert_responses_to_genspec(
        req, model_sampling={}, default_max_tokens=128
    )
    assert parsed.sampling_params.min_tokens == 16
