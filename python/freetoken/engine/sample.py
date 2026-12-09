from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from freetoken.env import ENV
from freetoken.utils import init_logger, is_sm90_supported, nvtx_annotate

if TYPE_CHECKING:
    from freetoken.core import Batch

logger = init_logger(__name__)


@dataclass
class LogitsPlan:
    """Inputs of the logits processors for the rows of one batch that asked for any
    (logit_bias, min_tokens, min_p). The penalties are not here: the sampler applies
    them from per-request device state.

    Built on the host in ``Sampler.prepare`` from the requests' SamplingParams, applied
    on the device by ``apply_logits_processors`` before the sampling kernel. ``None``
    when no request in the batch uses a processor, so the default path stays exactly
    as it was. Row indices inside the plan are LOCAL (0..r-1, in the order of ``rows``);
    ``rows`` maps them back to the batch.
    """

    rows: torch.Tensor  # [r] int64 batch rows
    temps: torch.Tensor  # [r, 1] float32 temperatures (min_p works on probabilities)
    bias_rows: torch.Tensor | None = None  # [b] int64 local rows
    bias_ids: torch.Tensor | None = None  # [b] int64
    bias_vals: torch.Tensor | None = None  # [b] float32
    # Rows still under min_tokens and the ids (EOS + stop_token_ids, padded with
    # vocab_size, a scratch column that is dropped) they must not sample yet.
    min_rows: torch.Tensor | None = None  # [m] int64 local rows
    min_ids: torch.Tensor | None = None  # [m, S] int64
    min_left: torch.Tensor | None = None  # [m] int64 tokens the row must still generate
    min_left_host: list[int] | None = None
    min_p: torch.Tensor | None = None  # [r, 1] float32 (0 = off for that row)
    # Rows with allowed_token_ids and their ids, padded with vocab_size like min_ids.
    allow_rows: torch.Tensor | None = None  # [a] int64 local rows
    allow_ids: torch.Tensor | None = None  # [a, A] int64
    # Grammar-constrained rows and their packed int32 vocabulary bitmasks ([g, ceil(V/32)]).
    grammar_rows: torch.Tensor | None = None  # [g] int64 local rows
    grammar_bitmask: torch.Tensor | None = None  # [g, W] int32 on device
    # True when grammar_rows/grammar_bitmask are already expanded across verify slots 0..k
    # (so _verify_plan must pass them through instead of repeating slot 0).
    grammar_per_verify_row: bool = False
    # Host copy of ``rows`` to avoid a synchronous D2H copy in attach_verify_grammar.
    rows_host: list[int] | None = None


class RowRepetition(NamedTuple):
    """One batch row's repetition_penalty. ``counts`` are the generated-token counts that the
    row's ``penalties`` entry keeps current on the device; ``prompt_mask`` [V] bool marks the
    prompt's ids. When ``window_buf`` is set (``FREETOKEN_REP_PENALTY_WINDOW > 0``), only the
    last-W token ids in ``window_buf`` (ordered circularly starting at ``window_pos``) are
    penalized in O(W) without scanning the full vocabulary."""

    row: int
    counts: torch.Tensor
    penalty: float
    prompt_mask: torch.Tensor | None
    window_buf: torch.Tensor | None = None
    window_pos: int = 0


@dataclass
class BatchSamplingArgs:
    temperatures: torch.Tensor | None
    top_k: torch.Tensor | None = None
    top_p: torch.Tensor | None = None
    greedy_mask: torch.Tensor | None = None
    penalties: list[tuple[int, torch.Tensor, float, float]] = field(
        default_factory=list
    )
    repetitions: list[RowRepetition] = field(default_factory=list)
    # Requests carrying a device repetition-penalty window ring buffer updated on token commit.
    rep_window_reqs: list[tuple[int, Any]] = field(default_factory=list)
    plan: LogitsPlan | None = None
    # Rows that asked for logprobs, as an int64 device index built on the host (no nonzero
    # sync). None with logprob_all_rows set when every row asks: no gather then.
    logprob_row_idx: torch.Tensor | None = None
    logprob_all_rows: bool = False
    max_top_logprobs: int = 0
    # Logprob rows restricted to their allowed_token_ids, indexing the logprob rows above.
    restrict_rows: torch.Tensor | None = None  # [q] int64
    restrict_ids: torch.Tensor | None = None  # [q, A] int64, padded with vocab_size
    # Logprob rows with an explicit candidate set (allowed_token_ids or logprob_token_ids),
    # indexing the logprob rows above so candidates are gathered directly without full-vocab topk.
    explicit_rows: torch.Tensor | None = None  # [e] int64
    explicit_ids: torch.Tensor | None = None  # [e, M] int64, padded with vocab_size
    explicit_include_sampled: torch.Tensor | None = None  # [e] bool
    need_full_topk: bool = False
    # Non-greedy rows with a deterministic seed: (batch_row, seed, gen_len, temp, top_k, top_p).
    seeded_rows: list[tuple[int, int, int, float, int, float]] = field(
        default_factory=list
    )
    # True when every non-greedy row in the batch is seeded (no unseeded stochastic rows).
    all_non_greedy_seeded: bool = False


_CHOICE_SEED_DOMAIN = 0xD1B54A32D192ED03
_DRAFT_SEED_DOMAIN = 0x94D049BB133111EB


def mix_step_seed(seed: int, step: int) -> int:
    """SplitMix64 mix of ``(seed, step)`` into a non-negative 63-bit integer."""
    x = (
        (int(seed) & 0xFFFFFFFFFFFFFFFF) + (int(step) * 0x9E3779B97F4A7C15)
    ) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0x7FFFFFFFFFFFFFFF


def mix_choice_seed(seed: int, choice_index: int) -> int:
    """Domain-separated SplitMix64 seed for multi-choice (``n > 1``) requests.

    Choice 0 returns ``seed`` unchanged; choices ``>= 1`` never collide with adjacent
    seeds (``seed + choice_index``) and never overflow signed 64-bit integer bounds.
    """
    if choice_index == 0:
        return int(seed)
    return mix_step_seed(int(seed) ^ _CHOICE_SEED_DOMAIN, choice_index)


def step_uniform(seed: int, step: int, *, domain: int = 0) -> float:
    """Deterministic float32 uniform in ``[0.0, 1.0)`` from SplitMix64.

    Extracts 24 bits of mantissa (`(h >> 39) * 2**-24`), yielding an exact IEEE-754
    float32 strictly below ``1.0`` that is identical across CPU, CUDA, and ROCm.
    """
    h = mix_step_seed(int(seed) ^ domain, step)
    return (h >> 39) * (1.0 / (1 << 24))


def sample_seeded_row(
    row_logits: torch.Tensor,
    *,
    seed: int,
    step: int,
    temp: float,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    """Reference single-row inverse-CDF sample using the same deterministic path as
    ``sample_impl(..., uniforms=...)``."""
    from freetoken.kernel import torch_sampling as sampling

    logits_2d = row_logits.float().unsqueeze(0)
    probs = sampling.softmax(logits_2d, max(temp, 1e-6))
    vocab_size = logits_2d.shape[-1]
    if 0 < top_k < vocab_size:
        probs = sampling.top_k_renorm_probs(probs, top_k)
    if top_p < 1.0:
        probs = sampling.top_p_renorm_probs(probs, top_p)
    u = torch.tensor(
        [step_uniform(seed, step)], dtype=torch.float32, device=row_logits.device
    )
    return sampling.sampling_from_probs(probs, uniforms=u).squeeze(0)


def make_device_tensor(
    data: list, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    if device.type != "cuda":  # the unit tests build plans on the CPU
        return torch.tensor(data, dtype=dtype, device=device)
    return torch.tensor(data, dtype=dtype, pin_memory=True).to(
        device, non_blocking=True
    )


def _padded_rows(rows: list[list[int]], pad: int, device: torch.device) -> torch.Tensor:
    """[len(rows), max_len] int64 with ``pad`` on the right."""
    width = max(1, max((len(r) for r in rows), default=1))
    return make_device_tensor(
        [r + [pad] * (width - len(r)) for r in rows], torch.int64, device
    )


def disallowed_mask(ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """[a, V] bool, True outside each row's ids (the vocab_size padding column is dropped)."""
    block = torch.ones(
        (ids.shape[0], vocab_size + 1), dtype=torch.bool, device=ids.device
    )
    block.scatter_(1, ids, False)
    return block[:, :vocab_size]


def _apply_window_repetition_row(
    row_logits: torch.Tensor, window_buf: torch.Tensor, penalty: float
) -> torch.Tensor:
    """Apply HF/vLLM multiplicative repetition penalty ONLY to token IDs in ``window_buf``.

    Sync-free & duplicate-safe: pads one scratch column at ``vocab_size`` so sentinel entries
    and duplicate token IDs read the unmodified logit and scatter the same penalized value once
    (O(W) work instead of scanning the full 248K vocabulary; ik_llama.cpp ``20eaec39``).
    """
    v = row_logits.shape[0]
    x_pad = F.pad(row_logits, (0, 1))
    orig = x_pad.index_select(0, window_buf)
    pen = torch.where(orig > 0, orig / penalty, orig * penalty)
    x_pad.index_copy_(0, window_buf, pen)
    return x_pad[:v]


def append_rep_window_tokens(req: Any, tokens: torch.Tensor, count: int) -> None:
    """Append ``count`` committed device tokens into ``req._rep_window_buf`` circularly (no sync)."""
    buf = getattr(req, "_rep_window_buf", None)
    if buf is None or count <= 0:
        return
    w = int(buf.shape[0])
    pos = int(getattr(req, "_rep_window_pos", 0))
    tok = tokens[:count].to(dtype=torch.int64, device=buf.device)
    if count >= w:
        # Only the last ``w`` tokens survive in the window.
        start = (pos + count - w) % w
        tail = tok[-w:]
        first = w - start
        buf[start:] = tail[:first]
        if start > 0:
            buf[:start] = tail[first:]
    else:
        start = pos % w
        end = start + count
        if end <= w:
            buf[start:end] = tok
        else:
            first = w - start
            buf[start:] = tok[:first]
            buf[: count - first] = tok[first:]
    req._rep_window_pos = (pos + count) % w


def apply_penalties(logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:
    """A float32 copy of ``logits`` with each row's penalties applied in vLLM's order:
    repetition (over prompt + generated ids, or last-W window when configured), then
    frequency and presence (generated)."""
    logits = logits.float().clone()
    for rep in args.repetitions:
        row, counts, penalty, prompt_mask = (
            rep.row,
            rep.counts,
            rep.penalty,
            rep.prompt_mask,
        )
        if rep.window_buf is not None:
            logits[row] = _apply_window_repetition_row(
                logits[row], rep.window_buf, penalty
            )
            continue
        x = logits[row]
        # HF / vLLM semantics: divide positive logits, multiply negative ones.
        penalized = torch.where(x > 0, x / penalty, x * penalty)
        logits[row] = torch.where((counts > 0) | prompt_mask, penalized, x)
    for row, counts, presence, frequency in args.penalties:
        if presence == 0.0 and frequency == 0.0:
            continue
        logits[row] -= frequency * counts + presence * (counts > 0)
    return logits


def apply_logits_processors(
    logits: torch.Tensor, plan: LogitsPlan, vocab_size: int
) -> torch.Tensor:
    """A float32 copy of ``logits`` with the plan applied to its rows: logit_bias, the
    allowed_token_ids and min_tokens masks, then min_p. Rows outside the plan are copied
    unchanged."""
    out = logits.to(torch.float32, copy=True)
    sub = out[plan.rows]  # [r, V] (advanced indexing copies)
    device = sub.device
    neg_inf = float("-inf")

    if plan.bias_ids is not None:
        sub.index_put_((plan.bias_rows, plan.bias_ids), plan.bias_vals, accumulate=True)

    if plan.allow_ids is not None:
        rows = sub[plan.allow_rows]
        sub[plan.allow_rows] = rows.masked_fill(
            disallowed_mask(plan.allow_ids, vocab_size), neg_inf
        )

    if plan.grammar_bitmask is not None and plan.grammar_rows is not None:
        from freetoken.grammar.bitmask import apply_token_bitmask_inplace

        # Apply grammar bitmask BEFORE min_ids (whose has_valid guard ensures min_tokens
        # never masks out the sole grammar-valid token such as EOS after '}') and BEFORE
        # min_p (so softmax runs over grammar-valid tokens only).
        apply_token_bitmask_inplace(
            sub, plan.grammar_bitmask, plan.grammar_rows, vocab_size
        )

    if plan.min_ids is not None:
        block = torch.zeros(
            (plan.min_ids.shape[0], vocab_size + 1), dtype=torch.bool, device=device
        )
        block.scatter_(1, plan.min_ids, torch.ones_like(plan.min_ids, dtype=torch.bool))
        rows = sub[plan.min_rows]
        masked = torch.where(
            block[:, :vocab_size], torch.full_like(rows, neg_inf), rows
        )
        has_valid = (masked > neg_inf).any(dim=-1, keepdim=True)
        sub[plan.min_rows] = torch.where(has_valid, masked, rows)

    if plan.min_p is not None:
        probs = torch.softmax(sub / plan.temps, dim=-1)
        keep = probs >= plan.min_p * probs.amax(dim=-1, keepdim=True)
        keep = keep | (plan.min_p <= 0.0)  # rows without min_p stay untouched
        sub = torch.where(keep, sub, torch.full_like(sub, neg_inf))

    out[plan.rows] = sub
    return out


def _verify_plan(plan: LogitsPlan, width: int) -> LogitsPlan:
    """``plan`` over a verify batch of ``width`` rows per request. Row j of a request stands
    j tokens further along, so min_tokens releases its mask j rows early."""
    offsets = torch.arange(width, device=plan.rows.device)

    def rows(t: torch.Tensor) -> torch.Tensor:
        return (t.unsqueeze(1) * width + offsets).flatten()

    def repeat(t: torch.Tensor) -> torch.Tensor:
        return t.repeat_interleave(width, dim=0)

    out = LogitsPlan(rows=rows(plan.rows), temps=repeat(plan.temps))
    if plan.bias_ids is not None:
        out.bias_rows = rows(plan.bias_rows)
        out.bias_ids = repeat(plan.bias_ids)
        out.bias_vals = repeat(plan.bias_vals)
    if plan.min_ids is not None:
        if plan.min_left_host is not None:
            pairs = [
                (e_idx, j_idx)
                for e_idx, left in enumerate(plan.min_left_host)
                for j_idx in range(min(width, max(0, int(left))))
            ]
            if pairs:
                entry = make_device_tensor(
                    [p[0] for p in pairs], torch.int64, plan.rows.device
                )
                j = make_device_tensor(
                    [p[1] for p in pairs], torch.int64, plan.rows.device
                )
                out.min_rows = plan.min_rows[entry] * width + j
                out.min_ids = plan.min_ids[entry]
        else:
            entry, j = (offsets < plan.min_left.unsqueeze(1)).nonzero(as_tuple=True)
            out.min_rows = plan.min_rows[entry] * width + j
            out.min_ids = plan.min_ids[entry]
    if plan.allow_ids is not None:
        out.allow_rows = rows(plan.allow_rows)
        out.allow_ids = repeat(plan.allow_ids)
    if plan.grammar_bitmask is not None and plan.grammar_rows is not None:
        if plan.grammar_per_verify_row:
            out.grammar_rows = plan.grammar_rows
            out.grammar_bitmask = plan.grammar_bitmask
            out.grammar_per_verify_row = True
        else:
            out.grammar_rows = rows(plan.grammar_rows)
            out.grammar_bitmask = repeat(plan.grammar_bitmask)
    if plan.min_p is not None:
        out.min_p = repeat(plan.min_p)
    return out


def sampling_module(device: torch.device | None = None):
    """flashinfer.sampling when installed, else triton on sm_70+ CUDA or torch on CPU/older GPUs."""
    if device is not None and device.type != "cuda":
        from freetoken.kernel import torch_sampling as sampling

        return sampling
    from freetoken.kernel.backend import is_flashinfer_installed
    from freetoken.utils import arch

    if is_flashinfer_installed():
        from flashinfer import sampling
    elif not arch.is_sm70_supported():
        from freetoken.kernel import torch_sampling as sampling
    else:
        from freetoken.kernel.triton import sampling
    return sampling


def sample_impl(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
    *,
    uniforms: torch.Tensor | None = None,
) -> torch.Tensor:
    if uniforms is not None:
        # Unified batch-invariant inverse-CDF path for batches with seeded rows: avoids
        # FlashInfer's slot-dependent Philox RNG and Triton's batch-dependent G / atomic
        # top-p reduction so solo, mixed, verify, and DFlash paths match bit-for-bit.
        from freetoken.kernel import torch_sampling as sampling

        scaled = logits.float() / temperatures.float().reshape(-1, 1).clamp_min(1e-6)
        probs = torch.softmax(scaled, dim=-1)
        if top_k is None and top_p is None:
            return sampling.sampling_from_probs(probs, uniforms=uniforms)
        if top_p is None:
            assert top_k is not None
            return sampling.top_k_sampling_from_probs(probs, top_k, uniforms=uniforms)
        if top_k is None:
            assert top_p is not None
            return sampling.top_p_sampling_from_probs(probs, top_p, uniforms=uniforms)
        assert top_k is not None and top_p is not None
        return sampling.top_k_top_p_sampling_from_probs(
            probs, top_k, top_p, uniforms=uniforms
        )

    sampling = sampling_module(logits.device)
    probs = sampling.softmax(logits, temperatures, enable_pdl=is_sm90_supported())
    if top_k is None and top_p is None:
        return sampling.sampling_from_probs(probs)

    if top_p is None:
        assert top_k is not None
        return sampling.top_k_sampling_from_probs(probs, top_k)

    if top_k is None:
        assert top_p is not None
        return sampling.top_p_sampling_from_probs(probs, top_p)

    assert top_k is not None and top_p is not None
    return sampling.top_k_top_p_sampling_from_probs(probs, top_k, top_p)


def _batch_uniforms(
    num_rows: int,
    seeded_rows: list[tuple[int, int, int, float, int, float]],
    *,
    width: int,
    all_seeded: bool,
    device: torch.device,
) -> torch.Tensor:
    """Build a ``[num_rows]`` float32 uniform vector with deterministic SplitMix64 values
    on every seeded row (and ``torch.rand`` on any unseeded rows in a mixed batch)."""
    if all_seeded:
        u_vals = [0.0] * num_rows
        for row, seed, gen_len, _, _, _ in seeded_rows:
            base = row * width
            for j in range(width):
                u_vals[base + j] = step_uniform(seed, gen_len + j)
        return make_device_tensor(u_vals, torch.float32, device)
    u = torch.rand(num_rows, device=device, dtype=torch.float32)
    idx_list: list[int] = []
    val_list: list[float] = []
    for row, seed, gen_len, _, _, _ in seeded_rows:
        base = row * width
        for j in range(width):
            idx_list.append(base + j)
            val_list.append(step_uniform(seed, gen_len + j))
    if idx_list:
        u.index_copy_(
            0,
            make_device_tensor(idx_list, torch.int64, device),
            make_device_tensor(val_list, torch.float32, device),
        )
    return u


def _has_active_grammar(req) -> bool:
    return getattr(req, "grammar_matcher", None) is not None and not getattr(
        req, "grammar_waiting_reasoning_end", False
    )


def _clear_bitmask_token(
    bitmask: torch.Tensor,
    row_idx: int,
    token_id: int | None,
    vocab_size: int,
    *,
    np_view: np.ndarray | None = None,
) -> None:
    """Clear a single token bit (e.g. banned ``<think>`` when thinking is off) in a host bitmask row."""
    if token_id is None or not (0 <= token_id < vocab_size):
        return
    word = token_id >> 5
    bit = 1 << (token_id & 31)
    if (
        ENV.GRAMMAR_FAST_FILTER.current()
        and bitmask.device.type == "cpu"
        and bitmask.dtype == torch.int32
    ):
        arr = np_view if np_view is not None else bitmask.numpy()
        cur = int(arr[row_idx, word]) & 0xFFFFFFFF
        nxt = cur & (~bit & 0xFFFFFFFF)
        if nxt >= 0x80000000:
            nxt -= 0x100000000
        arr[row_idx, word] = np.int32(nxt)
        return
    # Use int64 arithmetic before casting back to int32 to avoid sign-bit overflow on bit 31.
    cur = int(bitmask[row_idx, word].item()) & 0xFFFFFFFF
    nxt = cur & (~bit & 0xFFFFFFFF)
    if nxt >= 0x80000000:
        nxt -= 0x100000000
    bitmask[row_idx, word] = nxt


def filter_grammar_candidates_topk(
    logits_row: torch.Tensor,
    bitmask_row: torch.Tensor,
    top_k: int,
    vocab_size: int,
) -> tuple[list[int], list[float]]:
    """Descending logit-chunk grammar candidate filter (ik_llama.cpp ``6b7f5978``).

    Inspects candidates in descending logit chunks starting at ``max(4 * top_k, 64)`` (growing
    4x per pass) using ``.numpy()`` indexing (sglang ``8f51a5584d``) and exits as soon as the
    top-``k`` grammar-valid tokens separate strictly above the next unchecked logit.
    Returns ``(valid_token_ids, valid_logits)`` ordered descending for the top ``top_k`` valid
    candidates (or all valid candidates when fewer than ``top_k`` exist).
    """
    if top_k <= 0 or vocab_size <= 0:
        return [], []
    logits_np = (
        logits_row[:vocab_size].detach().to(device="cpu", dtype=torch.float32).numpy()
    )
    bm_np = bitmask_row.detach().to(device="cpu", dtype=torch.int32).numpy().reshape(-1)
    n = int(logits_np.shape[0])
    k = min(int(top_k), n)
    order = np.argsort(-logits_np, kind="stable")
    valid_ids: list[int] = []
    valid_vals: list[float] = []
    n_done = 0
    n_step = max(4 * k, 64)
    while n_done < n:
        end = min(n, n_done + n_step)
        chunk_idx = order[n_done:end].tolist()
        for tid in chunk_idx:
            word = int(bm_np[tid >> 5])
            if (word >> (tid & 31)) & 1:
                valid_ids.append(tid)
                valid_vals.append(float(logits_np[tid]))
        n_done = end
        n_step *= 4
        if len(valid_ids) >= k:
            if n_done == n or valid_vals[k - 1] > float(logits_np[order[n_done]]):
                return valid_ids[:k], valid_vals[:k]
    return valid_ids[:k], valid_vals[:k]


class _UvaArrayView:
    """Minimal ``__cuda_array_interface__`` descriptor wrapping a device-mapped UVA pointer."""

    def __init__(self, ptr: int, shape: tuple[int, ...], typestr: str = "<i4") -> None:
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": typestr,
            "data": (int(ptr), False),
            "version": 3,
        }


def _try_make_uva_cuda_view(
    cpu_buf: torch.Tensor, device: torch.device
) -> torch.Tensor | None:
    """Create a zero-copy CUDA tensor view of a pinned+mapped host buffer, or None on fallback."""
    if device.type != "cuda" or not cpu_buf.is_pinned():
        return None
    # Prefer vLLM's C++ stable UVA view helper when available in the runtime environment.
    c_ops = getattr(torch.ops, "_C", None)
    vllm_uva_fn = (
        getattr(c_ops, "get_cuda_view_from_cpu_tensor", None)
        if c_ops is not None
        else None
    )
    if callable(vllm_uva_fn):
        try:
            view = vllm_uva_fn(cpu_buf)
            if (
                view.is_cuda
                and view.device == device
                and tuple(view.shape) == tuple(cpu_buf.shape)
            ):
                return view
        except Exception:  # noqa: BLE001
            pass
    try:
        from freetoken.kernel.pinned import device_ptr

        dev_ptr = int(device_ptr(cpu_buf))
        view = torch.as_tensor(
            _UvaArrayView(dev_ptr, tuple(cpu_buf.shape), "<i4"), device=device
        )
        if view.is_cuda and view.device == device and view.data_ptr() == dev_ptr:
            return view
    except Exception:  # noqa: BLE001
        return None
    return None


@dataclass
class _BitmaskSlot:
    cpu: torch.Tensor
    np_view: np.ndarray
    uva: torch.Tensor | None = None

    def device_tensor(self, num_rows: int, device: torch.device) -> torch.Tensor:
        if self.uva is not None and ENV.GRAMMAR_UVA.current():
            return self.uva[:num_rows]
        if device.type == "cuda":
            return self.cpu[:num_rows].to(device, non_blocking=True)
        return self.cpu[:num_rows].clone()


class UvaBitmaskPool:
    """Round-robin pinned host-mapped UVA bitmask pool (vLLM ``UvaBufferPool``, ``49042f1d19``).

    Each bitmask word is read once by the Triton mask kernel, so mapping pinned host buffers
    into GPU UVA eliminates the per-step H2D copy and GPU bitmask allocation. Gracefully falls
    back to explicit async H2D copies whenever ``FREETOKEN_GRAMMAR_UVA=0``, on CPU, or when
    UVA mapping is unavailable on the host/driver.
    """

    def __init__(
        self,
        device: torch.device,
        vocab_size: int,
        max_concurrency: int | None = None,
    ) -> None:
        self.device = device
        self.vocab_size = vocab_size
        if max_concurrency is None:
            max_concurrency = (
                3 if (device.type == "cuda" and ENV.GRAMMAR_UVA.current()) else 2
            )
        self.max_concurrency = max(2, max_concurrency)
        self._slots: list[_BitmaskSlot | None] = [None] * self.max_concurrency
        self._curr: int = 0
        self._uva_unavailable: bool = False

    def _alloc_slot(self, cap: int, words: int) -> _BitmaskSlot:
        from freetoken.grammar.bitmask import allocate_host_bitmask

        want_uva = (
            self.device.type == "cuda"
            and ENV.GRAMMAR_UVA.current()
            and not self._uva_unavailable
        )
        cpu_buf: torch.Tensor | None = None
        uva_view: torch.Tensor | None = None
        if want_uva:
            try:
                from freetoken.kernel.pinned import alloc_pinned_tensor

                cpu_buf = alloc_pinned_tensor(cap, words, dtype=torch.int32)
            except Exception:  # noqa: BLE001
                cpu_buf = None
            if cpu_buf is None:
                cpu_buf = allocate_host_bitmask(cap, self.vocab_size, pin_memory=True)
            else:
                cpu_buf.fill_(-1)
            uva_view = _try_make_uva_cuda_view(cpu_buf, self.device)
            if uva_view is None:
                self._uva_unavailable = True
                logger.info(
                    "UVA grammar bitmask unavailable on %s; falling back to explicit H2D copies",
                    self.device,
                )
        if cpu_buf is None:
            cpu_buf = allocate_host_bitmask(
                cap, self.vocab_size, pin_memory=(self.device.type == "cuda")
            )
        return _BitmaskSlot(cpu=cpu_buf, np_view=cpu_buf.numpy(), uva=uva_view)

    def acquire(self, num_rows: int) -> tuple[_BitmaskSlot, torch.Tensor]:
        from freetoken.grammar.bitmask import bitmask_word_count

        words = bitmask_word_count(self.vocab_size)
        slot_idx = self._curr
        self._curr = (self._curr + 1) % self.max_concurrency
        slot = self._slots[slot_idx]
        if slot is None or slot.cpu.shape[0] < num_rows or slot.cpu.shape[1] != words:
            cap = max(16, 1 << (max(1, num_rows) - 1).bit_length())
            slot = self._alloc_slot(cap, words)
            self._slots[slot_idx] = slot
        view = slot.cpu[:num_rows]
        view.fill_(-1)
        return slot, view


def _ends_with_ids(seq: list[int], suffix: tuple[int, ...]) -> bool:
    n = len(suffix)
    return n > 0 and len(seq) >= n and tuple(seq[-n:]) == suffix


@dataclass
class Sampler:
    device: torch.device
    vocab_size: int
    # Round-robin pinned/UVA bitmask pool so step t's GPU read / async H2D copy is never
    # overwritten by step t+1's fill_(-1) before retirement (vllm #71717 / flashinfer #7157).
    _grammar_pool: UvaBitmaskPool | None = field(default=None, init=False, repr=False)

    def _get_grammar_pool(self) -> UvaBitmaskPool:
        if (
            self._grammar_pool is None
            or self._grammar_pool.vocab_size != self.vocab_size
            or self._grammar_pool.device != self.device
        ):
            self._grammar_pool = UvaBitmaskPool(self.device, self.vocab_size)
        return self._grammar_pool

    def _acquire_grammar_bitmask(
        self, num_rows: int
    ) -> tuple[_BitmaskSlot, torch.Tensor]:
        return self._get_grammar_pool().acquire(num_rows)

    def _get_grammar_host_buf(self, num_rows: int) -> torch.Tensor:
        _, view = self._acquire_grammar_bitmask(num_rows)
        return view

    def _plan(self, batch: Batch, params) -> LogitsPlan | None:
        """The LogitsPlan for this batch, or None when no request asks for a processor."""
        MIN_T = 1e-6
        is_verify = getattr(batch, "phase", None) == "verify"
        rows = [
            i
            for i, p in enumerate(params)
            if (
                p.needs_logits_processing
                or (not is_verify and _has_active_grammar(batch.reqs[i]))
                or getattr(batch.reqs[i], "grammar_force_eos_id", None) is not None
            )
            and getattr(batch.reqs[i], "can_decode", True)
        ]
        if not rows:
            return None
        picked = [(batch.reqs[i], params[i]) for i in rows]
        temps = [[max(0.0 if p.is_greedy else p.temperature, MIN_T)] for _, p in picked]
        plan = LogitsPlan(
            rows=make_device_tensor(rows, torch.int64, self.device),
            temps=make_device_tensor(temps, torch.float32, self.device),
            rows_host=list(rows),
        )
        pad = self.vocab_size

        bias_rows: list[int] = []
        bias_ids: list[int] = []
        bias_vals: list[float] = []
        for local, (_, p) in enumerate(picked):
            for tid, val in p.logit_bias or ():
                if 0 <= int(tid) < self.vocab_size:
                    bias_rows.append(local)
                    bias_ids.append(int(tid))
                    bias_vals.append(float(val))
        if bias_ids:
            plan.bias_rows = make_device_tensor(bias_rows, torch.int64, self.device)
            plan.bias_ids = make_device_tensor(bias_ids, torch.int64, self.device)
            plan.bias_vals = make_device_tensor(bias_vals, torch.float32, self.device)

        min_rows: list[int] = []
        min_ids: list[list[int]] = []
        min_left: list[int] = []
        for local, (req, p) in enumerate(picked):
            if getattr(req, "grammar_force_eos_id", None) is not None:
                continue
            if p.min_tokens > 0 and p.min_tokens_stop_ids:
                # device_len, not the host ids: under overlap scheduling the previous token
                # reaches req.input_ids only after this batch is prepared
                generated = req.device_len - (req.max_device_len - req.output_len)
                if generated < p.min_tokens:
                    min_rows.append(local)
                    min_ids.append(
                        [t for t in p.min_tokens_stop_ids if 0 <= t < self.vocab_size]
                    )
                    min_left.append(p.min_tokens - generated)
        if min_rows:
            plan.min_rows = make_device_tensor(min_rows, torch.int64, self.device)
            plan.min_ids = _padded_rows(min_ids, pad, self.device)
            plan.min_left = make_device_tensor(min_left, torch.int64, self.device)
            plan.min_left_host = min_left

        allow: list[tuple[int, list[int]]] = []
        for local, (req, p) in enumerate(picked):
            force_eos = getattr(req, "grammar_force_eos_id", None)
            if force_eos is not None and 0 <= int(force_eos) < self.vocab_size:
                allow.append((local, [int(force_eos)]))
            else:
                ids = self._allowed(p)
                if ids:
                    allow.append((local, ids))
        if allow:
            plan.allow_rows = make_device_tensor(
                [local for local, _ in allow], torch.int64, self.device
            )
            plan.allow_ids = _padded_rows([ids for _, ids in allow], pad, self.device)

        if not is_verify:
            g_entries = [
                (local, req, req.grammar_matcher)
                for local, (req, _) in enumerate(picked)
                if _has_active_grammar(req)
            ]
            if g_entries:
                bm_slot, host_bm = self._acquire_grammar_bitmask(len(g_entries))
                for g_i, (_, req, matcher) in enumerate(g_entries):
                    matcher.fill_next_token_bitmask(host_bm, g_i)
                    _clear_bitmask_token(
                        host_bm,
                        g_i,
                        getattr(req, "grammar_ban_token_id", None),
                        self.vocab_size,
                        np_view=bm_slot.np_view,
                    )
                plan.grammar_rows = make_device_tensor(
                    [local for local, _, _ in g_entries], torch.int64, self.device
                )
                plan.grammar_bitmask = bm_slot.device_tensor(
                    len(g_entries), self.device
                )

        if any(p.min_p > 0.0 for _, p in picked):
            plan.min_p = make_device_tensor(
                [[p.min_p] for _, p in picked], torch.float32, self.device
            )
        return plan

    def attach_verify_grammar(
        self, batch: Batch, args: BatchSamplingArgs, drafts: torch.Tensor
    ) -> None:
        """Build per-slot verify grammar bitmasks after drafting and attach them to ``args.plan``.

        Advances each constrained request's matcher along the linear draft chain
        ``[d_0, ..., d_{k-1}]`` (also tracking mid-block reasoning end tags), fills slots
        ``0..k``, and rolls the matcher cleanly back to its pre-verify state.
        """
        grammar_reqs = [
            (i, req)
            for i, req in enumerate(batch.reqs)
            if getattr(req, "grammar_matcher", None) is not None
        ]
        if not grammar_reqs:
            return
        k = int(drafts.shape[1])
        width = k + 1
        fast_filter = bool(ENV.GRAMMAR_FAST_FILTER.current())
        drafts_cpu = drafts.to("cpu") if k > 0 else None
        drafts_list: list[list[int]] | None = (
            drafts_cpu.tolist() if (fast_filter and drafts_cpu is not None) else None
        )

        # Ensure every grammar request is present in args.plan (extending plan.rows if needed).
        MIN_T = 1e-6
        if args.plan is None:
            plan_rows_list = [i for i, _ in grammar_reqs]
            temps_list = [
                [
                    max(
                        0.0
                        if req.sampling_params.is_greedy
                        else req.sampling_params.temperature,
                        MIN_T,
                    )
                ]
                for _, req in grammar_reqs
            ]
            args.plan = LogitsPlan(
                rows=make_device_tensor(plan_rows_list, torch.int64, self.device),
                temps=make_device_tensor(temps_list, torch.float32, self.device),
                rows_host=list(plan_rows_list),
            )
            req_to_local = {req_idx: loc for loc, req_idx in enumerate(plan_rows_list)}
        else:
            if fast_filter and args.plan.rows_host is not None:
                existing = list(args.plan.rows_host)
            else:
                existing = args.plan.rows.to("cpu").tolist()
            req_to_local = {req_idx: loc for loc, req_idx in enumerate(existing)}
            extra_rows: list[int] = []
            extra_temps: list[list[float]] = []
            for req_idx, req in grammar_reqs:
                if req_idx not in req_to_local:
                    req_to_local[req_idx] = len(existing) + len(extra_rows)
                    extra_rows.append(req_idx)
                    sp = req.sampling_params
                    extra_temps.append(
                        [max(0.0 if sp.is_greedy else sp.temperature, MIN_T)]
                    )
            if extra_rows:
                args.plan.rows = torch.cat(
                    [
                        args.plan.rows,
                        make_device_tensor(extra_rows, torch.int64, self.device),
                    ],
                    dim=0,
                )
                args.plan.rows_host = existing + extra_rows
                args.plan.temps = torch.cat(
                    [
                        args.plan.temps,
                        make_device_tensor(extra_temps, torch.float32, self.device),
                    ],
                    dim=0,
                )
                if args.plan.min_p is not None:
                    args.plan.min_p = torch.cat(
                        [
                            args.plan.min_p,
                            torch.zeros(
                                (len(extra_rows), 1),
                                dtype=torch.float32,
                                device=self.device,
                            ),
                        ],
                        dim=0,
                    )

        total_slots = len(grammar_reqs) * width
        bm_slot, host_bm = self._acquire_grammar_bitmask(total_slots)
        local_slot_rows: list[int] = []

        for g_idx, (req_idx, req) in enumerate(grammar_reqs):
            local_base = req_to_local[req_idx] * width
            matcher = req.grammar_matcher
            waiting = bool(getattr(req, "grammar_waiting_reasoning_end", False))
            end_ids = tuple(getattr(req, "grammar_think_end_ids", ()) or ())
            tail = (
                req.input_ids[-len(end_ids) :].tolist()
                if (waiting and end_ids and getattr(req, "input_ids", None) is not None)
                else []
            )
            ban_id = getattr(req, "grammar_ban_token_id", None)
            req_drafts = drafts_list[req_idx] if drafts_list is not None else None
            spec_accepted = 0
            for slot in range(width):
                row_slot = g_idx * width + slot
                local_slot_rows.append(local_base + slot)
                if not waiting and not getattr(matcher, "stop_token_accepted", False):
                    matcher.fill_next_token_bitmask(host_bm, row_slot)
                    _clear_bitmask_token(
                        host_bm,
                        row_slot,
                        ban_id,
                        self.vocab_size,
                        np_view=bm_slot.np_view,
                    )
                if slot < k and drafts_cpu is not None:
                    d_tok = (
                        int(req_drafts[slot])
                        if req_drafts is not None
                        else int(drafts_cpu[req_idx, slot].item())
                    )
                    if waiting:
                        tail.append(d_tok)
                        if _ends_with_ids(tail, end_ids):
                            waiting = False
                    else:
                        if matcher.accept_token(d_tok):
                            spec_accepted += 1
                            if getattr(matcher, "stop_token_accepted", False):
                                # Stop token already accepted at `slot`; remaining slots are
                                # unreachable after EOS, so leave them unconstrained and stop.
                                for rem in range(slot + 1, width):
                                    local_slot_rows.append(local_base + rem)
                                break
                        else:
                            # Slot `slot` already masks out d_tok (p(d_tok) == 0), so chain
                            # rejection stops here; fill remaining local_slot_rows as unconstrained
                            # placeholders so tensor shapes match total_slots.
                            for rem in range(slot + 1, width):
                                local_slot_rows.append(local_base + rem)
                            break
            if spec_accepted > 0:
                matcher.rollback(spec_accepted)

        args.plan.grammar_rows = make_device_tensor(
            local_slot_rows, torch.int64, self.device
        )
        args.plan.grammar_bitmask = bm_slot.device_tensor(total_slots, self.device)
        args.plan.grammar_per_verify_row = True

    def _allowed(self, p) -> list[int]:
        # an empty list after the filter leaves the row unmasked rather than all -inf
        return [t for t in p.allowed_token_ids or () if 0 <= t < self.vocab_size]

    def _logprob_targets(self, p) -> list[int]:
        seen: set[int] = set()
        out: list[int] = []
        for t in p.logprob_token_ids or ():
            ti = int(t)
            if 0 <= ti < self.vocab_size and ti not in seen:
                seen.add(ti)
                out.append(ti)
        return out

    def _prompt_mask(self, req) -> torch.Tensor:
        """[V] bool marking the request's prompt ids, uploaded once per request."""
        prompt_len = req.max_device_len - req.output_len
        # multimodal placeholders are pseudo-ids >= vocab_size (MM_PAD_SHIFT_VALUE);
        # send them to the scratch column, not past the scatter target
        ids = req.input_ids[:prompt_len].to(torch.int64).clamp(max=self.vocab_size)
        if self.device.type == "cuda":
            ids = ids.pin_memory().to(self.device, non_blocking=True)
        mask = torch.zeros(self.vocab_size + 1, dtype=torch.bool, device=self.device)
        mask[ids] = True
        return mask[: self.vocab_size]

    def _init_rep_window(self, req, window: int) -> tuple[torch.Tensor, int]:
        """Initialize the per-request ``[window]`` int64 ring buffer seeded from prompt tail."""
        prompt_len = req.max_device_len - req.output_len
        start = max(0, prompt_len - window)
        tail = (
            req.input_ids[start:prompt_len]
            .to(torch.int64)
            .clamp(min=0, max=self.vocab_size)
        )
        n = int(tail.numel())
        buf = torch.full(
            (window,), self.vocab_size, dtype=torch.int64, device=self.device
        )
        if n > 0:
            if self.device.type == "cuda":
                tail = tail.pin_memory().to(self.device, non_blocking=True)
            else:
                tail = tail.to(self.device)
            buf[:n] = tail
        pos = n % window
        req._rep_window_buf = buf
        req._rep_window_pos = pos
        return buf, pos

    def prepare(self, batch: Batch) -> BatchSamplingArgs:
        params = [r.sampling_params for r in batch.reqs]
        is_greedy = [p.is_greedy for p in params]
        penalties = []
        repetitions = []
        rep_window_reqs: list[tuple[int, Any]] = []
        rep_window = max(0, int(ENV.REP_PENALTY_WINDOW.current()))
        for row, req in enumerate(batch.reqs):
            p = req.sampling_params
            repetition = p.repetition_penalty
            if not (p.presence_penalty or p.frequency_penalty or repetition != 1.0):
                continue
            if not getattr(req, "can_decode", True):
                continue
            need_counts = bool(
                p.presence_penalty
                or p.frequency_penalty
                or (repetition != 1.0 and rep_window == 0)
            )
            if need_counts:
                if req.output_token_counts is None:
                    req.output_token_counts = torch.zeros(
                        self.vocab_size, dtype=torch.int32, device=self.device
                    )
                # also for a repetition-only row (window == 0): this entry keeps its counts current
                penalties.append(
                    (
                        row,
                        req.output_token_counts,
                        p.presence_penalty,
                        p.frequency_penalty,
                    )
                )
            if repetition != 1.0:
                if rep_window > 0:
                    wbuf = getattr(req, "_rep_window_buf", None)
                    if wbuf is None or int(wbuf.shape[0]) != rep_window:
                        wbuf, wpos = self._init_rep_window(req, rep_window)
                    else:
                        wpos = int(getattr(req, "_rep_window_pos", 0))
                    repetitions.append(
                        RowRepetition(
                            row,
                            req.output_token_counts
                            if req.output_token_counts is not None
                            else wbuf,
                            repetition,
                            None,
                            window_buf=wbuf,
                            window_pos=wpos,
                        )
                    )
                    rep_window_reqs.append((row, req))
                else:
                    if req.prompt_token_mask is None:
                        req.prompt_token_mask = self._prompt_mask(req)
                    repetitions.append(
                        RowRepetition(
                            row,
                            req.output_token_counts,
                            repetition,
                            req.prompt_token_mask,
                        )
                    )
        plan = self._plan(batch, params)
        want_logprobs = [
            bool(p.logprobs and getattr(batch.reqs[i], "can_decode", True))
            for i, p in enumerate(params)
        ]
        logprob_all_rows = bool(want_logprobs) and all(want_logprobs)
        logprob_row_idx = (
            make_device_tensor(
                [i for i, want in enumerate(want_logprobs) if want],
                torch.int64,
                self.device,
            )
            if any(want_logprobs) and not logprob_all_rows
            else None
        )
        logprob_params = [p for p, want in zip(params, want_logprobs) if want]
        restrict = [(i, self._allowed(p)) for i, p in enumerate(logprob_params)]
        restrict = [(i, ids) for i, ids in restrict if ids]
        restrict_rows = restrict_ids = None
        if restrict:
            restrict_rows = make_device_tensor(
                [i for i, _ in restrict], torch.int64, self.device
            )
            restrict_ids = _padded_rows(
                [ids for _, ids in restrict], self.vocab_size, self.device
            )

        explicit_entries: list[tuple[int, list[int], bool]] = []
        row_widths: list[int] = []
        need_full_topk = False
        for i, p in enumerate(logprob_params):
            targets = self._logprob_targets(p)
            allowed = self._allowed(p)
            if targets:
                if allowed:
                    allowed_set = set(allowed)
                    targets = [t for t in targets if t in allowed_set]
                # reserve one extra pad slot so compute_logprobs can append sampled_token if needed
                explicit_entries.append((i, targets + [self.vocab_size], True))
                row_widths.append(len(targets) + 1)
            elif allowed:
                k_req = min(p.top_logprobs, len(allowed))
                if k_req > 0:
                    explicit_entries.append((i, allowed, False))
                row_widths.append(k_req)
            else:
                k_req = min(p.top_logprobs, self.vocab_size)
                if k_req > 0:
                    need_full_topk = True
                row_widths.append(k_req)
        max_top_logprobs = max(row_widths, default=0)
        explicit_rows = explicit_ids = explicit_include_sampled = None
        if explicit_entries and max_top_logprobs > 0:
            explicit_rows = make_device_tensor(
                [i for i, _, _ in explicit_entries], torch.int64, self.device
            )
            explicit_ids = _padded_rows(
                [ids for _, ids, _ in explicit_entries], self.vocab_size, self.device
            )
            if any(inc for _, _, inc in explicit_entries):
                explicit_include_sampled = make_device_tensor(
                    [inc for _, _, inc in explicit_entries], torch.bool, self.device
                )
        if all(is_greedy):
            return BatchSamplingArgs(
                temperatures=None,
                penalties=penalties,
                repetitions=repetitions,
                rep_window_reqs=rep_window_reqs,
                plan=plan,
                logprob_row_idx=logprob_row_idx,
                logprob_all_rows=logprob_all_rows,
                max_top_logprobs=max_top_logprobs,
                restrict_rows=restrict_rows,
                restrict_ids=restrict_ids,
                explicit_rows=explicit_rows,
                explicit_ids=explicit_ids,
                explicit_include_sampled=explicit_include_sampled,
                need_full_topk=need_full_topk,
            )

        MIN_P = MIN_T = 1e-6
        # Greedy outputs are selected explicitly in sample(); use neutral sampling
        # parameters for those rows instead of approximating argmax at low temperature.
        ts = [
            1.0 if g else max(p.temperature, MIN_T) for p, g in zip(params, is_greedy)
        ]
        top_ks = [
            min(p.top_k, self.vocab_size) if not g and p.top_k >= 1 else self.vocab_size
            for p, g in zip(params, is_greedy)
        ]
        top_ps = [
            1.0 if g else min(max(p.top_p, MIN_P), 1.0)
            for p, g in zip(params, is_greedy)
        ]
        seeded_rows: list[tuple[int, int, int, float, int, float]] = []
        has_unseeded_stochastic = False
        for row, (req, p, g) in enumerate(zip(batch.reqs, params, is_greedy)):
            if g or not getattr(req, "can_decode", True):
                continue
            if p.seed is None:
                has_unseeded_stochastic = True
                continue
            prompt_len = req.max_device_len - req.output_len
            gen_len = max(0, req.device_len - prompt_len)
            seeded_rows.append(
                (row, int(p.seed), gen_len, ts[row], top_ks[row], top_ps[row])
            )
        all_non_greedy_seeded = bool(seeded_rows) and not has_unseeded_stochastic
        temperatures = make_device_tensor(ts, torch.float32, self.device)
        top_k, top_p = None, None
        if any(k != self.vocab_size for k in top_ks):
            top_k = make_device_tensor(top_ks, torch.int32, self.device)
        if any(p < 1.0 for p in top_ps):
            top_p = make_device_tensor(top_ps, torch.float32, self.device)
        greedy_mask = (
            make_device_tensor(is_greedy, torch.bool, self.device)
            if any(is_greedy)
            else None
        )
        return BatchSamplingArgs(
            temperatures,
            top_k=top_k,
            top_p=top_p,
            greedy_mask=greedy_mask,
            penalties=penalties,
            repetitions=repetitions,
            rep_window_reqs=rep_window_reqs,
            plan=plan,
            logprob_row_idx=logprob_row_idx,
            logprob_all_rows=logprob_all_rows,
            max_top_logprobs=max_top_logprobs,
            restrict_rows=restrict_rows,
            restrict_ids=restrict_ids,
            explicit_rows=explicit_rows,
            explicit_ids=explicit_ids,
            explicit_include_sampled=explicit_include_sampled,
            need_full_topk=need_full_topk,
            seeded_rows=seeded_rows,
            all_non_greedy_seeded=all_non_greedy_seeded,
        )

    @nvtx_annotate("Sampler")
    def sample(
        self,
        logits: torch.Tensor,
        args: BatchSamplingArgs,
        *,
        record_counts: bool = True,
    ) -> torch.Tensor:
        if args.penalties or args.repetitions:
            logits = apply_penalties(logits, args)
        # after the penalties: min_p must see the final distribution
        if args.plan is not None:
            logits = apply_logits_processors(logits, args.plan, self.vocab_size)
        if args.temperatures is None:  # greedy sampling
            tokens = torch.argmax(logits, dim=-1)
        else:
            if args.seeded_rows:
                uniforms = _batch_uniforms(
                    logits.shape[0],
                    args.seeded_rows,
                    width=1,
                    all_seeded=args.all_non_greedy_seeded,
                    device=logits.device,
                )
                tokens = sample_impl(
                    logits.float(),
                    args.temperatures,
                    args.top_k,
                    args.top_p,
                    uniforms=uniforms,
                )
            else:
                tokens = sample_impl(
                    logits.float(), args.temperatures, args.top_k, args.top_p
                )
            if args.greedy_mask is not None:
                # Mixed batches still run probability sampling for all rows, but
                # greedy rows must follow argmax's deterministic tie-breaking.
                greedy_tokens = torch.argmax(logits, dim=-1).to(tokens.dtype)
                tokens = torch.where(args.greedy_mask, greedy_tokens, tokens)
        if record_counts:
            self.record_tokens(tokens, args)
        return tokens

    def record_tokens(self, tokens: torch.Tensor, args: BatchSamplingArgs) -> None:
        # Update on the sampling stream: overlapped scheduling can prepare the next
        # batch before the previous token reaches Req.input_ids on the CPU.
        for row, counts, _, _ in args.penalties:
            counts.scatter_add_(0, tokens[row : row + 1].long(), counts.new_ones(1))
        for row, req in args.rep_window_reqs:
            append_rep_window_tokens(req, tokens[row : row + 1], 1)

    def compute_logprobs(
        self,
        logits: torch.Tensor,
        sampled_tokens: torch.Tensor,
        args: BatchSamplingArgs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """(chosen [bs], top ids [bs, K], top logprobs [bs, K]) as non-blocking host copies,
        K the batch's widest top_logprobs; None when no row asked. Rows that did not ask are
        NaN / -1 / -inf."""
        rows = args.logprob_row_idx
        if not args.logprob_all_rows and (rows is None or rows.numel() == 0):
            return None

        request_logits = (
            logits if rows is None else logits.index_select(0, rows)
        ).float()
        if args.restrict_rows is not None:
            # not in place: on an fp32 batch request_logits can be the engine's logits view
            masked = request_logits[args.restrict_rows].masked_fill(
                disallowed_mask(args.restrict_ids, self.vocab_size), float("-inf")
            )
            request_logits = request_logits.index_put((args.restrict_rows,), masked)
        # Reported values are raw model logprobs (pre-temperature log_softmax over logits),
        # renormalized over allowed_token_ids on the restricted rows.
        request_logprobs = torch.log_softmax(request_logits, dim=-1)

        request_tokens = sampled_tokens.to(dtype=torch.long, device=logits.device)
        if rows is not None:
            request_tokens = request_tokens.index_select(0, rows)
        request_row_idx = torch.arange(request_logprobs.shape[0], device=logits.device)
        request_chosen_logprobs = request_logprobs[request_row_idx, request_tokens]

        if rows is None:
            chosen_logprobs = request_chosen_logprobs
        else:
            chosen_logprobs = torch.full(
                (logits.shape[0],),
                float("nan"),
                dtype=torch.float32,
                device=logits.device,
            )
            chosen_logprobs.index_copy_(0, rows, request_chosen_logprobs)

        if args.max_top_logprobs > 0:
            n_req = request_logprobs.shape[0]
            k_out = args.max_top_logprobs
            request_top_ids = torch.full(
                (n_req, k_out), -1, dtype=torch.int64, device=logits.device
            )
            request_top_logprobs = torch.full(
                (n_req, k_out), float("-inf"), dtype=torch.float32, device=logits.device
            )
            if args.need_full_topk or args.explicit_rows is None:
                k_vocab = min(k_out, self.vocab_size)
                tk_lps, tk_ids = torch.topk(request_logprobs, k=k_vocab, dim=-1)
                request_top_ids[:, :k_vocab] = tk_ids
                request_top_logprobs[:, :k_vocab] = tk_lps
            if args.explicit_rows is not None and args.explicit_ids is not None:
                cand_ids = args.explicit_ids.clone()
                if args.explicit_include_sampled is not None:
                    samp = request_tokens[args.explicit_rows].unsqueeze(1)
                    already = (cand_ids == samp).any(dim=1)
                    need = args.explicit_include_sampled & (~already)
                    cand_ids[:, -1] = torch.where(
                        need, samp.squeeze(1), cand_ids[:, -1]
                    )
                scratch = torch.full(
                    (cand_ids.shape[0], 1),
                    float("-inf"),
                    dtype=torch.float32,
                    device=logits.device,
                )
                padded_lps = torch.cat(
                    [request_logprobs[args.explicit_rows], scratch], dim=1
                )
                cand_lps = padded_lps.gather(1, cand_ids)
                valid = cand_ids < self.vocab_size
                # Keep valid -inf candidates ahead of vocab_size padding slots.
                sort_key = torch.where(
                    valid,
                    cand_lps.clamp_min(-1e38),
                    torch.full_like(cand_lps, float("-inf")),
                )
                order = torch.argsort(sort_key, dim=1, descending=True)
                sorted_ids = cand_ids.gather(1, order)
                sorted_lps = cand_lps.gather(1, order)
                sorted_ids = torch.where(
                    sorted_ids < self.vocab_size,
                    sorted_ids,
                    torch.full_like(sorted_ids, -1),
                )
                take = min(k_out, sorted_ids.shape[1])
                exp_ids = torch.full(
                    (cand_ids.shape[0], k_out),
                    -1,
                    dtype=torch.int64,
                    device=logits.device,
                )
                exp_lps = torch.full(
                    (cand_ids.shape[0], k_out),
                    float("-inf"),
                    dtype=torch.float32,
                    device=logits.device,
                )
                exp_ids[:, :take] = sorted_ids[:, :take]
                exp_lps[:, :take] = sorted_lps[:, :take]
                request_top_ids[args.explicit_rows] = exp_ids
                request_top_logprobs[args.explicit_rows] = exp_lps

            if rows is None:
                top_ids = request_top_ids.to(torch.int32)
                top_logprobs = request_top_logprobs
            else:
                top_ids = torch.full(
                    (logits.shape[0], k_out),
                    -1,
                    dtype=torch.int32,
                    device=logits.device,
                )
                top_logprobs = torch.full(
                    (logits.shape[0], k_out),
                    float("-inf"),
                    dtype=torch.float32,
                    device=logits.device,
                )
                top_ids[rows] = request_top_ids.to(torch.int32)
                top_logprobs[rows] = request_top_logprobs
        else:
            top_ids = torch.empty(
                (logits.shape[0], 0), dtype=torch.int32, device=logits.device
            )
            top_logprobs = torch.empty(
                (logits.shape[0], 0), dtype=torch.float32, device=logits.device
            )

        return (
            chosen_logprobs.to("cpu", non_blocking=True),
            top_ids.to("cpu", non_blocking=True),
            top_logprobs.to("cpu", non_blocking=True),
        )

    def compute_verify_logprobs(
        self,
        logits: torch.Tensor,
        sampled_tokens: torch.Tensor,
        args: BatchSamplingArgs,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Per-row logprobs across a speculative verify batch of ``width`` rows per request,
        returning ``(chosen [bs, width], top_ids [bs, width, K], top_logprobs [bs, width, K])`` on CPU."""
        if not args.logprob_all_rows and (
            args.logprob_row_idx is None or args.logprob_row_idx.numel() == 0
        ):
            return None
        offsets = torch.arange(width, device=logits.device)

        def expand_rows(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else (t.unsqueeze(1) * width + offsets).flatten()

        def repeat_rows(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.repeat_interleave(width, dim=0)

        verify_args = BatchSamplingArgs(
            temperatures=None,
            logprob_row_idx=expand_rows(args.logprob_row_idx),
            logprob_all_rows=args.logprob_all_rows,
            max_top_logprobs=args.max_top_logprobs,
            restrict_rows=expand_rows(args.restrict_rows),
            restrict_ids=repeat_rows(args.restrict_ids),
            explicit_rows=expand_rows(args.explicit_rows),
            explicit_ids=repeat_rows(args.explicit_ids),
            explicit_include_sampled=repeat_rows(args.explicit_include_sampled),
            need_full_topk=args.need_full_topk,
        )
        res = self.compute_logprobs(logits, sampled_tokens.reshape(-1), verify_args)
        if res is None:
            return None
        bs = logits.shape[0] // width
        chosen_cpu, top_ids_cpu, top_lps_cpu = res
        return (
            chosen_cpu.view(bs, width),
            top_ids_cpu.view(bs, width, -1),
            top_lps_cpu.view(bs, width, -1),
        )

    def _prepare_verify_logits(
        self, logits: torch.Tensor, args: BatchSamplingArgs, drafts: torch.Tensor
    ) -> torch.Tensor:
        width = drafts.shape[1] + 1
        if args.penalties or args.repetitions:
            logits = self._penalize_rows(logits, args, drafts)
        if args.plan is not None:
            logits = apply_logits_processors(
                logits, _verify_plan(args.plan, width), self.vocab_size
            )
        return logits

    def sample_verify(
        self, logits: torch.Tensor, args: BatchSamplingArgs, drafts: torch.Tensor
    ) -> torch.Tensor:
        """One token per verify row as decode would sample it, ``drafts`` [bs, k] giving k+1 rows per request.

        Row j of a request is penalized as if its drafts d1..dj were already committed; the penalty counts are not updated.
        """
        bs, k = drafts.shape
        width = k + 1
        logits = self._prepare_verify_logits(logits, args, drafts)
        if args.temperatures is None:
            return torch.argmax(logits, dim=-1)

        def rows(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.repeat_interleave(width)

        if args.seeded_rows:
            uniforms = _batch_uniforms(
                bs * width,
                args.seeded_rows,
                width=width,
                all_seeded=args.all_non_greedy_seeded,
                device=logits.device,
            )
            tokens = sample_impl(
                logits.float(),
                rows(args.temperatures),
                rows(args.top_k),
                rows(args.top_p),
                uniforms=uniforms,
            )
        else:
            tokens = sample_impl(
                logits.float(),
                rows(args.temperatures),
                rows(args.top_k),
                rows(args.top_p),
            )
        if args.greedy_mask is not None:
            greedy_tokens = torch.argmax(logits, dim=-1).to(tokens.dtype)
            tokens = torch.where(rows(args.greedy_mask), greedy_tokens, tokens)
        return tokens

    def sample_seeded_verify_subset(
        self,
        prepared_logits: torch.Tensor,
        args: BatchSamplingArgs,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized inverse-CDF verify draw for only ``args.seeded_rows`` from already
        penalized/processed verify logits. Returns ``(row_idx [S], tokens [S, width])``."""
        assert args.temperatures is not None and args.seeded_rows
        dev = prepared_logits.device
        req_rows = [r for r, _, _, _, _, _ in args.seeded_rows]
        row_idx = make_device_tensor(req_rows, torch.int64, dev)
        offsets = torch.arange(width, device=dev)
        flat_idx = (row_idx.unsqueeze(1) * width + offsets).flatten()
        sub_logits = prepared_logits.index_select(0, flat_idx).float()
        sub_temps = args.temperatures.index_select(0, row_idx).repeat_interleave(width)
        sub_tk = (
            None
            if args.top_k is None
            else args.top_k.index_select(0, row_idx).repeat_interleave(width)
        )
        sub_tp = (
            None
            if args.top_p is None
            else args.top_p.index_select(0, row_idx).repeat_interleave(width)
        )
        u_vals = [
            step_uniform(seed, gen_len + j)
            for _, seed, gen_len, _, _, _ in args.seeded_rows
            for j in range(width)
        ]
        uniforms = make_device_tensor(u_vals, torch.float32, dev)
        toks = sample_impl(sub_logits, sub_temps, sub_tk, sub_tp, uniforms=uniforms).to(
            torch.int64
        )
        return row_idx, toks.view(len(req_rows), width)

    def _probs_from_prepared(
        self, logits: torch.Tensor, args: BatchSamplingArgs, width: int
    ) -> torch.Tensor:
        assert args.temperatures is not None
        sampling = sampling_module(logits.device)
        top = (
            None
            if args.greedy_mask is None
            else torch.argmax(logits, dim=-1, keepdim=True)
        )
        probs = sampling.softmax(
            logits.float(),
            args.temperatures.repeat_interleave(width),
            enable_pdl=is_sm90_supported(),
        )
        if args.top_k is not None:
            probs = sampling.top_k_renorm_probs(
                probs, args.top_k.repeat_interleave(width)
            )
        if args.top_p is not None:
            probs = sampling.top_p_renorm_probs(
                probs, args.top_p.repeat_interleave(width)
            )
        if top is not None:
            greedy = args.greedy_mask.repeat_interleave(width).unsqueeze(1)
            hot = torch.where(greedy, 1.0, probs.gather(1, top))
            probs.masked_fill_(greedy, 0.0).scatter_(1, top, hot)
        return probs

    def probs(
        self, logits: torch.Tensor, args: BatchSamplingArgs, drafts: torch.Tensor
    ) -> torch.Tensor | None:
        """[bs*(k+1), V] fp32 distribution each verify row samples from (softmax(T), then top-k, then top-p, as the fused samplers apply them), penalized like sample_verify and one-hot at the argmax on greedy rows; None when every request is greedy."""
        if args.temperatures is None:
            return None
        width = drafts.shape[1] + 1
        prepared = self._prepare_verify_logits(logits, args, drafts)
        return self._probs_from_prepared(prepared, args, width)

    def _penalize_rows(
        self, logits: torch.Tensor, args: BatchSamplingArgs, drafts: torch.Tensor
    ) -> torch.Tensor:
        k = drafts.shape[1]
        width = k + 1
        logits = logits.float().clone()
        # (row j, draft i) pairs with i < j: row j has seen drafts 0..j-1
        pair_rows, pair_drafts = torch.tril_indices(
            width, k, offset=-1, device=logits.device
        )
        earlier = torch.ones(k, k, dtype=torch.bool, device=logits.device).tril(-1)
        for rep in args.repetitions:
            req_row, counts, penalty, prompt_mask = (
                rep.row,
                rep.counts,
                rep.penalty,
                rep.prompt_mask,
            )
            block = logits[req_row * width : (req_row + 1) * width]
            if rep.window_buf is not None:
                w = int(rep.window_buf.shape[0])
                wpos = int(rep.window_pos)
                d_row = drafts[req_row].long() if k > 0 else None
                for j in range(width):
                    if j == 0 or d_row is None:
                        win = rep.window_buf
                    elif j >= w:
                        win = d_row[j - w : j]
                    else:
                        win = rep.window_buf.clone()
                        start = wpos % w
                        end = start + j
                        if end <= w:
                            win[start:end] = d_row[:j]
                        else:
                            first = w - start
                            win[start:] = d_row[:first]
                            win[: j - first] = d_row[first:j]
                    block[j] = _apply_window_repetition_row(block[j], win, penalty)
                continue
            seen = ((counts > 0) | prompt_mask).repeat(width, 1)
            if k > 0:
                seen[pair_rows, drafts[req_row].long()[pair_drafts]] = True
            penalized = torch.where(block > 0, block / penalty, block * penalty)
            block.copy_(torch.where(seen, penalized, block))
        for req_row, counts, presence, frequency in args.penalties:
            if presence == 0.0 and frequency == 0.0:
                continue
            block = logits[req_row * width : (req_row + 1) * width]
            block -= frequency * counts + presence * (counts > 0)
            if k == 0:
                continue
            d = drafts[req_row].long()
            # presence applies once per token: only to a draft that is new to both the counts and the earlier drafts
            first = ~((d.unsqueeze(1) == d.unsqueeze(0)) & earlier).any(dim=1)
            extra = frequency + presence * ((counts[d] == 0) & first).float()
            block.index_put_(
                (pair_rows, d[pair_drafts]), -extra[pair_drafts], accumulate=True
            )
        return logits
