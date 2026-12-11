"""Hybrid adaptive speculative draft controller and MoE batch-cap policy (P0 #4).

Combines two complementary mechanisms:
  - Option A (batch-bucket EMA + hysteresis + periodic zero-probe, from warp34 ``38359cf``):
    Tracks exponential moving average of accepted drafts per batch-size bucket
    (``B=1``, ``B=2..4``, ``B=5..8``, ``B>=9``) with hysteresis and throughput safety override
    to gate drafting off (``k = 0``) when acceptance is too low or speculation is slower than
    plain decode, probing periodically every 16 rounds.
  - Option B (verify-side cost model + sum-level calibrated survival pruning + PAVA +
    16-round full-block refresh, from warp34 ``38359cf`` & tessera ``#2250``):
    Tracks online smoothed verify latency ``verify_ms[total_tokens]`` (ignoring cold graph
    capture samples, rejecting single >2.5x spikes, accepting 2 consecutive high observations
    as a context-length regime shift, with weighted PAVA monotonicity), calibrates draft
    confidences at the sum level, requires the full block to be measured before pruning,
    refreshes full-block measurements every 16 rounds, and enforces a 5% trim dead-band.

References:
  - warp34 ``crates/warp34-host/src/proposer/adaptive.rs`` (``38359cf``) & ``runner.rs`` (``321b408``)
  - tessera ``engine/speculate/core/src/spec_len/length.rs`` (``#2250``)
  - PolyStrata ``engine/src/poly/guesses.hpp`` (``13a254a3b``)
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field

from freetoken.env import ENV

MAX_TRACKED_VERIFY_TOKENS = 256
MAX_TRACKED_BATCH_SIZE = 16
NUM_BATCH_BUCKETS = 4
DEFAULT_MOE_SPEC_MAX_BATCH = 16
MIN_AUTO_MOE_SPEC_MAX_BATCH = 4
MOE_EXPERT_THRESHOLD = 64
DEFAULT_MOE_ACTIVE_EXPERTS = 8

ACCEPT_EMA_ALPHA = 0.20
LATENCY_EMA_ALPHA = 0.15
VERIFY_TRIM_MARGIN = 0.05
VERIFY_FULL_BLOCK_REFRESH_INTERVAL = 16
CALIBRATION_EMA_ALPHA = 0.12
CALIBRATION_MIN = 0.25
CALIBRATION_MAX = 1.35


def adaptive_draft_enabled() -> bool:
    """Whether ``FREETOKEN_ADAPTIVE_DRAFT`` is active (default True; set ``0`` for fixed-k / KLD)."""
    raw = os.getenv("FREETOKEN_ADAPTIVE_DRAFT")
    if raw is not None and raw.strip():
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return bool(ENV.ADAPTIVE_DRAFT.value)


def dflash_early_commit_enabled() -> bool:
    """Whether ``FREETOKEN_DFLASH_EARLY_COMMIT`` is active (default True)."""
    raw = os.getenv("FREETOKEN_DFLASH_EARLY_COMMIT")
    if raw is not None and raw.strip():
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return bool(ENV.DFLASH_EARLY_COMMIT.value)


def _moe_num_experts(config) -> int:
    """Return the target model's routed expert count, or ``0`` for dense targets."""
    for obj in (
        getattr(config, "model_config", None),
        getattr(config, "hf_config", None),
    ):
        if obj is None:
            continue
        for attr in ("num_experts", "num_routed_experts", "n_routed_experts"):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and val > 0:
                return val
        moe_cfg = getattr(obj, "moe_config", None)
        if moe_cfg is not None:
            val = getattr(moe_cfg, "num_experts", None)
            if isinstance(val, int) and val > 0:
                return val
    return 0


def _moe_active_experts(config) -> int:
    """Return active routed experts per token (top-k), defaulting to 8."""
    for obj in (
        getattr(config, "model_config", None),
        getattr(config, "hf_config", None),
    ):
        if obj is None:
            continue
        for attr in (
            "num_experts_per_tok",
            "top_k",
            "num_selected_experts",
        ):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and val > 0:
                return val
        moe_cfg = getattr(obj, "moe_config", None)
        if moe_cfg is not None:
            for attr in ("num_experts_per_tok", "top_k"):
                val = getattr(moe_cfg, attr, None)
                if isinstance(val, int) and val > 0:
                    return val
    return DEFAULT_MOE_ACTIVE_EXPERTS


def _detect_compute_capability() -> tuple[int, int] | None:
    """Best-effort current CUDA compute capability ``(major, minor)``, or ``None`` on CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            cap = torch.cuda.get_device_capability()
            return int(cap[0]), int(cap[1])
    except Exception:  # noqa: BLE001
        return None
    return None


def is_moe_target(config) -> bool:
    """Return True when the target model has ``>= 64`` routed experts (e.g. Qwen3.8 512E, Qwen4 256E)."""
    return _moe_num_experts(config) >= MOE_EXPERT_THRESHOLD


def auto_spec_max_batch(
    config, *, compute_capability: tuple[int, int] | None = None
) -> int | None:
    """Estimate bandwidth-vs-compute break-even speculative batch cap for ``FREETOKEN_SPEC_MAX_BATCH=auto``.

    Dense targets return ``None`` (uncapped). MoE targets (``>= 64`` routed experts) compute
    a verify-token budget ``T_budget = B * (k + 1)`` scaled by:
      - GPU compute-to-bandwidth ridge (``sm >= 90`` Hopper/Blackwell, ``sm >= 89`` Ada, ``sm < 89`` Ampere),
      - speculative algorithm (parallel DFlash2 vs sequential drafters),
      - expert sparsity ``num_experts / active_experts`` (higher sparsity keeps per-expert GEMMs
        memory-bound to higher batch sizes: e.g. Qwen3.8 512E/k=4 -> 24, Qwen4 256E/k=5 -> 16 on sm_89),
      - pure-CPU MoE strategy (``moe_strategy == "cpu"`` halves the budget; resident/hybrid stay full).
    """
    num_experts = _moe_num_experts(config)
    if num_experts < MOE_EXPERT_THRESHOLD:
        return None

    cap = (
        compute_capability
        if compute_capability is not None
        else _detect_compute_capability()
    )
    sm = (int(cap[0]) * 10 + int(cap[1])) if cap is not None else 89

    algorithm = str(getattr(config, "speculative_algorithm", "") or "").strip().lower()
    is_dflash = algorithm == "dflash"
    spec_steps = int(getattr(config, "speculative_num_steps", 0) or 0)
    if spec_steps <= 0:
        spec_steps = 4 if is_dflash else 3
    verify_width = spec_steps + 1

    if sm >= 90:
        base_tokens = 128.0 if is_dflash else 80.0
    elif sm >= 89:
        base_tokens = 96.0 if is_dflash else 64.0
    else:
        base_tokens = 80.0 if is_dflash else 48.0

    active_experts = _moe_active_experts(config)
    sparsity = num_experts / max(1, active_experts)
    if sparsity >= 48.0:
        scale = 1.25
    elif sparsity >= 24.0:
        scale = 1.0
    else:
        scale = 0.85

    moe_strategy = (
        str(getattr(config, "moe_strategy", "auto") or "auto").strip().lower()
    )
    if moe_strategy == "cpu":
        scale *= 0.5

    max_batch = int((base_tokens * scale) // verify_width)
    return max(MIN_AUTO_MOE_SPEC_MAX_BATCH, max_batch)


def resolve_spec_max_batch(
    config, *, compute_capability: tuple[int, int] | None = None
) -> int | None:
    """Resolve ``FREETOKEN_SPEC_MAX_BATCH`` when CLI ``--speculative-max-batch-size`` is unset.

    Accepts ``"0"`` / ``"off"`` (disabled), a positive integer (e.g. ``"16"``), or ``"auto"``
    (model/spec-steps/hardware break-even cap via :func:`auto_spec_max_batch`).
    """
    raw = os.getenv("FREETOKEN_SPEC_MAX_BATCH")
    if raw is None or not raw.strip():
        raw = str(ENV.SPEC_MAX_BATCH.value or "auto")
    val = raw.strip().lower()
    if val in ("", "0", "off", "false", "none"):
        return None
    if val == "auto":
        return auto_spec_max_batch(config, compute_capability=compute_capability)
    parsed = int(val)
    if parsed < 1:
        raise ValueError(
            f"FREETOKEN_SPEC_MAX_BATCH must be >= 1, 0/off, or auto; got {raw!r}"
        )
    return parsed


def pava_nondecreasing(vals: list[float], wts: list[float]) -> list[float]:
    """Weighted pool-adjacent-violators regression enforcing non-decreasing verify latencies."""
    assert len(vals) == len(wts)
    blocks: list[list[float | int]] = []  # [start, end, mean, total_weight]
    for i, (v, w) in enumerate(zip(vals, wts)):
        w_pos = max(float(w), 1e-6)
        blocks.append([i, i, float(v), w_pos])
        while len(blocks) >= 2 and blocks[-2][2] > blocks[-1][2]:
            b1 = blocks[-2]
            b2 = blocks.pop()
            tw = float(b1[3]) + float(b2[3])
            b1[1] = b2[1]
            b1[2] = (float(b1[2]) * float(b1[3]) + float(b2[2]) * float(b2[3])) / tw
            b1[3] = tw
    out = [0.0] * len(vals)
    for start, end, mean, _ in blocks:
        for idx in range(int(start), int(end) + 1):
            out[idx] = float(mean)
    return out


@dataclass
class AdaptiveBatchSlot:
    """Per-batch-size-bucket EMA + hysteresis controller (Option A)."""

    candidate_steps: list[int]
    current_steps: int
    down_hysteresis: float
    up_hysteresis: float
    ema_accept_len: float = -1.0
    warmup_batches: int = 4
    update_interval: int = 4
    zero_probe_interval: int = 16
    batch_count: int = 0
    zero_rounds: int = 0

    @classmethod
    def create(
        cls,
        candidate_steps: list[int],
        initial_steps: int,
        down_hysteresis: float,
        up_hysteresis: float,
    ) -> AdaptiveBatchSlot:
        clamped = (
            min(candidate_steps, key=lambda s: abs(s - initial_steps))
            if candidate_steps
            else 0
        )
        return cls(
            candidate_steps=list(candidate_steps),
            current_steps=clamped,
            down_hysteresis=down_hysteresis,
            up_hysteresis=up_hysteresis,
        )

    def draft_budget(self) -> int:
        if self.current_steps > 0:
            return self.current_steps
        if self.zero_rounds >= self.zero_probe_interval:
            for s in self.candidate_steps:
                if s > 0:
                    return s
        return 0

    def observe(
        self, drafted: int, accepted_avg: float, spec_slower_than_plain: bool
    ) -> None:
        if drafted == 0:
            self.zero_rounds += 1
            return
        self.zero_rounds = 0
        if self.ema_accept_len < 0.0:
            self.ema_accept_len = accepted_avg
        else:
            self.ema_accept_len = (
                1.0 - ACCEPT_EMA_ALPHA
            ) * self.ema_accept_len + ACCEPT_EMA_ALPHA * accepted_avg
        self.batch_count += 1
        if self.batch_count <= self.warmup_batches:
            return
        if (self.batch_count - self.warmup_batches) % self.update_interval != 0:
            return
        self._recompute(spec_slower_than_plain)

    def _recompute(self, spec_slower_than_plain: bool) -> None:
        if self.current_steps not in self.candidate_steps:
            return
        idx = self.candidate_steps.index(self.current_steps)
        old_idx = idx

        if self.current_steps == 0:
            if (
                not spec_slower_than_plain
                and self.ema_accept_len > 0.5 + self.up_hysteresis
            ):
                idx = min(idx + 1, len(self.candidate_steps) - 1)
                self.current_steps = self.candidate_steps[idx]
            return

        if spec_slower_than_plain and self.ema_accept_len < 0.45 and idx > 0:
            idx -= 1
            self.current_steps = self.candidate_steps[idx]
            return

        while idx > 0:
            prev_step = self.candidate_steps[idx - 1]
            if prev_step == 0:
                drop_threshold = max(0.35 + self.down_hysteresis, 0.20)
            else:
                drop_threshold = max(
                    prev_step * 0.35 + 0.15 + self.down_hysteresis, 0.25
                )
            if self.ema_accept_len <= drop_threshold:
                idx -= 1
            else:
                break

        if idx == old_idx:
            while idx + 1 < len(self.candidate_steps):
                cur_step = self.candidate_steps[idx]
                if cur_step == 0:
                    rise_threshold = 0.50 + self.up_hysteresis
                else:
                    rise_threshold = cur_step * 0.40 + 0.25 + self.up_hysteresis
                if self.ema_accept_len > rise_threshold:
                    idx += 1
                else:
                    break

        self.current_steps = self.candidate_steps[idx]


@dataclass
class AdaptiveDraftController:
    """Hybrid Option A (batch-bucket EMA) + Option B (survival-cost pruning) draft controller."""

    enabled: bool
    algorithm: str  # "dflash" | "mtp" | other
    max_k: int
    is_moe: bool
    slots: list[AdaptiveBatchSlot] = field(init=False)
    verify_ms: list[float] = field(init=False)
    verify_seen: list[int] = field(init=False)
    verify_spike_streak: list[int] = field(init=False)
    draft_ms: list[float] = field(init=False)
    draft_seen: list[int] = field(init=False)
    draft_spike_streak: list[int] = field(init=False)
    prob_calibration: float = 1.0
    rounds_observed: int = 0

    def __post_init__(self) -> None:
        is_dflash = self.algorithm.lower() == "dflash"
        max_k = max(0, int(self.max_k))

        def make_candidates(cap: int) -> list[int]:
            c = min(cap, max_k)
            steps = [0]
            if is_dflash:
                if c > 0:
                    steps.append(c)
            else:
                steps.extend(range(1, c + 1))
            return steps

        cap_b24 = min(max_k, 7) if is_dflash else max_k
        cap_b58 = min(max_k, 4) if is_dflash else min(max_k, 3)
        cap_b9 = min(max_k, 2)
        self.slots = [
            AdaptiveBatchSlot.create(make_candidates(max_k), max_k, -0.10, 0.0),
            AdaptiveBatchSlot.create(make_candidates(cap_b24), cap_b24, -0.15, 0.0),
            AdaptiveBatchSlot.create(make_candidates(cap_b58), cap_b58, 0.0, 0.0),
            AdaptiveBatchSlot.create(make_candidates(cap_b9), cap_b9, 0.0, 0.1),
        ]
        self.verify_ms = [0.0] * (MAX_TRACKED_VERIFY_TOKENS + 1)
        self.verify_seen = [0] * (MAX_TRACKED_VERIFY_TOKENS + 1)
        self.verify_spike_streak = [0] * (MAX_TRACKED_VERIFY_TOKENS + 1)
        self.draft_ms = [0.0] * (MAX_TRACKED_BATCH_SIZE + 1)
        self.draft_seen = [0] * (MAX_TRACKED_BATCH_SIZE + 1)
        self.draft_spike_streak = [0] * (MAX_TRACKED_BATCH_SIZE + 1)

    @staticmethod
    def bucket_index(batch_size: int) -> int:
        if batch_size <= 1:
            return 0
        if batch_size <= 4:
            return 1
        if batch_size <= 8:
            return 2
        return 3

    def current_steps_for_batch(self, batch_size: int) -> int:
        return self.slots[self.bucket_index(batch_size)].current_steps

    def draft_budget_for_batch(self, batch_size: int, k_cap: int) -> int:
        """Option A draft-side budget: ``0`` skips GPU drafting; ``> 0`` runs the drafter."""
        if not self.enabled or k_cap <= 0:
            return k_cap
        budget = self.slots[self.bucket_index(batch_size)].draft_budget()
        if budget == 0:
            return 0
        if self.algorithm.lower() == "dflash":
            return k_cap
        return min(budget, k_cap)

    def _monotonic_verify_table(self) -> dict[int, float]:
        indices = [
            i
            for i in range(1, MAX_TRACKED_VERIFY_TOKENS + 1)
            if self.verify_ms[i] > 0.0
        ]
        if not indices:
            return {}
        vals = [self.verify_ms[i] for i in indices]
        wts = [float(max(1, self.verify_seen[i])) for i in indices]
        smoothed = pava_nondecreasing(vals, wts)
        return dict(zip(indices, smoothed))

    def _marginal_token_slope_prior(self, ref_ms: float, ref_tokens: int) -> float:
        frac = 0.08 if self.is_moe else 0.006
        base_est = ref_ms / (1.0 + frac * max(0, ref_tokens - 1))
        return base_est * frac

    def estimated_verify_ms_is_measured(self, total_tokens: int) -> bool:
        t = max(1, min(total_tokens, MAX_TRACKED_VERIFY_TOKENS))
        return self.verify_ms[t] > 0.0

    def estimated_verify_ms(self, total_tokens: int) -> float:
        t = max(1, min(total_tokens, MAX_TRACKED_VERIFY_TOKENS))
        mono = self._monotonic_verify_table()
        if t in mono:
            return mono[t]
        lower = max((i for i in mono if i < t), default=None)
        upper = min((i for i in mono if i > t), default=None)
        if lower is not None and upper is not None:
            frac = (t - lower) / (upper - lower)
            return mono[lower] + frac * (mono[upper] - mono[lower])
        if lower is not None:
            slope = self._marginal_token_slope_prior(mono[lower], lower)
            return mono[lower] + slope * (t - lower)
        if upper is not None:
            slope = self._marginal_token_slope_prior(mono[upper], upper)
            return max(mono[upper] - slope * (upper - t), mono[upper] * 0.35)
        per_tok = 0.08 if self.is_moe else 0.006
        return 1.0 + per_tok * (t - 1)

    def estimated_draft_ms(self, batch_size: int) -> float:
        b = max(1, min(batch_size, MAX_TRACKED_BATCH_SIZE))
        if self.draft_ms[b] > 0.0:
            return self.draft_ms[b]
        if self.draft_ms[1] > 0.0:
            return self.draft_ms[1] * (1.0 + 0.15 * (b - 1))
        return 0.15

    @staticmethod
    def _is_single_verify_candidate(k: int, max_len: int) -> bool:
        return k == max_len or k in (0, 1, 3, 5, 7, 11, 15)

    def choose_single_verify_len(self, confs: Sequence[float]) -> int:
        """Option B single-request survival-cost pruning with 16-round full-block refresh."""
        max_len = len(confs)
        if not self.enabled or max_len == 0:
            return max_len
        if not self.estimated_verify_ms_is_measured(max_len + 1):
            return max_len
        if (
            self.rounds_observed % VERIFY_FULL_BLOCK_REFRESH_INTERVAL
            == VERIFY_FULL_BLOCK_REFRESH_INTERVAL - 1
        ):
            return max_len

        draft_ms = self.estimated_draft_ms(1)
        survival = 1.0
        raw_sum = 0.0
        best_k = 0
        best_tps = 1.0 / max(draft_ms + self.estimated_verify_ms(1), 1e-6)
        full_tps = 0.0

        for idx, raw_p in enumerate(confs):
            p = max(0.0, min(float(raw_p), 0.995)) if math.isfinite(raw_p) else 0.0
            survival *= p
            raw_sum += survival
            k = idx + 1
            if not self._is_single_verify_candidate(k, max_len):
                continue
            expected = 1.0 + self.prob_calibration * raw_sum
            cost = draft_ms + self.estimated_verify_ms(k + 1)
            tps = expected / max(cost, 1e-6)
            if k == max_len:
                full_tps = tps
            if tps > best_tps:
                best_tps = tps
                best_k = k

        if (
            best_k < max_len
            and full_tps > 0.0
            and best_tps < full_tps * (1.0 + VERIFY_TRIM_MARGIN)
        ):
            return max_len
        return min(best_k, max_len)

    def choose_batch_verify_lens(
        self, batch_confs: Sequence[Sequence[float]]
    ) -> list[int]:
        """Option B batched global survival ranking with measure-before-prune and 16-round refresh."""
        num_reqs = len(batch_confs)
        if not self.enabled or num_reqs == 0:
            return [len(c) for c in batch_confs]
        total_candidates = sum(len(c) for c in batch_confs)
        if total_candidates == 0:
            return [0] * num_reqs
        full_verify_tokens = num_reqs + total_candidates
        if (
            not self.estimated_verify_ms_is_measured(full_verify_tokens)
            or self.rounds_observed % VERIFY_FULL_BLOCK_REFRESH_INTERVAL
            == VERIFY_FULL_BLOCK_REFRESH_INTERVAL - 1
        ):
            return [len(c) for c in batch_confs]

        ranked: list[tuple[float, int]] = []
        for req_idx, confs in enumerate(batch_confs):
            survival = 1.0
            for raw_p in confs:
                p = max(0.0, min(float(raw_p), 0.995)) if math.isfinite(raw_p) else 0.0
                survival *= p
                ranked.append((survival, req_idx))
        ranked.sort(key=lambda item: (-item[0], item[1]))

        draft_ms = self.estimated_draft_ms(num_reqs)
        anchors = float(num_reqs)
        raw_sum = 0.0
        best_budget = 0
        best_tps = anchors / max(draft_ms + self.estimated_verify_ms(num_reqs), 1e-6)
        coarse_step = max(1, num_reqs)

        for i, (surv, _) in enumerate(ranked):
            raw_sum += surv
            expected = anchors + self.prob_calibration * raw_sum
            budget = i + 1
            is_candidate = (
                budget == total_candidates
                or (budget <= 4 * coarse_step and budget % coarse_step == 0)
                or (budget > 4 * coarse_step and budget % (2 * coarse_step) == 0)
            )
            if not is_candidate:
                continue
            cost = draft_ms + self.estimated_verify_ms(num_reqs + budget)
            tps = expected / max(cost, 1e-6)
            if tps > best_tps:
                best_tps = tps
                best_budget = budget

        keep = [0] * num_reqs
        for _, req_idx in ranked[:best_budget]:
            keep[req_idx] += 1
        return keep

    @staticmethod
    def _update_latency_ema(
        table: list[float],
        seen: list[int],
        streak: list[int],
        idx: int,
        ms: float,
    ) -> None:
        seen[idx] += 1
        if seen[idx] < 2:
            # Skip first sample per shape to avoid cold CUDA graph capture spikes.
            return
        cur = table[idx]
        if cur <= 0.0:
            table[idx] = ms
            streak[idx] = 0
        elif ms <= cur * 2.5:
            table[idx] = (1.0 - LATENCY_EMA_ALPHA) * cur + LATENCY_EMA_ALPHA * ms
            streak[idx] = 0
        else:
            streak[idx] += 1
            if streak[idx] >= 2:
                table[idx] = ms
                streak[idx] = 0

    def observe_round(
        self,
        *,
        batch_size: int,
        total_drafted: int,
        total_verify_tokens: int,
        draft_ms: float,
        verify_ms: float,
        accepted_per_req: Sequence[int],
        verified_confs_per_req: Sequence[Sequence[float]] = (),
    ) -> None:
        """Record round latencies, acceptance counts, and draft confidences."""
        if not self.enabled or batch_size <= 0:
            return
        self.rounds_observed += 1

        if (
            math.isfinite(verify_ms)
            and verify_ms > 0.0
            and 1 <= total_verify_tokens <= MAX_TRACKED_VERIFY_TOKENS
        ):
            self._update_latency_ema(
                self.verify_ms,
                self.verify_seen,
                self.verify_spike_streak,
                total_verify_tokens,
                verify_ms,
            )

        if total_drafted > 0 and math.isfinite(draft_ms) and draft_ms > 0.0:
            b = max(1, min(batch_size, MAX_TRACKED_BATCH_SIZE))
            self._update_latency_ema(
                self.draft_ms,
                self.draft_seen,
                self.draft_spike_streak,
                b,
                draft_ms,
            )

        if verified_confs_per_req and len(verified_confs_per_req) == len(
            accepted_per_req
        ):
            sum_raw_expected = 0.0
            sum_actual = 0.0
            for acc, confs in zip(accepted_per_req, verified_confs_per_req):
                if not confs or any(not math.isfinite(p) for p in confs):
                    continue
                surv = 1.0
                for p in confs:
                    surv *= max(0.0, min(float(p), 0.995))
                    sum_raw_expected += surv
                sum_actual += float(acc)
            if sum_raw_expected >= 0.25:
                ratio = max(
                    CALIBRATION_MIN,
                    min(CALIBRATION_MAX, sum_actual / sum_raw_expected),
                )
                self.prob_calibration = max(
                    CALIBRATION_MIN,
                    min(
                        CALIBRATION_MAX,
                        (1.0 - CALIBRATION_EMA_ALPHA) * self.prob_calibration
                        + CALIBRATION_EMA_ALPHA * ratio,
                    ),
                )

        accepted_avg = (
            sum(accepted_per_req) / len(accepted_per_req) if accepted_per_req else 0.0
        )
        plain_verify = (
            self.verify_ms[batch_size]
            if batch_size <= MAX_TRACKED_VERIFY_TOKENS
            else 0.0
        )
        if plain_verify > 0.0 and total_drafted > 0:
            plain_tps = batch_size / plain_verify
            spec_tps = (batch_size * (1.0 + accepted_avg)) / max(
                draft_ms + verify_ms, 1e-6
            )
            spec_slower_than_plain = spec_tps < plain_tps * 0.95
        else:
            spec_slower_than_plain = False

        self.slots[self.bucket_index(batch_size)].observe(
            total_drafted, accepted_avg, spec_slower_than_plain
        )
