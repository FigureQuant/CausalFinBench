"""Pillar 1: Bit-Exact Causal Perturbation Invariance Test (T_causal) & Calibrators.

Certifies exact zero look-ahead leakage (Delta = 0) across feature preprocessing,
model scoring, threshold calibration, and net return execution.
"""

from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .types import CausalityAuditResult, PerturbationCutoffResult

PipelineFn = Callable[
    [Sequence[float], Sequence[float]], Tuple[List[int], List[float]]
]


def _quantile(values: Sequence[float], q: float) -> float:
    """Deterministic linear-interpolated empirical quantile in pure Python."""
    if not values:
        return 0.0
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"Quantile q must be in [0, 1], got {q}")
    ordered = sorted(values)
    n = len(ordered)
    if n == 1:
        return float(ordered[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def compute_net_returns(
    positions: Sequence[int],
    forward_returns: Sequence[float],
    cost_bps: float = 0.0,
) -> List[float]:
    """Compute net returns r_t^net(c) = a_t * r_{t,t+h} - c * |a_t - a_{t-1}|."""
    if len(positions) != len(forward_returns):
        raise ValueError("positions and forward_returns must have identical length")
    c = cost_bps * 1e-4
    net: List[float] = []
    prev_pos = 0
    for pos, ret in zip(positions, forward_returns):
        turnover = abs(pos - prev_pos)
        net.append(float(pos) * float(ret) - c * float(turnover))
        prev_pos = pos
    return net


def count_trades(positions: Sequence[int]) -> int:
    """Count non-zero position transitions (entries, reversals, and exits)."""
    trades = 0
    prev = 0
    for pos in positions:
        if pos != prev:
            trades += 1
        prev = pos
    return trades


# ---------------------------------------------------------------------------
# Four Canonical Causal Calibration Regimes + Quarantined Diagnostic Comparator
# ---------------------------------------------------------------------------


def calibrate_frozen(
    scores: Sequence[float],
    prior_fold_scores: Sequence[float],
    quantile: float = 0.75,
) -> Tuple[List[int], List[float]]:
    """Cal-Frozen (Primary Causal Benchmark): threshold frozen strictly from fold k-1."""
    if not prior_fold_scores:
        raise ValueError("prior_fold_scores must be non-empty for Cal-Frozen")
    abs_prior = [abs(float(s)) for s in prior_fold_scores]
    tau = _quantile(abs_prior, quantile)
    positions = [1 if s > tau else (-1 if s < -tau else 0) for s in scores]
    thresholds = [tau] * len(scores)
    return positions, thresholds


def calibrate_rolling(
    scores: Sequence[float],
    window: int = 60,
    quantile: float = 0.75,
    warmup_threshold: float = 0.0,
) -> Tuple[List[int], List[float]]:
    """Cal-Rolling (Adaptive Causal): threshold uses strictly past scores [t-W, t-1]."""
    if window < 1:
        raise ValueError("window must be >= 1")
    positions: List[int] = []
    thresholds: List[float] = []
    history_abs: List[float] = []
    for s_raw in scores:
        s = float(s_raw)
        if not history_abs:
            tau = float(warmup_threshold)
        else:
            start = max(0, len(history_abs) - window)
            tau = _quantile(history_abs[start:], quantile)
        pos = 1 if s > tau else (-1 if s < -tau else 0)
        positions.append(pos)
        thresholds.append(tau)
        history_abs.append(abs(s))
    return positions, thresholds


def calibrate_cost_floor(
    scores: Sequence[float],
    cost_bps: float,
) -> Tuple[List[int], List[float]]:
    """Cal-CostFloor (Economic Friction Floor): explicit hurdle tau = 2c."""
    if cost_bps < 0.0:
        raise ValueError("cost_bps must be non-negative")
    tau = 2.0 * cost_bps * 1e-4
    positions = [1 if s > tau else (-1 if s < -tau else 0) for s in scores]
    thresholds = [tau] * len(scores)
    return positions, thresholds


def calibrate_raw_sign(scores: Sequence[float]) -> Tuple[List[int], List[float]]:
    """Cal-RawSign (Zero-Threshold Lower Bound): pure directional sign (tau = 0)."""
    positions = [1 if s > 0.0 else (-1 if s < 0.0 else 0) for s in scores]
    thresholds = [0.0] * len(scores)
    return positions, thresholds


def calibrate_ex_post_diagnostic(
    scores: Sequence[float],
    quantile: float = 0.75,
) -> Tuple[List[int], List[float]]:
    """Diag-ExPost (QUARANTINED NON-CAUSAL COMPARATOR).

    Computes a fold-wide quantile across the entire evaluation fold, deliberately
    exhibiting L1 ex-post leakage for diagnostic rank-distortion audits only.
    Mechanically blocked from leaderboard eligibility by T_causal.
    """
    abs_all = [abs(float(s)) for s in scores]
    tau = _quantile(abs_all, quantile)
    positions = [1 if s > tau else (-1 if s < -tau else 0) for s in scores]
    thresholds = [tau] * len(scores)
    return positions, thresholds


# ---------------------------------------------------------------------------
# Pillar 1: Automated Causal Perturbation Invariance Test (T_causal)
# ---------------------------------------------------------------------------


def _apply_perturbation(
    series: Sequence[float],
    cutoff: int,
    mode: str,
    rng: random.Random,
    sigma_multiplier: float = 999.0,
) -> List[float]:
    """Construct perturbed stream X~ identical for t < cutoff and shocked for t >= cutoff."""
    n = len(series)
    if not (0 < cutoff < n):
        raise ValueError(f"cutoff must satisfy 0 < cutoff < len(series), got {cutoff}")

    vals = [float(x) for x in series]
    mean_v = sum(vals) / n
    var_v = sum((x - mean_v) ** 2 for x in vals) / max(n - 1, 1)
    std_v = math.sqrt(var_v) if var_v > 0.0 else 1.0

    prefix = list(vals[:cutoff])
    suffix = list(vals[cutoff:])

    if mode == "shock_plus":
        perturbed_suffix = [x + sigma_multiplier * std_v for x in suffix]
    elif mode == "shock_minus":
        perturbed_suffix = [x - sigma_multiplier * std_v for x in suffix]
    elif mode == "sign_flip":
        perturbed_suffix = [-x * 10.0 for x in suffix]
    elif mode == "permute":
        perturbed_suffix = list(suffix)
        rng.shuffle(perturbed_suffix)
        if perturbed_suffix == suffix and len(perturbed_suffix) >= 2:
            perturbed_suffix[0], perturbed_suffix[-1] = (
                perturbed_suffix[-1],
                perturbed_suffix[0],
            )
    else:
        raise ValueError(f"Unsupported perturbation mode: {mode}")

    return prefix + perturbed_suffix


def causal_perturbation_audit(
    scores: Sequence[float],
    forward_returns: Sequence[float],
    pipeline_fn: PipelineFn,
    *,
    regime_name: str = "unnamed_pipeline",
    cost_bps: float = 3.0,
    cutoffs: Optional[Sequence[int]] = None,
    modes: Sequence[str] = ("shock_plus", "shock_minus", "sign_flip", "permute"),
    quarantined: bool = False,
    seed: int = 20261225,
) -> CausalityAuditResult:
    """Execute Algorithm 1: Deterministic Multi-Cutoff Causal Perturbation Audit.

    Parameters
    ----------
    scores:
        Input score (or raw feature) stream of length T.
    forward_returns:
        Realized forward returns aligned with scores (length T).
    pipeline_fn:
        Callable mapping (scores, forward_returns) -> (positions, net_returns).
        Must operate on the full supplied sequence so any fold-wide or future
        bleed is exposed under perturbation.
    regime_name:
        Human-readable label for the pipeline or calibration regime.
    cost_bps:
        Included for metadata/consistency (pipeline_fn computes net returns).
    cutoffs:
        Indices t0 in (0, T) where future perturbations begin. Defaults to
        25%, 50%, and 75% of the series length.
    modes:
        Adversarial perturbation modes applied to indices t >= t0.
    quarantined:
        True if the regime is an intentionally non-causal diagnostic baseline
        (such as Diag-ExPost), which is always disqualified from leaderboards.
    seed:
        Deterministic RNG seed for permutation perturbations.

    Returns
    -------
    CausalityAuditResult
        Passes iff quarantined is False and every cutoff x mode yields exact
        Delta N_trades(t < t0) == 0 and max_{t < t0} |r_t^net(X~) - r_t^net(X)| == 0.0.
    """
    _ = cost_bps  # documented parameter for audit traceability
    n = len(scores)
    if n < 8:
        raise ValueError("Series length must be >= 8 for multi-cutoff perturbation audit")
    if len(forward_returns) != n:
        raise ValueError("scores and forward_returns must have equal length")
    if not all(math.isfinite(float(x)) for x in scores):
        raise ValueError("scores must contain only finite numeric values")
    if not all(math.isfinite(float(r)) for r in forward_returns):
        raise ValueError("forward_returns must contain only finite numeric values")

    if cutoffs is None:
        cutoff_list = sorted(set([max(1, n // 4), max(2, n // 2), min(n - 1, (3 * n) // 4)]))
    else:
        cutoff_list = list(cutoffs)
        if not cutoff_list:
            raise ValueError("cutoffs must be non-empty for causal perturbation audit")
        for t0 in cutoff_list:
            if not isinstance(t0, int) or isinstance(t0, bool) or not (0 < t0 < n):
                raise ValueError(f"Invalid cutoff index {t0!r}; expected int in (0, {n})")

    mode_list = list(modes)
    if not mode_list:
        raise ValueError("modes must be non-empty for causal perturbation audit")

    orig_positions, orig_net = pipeline_fn(scores, forward_returns)
    if len(orig_positions) != n or len(orig_net) != n:
        raise ValueError("pipeline_fn must return positions and net_returns of length T")
    orig_all_finite = all(math.isfinite(float(x)) for x in orig_net) and all(
        math.isfinite(float(p)) for p in orig_positions
    )

    rng = random.Random(seed)
    checks: List[PerturbationCutoffResult] = []
    max_delta_trades = 0
    max_abs_ret_diff = 0.0
    num_failed = 0

    for t0 in cutoff_list:
        for mode in mode_list:
            pert_scores = _apply_perturbation(scores, t0, mode, rng)
            pert_rets = _apply_perturbation(forward_returns, t0, mode, rng)
            pert_positions, pert_net = pipeline_fn(pert_scores, pert_rets)
            if len(pert_positions) != n or len(pert_net) != n:
                raise ValueError("pipeline_fn must return length-T outputs on perturbed inputs")
            pert_all_finite = all(math.isfinite(float(x)) for x in pert_net) and all(
                math.isfinite(float(p)) for p in pert_positions
            )

            pre_trades_orig = count_trades(orig_positions[:t0])
            pre_trades_pert = count_trades(pert_positions[:t0])
            delta_trades = abs(pre_trades_pert - pre_trades_orig)

            # Full-length finiteness guard (indices 0..n-1 on both original and perturbed outputs)
            all_finite = orig_all_finite and pert_all_finite
            if all_finite:
                pos_diff = max(
                    (abs(orig_positions[i] - pert_positions[i]) for i in range(t0)),
                    default=0,
                )
                ret_diff = max(
                    (abs(orig_net[i] - pert_net[i]) for i in range(t0)),
                    default=0.0,
                )
            else:
                pos_diff = float("inf")
                ret_diff = float("inf")

            # Bit-exact check: finite, identical positions, and zero floating-point drift
            bit_exact = (
                all_finite
                and delta_trades == 0
                and pos_diff == 0
                and ret_diff == 0.0
                and all(orig_net[i] == pert_net[i] for i in range(t0))
            )

            if not bit_exact:
                num_failed += 1
            if delta_trades > max_delta_trades:
                max_delta_trades = delta_trades
            if ret_diff > max_abs_ret_diff or not math.isfinite(ret_diff):
                max_abs_ret_diff = ret_diff

            checks.append(
                PerturbationCutoffResult(
                    cutoff_index=t0,
                    mode=mode,
                    pre_shock_trades_orig=pre_trades_orig,
                    pre_shock_trades_perturbed=pre_trades_pert,
                    delta_trades=delta_trades,
                    max_abs_score_diff=float(pos_diff),
                    max_abs_return_diff=ret_diff,
                    bit_exact=bit_exact,
                )
            )

    if not checks:
        raise ValueError("Causal perturbation audit must execute at least one check")

    passed = (len(checks) > 0) and (num_failed == 0) and (not quarantined)
    return CausalityAuditResult(
        regime_name=regime_name,
        passed=passed,
        quarantined=quarantined,
        num_checks=len(checks),
        num_failed=num_failed,
        max_delta_trades=max_delta_trades,
        max_abs_return_diff=max_abs_ret_diff,
        checks=tuple(checks),
    )
