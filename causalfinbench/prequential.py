"""Pillar 2: Purged & Embargoed Prequential Evaluation with Tiered Cost Floors."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

from .causality import compute_net_returns, count_trades
from .types import CostLevelMetrics, PrequentialFold

DEFAULT_COST_GRID_BPS: Tuple[float, ...] = (1.0, 3.0, 5.0, 10.0)


def generate_purged_embargoed_splits(
    n_samples: int,
    n_folds: int,
    purge_gap: int,
    embargo_bars: int,
    min_train_size: int,
) -> List[PrequentialFold]:
    """Generate strictly chronological walk-forward folds with active purge & embargo slices.

    Each fold k enforces:
      - Training indices: [0, train_end)
      - Active purge + embargo boundary buffer: [train_end, test_start) of length
        at least (purge_gap + embargo_bars), preventing both label-horizon overlap
        and cross-boundary serial-autocorrelation bleed
      - Test indices: [test_start, test_end)
      - Active post-test embargo exclusion slice: [test_end, embargo_end) of length
        embargo_bars, strictly skipped before the next fold's test block begins
        (folds[k].test_start == folds[k-1].test_end + embargo_bars).

    Raises ValueError if n_samples cannot accommodate the requested schedule.
    """
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    if purge_gap < 0 or embargo_bars < 0:
        raise ValueError("purge_gap and embargo_bars must be non-negative")
    if min_train_size < 1:
        raise ValueError("min_train_size must be >= 1")

    boundary_buffer = purge_gap + embargo_bars
    inter_fold_embargo_total = (n_folds - 1) * embargo_bars
    available_test = n_samples - min_train_size - boundary_buffer - inter_fold_embargo_total
    if available_test < n_folds:
        raise ValueError(
            f"Insufficient samples ({n_samples}) for min_train_size={min_train_size}, "
            f"purge_gap={purge_gap}, embargo_bars={embargo_bars}, n_folds={n_folds}"
        )

    fold_size = available_test // n_folds
    folds: List[PrequentialFold] = []
    first_test_start = min_train_size + boundary_buffer

    for k in range(n_folds):
        test_start = first_test_start + k * (fold_size + embargo_bars)
        test_end = test_start + fold_size if k < n_folds - 1 else n_samples
        train_end = test_start - boundary_buffer
        embargo_end = min(n_samples, test_end + embargo_bars)

        # Invariant verification: active purge + embargo separation
        assert train_end + purge_gap + embargo_bars <= test_start
        assert train_end >= min_train_size
        assert test_start < test_end <= n_samples
        if k > 0:
            assert folds[-1].test_end + embargo_bars <= test_start
            assert train_end <= folds[-1].test_end  # never ingests prior embargo slice

        folds.append(
            PrequentialFold(
                fold_id=k + 1,
                train_start=0,
                train_end=train_end,
                purge_gap=purge_gap,
                test_start=test_start,
                test_end=test_end,
                embargo_end=embargo_end,
            )
        )
    return folds


def verify_no_overlap(
    folds: Sequence[PrequentialFold],
    label_horizon: int,
    embargo_bars: int = 0,
) -> bool:
    """Verify every fold enforces active purge gap h and embargo buffer e.

    Checks:
      1. train_end + label_horizon + embargo_bars <= test_start for every fold
      2. prev.test_end + embargo_bars <= curr.test_start between consecutive folds
      3. curr.train_end <= prev.test_end (no training slice enters the immediately
         preceding fold's post-test embargo zone).
    """
    if not folds:
        return False
    prev_fold = None
    for fold in folds:
        if fold.train_end + label_horizon + embargo_bars > fold.test_start:
            return False
        if fold.test_start >= fold.test_end:
            return False
        if prev_fold is not None:
            if prev_fold.test_end + embargo_bars > fold.test_start:
                return False
            if fold.train_end > prev_fold.test_end:
                return False
        prev_fold = fold
    return True


def annualized_sharpe(
    returns: Sequence[float],
    periods_per_year: float = 252.0 * 78.0,
) -> float:
    """Compute annualized Sharpe ratio (zero risk-free rate for intraday bars)."""
    n = len(returns)
    if n < 2:
        return 0.0
    mean_r = sum(returns) / n
    var_r = sum((r - mean_r) ** 2 for r in returns) / (n - 1)
    if var_r <= 0.0:
        return 0.0
    return (mean_r / math.sqrt(var_r)) * math.sqrt(periods_per_year)


def max_drawdown(returns: Sequence[float]) -> float:
    """Compute peak-to-trough additive drawdown on cumulative return curve."""
    cum = 0.0
    peak = 0.0
    mdd = 0.0
    for r in returns:
        cum += float(r)
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > mdd:
            mdd = dd
    return mdd


def stationary_bootstrap_sharpe_ci(
    returns: Sequence[float],
    *,
    periods_per_year: float = 252.0 * 78.0,
    n_bootstrap: int = 500,
    expected_block_length: float = 12.0,
    alpha: float = 0.05,
    seed: int = 20261225,
) -> Tuple[float, float]:
    """Stationary bootstrap (Politis & Romano, 1994) confidence interval for Sharpe."""
    n = len(returns)
    if n < 4 or n_bootstrap < 10:
        sr = annualized_sharpe(returns, periods_per_year)
        return sr, sr

    p_restart = 1.0 / max(expected_block_length, 1.0)
    rng = random.Random(seed)
    boot_sharpes: List[float] = []
    vals = [float(r) for r in returns]

    for _ in range(n_bootstrap):
        sample: List[float] = []
        idx = rng.randrange(n)
        for _step in range(n):
            sample.append(vals[idx])
            if rng.random() < p_restart:
                idx = rng.randrange(n)
            else:
                idx = (idx + 1) % n
        boot_sharpes.append(annualized_sharpe(sample, periods_per_year))

    boot_sharpes.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_bootstrap)))
    hi_idx = min(n_bootstrap - 1, int(math.ceil((1.0 - alpha / 2.0) * n_bootstrap)) - 1)
    return boot_sharpes[lo_idx], boot_sharpes[hi_idx]


def evaluate_cost_grid(
    positions: Sequence[int],
    forward_returns: Sequence[float],
    *,
    cost_grid_bps: Sequence[float] = DEFAULT_COST_GRID_BPS,
    periods_per_year: float = 252.0 * 78.0,
    n_bootstrap: int = 300,
    expected_block_length: float = 12.0,
    seed: int = 20261225,
) -> Dict[float, CostLevelMetrics]:
    """Evaluate a position series across tiered one-way transaction cost floors."""
    if len(positions) != len(forward_returns):
        raise ValueError("positions and forward_returns must have identical length")

    n = len(positions)
    n_trades = count_trades(positions)
    total_turnover = 0.0
    prev_pos = 0
    for pos in positions:
        total_turnover += abs(pos - prev_pos)
        prev_pos = pos

    results: Dict[float, CostLevelMetrics] = {}
    for cost_bps in cost_grid_bps:
        net = compute_net_returns(positions, forward_returns, cost_bps=cost_bps)
        total_net = sum(net)
        mean_bps_trade = (total_net * 1e4 / n_trades) if n_trades > 0 else 0.0
        sr = annualized_sharpe(net, periods_per_year=periods_per_year)
        mdd = max_drawdown(net)
        ann_return = (total_net / max(n, 1)) * periods_per_year
        calmar = (ann_return / mdd) if mdd > 1e-12 else 0.0
        ci_lo, ci_hi = stationary_bootstrap_sharpe_ci(
            net,
            periods_per_year=periods_per_year,
            n_bootstrap=n_bootstrap,
            expected_block_length=expected_block_length,
            seed=seed,
        )
        results[float(cost_bps)] = CostLevelMetrics(
            cost_bps=float(cost_bps),
            num_observations=n,
            num_trades=n_trades,
            turnover=total_turnover,
            mean_net_bps_per_trade=mean_bps_trade,
            total_net_return=total_net,
            annualized_net_sharpe=sr,
            max_drawdown=mdd,
            calmar_ratio=calmar,
            ci95_low_sharpe=ci_lo,
            ci95_high_sharpe=ci_hi,
        )
    return results
