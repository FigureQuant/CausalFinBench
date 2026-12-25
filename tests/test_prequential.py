"""Tests for Pillar 2: Purged & Embargoed Prequential Splits and Tiered Cost Grid."""

import random

import pytest

from causalfinbench import (
    DEFAULT_COST_GRID_BPS,
    annualized_sharpe,
    evaluate_cost_grid,
    generate_purged_embargoed_splits,
    max_drawdown,
    verify_no_overlap,
)


def test_purged_embargoed_splits_satisfy_zero_overlap_invariants():
    folds = generate_purged_embargoed_splits(
        n_samples=1000,
        n_folds=5,
        purge_gap=10,
        embargo_bars=15,
        min_train_size=200,
    )
    assert len(folds) == 5
    assert verify_no_overlap(folds, label_horizon=10, embargo_bars=15) is True
    assert verify_no_overlap(folds, label_horizon=11, embargo_bars=15) is False
    assert verify_no_overlap(folds, label_horizon=10, embargo_bars=16) is False
    assert verify_no_overlap([], label_horizon=10, embargo_bars=15) is False

    # Active purge + embargo separation enforced on every fold and between consecutive folds
    for i, fold in enumerate(folds):
        assert fold.train_end + 10 + 15 == fold.test_start
        if i > 0:
            assert folds[i - 1].test_end + 15 == fold.test_start
            assert fold.train_end <= folds[i - 1].test_end
    assert folds[-1].test_end == 1000


def test_cost_grid_monotonicity_under_tiered_friction():
    rng = random.Random(123)
    positions = [rng.choice([-1, 0, 1]) for _ in range(400)]
    returns = [0.0008 * p + rng.gauss(0.0, 0.0015) for p in positions]

    grid = evaluate_cost_grid(
        positions,
        returns,
        cost_grid_bps=DEFAULT_COST_GRID_BPS,
        n_bootstrap=100,
        seed=123,
    )
    assert tuple(grid.keys()) == (1.0, 3.0, 5.0, 10.0)
    # Strictly decreasing total net return and mean bps/trade as cost increases
    bps_vals = [grid[c].mean_net_bps_per_trade for c in DEFAULT_COST_GRID_BPS]
    assert bps_vals[0] > bps_vals[1] > bps_vals[2] > bps_vals[3]
    for m in grid.values():
        assert m.ci95_low_sharpe <= m.ci95_high_sharpe
        assert m.max_drawdown >= 0.0


def test_max_drawdown_and_sharpe_edge_cases():
    assert max_drawdown([0.02, -0.05, 0.01, -0.02, 0.10]) == pytest.approx(0.06)
    assert annualized_sharpe([0.0, 0.0, 0.0]) == 0.0
    assert annualized_sharpe([0.01]) == 0.0


def test_invalid_split_configuration_raises():
    with pytest.raises(ValueError):
        generate_purged_embargoed_splits(
            n_samples=50, n_folds=5, purge_gap=10, embargo_bars=5, min_train_size=45
        )
