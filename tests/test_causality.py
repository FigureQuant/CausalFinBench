"""Tests for Pillar 1: Causal Perturbation Invariance Test (T_causal) & Calibrators."""

import random

import pytest

from causalfinbench import (
    calibrate_cost_floor,
    calibrate_ex_post_diagnostic,
    calibrate_frozen,
    calibrate_raw_sign,
    calibrate_rolling,
    causal_perturbation_audit,
    compute_net_returns,
)


def _sample_data(n: int = 240, seed: int = 42):
    rng = random.Random(seed)
    scores = [rng.gauss(0.0, 0.002) for _ in range(n)]
    rets = [0.2 * s + rng.gauss(0.0, 0.002) for s in scores]
    prior = [rng.gauss(0.0, 0.002) for _ in range(120)]
    return scores, rets, prior


@pytest.mark.parametrize(
    "regime", ["Cal-Frozen", "Cal-Rolling", "Cal-CostFloor", "Cal-RawSign"]
)
def test_all_four_causal_calibrators_pass_bit_exact(regime):
    scores, rets, prior = _sample_data()

    def pipe(sc, rt):
        if regime == "Cal-Frozen":
            pos, _ = calibrate_frozen(sc, prior, quantile=0.75)
        elif regime == "Cal-Rolling":
            pos, _ = calibrate_rolling(sc, window=40, quantile=0.75)
        elif regime == "Cal-CostFloor":
            pos, _ = calibrate_cost_floor(sc, cost_bps=3.0)
        else:
            pos, _ = calibrate_raw_sign(sc)
        return pos, compute_net_returns(pos, rt, cost_bps=3.0)

    res = causal_perturbation_audit(scores, rets, pipe, regime_name=regime)
    assert res.passed is True
    assert res.num_failed == 0
    assert res.max_delta_trades == 0
    assert res.max_abs_return_diff == 0.0
    assert all(c.bit_exact for c in res.checks)


def test_ex_post_quantile_calibration_caught_by_t_causal():
    scores, rets, _ = _sample_data()

    def leaky_pipe(sc, rt):
        pos, _ = calibrate_ex_post_diagnostic(sc, quantile=0.75)
        return pos, compute_net_returns(pos, rt, cost_bps=3.0)

    res = causal_perturbation_audit(
        scores, rets, leaky_pipe, regime_name="Diag-ExPost", quarantined=True
    )
    assert res.passed is False
    assert res.quarantined is True
    assert res.num_failed > 0
    assert res.max_delta_trades > 0
    assert res.max_abs_return_diff > 0.0


def test_non_causal_whole_fold_normalization_caught():
    scores, rets, _ = _sample_data()

    def leaky_zscore_pipe(sc, rt):
        mean_s = sum(sc) / len(sc)
        std_s = (sum((x - mean_s) ** 2 for x in sc) / len(sc)) ** 0.5 or 1.0
        z = [(x - mean_s) / std_s for x in sc]
        pos = [1 if v > 0.5 else (-1 if v < -0.5 else 0) for v in z]
        return pos, compute_net_returns(pos, rt, cost_bps=3.0)

    res = causal_perturbation_audit(
        scores, rets, leaky_zscore_pipe, regime_name="Leaky-ZScore"
    )
    assert res.passed is False
    assert res.num_failed > 0
    assert res.max_delta_trades > 0


def test_cost_floor_threshold_equals_round_trip_cost():
    scores = [-0.0007, -0.0006, 0.0, 0.00059, 0.00061]
    pos, taus = calibrate_cost_floor(scores, cost_bps=3.0)
    # 2 * 3 bps = 6 bps = 0.0006
    assert all(abs(t - 0.0006) < 1e-12 for t in taus)
    assert pos == [-1, 0, 0, 0, 1]


def test_causal_audit_rejects_empty_checks_and_non_finite_inputs():
    scores, rets, prior = _sample_data()

    def pipe(sc, rt):
        pos, _ = calibrate_frozen(sc, prior, quantile=0.75)
        return pos, compute_net_returns(pos, rt, cost_bps=3.0)

    with pytest.raises(ValueError, match="cutoffs must be non-empty"):
        causal_perturbation_audit(scores, rets, pipe, cutoffs=[])

    with pytest.raises(ValueError, match="modes must be non-empty"):
        causal_perturbation_audit(scores, rets, pipe, modes=[])

    with pytest.raises(ValueError, match="Series length must be >= 8"):
        causal_perturbation_audit([], [], pipe)

    bad_scores = list(scores)
    bad_scores[5] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        causal_perturbation_audit(bad_scores, rets, pipe)

    def nan_output_pipe(sc, rt):
        pos = [0] * len(sc)
        net = [float("nan")] * len(sc)
        return pos, net

    res_nan = causal_perturbation_audit(scores, rets, nan_output_pipe, regime_name="NaN-Pipe")
    assert res_nan.passed is False
    assert res_nan.num_failed == res_nan.num_checks


def test_causal_audit_rejects_tail_non_finite_output():
    scores = [0.001 * (i + 1) for i in range(8)]
    rets = [0.0005 for _ in range(8)]

    def tail_nan_pipe(sc, rt):
        pos = [0] * len(sc)
        net = [0.0] * (len(sc) - 1) + [float("nan")]
        return pos, net

    res = causal_perturbation_audit(
        scores, rets, tail_nan_pipe, regime_name="Tail-NaN-Pipe", cutoffs=[2, 4, 6]
    )
    assert res.passed is False
    assert res.num_failed == res.num_checks

    def perturbed_tail_inf_pipe(sc, rt):
        pos = [0] * len(sc)
        # Only emits Inf in the tail when future inputs are shocked
        tail_val = float("inf") if abs(sc[-1]) > 1.0 else 0.0
        net = [0.0] * (len(sc) - 1) + [tail_val]
        return pos, net

    res_inf = causal_perturbation_audit(
        scores, rets, perturbed_tail_inf_pipe, regime_name="Perturbed-Tail-Inf", cutoffs=[4]
    )
    assert res_inf.passed is False
    assert res_inf.num_failed > 0
