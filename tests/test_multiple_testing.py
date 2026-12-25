"""Tests for Pillar 3: DSR, Holm-Bonferroni FWER, and Sequential E-Values."""

import math
import random

import pytest

from causalfinbench import (
    deflated_sharpe_from_returns,
    deflated_sharpe_ratio,
    holm_bonferroni,
    norm_cdf,
    norm_ppf,
    sequential_e_values,
    stationary_bootstrap_p_value,
)


def test_norm_cdf_and_ppf_accuracy():
    for p in (1e-4, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0 - 1e-4):
        z = norm_ppf(p)
        assert norm_cdf(z) == pytest.approx(p, abs=1e-7)

    # Cross-check against scipy if installed in test environment
    try:
        from scipy.stats import norm as sp_norm
    except ImportError:
        return
    for p in (0.001, 0.025, 0.5, 0.975, 0.999):
        assert norm_ppf(p) == pytest.approx(float(sp_norm.ppf(p)), abs=1e-7)


def test_dsr_decreases_monotonically_with_num_trials():
    r1 = deflated_sharpe_ratio(observed_sharpe=0.08, num_trials=1, sample_size=1000)
    r10 = deflated_sharpe_ratio(observed_sharpe=0.08, num_trials=10, sample_size=1000)
    r100 = deflated_sharpe_ratio(observed_sharpe=0.08, num_trials=100, sample_size=1000)
    assert r1.dsr_probability > r10.dsr_probability > r100.dsr_probability
    assert r1.expected_max_sharpe == 0.0
    assert r100.expected_max_sharpe > r10.expected_max_sharpe > 0.0


def test_holm_bonferroni_exact_stepdown():
    pvals = {
        "hyp_a": 0.004,
        "hyp_b": 0.018,
        "hyp_c": 0.030,
        "hyp_d": 0.200,
    }
    res = holm_bonferroni(pvals, alpha=0.05)
    by_name = {r.name: r for r in res}
    # Step 1: 0.004 * 4 = 0.016 <= 0.05 -> reject
    assert by_name["hyp_a"].rejected is True
    assert by_name["hyp_a"].adjusted_p_value == pytest.approx(0.016)
    # Step 2: 0.018 * 3 = 0.054 > 0.05 -> stop rejecting
    assert by_name["hyp_b"].rejected is False
    assert by_name["hyp_b"].adjusted_p_value == pytest.approx(0.054)
    # Step 3: monotone adjusted p = max(0.054, 0.030 * 2 = 0.060) = 0.060
    assert by_name["hyp_c"].rejected is False
    assert by_name["hyp_c"].adjusted_p_value == pytest.approx(0.060)
    assert by_name["hyp_d"].rejected is False
    assert by_name["hyp_d"].adjusted_p_value == pytest.approx(0.200)


def test_sequential_e_values_validity_under_null_and_power_under_drift():
    # Null check across 100 independent zero-mean Gaussian trajectories:
    # Type-I error rate P(exists t: E_t >= 20) must remain <= alpha (0.05)
    rejections = 0
    mean_final_e = 0.0
    n_sims = 100
    for s in range(n_sims):
        rng = random.Random(1000 + s)
        null_rets = [rng.gauss(0.0, 0.002) for _ in range(300)]
        ev = sequential_e_values(null_rets, alpha=0.05)
        if ev.rejected_anytime:
            rejections += 1
        mean_final_e += ev.final_e_value
    assert rejections / n_sims <= 0.08  # tight around <= 0.05 with small-sample slack
    assert (mean_final_e / n_sims) <= 1.25  # supermartingale E[E_t] <= 1

    # Alternative check: strong positive drift must trigger anytime rejection
    rng = random.Random(77)
    pos_rets = [0.0008 + rng.gauss(0.0, 0.0015) for _ in range(400)]
    ev_pos = sequential_e_values(pos_rets, alpha=0.05)
    assert ev_pos.rejected_anytime is True
    assert ev_pos.first_rejection_step is not None
    assert ev_pos.final_log_e_value > math.log(20.0)


def test_stationary_bootstrap_p_value_and_dsr_from_returns():
    rng = random.Random(99)
    pos_rets = [0.0007 + rng.gauss(0.0, 0.0015) for _ in range(400)]
    p_val = stationary_bootstrap_p_value(pos_rets, n_bootstrap=300, seed=99)
    assert p_val < 0.02
    dsr = deflated_sharpe_from_returns(pos_rets, num_trials=12)
    assert dsr.passed is True
    assert dsr.dsr_probability > 0.99
