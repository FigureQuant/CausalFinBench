"""Pillar 3: Multiple-Testing Deflation (DSR, Holm-Bonferroni) & Sequential E-Values."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .types import DSRResult, HolmBonferroniEntry, SequentialEValueResult

EULER_MASCHERONI = 0.5772156649015329


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function via math.erf."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Accurate pure-Python inverse standard normal CDF (Acklam's rational approx).

    Achieves relative error < 1.15e-9 across (0, 1).
    """
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be strictly inside (0, 1), got {p}")

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (
            ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        ) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)

    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(
        ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
    ) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)


def sample_moments(returns: Sequence[float]) -> Tuple[float, float, float, float]:
    """Return (mean, std, skewness, raw_kurtosis) for a return sequence."""
    n = len(returns)
    if n < 4:
        raise ValueError("Need at least 4 observations to estimate skewness and kurtosis")
    vals = [float(x) for x in returns]
    mu = sum(vals) / n
    centered = [x - mu for x in vals]
    var = sum(d * d for d in centered) / (n - 1)
    if var <= 0.0:
        return mu, 0.0, 0.0, 3.0
    std = math.sqrt(var)
    m3 = sum(d ** 3 for d in centered) / n
    m4 = sum(d ** 4 for d in centered) / n
    # Population std for standardized central moments (consistent with DSR formula)
    sigma_pop = math.sqrt(sum(d * d for d in centered) / n)
    skew = m3 / (sigma_pop ** 3) if sigma_pop > 0.0 else 0.0
    kurt = m4 / (sigma_pop ** 4) if sigma_pop > 0.0 else 3.0
    return mu, std, skew, kurt


def expected_max_sharpe(
    num_trials: int,
    trial_sharpe_std: float = 1.0,
) -> float:
    """Expected maximum Sharpe under N_trials independent null trials (False Strategy Theorem)."""
    if num_trials < 1:
        raise ValueError("num_trials must be >= 1")
    if num_trials == 1:
        return 0.0
    z1 = norm_ppf(1.0 - 1.0 / num_trials)
    z2 = norm_ppf(1.0 - 1.0 / (num_trials * math.e))
    return trial_sharpe_std * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)


def deflated_sharpe_ratio(
    observed_sharpe: float,
    num_trials: int,
    sample_size: int,
    *,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    trial_sharpe_std: Optional[float] = None,
    pass_threshold: float = 0.95,
) -> DSRResult:
    """Compute Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    Parameters
    ----------
    observed_sharpe:
        Non-annualized per-period Sharpe ratio SR_hat (mean / std).
    num_trials:
        Total logged effective trials N_trials across the search tree.
    sample_size:
        Number of return observations T.
    skewness:
        Sample skewness gamma_3 of returns.
    kurtosis:
        Raw (Pearson) kurtosis gamma_4 of returns (normal = 3.0).
    trial_sharpe_std:
        Cross-trial standard deviation sigma_trials of per-period Sharpe ratios
        across the N_trials experiment ledger. When omitted (`None`, e.g., when
        auditing a single candidate from summary statistics via CLI), defaults to
        the canonical null asymptotic dispersion 1 / sqrt(T - 1) under zero-mean
        i.i.d. returns so SR_0(N_trials) equals the expected maximum null Sharpe
        of N_trials independent zero-skill trials of length T.
    pass_threshold:
        Minimum DSR probability required to pass (default 0.95).
    """
    if sample_size < 3:
        raise ValueError("sample_size must be >= 3")
    if num_trials < 1:
        raise ValueError("num_trials must be >= 1")

    sr_var_term = (
        1.0
        - skewness * observed_sharpe
        + ((kurtosis - 1.0) / 4.0) * (observed_sharpe ** 2)
    )
    sr_var_term = max(sr_var_term, 1e-12)
    sr_se = math.sqrt(sr_var_term / (sample_size - 1))

    sigma_trials = (
        float(trial_sharpe_std)
        if trial_sharpe_std is not None
        else 1.0 / math.sqrt(sample_size - 1)
    )
    sr0 = expected_max_sharpe(num_trials, trial_sharpe_std=sigma_trials)
    z_stat = (observed_sharpe - sr0) / sr_se
    dsr_prob = norm_cdf(z_stat)

    return DSRResult(
        observed_sharpe=float(observed_sharpe),
        expected_max_sharpe=float(sr0),
        sharpe_std_error=float(sr_se),
        dsr_probability=float(dsr_prob),
        num_trials=int(num_trials),
        sample_size=int(sample_size),
        skewness=float(skewness),
        kurtosis=float(kurtosis),
        passed=bool(dsr_prob >= pass_threshold),
    )


def deflated_sharpe_from_returns(
    returns: Sequence[float],
    num_trials: int,
    *,
    trial_sharpe_std: Optional[float] = None,
    pass_threshold: float = 0.95,
) -> DSRResult:
    """Convenience wrapper computing per-period DSR directly from a return series."""
    mu, std, skew, kurt = sample_moments(returns)
    sr_per_period = (mu / std) if std > 0.0 else 0.0
    return deflated_sharpe_ratio(
        observed_sharpe=sr_per_period,
        num_trials=num_trials,
        sample_size=len(returns),
        skewness=skew,
        kurtosis=kurt,
        trial_sharpe_std=trial_sharpe_std,
        pass_threshold=pass_threshold,
    )


def stationary_bootstrap_p_value(
    returns: Sequence[float],
    *,
    n_bootstrap: int = 1000,
    expected_block_length: float = 12.0,
    seed: int = 20261225,
) -> float:
    """One-sided stationary bootstrap p-value testing H0: E[r] <= 0 vs H1: E[r] > 0."""
    n = len(returns)
    if n < 4:
        return 1.0
    vals = [float(r) for r in returns]
    obs_mean = sum(vals) / n
    obs_var = sum((r - obs_mean) ** 2 for r in vals) / (n - 1)
    if obs_var <= 0.0:
        return 0.0 if obs_mean > 0.0 else 1.0
    obs_t = obs_mean / math.sqrt(obs_var / n)

    centered = [r - obs_mean for r in vals]
    p_restart = 1.0 / max(expected_block_length, 1.0)
    rng = random.Random(seed)
    ge_count = 0

    for _ in range(n_bootstrap):
        sample: List[float] = []
        idx = rng.randrange(n)
        for _step in range(n):
            sample.append(centered[idx])
            if rng.random() < p_restart:
                idx = rng.randrange(n)
            else:
                idx = (idx + 1) % n
        m = sum(sample) / n
        v = sum((x - m) ** 2 for x in sample) / (n - 1)
        t_stat = (m / math.sqrt(v / n)) if v > 0.0 else 0.0
        if t_stat >= obs_t:
            ge_count += 1

    return (ge_count + 1.0) / (n_bootstrap + 1.0)


def holm_bonferroni(
    p_values: Mapping[str, float],
    alpha: float = 0.05,
) -> List[HolmBonferroniEntry]:
    """Holm-Bonferroni step-down family-wise error rate (FWER) control."""
    if not p_values:
        return []
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    items = sorted(p_values.items(), key=lambda kv: (float(kv[1]), kv[0]))
    m = len(items)
    results: List[HolmBonferroniEntry] = []
    running_max_adj = 0.0
    still_rejecting = True

    for rank_idx, (name, raw_p) in enumerate(items):
        p = float(raw_p)
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p-value for {name} out of [0, 1]: {p}")
        factor = m - rank_idx
        adj_p = min(1.0, max(running_max_adj, p * factor))
        running_max_adj = adj_p
        if still_rejecting and p <= alpha / factor:
            rejected = True
        else:
            still_rejecting = False
            rejected = False

        results.append(
            HolmBonferroniEntry(
                name=name,
                raw_p_value=p,
                adjusted_p_value=adj_p,
                rejected=rejected,
                rank=rank_idx + 1,
            )
        )
    return results


def sequential_e_values(
    returns: Sequence[float],
    *,
    alpha: float = 0.05,
    max_bet: float = 0.5,
    scale_warmup: int = 20,
) -> SequentialEValueResult:
    """Anytime-valid sequential test martingale via predictable bounded betting.

    Tests the composite conditional non-positive bounded-score null hypothesis:
        H0: E[psi_s | F_{s-1}] <= 0   a.s. for all s >= 1,
    where psi_s = tanh(r_s / sigma_{s-1}) in (-1, 1) uses strictly predictable
    scale sigma_{s-1} in F_{s-1}. This null holds automatically for any
    conditionally symmetric zero-mean (or non-positive location) net-return
    process, while bounding psi_s avoids moment explosion under heavy tails.

    Constructs the wealth process:
        E_t = prod_{s=1}^t (1 + lambda_s * psi_s)
    with predictable betting fraction lambda_s in [0, max_bet] in F_{s-1}.
    Under H0, E_t is a non-negative supermartingale with E[E_t] <= 1, guaranteeing
    P_{H0}(exists t >= 1: E_t >= 1/alpha) <= alpha by Ville's inequality.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not (0.0 < max_bet < 1.0):
        raise ValueError(f"max_bet must be in (0, 1), got {max_bet}")

    threshold = 1.0 / alpha
    log_threshold = math.log(threshold)

    log_e = 0.0
    max_log_e = 0.0
    first_reject: Optional[int] = None
    log_traj: List[float] = []

    # Strictly predictable running statistics (updated AFTER step s is scored)
    past_sq_sum = 0.0
    past_psi_sum = 0.0
    past_psi_sq_sum = 0.0
    count = 0

    for step_idx, r_raw in enumerate(returns, start=1):
        r = float(r_raw)

        # Predictable scale estimate strictly from F_{s-1}
        if count >= max(2, scale_warmup):
            rms = math.sqrt(past_sq_sum / count)
            scale = rms if rms > 1e-12 else 1.0
            psi = math.tanh(r / scale)
            # Predictable clipped plugin Kelly bet strictly from F_{s-1}
            mean_psi = past_psi_sum / count
            sec_mom = past_psi_sq_sum / count
            lam = mean_psi / max(sec_mom, 0.25)
            lam = max(0.0, min(max_bet, lam))
        else:
            # During warmup, zero bet preserves E_t = 1 exactly while calibrating scale
            psi = 0.0
            lam = 0.0

        factor = 1.0 + lam * psi
        if factor <= 0.0:
            factor = 1e-12
        log_e += math.log(factor)
        if log_e > max_log_e:
            max_log_e = log_e
        if first_reject is None and log_e >= log_threshold:
            first_reject = step_idx
        log_traj.append(log_e)

        # Update predictable filtration state AFTER observing r_s
        past_sq_sum += r * r
        if count >= max(2, scale_warmup):
            past_psi_sum += psi
            past_psi_sq_sum += psi * psi
        count += 1

    # Clamp exponent to avoid overflow on extreme synthetic edges
    safe_final_e = math.exp(min(log_e, 700.0))
    safe_max_e = math.exp(min(max_log_e, 700.0))

    return SequentialEValueResult(
        final_e_value=safe_final_e,
        max_e_value=safe_max_e,
        final_log_e_value=log_e,
        max_log_e_value=max_log_e,
        alpha=alpha,
        rejection_threshold=threshold,
        rejected_anytime=(first_reject is not None),
        first_rejection_step=first_reject,
        log_trajectory=tuple(log_traj),
    )
