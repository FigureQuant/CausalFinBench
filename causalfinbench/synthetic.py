"""Deterministic synthetic verification suite demonstrating all 4 referee pillars.

Generates purely synthetic intraday return and score streams (zero external or
private data) to verify and demonstrate:
  1. Pillar 1 (T_causal): Bit-exact zero-leakage certification for causal calibrators
     and guaranteed detection of Diag-ExPost fold-wide quantile leakage.
  2. Pillar 2 (Prequential): Purged & embargoed walk-forward evaluation across
     1, 3, 5, and 10 bps one-way friction.
  3. Pillar 3 (Multiple Testing): DSR, Holm-Bonferroni FWER, and sequential e-values
     separating a genuine planted-edge synthetic benchmark from N_trials pure-noise
     candidates selected by raw Sharpe.
  4. Pillar 4 (Blind Lockbox): SHA-256 pre-registration verification, single-pass
     lockbox scoring, and honest SURVIVE / TOMBSTONED verdicts.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Tuple

from .causality import (
    calibrate_cost_floor,
    calibrate_ex_post_diagnostic,
    calibrate_frozen,
    calibrate_raw_sign,
    calibrate_rolling,
    causal_perturbation_audit,
    compute_net_returns,
)
from .lockbox import (
    BlindLockbox,
    create_preregistration_manifest,
    sha256_bytes,
)
from .multiple_testing import (
    deflated_sharpe_from_returns,
    holm_bonferroni,
    sequential_e_values,
    stationary_bootstrap_p_value,
)
from .prequential import (
    DEFAULT_COST_GRID_BPS,
    annualized_sharpe,
    evaluate_cost_grid,
    generate_purged_embargoed_splits,
    verify_no_overlap,
)


def _gen_synthetic_intraday_stream(
    n_total: int,
    seed: int,
    *,
    bar_vol: float = 0.0018,
    signal_beta: float = 0.00085,
    signal_persistence: float = 0.72,
) -> Tuple[List[float], List[float], List[float]]:
    """Generate synthetic (latent_signal, forward_returns, noisy_predictor_scores).

    All values are purely synthetic Gaussian / AR(1) draws controlled by `seed`.
    """
    rng = random.Random(seed)
    latent: List[float] = []
    returns: List[float] = []
    scores: List[float] = []

    z = 0.0
    for _ in range(n_total):
        eps_z = rng.gauss(0.0, math.sqrt(1.0 - signal_persistence ** 2))
        z = signal_persistence * z + eps_z
        # Forward return has genuine weak predictable component + market noise
        r = signal_beta * z + rng.gauss(0.0, bar_vol)
        # Strictly causal noisy estimate of expected forward return
        s_hat = signal_beta * (0.85 * z + rng.gauss(0.0, 0.35))
        latent.append(z)
        returns.append(r)
        scores.append(s_hat)
    return latent, returns, scores


def run_synthetic_verification_suite(
    *,
    seed: int = 20261225,
    n_walkforward: int = 2000,
    n_blind: int = 1000,
    n_null_trials: int = 24,
    primary_cost_bps: float = 3.0,
    periods_per_year: float = 252.0 * 13.0,
) -> Dict[str, Any]:
    """Run the complete 4-pillar deterministic synthetic verification suite."""
    _, wf_returns, wf_scores = _gen_synthetic_intraday_stream(n_walkforward, seed=seed)
    _, blind_returns, blind_scores = _gen_synthetic_intraday_stream(
        n_blind, seed=seed + 101
    )

    # ------------------------------------------------------------------
    # Pillar 1: Causal Perturbation Invariance Audit across 5 regimes
    # ------------------------------------------------------------------
    prior_fold_scores = wf_scores[:300]
    audit_slice_scores = wf_scores[300:900]
    audit_slice_rets = wf_returns[300:900]

    def _make_pipe(regime: str):
        def _pipe(sc, rt):
            if regime == "Cal-Frozen":
                pos, _ = calibrate_frozen(sc, prior_fold_scores, quantile=0.75)
            elif regime == "Cal-Rolling":
                pos, _ = calibrate_rolling(sc, window=60, quantile=0.75)
            elif regime == "Cal-CostFloor":
                pos, _ = calibrate_cost_floor(sc, cost_bps=primary_cost_bps)
            elif regime == "Cal-RawSign":
                pos, _ = calibrate_raw_sign(sc)
            elif regime == "Diag-ExPost":
                pos, _ = calibrate_ex_post_diagnostic(sc, quantile=0.75)
            else:
                raise ValueError(regime)
            net = compute_net_returns(pos, rt, cost_bps=primary_cost_bps)
            return pos, net

        return _pipe

    pillar1_results: Dict[str, Any] = {}
    for regime in ("Cal-Frozen", "Cal-Rolling", "Cal-CostFloor", "Cal-RawSign", "Diag-ExPost"):
        res = causal_perturbation_audit(
            audit_slice_scores,
            audit_slice_rets,
            _make_pipe(regime),
            regime_name=regime,
            cost_bps=primary_cost_bps,
            quarantined=(regime == "Diag-ExPost"),
            seed=seed,
        )
        pillar1_results[regime] = {
            "passed": res.passed,
            "quarantined": res.quarantined,
            "num_checks": res.num_checks,
            "num_failed": res.num_failed,
            "max_delta_trades": res.max_delta_trades,
            "max_abs_return_diff": res.max_abs_return_diff,
        }

    # ------------------------------------------------------------------
    # Pillar 2: Purged & Embargoed Prequential Splits + Cost Grid (1/3/5/10 bps)
    # ------------------------------------------------------------------
    purge_gap = 6
    embargo_bars = 12
    folds = generate_purged_embargoed_splits(
        n_samples=n_walkforward,
        n_folds=4,
        purge_gap=purge_gap,
        embargo_bars=embargo_bars,
        min_train_size=240,
    )
    no_overlap_ok = verify_no_overlap(
        folds, label_horizon=purge_gap, embargo_bars=embargo_bars
    )

    def _run_preceding_fold_cal_frozen(
        score_stream: List[float],
    ) -> Tuple[List[int], List[float]]:
        """Evaluate Cal-Frozen strictly from preceding fold k-1 (never full history)."""
        positions_all: List[int] = []
        returns_all: List[float] = []
        for idx_f, fold in enumerate(folds):
            if idx_f == 0:
                # Fold 1 calibrates strictly from its immediately preceding warm-up block
                prior_sc = score_stream[fold.train_start : fold.train_end]
            else:
                # Fold k >= 2 calibrates strictly from preceding fold k-1's window
                prev_fold = folds[idx_f - 1]
                prior_sc = score_stream[prev_fold.test_start : prev_fold.test_end]
            test_sc = score_stream[fold.test_start : fold.test_end]
            test_rt = wf_returns[fold.test_start : fold.test_end]
            pos, _ = calibrate_frozen(test_sc, prior_sc, quantile=0.75)
            positions_all.extend(pos)
            returns_all.extend(test_rt)
        return positions_all, returns_all

    oos_wf_positions, oos_wf_returns = _run_preceding_fold_cal_frozen(wf_scores)

    cost_grid_metrics = evaluate_cost_grid(
        oos_wf_positions,
        oos_wf_returns,
        cost_grid_bps=DEFAULT_COST_GRID_BPS,
        periods_per_year=periods_per_year,
        n_bootstrap=250,
        seed=seed,
    )

    # ------------------------------------------------------------------
    # Pillar 3: Multiple-Testing Deflation (1 Planted Signal vs N_null Null Noise)
    # ------------------------------------------------------------------
    total_trials = n_null_trials + 1
    rng_null = random.Random(seed + 777)

    # Planted-signal candidate under Cal-Frozen at primary_cost_bps
    planted_wf_net = compute_net_returns(
        oos_wf_positions, oos_wf_returns, cost_bps=primary_cost_bps
    )
    candidate_wf_nets: Dict[str, List[float]] = {"Synthetic-PlantedEdge": planted_wf_net}
    null_score_streams: Dict[str, List[float]] = {}

    # Null candidates: pure zero-alpha random signals evaluated via the exact same
    # preceding-fold Cal-Frozen schedule on the same purged & embargoed folds
    best_null_name = ""
    best_null_sr = -1e9
    for idx in range(1, n_null_trials + 1):
        name = f"Synthetic-Null-{idx:02d}"
        null_full_scores = [rng_null.gauss(0.0, 0.001) for _ in range(n_walkforward)]
        null_score_streams[name] = null_full_scores
        null_pos, null_rets = _run_preceding_fold_cal_frozen(null_full_scores)
        null_net = compute_net_returns(null_pos, null_rets, cost_bps=primary_cost_bps)
        candidate_wf_nets[name] = null_net
        sr_val = annualized_sharpe(null_net, periods_per_year=periods_per_year)
        if sr_val > best_null_sr:
            best_null_sr = sr_val
            best_null_name = name

    raw_p_values = {
        name: stationary_bootstrap_p_value(net, n_bootstrap=1000, seed=seed + i)
        for i, (name, net) in enumerate(candidate_wf_nets.items())
    }
    holm_entries = holm_bonferroni(raw_p_values, alpha=0.05)
    holm_map = {e.name: e for e in holm_entries}

    dsr_planted = deflated_sharpe_from_returns(planted_wf_net, num_trials=total_trials)
    dsr_best_null = deflated_sharpe_from_returns(
        candidate_wf_nets[best_null_name], num_trials=total_trials
    )
    e_planted = sequential_e_values(planted_wf_net, alpha=0.05)
    e_best_null = sequential_e_values(candidate_wf_nets[best_null_name], alpha=0.05)

    # ------------------------------------------------------------------
    # Pillar 4: SHA-256 Pre-Registration & Single-Pass Blind Lockbox
    # ------------------------------------------------------------------
    lockbox = BlindLockbox(
        primary_cost_bps=primary_cost_bps,
        periods_per_year=periods_per_year,
        dsr_threshold=0.95,
        holm_alpha=0.05,
        require_evalue_rejection=False,
    )

    # Candidate A: Planted edge (strictly causal, frozen threshold from final WF fold k=K)
    final_wf_fold = folds[-1]
    pos_blind_planted, tau_list_planted = calibrate_frozen(
        blind_scores,
        wf_scores[final_wf_fold.test_start : final_wf_fold.test_end],
        quantile=0.75,
    )
    manifest_planted = create_preregistration_manifest(
        candidate_id="Synthetic-PlantedEdge",
        model_family="Synthetic-Causal-Reference",
        calibration_regime="Cal-Frozen",
        code_commit_sha="0" * 40,
        checkpoint_sha256=sha256_bytes(b"synthetic-planted-edge-v1"),
        feature_schema_sha256=sha256_bytes(b"synthetic-feature-schema-v1"),
        frozen_thresholds={"tau": round(tau_list_planted[0], 10)},
        cost_grid_bps=DEFAULT_COST_GRID_BPS,
        num_trials_logged=total_trials,
        created_utc="2026-12-25T00:00:00Z",
    )
    verdict_planted = lockbox.score_once(
        manifest_planted,
        pos_blind_planted,
        blind_returns,
        causality_passed=pillar1_results["Cal-Frozen"]["passed"],
        holm_adjusted_p=holm_map["Synthetic-PlantedEdge"].adjusted_p_value,
    )

    # Candidate B: Best-in-sample null candidate (frozen threshold from its own final WF fold)
    rng_null_blind = random.Random(seed + 999)
    null_blind_scores = [rng_null_blind.gauss(0.0, 0.001) for _ in range(n_blind)]
    best_null_final_fold_scores = null_score_streams[best_null_name][
        final_wf_fold.test_start : final_wf_fold.test_end
    ]
    pos_blind_null, tau_list_null = calibrate_frozen(
        null_blind_scores, best_null_final_fold_scores, quantile=0.75
    )
    manifest_null = create_preregistration_manifest(
        candidate_id=best_null_name,
        model_family="Synthetic-Null-Winner",
        calibration_regime="Cal-Frozen",
        code_commit_sha="0" * 40,
        checkpoint_sha256=sha256_bytes(b"synthetic-null-winner-v1"),
        feature_schema_sha256=sha256_bytes(b"synthetic-feature-schema-v1"),
        frozen_thresholds={"tau": round(tau_list_null[0], 10)},
        cost_grid_bps=DEFAULT_COST_GRID_BPS,
        num_trials_logged=total_trials,
        created_utc="2026-12-25T00:00:00Z",
    )
    verdict_null = lockbox.score_once(
        manifest_null,
        pos_blind_null,
        blind_returns,
        causality_passed=True,
        holm_adjusted_p=holm_map[best_null_name].adjusted_p_value,
    )

    return {
        "seed": seed,
        "config": {
            "n_walkforward": n_walkforward,
            "n_blind": n_blind,
            "n_null_trials": n_null_trials,
            "total_trials": total_trials,
            "purge_gap": purge_gap,
            "embargo_bars": embargo_bars,
            "primary_cost_bps": primary_cost_bps,
        },
        "pillar1_causality_audit": pillar1_results,
        "pillar2_prequential": {
            "num_folds": len(folds),
            "no_overlap_verified": no_overlap_ok,
            "cost_grid": {
                f"{int(k)}bps": v.to_dict() for k, v in cost_grid_metrics.items()
            },
        },
        "pillar3_multiple_testing": {
            "total_trials": total_trials,
            "best_null_name": best_null_name,
            "best_null_wf_sharpe": best_null_sr,
            "planted_wf_sharpe": annualized_sharpe(
                planted_wf_net, periods_per_year=periods_per_year
            ),
            "planted_dsr": dsr_planted.to_dict(),
            "best_null_dsr": dsr_best_null.to_dict(),
            "planted_holm": holm_map["Synthetic-PlantedEdge"].to_dict(),
            "best_null_holm": holm_map[best_null_name].to_dict(),
            "holm_survivors": [e.name for e in holm_entries if e.rejected],
            "planted_evalue": {
                "final_log_e_value": e_planted.final_log_e_value,
                "max_log_e_value": e_planted.max_log_e_value,
                "rejected_anytime": e_planted.rejected_anytime,
                "first_rejection_step": e_planted.first_rejection_step,
            },
            "best_null_evalue": {
                "final_log_e_value": e_best_null.final_log_e_value,
                "max_log_e_value": e_best_null.max_log_e_value,
                "rejected_anytime": e_best_null.rejected_anytime,
                "first_rejection_step": e_best_null.first_rejection_step,
            },
        },
        "pillar4_blind_lockbox": {
            "planted_verdict": verdict_planted.to_dict(),
            "best_null_verdict": verdict_null.to_dict(),
            "tombstone_count": len(lockbox.tombstone_ledger),
        },
    }
