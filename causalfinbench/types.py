"""Core data structures for the CausalFinBench referee harness."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class PerturbationCutoffResult:
    """Result of a single future-masking perturbation check at index t0."""

    cutoff_index: int
    mode: str
    pre_shock_trades_orig: int
    pre_shock_trades_perturbed: int
    delta_trades: int
    max_abs_score_diff: float
    max_abs_return_diff: float
    bit_exact: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CausalityAuditResult:
    """Aggregate verdict of the Causal Perturbation Invariance Test (T_causal)."""

    regime_name: str
    passed: bool
    quarantined: bool
    num_checks: int
    num_failed: int
    max_delta_trades: int
    max_abs_return_diff: float
    checks: Tuple[PerturbationCutoffResult, ...]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["checks"] = [c.to_dict() for c in self.checks]
        return d


@dataclass(frozen=True)
class PrequentialFold:
    """Index boundaries for a purged and embargoed walk-forward fold."""

    fold_id: int
    train_start: int
    train_end: int  # exclusive
    purge_gap: int
    test_start: int
    test_end: int  # exclusive
    embargo_end: int  # exclusive, for post-test exclusion in rolling contexts


@dataclass(frozen=True)
class CostLevelMetrics:
    """Performance metrics at a single one-way transaction cost level (in bps)."""

    cost_bps: float
    num_observations: int
    num_trades: int
    turnover: float
    mean_net_bps_per_trade: float
    total_net_return: float
    annualized_net_sharpe: float
    max_drawdown: float
    calmar_ratio: float
    ci95_low_sharpe: float
    ci95_high_sharpe: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DSRResult:
    """Result of the Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014)."""

    observed_sharpe: float
    expected_max_sharpe: float
    sharpe_std_error: float
    dsr_probability: float
    num_trials: int
    sample_size: int
    skewness: float
    kurtosis: float
    passed: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HolmBonferroniEntry:
    """Per-hypothesis result under Holm-Bonferroni FWER control."""

    name: str
    raw_p_value: float
    adjusted_p_value: float
    rejected: bool
    rank: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SequentialEValueResult:
    """Anytime-valid sequential test martingale summary."""

    final_e_value: float
    max_e_value: float
    final_log_e_value: float
    max_log_e_value: float
    alpha: float
    rejection_threshold: float
    rejected_anytime: bool
    first_rejection_step: Optional[int]
    log_trajectory: Tuple[float, ...] = field(repr=False)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["log_trajectory"] = list(self.log_trajectory)
        return d


@dataclass(frozen=True)
class PreRegistrationManifest:
    """Canonical SHA-256 pre-registration artifact for single-pass blind scoring."""

    schema_version: str
    candidate_id: str
    model_family: str
    calibration_regime: str
    code_commit_sha: str
    checkpoint_sha256: str
    feature_schema_sha256: str
    frozen_thresholds: Dict[str, float]
    cost_grid_bps: Tuple[float, ...]
    num_trials_logged: int
    created_utc: str
    manifest_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["cost_grid_bps"] = list(self.cost_grid_bps)
        return d


@dataclass(frozen=True)
class BlindHoldoutVerdict:
    """Immutable single-pass outcome on the physically isolated blind holdout."""

    candidate_id: str
    manifest_sha256: str
    receipt_sha256: str
    verdict: str  # "SURVIVE" or "TOMBSTONED"
    failure_reasons: Tuple[str, ...]
    blind_net_sharpe: float
    blind_mean_net_bps_per_trade: float
    blind_num_trades: int
    dsr_probability: float
    holm_adjusted_p: float
    final_log_e_value: float

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["failure_reasons"] = list(self.failure_reasons)
        return d
