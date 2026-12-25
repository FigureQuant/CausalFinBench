"""Pillar 4: SHA-256 Cryptographic Pre-Registration & Single-Pass Blind Lockbox."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .causality import compute_net_returns, count_trades
from .multiple_testing import deflated_sharpe_from_returns, sequential_e_values
from .prequential import annualized_sharpe
from .types import BlindHoldoutVerdict, PreRegistrationManifest

SCHEMA_VERSION = "causalfinbench.prereg.v1"


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize a mapping to canonical UTF-8 JSON bytes for deterministic hashing."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase 64-char hex SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def create_preregistration_manifest(
    *,
    candidate_id: str,
    model_family: str,
    calibration_regime: str,
    code_commit_sha: str,
    checkpoint_sha256: str,
    feature_schema_sha256: str,
    frozen_thresholds: Mapping[str, float],
    cost_grid_bps: Sequence[float] = (1.0, 3.0, 5.0, 10.0),
    num_trials_logged: int = 1,
    created_utc: Optional[str] = None,
) -> PreRegistrationManifest:
    """Create a cryptographically sealed PRE_REGISTRATION.json manifest."""
    if num_trials_logged < 1:
        raise ValueError("num_trials_logged must be >= 1")
    ts = created_utc or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = {
        "schema_version": SCHEMA_VERSION,
        "candidate_id": candidate_id,
        "model_family": model_family,
        "calibration_regime": calibration_regime,
        "code_commit_sha": code_commit_sha,
        "checkpoint_sha256": checkpoint_sha256,
        "feature_schema_sha256": feature_schema_sha256,
        "frozen_thresholds": {str(k): float(v) for k, v in sorted(frozen_thresholds.items())},
        "cost_grid_bps": [float(c) for c in cost_grid_bps],
        "num_trials_logged": int(num_trials_logged),
        "created_utc": ts,
    }
    digest = sha256_bytes(canonical_json_bytes(body))
    return PreRegistrationManifest(
        schema_version=SCHEMA_VERSION,
        candidate_id=candidate_id,
        model_family=model_family,
        calibration_regime=calibration_regime,
        code_commit_sha=code_commit_sha,
        checkpoint_sha256=checkpoint_sha256,
        feature_schema_sha256=feature_schema_sha256,
        frozen_thresholds=dict(body["frozen_thresholds"]),
        cost_grid_bps=tuple(body["cost_grid_bps"]),
        num_trials_logged=int(num_trials_logged),
        created_utc=ts,
        manifest_sha256=digest,
    )


def verify_preregistration_manifest(
    manifest: PreRegistrationManifest,
    *,
    expected_checkpoint_sha256: Optional[str] = None,
    expected_feature_schema_sha256: Optional[str] = None,
) -> Tuple[bool, List[str]]:
    """Verify cryptographic integrity and artifact hashes of a pre-registration manifest."""
    errors: List[str] = []
    body = {
        "schema_version": manifest.schema_version,
        "candidate_id": manifest.candidate_id,
        "model_family": manifest.model_family,
        "calibration_regime": manifest.calibration_regime,
        "code_commit_sha": manifest.code_commit_sha,
        "checkpoint_sha256": manifest.checkpoint_sha256,
        "feature_schema_sha256": manifest.feature_schema_sha256,
        "frozen_thresholds": {
            str(k): float(v) for k, v in sorted(manifest.frozen_thresholds.items())
        },
        "cost_grid_bps": [float(c) for c in manifest.cost_grid_bps],
        "num_trials_logged": int(manifest.num_trials_logged),
        "created_utc": manifest.created_utc,
    }
    recomputed = sha256_bytes(canonical_json_bytes(body))
    if recomputed != manifest.manifest_sha256:
        errors.append("MANIFEST_HASH_MISMATCH")
    if (
        expected_checkpoint_sha256 is not None
        and manifest.checkpoint_sha256 != expected_checkpoint_sha256
    ):
        errors.append("CHECKPOINT_HASH_MISMATCH")
    if (
        expected_feature_schema_sha256 is not None
        and manifest.feature_schema_sha256 != expected_feature_schema_sha256
    ):
        errors.append("FEATURE_SCHEMA_HASH_MISMATCH")
    return (len(errors) == 0), errors


def save_manifest(manifest: PreRegistrationManifest, path: Path) -> None:
    """Persist a PreRegistrationManifest as canonical formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_manifest(path: Path) -> PreRegistrationManifest:
    """Load a PreRegistrationManifest from disk."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return PreRegistrationManifest(
        schema_version=raw["schema_version"],
        candidate_id=raw["candidate_id"],
        model_family=raw["model_family"],
        calibration_regime=raw["calibration_regime"],
        code_commit_sha=raw["code_commit_sha"],
        checkpoint_sha256=raw["checkpoint_sha256"],
        feature_schema_sha256=raw["feature_schema_sha256"],
        frozen_thresholds={str(k): float(v) for k, v in raw["frozen_thresholds"].items()},
        cost_grid_bps=tuple(float(c) for c in raw["cost_grid_bps"]),
        num_trials_logged=int(raw["num_trials_logged"]),
        created_utc=raw["created_utc"],
        manifest_sha256=raw["manifest_sha256"],
    )


class BlindLockboxError(RuntimeError):
    """Raised on any violation of the single-pass cryptographic blind holdout contract."""


def _validate_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite (no NaN/Inf), got {value!r}")
    return val


class BlindLockbox:
    """Single-pass cryptographic evaluator for a physically isolated blind holdout.

    Locking Modes
    -------------
    - Persistent filesystem atomic lock (`lock_dir` provided): Creates an atomic
      `O_CREAT | O_EXCL` per-manifest lock file (`<manifest_sha256>.lock.json`)
      before scoring, preventing re-evaluation across separate `BlindLockbox`
      instances or separate OS processes, and appends tombstoned records to
      `tombstone_ledger.jsonl`. Recommended for all benchmark blind evaluations.
    - Process-local in-memory lock (`lock_dir=None`): Enforces single-pass locking
      within the current `BlindLockbox` instance for lightweight unit tests.
    """

    def __init__(
        self,
        *,
        primary_cost_bps: float = 3.0,
        periods_per_year: float = 252.0 * 78.0,
        dsr_threshold: float = 0.95,
        holm_alpha: float = 0.05,
        require_evalue_rejection: bool = False,
        lock_dir: Optional[Union[Path, str]] = None,
    ) -> None:
        self.primary_cost_bps = _validate_finite_float("primary_cost_bps", primary_cost_bps)
        if self.primary_cost_bps < 0.0:
            raise ValueError("primary_cost_bps must be non-negative")
        self.periods_per_year = _validate_finite_float("periods_per_year", periods_per_year)
        if self.periods_per_year <= 0.0:
            raise ValueError("periods_per_year must be strictly positive")
        self.dsr_threshold = _validate_finite_float("dsr_threshold", dsr_threshold)
        if not (0.0 < self.dsr_threshold < 1.0):
            raise ValueError("dsr_threshold must be strictly inside (0, 1)")
        self.holm_alpha = _validate_finite_float("holm_alpha", holm_alpha)
        if not (0.0 < self.holm_alpha < 1.0):
            raise ValueError("holm_alpha must be strictly inside (0, 1)")
        self.require_evalue_rejection = bool(require_evalue_rejection)
        self.lock_dir: Optional[Path] = Path(lock_dir) if lock_dir is not None else None
        if self.lock_dir is not None:
            self.lock_dir.mkdir(parents=True, exist_ok=True)
        self._consumed_manifests: Dict[str, BlindHoldoutVerdict] = {}
        self._tombstones: List[BlindHoldoutVerdict] = []

    def _acquire_persistent_lock(self, manifest_sha256: str) -> Optional[Path]:
        """Atomically claim `<lock_dir>/<manifest_sha256>.lock.json` via O_CREAT|O_EXCL."""
        if self.lock_dir is None:
            return None
        lock_path = self.lock_dir / f"{manifest_sha256}.lock.json"
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            fd = os.open(str(lock_path), flags, 0o600)
        except FileExistsError as exc:
            raise BlindLockboxError(
                f"Single-pass lock violation: persistent lock for manifest "
                f"{manifest_sha256[:12]} already exists at {lock_path.name}."
            ) from exc
        try:
            placeholder = json.dumps(
                {"manifest_sha256": manifest_sha256, "status": "LOCKED_IN_PROGRESS"},
                sort_keys=True,
            ).encode("utf-8")
            os.write(fd, placeholder)
            os.fsync(fd)
        finally:
            os.close(fd)
        return lock_path

    def score_once(
        self,
        manifest: PreRegistrationManifest,
        blind_positions: Sequence[int],
        blind_forward_returns: Sequence[float],
        *,
        causality_passed: bool,
        holm_adjusted_p: float,
        expected_checkpoint_sha256: Optional[str] = None,
        expected_feature_schema_sha256: Optional[str] = None,
    ) -> BlindHoldoutVerdict:
        """Score a pre-registered candidate strictly ONCE on blind holdout data."""
        # 1. Fail-closed numeric & domain validation before touching any lock
        holm_p = _validate_finite_float("holm_adjusted_p", holm_adjusted_p)
        if not (0.0 <= holm_p <= 1.0):
            raise ValueError(
                f"holm_adjusted_p must lie in [0.0, 1.0], got {holm_adjusted_p!r}"
            )
        if not isinstance(causality_passed, bool):
            raise ValueError("causality_passed must be a bool")
        if not blind_positions or len(blind_positions) != len(blind_forward_returns):
            raise ValueError(
                "blind_positions and blind_forward_returns must be non-empty and equal length"
            )
        if len(blind_positions) < 4:
            raise ValueError("blind holdout series must contain at least 4 observations")
        for pos in blind_positions:
            if isinstance(pos, bool) or pos not in (-1, 0, 1):
                raise ValueError(f"Invalid position value {pos!r}; expected -1, 0, or 1")
        for ret in blind_forward_returns:
            _validate_finite_float("blind_forward_return", ret)

        # 2. Verify cryptographic integrity before claiming single-pass lock
        ok, hash_errors = verify_preregistration_manifest(
            manifest,
            expected_checkpoint_sha256=expected_checkpoint_sha256,
            expected_feature_schema_sha256=expected_feature_schema_sha256,
        )
        if not ok:
            raise BlindLockboxError(
                f"Pre-registration integrity verification failed: {', '.join(hash_errors)}"
            )

        # 3. Check in-memory and atomic persistent filesystem single-pass locks
        if manifest.manifest_sha256 in self._consumed_manifests:
            raise BlindLockboxError(
                f"Single-pass lock violation: manifest {manifest.manifest_sha256[:12]} "
                "has already been scored on the blind holdout."
            )
        lock_path = self._acquire_persistent_lock(manifest.manifest_sha256)

        net = compute_net_returns(
            blind_positions, blind_forward_returns, cost_bps=self.primary_cost_bps
        )
        n_trades = count_trades(blind_positions)
        total_net = sum(net)
        mean_bps = (total_net * 1e4 / n_trades) if n_trades > 0 else 0.0
        blind_sr = annualized_sharpe(net, periods_per_year=self.periods_per_year)
        dsr_res = deflated_sharpe_from_returns(
            net,
            num_trials=manifest.num_trials_logged,
            pass_threshold=self.dsr_threshold,
        )
        e_res = sequential_e_values(net, alpha=self.holm_alpha)

        failures: List[str] = []
        if not causality_passed:
            failures.append("FAILED_CAUSALITY_AUDIT")
        if blind_sr <= 0.0 or mean_bps <= 0.0:
            failures.append("FAILED_COST_FLOOR_SURVIVAL")
        if not dsr_res.passed:
            failures.append("FAILED_DSR_GATE")
        if holm_p > self.holm_alpha:
            failures.append("FAILED_HOLM_FWER_GATE")
        if self.require_evalue_rejection and not e_res.rejected_anytime:
            failures.append("FAILED_EVALUE_MARTINGALE_GATE")

        verdict_label = "SURVIVE" if not failures else "TOMBSTONED"
        receipt_payload = {
            "candidate_id": manifest.candidate_id,
            "manifest_sha256": manifest.manifest_sha256,
            "verdict": verdict_label,
            "blind_net_sharpe": round(blind_sr, 8),
            "blind_num_trades": n_trades,
            "failures": failures,
        }
        receipt_sha = sha256_bytes(canonical_json_bytes(receipt_payload))

        verdict = BlindHoldoutVerdict(
            candidate_id=manifest.candidate_id,
            manifest_sha256=manifest.manifest_sha256,
            receipt_sha256=receipt_sha,
            verdict=verdict_label,
            failure_reasons=tuple(failures),
            blind_net_sharpe=blind_sr,
            blind_mean_net_bps_per_trade=mean_bps,
            blind_num_trades=n_trades,
            dsr_probability=dsr_res.dsr_probability,
            holm_adjusted_p=holm_p,
            final_log_e_value=e_res.final_log_e_value,
        )

        self._consumed_manifests[manifest.manifest_sha256] = verdict
        if verdict_label == "TOMBSTONED":
            self._tombstones.append(verdict)

        if lock_path is not None:
            lock_path.write_text(
                json.dumps(verdict.to_dict(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            if verdict_label == "TOMBSTONED" and self.lock_dir is not None:
                ledger_path = self.lock_dir / "tombstone_ledger.jsonl"
                with ledger_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(verdict.to_dict(), sort_keys=True) + "\n")

        return verdict

    @property
    def tombstone_ledger(self) -> Tuple[BlindHoldoutVerdict, ...]:
        """Immutable view of all tombstoned candidates recorded by this lockbox."""
        return tuple(self._tombstones)
