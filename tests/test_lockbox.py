"""Tests for Pillar 4: SHA-256 Pre-Registration & Single-Pass Blind Lockbox."""

import dataclasses
import random

import pytest

from causalfinbench import (
    BlindLockbox,
    BlindLockboxError,
    create_preregistration_manifest,
    load_manifest,
    save_manifest,
    sha256_bytes,
    verify_preregistration_manifest,
)


def _make_manifest(candidate_id: str = "LightGBM-CalFrozen"):
    return create_preregistration_manifest(
        candidate_id=candidate_id,
        model_family="LightGBM",
        calibration_regime="Cal-Frozen",
        code_commit_sha="a" * 40,
        checkpoint_sha256=sha256_bytes(b"checkpoint-weights-v1"),
        feature_schema_sha256=sha256_bytes(b"feature-schema-v1"),
        frozen_thresholds={"tau": 0.00065},
        num_trials_logged=12,
        created_utc="2026-12-25T00:00:00Z",
    )


def test_manifest_roundtrip_and_tamper_detection(tmp_path):
    m = _make_manifest()
    ok, errs = verify_preregistration_manifest(m)
    assert ok is True and errs == []

    path = tmp_path / "PRE_REGISTRATION.json"
    save_manifest(m, path)
    loaded = load_manifest(path)
    assert loaded == m

    # Tampering frozen threshold invalidates SHA-256 seal
    tampered = dataclasses.replace(loaded, frozen_thresholds={"tau": 0.00010})
    ok_t, errs_t = verify_preregistration_manifest(tampered)
    assert ok_t is False
    assert "MANIFEST_HASH_MISMATCH" in errs_t

    # Checkpoint mismatch detected
    ok_c, errs_c = verify_preregistration_manifest(
        loaded, expected_checkpoint_sha256=sha256_bytes(b"different-weights")
    )
    assert ok_c is False
    assert "CHECKPOINT_HASH_MISMATCH" in errs_c


def test_blind_lockbox_enforces_single_pass_and_tombstoning():
    rng = random.Random(2026)
    n = 400
    pos_good = [1 if i % 3 != 0 else 0 for i in range(n)]
    rets_good = [0.0009 * p + rng.gauss(0.0, 0.0012) for p in pos_good]

    lockbox = BlindLockbox(primary_cost_bps=3.0, dsr_threshold=0.95, holm_alpha=0.05)
    m_good = _make_manifest("Candidate-Strong")

    v1 = lockbox.score_once(
        m_good, pos_good, rets_good, causality_passed=True, holm_adjusted_p=0.005
    )
    assert v1.verdict == "SURVIVE"
    assert v1.failure_reasons == ()
    assert len(lockbox.tombstone_ledger) == 0

    # Second pass on the exact same manifest MUST raise BlindLockboxError
    with pytest.raises(BlindLockboxError, match="Single-pass lock violation"):
        lockbox.score_once(
            m_good, pos_good, rets_good, causality_passed=True, holm_adjusted_p=0.005
        )

    # Candidate that fails causality or noise test MUST be TOMBSTONED
    m_bad = _make_manifest("Candidate-Leaky")
    rets_noise = [rng.gauss(0.0, 0.002) for _ in range(n)]
    v_bad = lockbox.score_once(
        m_bad, pos_good, rets_noise, causality_passed=False, holm_adjusted_p=0.40
    )
    assert v_bad.verdict == "TOMBSTONED"
    assert "FAILED_CAUSALITY_AUDIT" in v_bad.failure_reasons
    assert "FAILED_HOLM_FWER_GATE" in v_bad.failure_reasons
    assert len(lockbox.tombstone_ledger) == 1


@pytest.mark.parametrize("bad_p", [-0.01, -1e-9, 1.01, float("nan"), float("inf"), float("-inf")])
def test_blind_lockbox_rejects_invalid_holm_p_values(bad_p):
    rng = random.Random(7)
    pos = [1, 0, -1, 1, 0, -1, 1, 0]
    rets = [rng.gauss(0.0, 0.001) for _ in pos]
    lockbox = BlindLockbox()
    m = _make_manifest("Candidate-BadP")
    with pytest.raises(ValueError, match="holm_adjusted_p"):
        lockbox.score_once(m, pos, rets, causality_passed=True, holm_adjusted_p=bad_p)


def test_blind_lockbox_rejects_non_finite_returns():
    pos = [1, 0, -1, 1, 0, -1]
    rets = [0.001, float("nan"), -0.001, 0.002, 0.0, 0.001]
    lockbox = BlindLockbox()
    m = _make_manifest("Candidate-NaNRet")
    with pytest.raises(ValueError, match="finite"):
        lockbox.score_once(m, pos, rets, causality_passed=True, holm_adjusted_p=0.01)


def test_blind_lockbox_persistent_atomic_file_lock_blocks_new_instance(tmp_path):
    lock_dir = tmp_path / "blind_locks"
    rng = random.Random(2026)
    n = 200
    pos = [1 if i % 2 == 0 else 0 for i in range(n)]
    rets = [rng.gauss(0.0, 0.002) for _ in range(n)]

    m = _make_manifest("Candidate-Persistent")
    lb1 = BlindLockbox(primary_cost_bps=3.0, lock_dir=lock_dir)
    v1 = lb1.score_once(m, pos, rets, causality_passed=True, holm_adjusted_p=0.50)
    assert v1.verdict == "TOMBSTONED"
    assert (lock_dir / f"{m.manifest_sha256}.lock.json").exists()
    assert (lock_dir / "tombstone_ledger.jsonl").exists()

    # A brand-new BlindLockbox instance pointing to the same lock_dir MUST refuse re-scoring
    lb2 = BlindLockbox(primary_cost_bps=3.0, lock_dir=lock_dir)
    with pytest.raises(BlindLockboxError, match="persistent lock"):
        lb2.score_once(m, pos, rets, causality_passed=True, holm_adjusted_p=0.01)
