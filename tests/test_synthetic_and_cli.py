"""Tests for end-to-end synthetic verification suite and CLI entrypoints."""

import json

from causalfinbench import run_synthetic_verification_suite
from causalfinbench.cli import main


def test_synthetic_verification_suite_end_to_end():
    report = run_synthetic_verification_suite(seed=20261225)

    p1 = report["pillar1_causality_audit"]
    assert p1["Cal-Frozen"]["passed"] is True
    assert p1["Cal-Rolling"]["passed"] is True
    assert p1["Cal-CostFloor"]["passed"] is True
    assert p1["Cal-RawSign"]["passed"] is True
    assert p1["Diag-ExPost"]["passed"] is False
    assert p1["Diag-ExPost"]["max_delta_trades"] > 0

    p2 = report["pillar2_prequential"]
    assert p2["no_overlap_verified"] is True
    assert set(p2["cost_grid"].keys()) == {"1bps", "3bps", "5bps", "10bps"}

    p4 = report["pillar4_blind_lockbox"]
    assert p4["planted_verdict"]["verdict"] == "SURVIVE"
    assert p4["best_null_verdict"]["verdict"] == "TOMBSTONED"
    assert p4["tombstone_count"] == 1


def test_cli_demo_dsr_and_prereg(tmp_path, capsys):
    rc = main(["demo", "--seed", "20261225", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["pillar1_causality_audit"]["Cal-Frozen"]["passed"] is True

    rc_dsr = main(["dsr", "--sharpe", "0.18", "--trials", "12", "--n", "1000"])
    assert rc_dsr == 0
    dsr_out = json.loads(capsys.readouterr().out)
    assert dsr_out["passed"] is True

    manifest_file = tmp_path / "PRE_REGISTRATION.json"
    rc_create = main(
        [
            "prereg-create",
            "--candidate-id",
            "LightGBM-v1",
            "--model-family",
            "LightGBM",
            "--code-commit",
            "b" * 40,
            "--checkpoint-sha",
            "c" * 64,
            "--feature-schema-sha",
            "d" * 64,
            "--threshold-tau",
            "0.0005",
            "--trials",
            "12",
            "--output",
            str(manifest_file),
        ]
    )
    assert rc_create == 0
    _ = capsys.readouterr()

    rc_verify = main(["prereg-verify", str(manifest_file)])
    assert rc_verify == 0
    verify_out = json.loads(capsys.readouterr().out)
    assert verify_out["valid"] is True


def test_cli_rejects_duplicate_arguments(capsys):
    import pytest

    with pytest.raises(SystemExit) as exc1:
        main(["dsr", "--sharpe", "0.18", "--trials", "25", "--trials", "1", "--n", "1000"])
    assert exc1.value.code == 2
    assert "Duplicate argument not allowed: --trials" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc2:
        main(["demo", "--seed", "1", "--seed", "2"])
    assert exc2.value.code == 2
    assert "Duplicate argument not allowed: --seed" in capsys.readouterr().err
