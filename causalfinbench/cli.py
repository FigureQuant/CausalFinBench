"""Command-line interface for the CausalFinBench open-source referee harness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from .lockbox import (
    create_preregistration_manifest,
    load_manifest,
    save_manifest,
    verify_preregistration_manifest,
)
from .multiple_testing import deflated_sharpe_ratio
from .synthetic import run_synthetic_verification_suite


class _UniqueStoreAction(argparse.Action):
    """Store action that rejects duplicate occurrences of the same CLI flag."""

    def __call__(self, parser, namespace, values, option_string=None):
        seen = getattr(namespace, "_seen_dests", None)
        if seen is None:
            seen = set()
            setattr(namespace, "_seen_dests", seen)
        if self.dest in seen:
            flag = option_string or self.dest
            parser.error(f"Duplicate argument not allowed: {flag}")
        seen.add(self.dest)
        setattr(namespace, self.dest, values)


class _UniqueStoreTrueAction(argparse.Action):
    """Store-true action that rejects duplicate occurrences of the same boolean flag."""

    def __init__(self, option_strings, dest, default=False, required=False, help=None):
        super().__init__(
            option_strings=option_strings,
            dest=dest,
            nargs=0,
            const=True,
            default=default,
            required=required,
            help=help,
        )

    def __call__(self, parser, namespace, values, option_string=None):
        seen = getattr(namespace, "_seen_dests", None)
        if seen is None:
            seen = set()
            setattr(namespace, "_seen_dests", seen)
        if self.dest in seen:
            flag = option_string or self.dest
            parser.error(f"Duplicate argument not allowed: {flag}")
        seen.add(self.dest)
        setattr(namespace, self.dest, True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="causalfinbench",
        description="CausalFinBench: Zero-Leakage Prequential Evaluation Referee CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. demo
    p_demo = sub.add_parser(
        "demo",
        help="Run the deterministic 4-pillar synthetic verification suite.",
    )
    p_demo.add_argument("--seed", type=int, default=20261225, action=_UniqueStoreAction)
    p_demo.add_argument("--cost-bps", type=float, default=3.0, action=_UniqueStoreAction)
    p_demo.add_argument("--null-trials", type=int, default=24, action=_UniqueStoreAction)
    p_demo.add_argument("--json", action=_UniqueStoreTrueAction, dest="as_json")

    # 2. dsr
    p_dsr = sub.add_parser(
        "dsr",
        help="Compute the Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).",
    )
    p_dsr.add_argument(
        "--sharpe", type=float, required=True, action=_UniqueStoreAction, help="Per-period Sharpe ratio"
    )
    p_dsr.add_argument(
        "--trials", type=int, required=True, action=_UniqueStoreAction, help="Total logged N_trials"
    )
    p_dsr.add_argument(
        "--n", type=int, required=True, action=_UniqueStoreAction, help="Sample size T"
    )
    p_dsr.add_argument(
        "--skew", type=float, default=0.0, action=_UniqueStoreAction, help="Sample skewness"
    )
    p_dsr.add_argument(
        "--kurtosis",
        type=float,
        default=3.0,
        action=_UniqueStoreAction,
        help="Raw kurtosis (normal=3)",
    )
    p_dsr.add_argument("--threshold", type=float, default=0.95, action=_UniqueStoreAction)

    # 3. prereg-create
    p_pc = sub.add_parser(
        "prereg-create",
        help="Create a SHA-256 sealed PRE_REGISTRATION.json manifest.",
    )
    p_pc.add_argument("--candidate-id", required=True, action=_UniqueStoreAction)
    p_pc.add_argument("--model-family", required=True, action=_UniqueStoreAction)
    p_pc.add_argument("--calibration", default="Cal-Frozen", action=_UniqueStoreAction)
    p_pc.add_argument("--code-commit", required=True, action=_UniqueStoreAction)
    p_pc.add_argument("--checkpoint-sha", required=True, action=_UniqueStoreAction)
    p_pc.add_argument("--feature-schema-sha", required=True, action=_UniqueStoreAction)
    p_pc.add_argument("--threshold-tau", type=float, required=True, action=_UniqueStoreAction)
    p_pc.add_argument("--trials", type=int, default=1, action=_UniqueStoreAction)
    p_pc.add_argument("--output", type=Path, required=True, action=_UniqueStoreAction)

    # 4. prereg-verify
    p_pv = sub.add_parser(
        "prereg-verify",
        help="Verify cryptographic integrity of a PRE_REGISTRATION.json manifest.",
    )
    p_pv.add_argument("manifest_path", type=Path)
    p_pv.add_argument("--expected-checkpoint-sha", default=None, action=_UniqueStoreAction)
    p_pv.add_argument("--expected-feature-schema-sha", default=None, action=_UniqueStoreAction)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        report = run_synthetic_verification_suite(
            seed=args.seed,
            primary_cost_bps=args.cost_bps,
            n_null_trials=args.null_trials,
        )
        if args.as_json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            p1 = report["pillar1_causality_audit"]
            p4 = report["pillar4_blind_lockbox"]
            print(f"CausalFinBench Synthetic Verification (seed={args.seed})")
            for reg, info in p1.items():
                status = "PASS" if info["passed"] else "FAIL/QUARANTINED"
                print(
                    f"  [Pillar 1] {reg:14s}: {status:16s} "
                    f"(max_delta_trades={info['max_delta_trades']}, "
                    f"max_ret_diff={info['max_abs_return_diff']:.2e})"
                )
            print(
                f"  [Pillar 4] PlantedEdge verdict: {p4['planted_verdict']['verdict']} "
                f"(blind_sharpe={p4['planted_verdict']['blind_net_sharpe']:.2f}, "
                f"DSR={p4['planted_verdict']['dsr_probability']:.4f})"
            )
            print(
                f"  [Pillar 4] BestNull    verdict: {p4['best_null_verdict']['verdict']} "
                f"(blind_sharpe={p4['best_null_verdict']['blind_net_sharpe']:.2f}, "
                f"DSR={p4['best_null_verdict']['dsr_probability']:.4f})"
            )
        return 0

    if args.command == "dsr":
        res = deflated_sharpe_ratio(
            observed_sharpe=args.sharpe,
            num_trials=args.trials,
            sample_size=args.n,
            skewness=args.skew,
            kurtosis=args.kurtosis,
            pass_threshold=args.threshold,
        )
        print(json.dumps(res.to_dict(), indent=2, sort_keys=True))
        return 0 if res.passed else 1

    if args.command == "prereg-create":
        manifest = create_preregistration_manifest(
            candidate_id=args.candidate_id,
            model_family=args.model_family,
            calibration_regime=args.calibration,
            code_commit_sha=args.code_commit,
            checkpoint_sha256=args.checkpoint_sha,
            feature_schema_sha256=args.feature_schema_sha,
            frozen_thresholds={"tau": args.threshold_tau},
            num_trials_logged=args.trials,
        )
        save_manifest(manifest, args.output)
        print(json.dumps({"saved": str(args.output), "manifest_sha256": manifest.manifest_sha256}))
        return 0

    if args.command == "prereg-verify":
        manifest = load_manifest(args.manifest_path)
        ok, errors = verify_preregistration_manifest(
            manifest,
            expected_checkpoint_sha256=args.expected_checkpoint_sha,
            expected_feature_schema_sha256=args.expected_feature_schema_sha,
        )
        print(
            json.dumps(
                {
                    "valid": ok,
                    "errors": errors,
                    "manifest_sha256": manifest.manifest_sha256,
                }
            )
        )
        return 0 if ok else 2

    return 1
