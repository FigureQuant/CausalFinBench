# CausalFinBench

**A Zero-Leakage Prequential Evaluation Referee Harness for High-Frequency Financial Machine Learning**

- **Author**: Figure Zhuang
- **Affiliation**: FigureQuant Autonomous Financial Model Lab (Independent Research Lab)
- **Paper (SSRN)**: [CausalFinBench: A Zero-Leakage Prequential Evaluation Benchmark for High-Frequency Financial Machine Learning](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7865520) (Abstract ID: `7865520`)
- **Repository**: `https://github.com/FigureQuant/CausalFinBench`
- **License**: MIT

## Overview

`causalfinbench` is a lightweight, zero-dependency, pure-Python referee harness implementing the four auditable anti-overfitting and zero-leakage gates introduced in *CausalFinBench: A Zero-Leakage Prequential Evaluation Benchmark for High-Frequency Financial Machine Learning*:

1. **Pillar 1 — Bit-Exact Causal Perturbation Invariance Test ($\mathcal{T}_{\text{causal}}$)** (`causalfinbench.causality`): Certifies exact zero future-information flow ($\Delta N_{\text{trades}} = 0$ and $\max_{t < t_0} |r_t^{\text{net}}(\tilde{X}) - r_t^{\text{net}}(X)| = 0$) across multi-cutoff adversarial future shocks, and compares four causal threshold calibrators (`Cal-Frozen`, `Cal-Rolling`, `Cal-CostFloor`, `Cal-RawSign`) against a quarantined diagnostic comparator (`Diag-ExPost`).
2. **Pillar 2 — Purged & Embargoed Prequential Evaluation** (`causalfinbench.prequential`): Enforces chronological walk-forward splits with explicit label-horizon purge gap $h$ and embargo buffer $e$, evaluating net execution returns $r_t^{\text{net}}(c) = a_t r_{t,t+h} - c|a_t - a_{t-1}|$ across tiered one-way transaction costs (1, 3, 5, and 10 bps) with Politis–Romano stationary bootstrap confidence intervals.
3. **Pillar 3 — Multiple-Testing & Anytime-Valid Sequential Control** (`causalfinbench.multiple_testing`): Implements the Deflated Sharpe Ratio (DSR), Holm–Bonferroni step-down FWER control ($\alpha = 0.05$) with stationary bootstrap $p$-values, and predictable test-martingale sequential e-values ($E_t$).
4. **Pillar 4 — SHA-256 Cryptographic Pre-Registration & Single-Pass Blind Lockbox** (`causalfinbench.lockbox`): Generates and verifies canonical `PRE_REGISTRATION.json` manifests, enforces strictly single-pass blind holdout scoring, and maintains an append-only tombstoning ledger for failed candidates.

## Quickstart

Requires Python 3.9+ with zero runtime dependencies.

```bash
# Run the deterministic 4-pillar synthetic verification suite
python3 -m causalfinbench demo --seed 20261225

# Output full machine-readable JSON audit report
python3 -m causalfinbench demo --seed 20261225 --json

# Compute Deflated Sharpe Ratio from the CLI
python3 -m causalfinbench dsr --sharpe 0.12 --trials 25 --n 1000

# Run the full unit test suite (31 tests)
python3 -m pytest
```

## Python API Example

```python
from causalfinbench import (
    calibrate_frozen,
    causal_perturbation_audit,
    compute_net_returns,
    deflated_sharpe_from_returns,
    holm_bonferroni,
    sequential_e_values,
)

def causal_pipeline(scores, forward_returns):
    positions, _ = calibrate_frozen(scores, prior_fold_scores, quantile=0.75)
    net = compute_net_returns(positions, forward_returns, cost_bps=3.0)
    return positions, net

audit = causal_perturbation_audit(
    scores, forward_returns, causal_pipeline, regime_name="Cal-Frozen"
)
assert audit.passed and audit.max_delta_trades == 0
```

## Scope & Release Hygiene

`causalfinbench` strictly provides open evaluation methodology, causal invariance unit tests, statistical deflation routines, and cryptographic blind-holdout verification (supporting both in-memory single-pass locks for unit tests and persistent `O_CREAT | O_EXCL` filesystem atomic locks via `BlindLockbox(lock_dir=...)` for production blind evaluations). It contains no proprietary trading strategies, private datasets, execution venue connectors, local environment paths, or internal pre-release audit logs.

## Citation

```bibtex
@article{zhuang2026causalfinbench,
  title   = {CausalFinBench: A Zero-Leakage Prequential Evaluation Benchmark for High-Frequency Financial Machine Learning},
  author  = {Zhuang, Figure},
  year    = {2026},
  note    = {FigureQuant Autonomous Financial Model Lab Working Paper, SSRN Abstract ID 7865520},
  url     = {https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7865520}
}
```
