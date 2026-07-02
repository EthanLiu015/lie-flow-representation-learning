# Handoff — LieFlow Market-State Symmetries

## 1. Project Objective

Research-quality portfolio project (aimed at quant firms + ML recruiters).
**Not** "predict prices with LieFlow." Instead:

> Financial markets are not expected to possess exact Lie-group symmetries. We
> investigate whether **approximate local symmetries** exist in latent
> market-state geometry, and whether representations derived from these learned
> transformations provide useful information for downstream forecasting.

Pipeline: market features → encoder → latent → LieFlow-style **local generator
field** (position-dependent, low-rank velocity via flow matching) → embedding →
risk/regime forecasting heads → defensive vol-timed strategy. Emphasis on honest
measurement (a rigorous null result is a first-class deliverable), leakage-free
evaluation, and beating strong baselines.

## 2. Current State (this session)

Design-first, then a self-verifying implementation. **17 tests pass.** 3 commits
on branch `lieflow-foundation` (off `main`; nothing pushed to remote).

Validated on synthetic ground truth (planted generators), *before* markets:
- **Symmetry metric works**: planted VER_c = 0.97, coverage knee at true m=3,
  block-null z = 33. Random-frame control stays low (~0.5).
- **Model recovers planted generators** (E0): lieflow subspace recovery 0.78,
  held-out VER 0.90; **beats both ablations** (global 0.57, free_ode 0.65). The
  "iff lieflow > global AND free_ode" contribution bar is met.
- **Full pipeline** (E0b): encoder (never sees true latent) yields a latent where
  symmetry survives (VER 0.83, z 11), no collapse (min std 1.02). **Honest
  negative**: regime NOT recoverable from a single latent snapshot (activations
  0.34 vs majority 0.38) → regime lives in *motion*, not *position*.
- **Temporal stability** (E5): STAB = 0.915 (generators recur across 4 epochs).

Real data: **pulled and cached**. yfinance ETF-proxy panel 2004–2024 → 4399 clean
feature rows (2007–2024), 38 features, all finite. Look-ahead assertion passed on
real data.

## 3. Recently Touched Files

Created/modified this session:
- Docs: `README.md`, `docs/symmetry_metrics.md`, `docs/model_spec.md`,
  `docs/data_splits.md`, `docs/PROJECT_PLAN.md`, `handoff.md`
- Config/build: `pyproject.toml`, `.gitignore`, `configs/config.yaml`
- Scripts: `scripts/download_data.py`, `scripts/reproduce_all.sh`
- Source:
  - `src/data/splits.py` (walk-forward + purge/embargo)
  - `src/data/synthetic.py` (planted-generator simulator)
  - `src/data/ingest.py` (yfinance panel + validation)
  - `src/features/scaling.py` (TrainOnlyScaler)
  - `src/features/build.py` (backward-only features + look-ahead assert)
  - `src/eval/symmetry.py` (VER, coverage, block-permutation null, frame_alignment)
  - `src/eval/stability.py` (STAB across epochs)
  - `src/models/device.py`, `encoder.py` (+VICReg), `lieflow.py`
    (3 modes: lieflow/global/free_ode), `pipeline.py` (train_pipeline)
  - package `__init__.py` files under src/*
- Experiments: `experiments/E0_planted_recovery.py`,
  `experiments/E0b_pipeline.py`, `experiments/E5_stability.py`,
  `experiments/E1_real_symmetry.py`
- Tests: `tests/test_splits.py`, `test_scaler.py`, `test_symmetry_planted.py`,
  `test_lieflow_recovers.py`, `test_features_leakage.py`, `test_stability.py`
- Data (gitignored, present locally): `data/processed/prices.parquet`,
  `data/processed/features.parquet`

## 4. Current Blockers / In-Flight Tasks

**Immediate next step: run the first real-market experiment.**
`experiments/E1_real_symmetry.py` is written but **NOT yet run**. It does a
leakage-safe single chronological split (train-only scaler + pipeline), then
reports on held-out test:
- VER_c + block-null z for lieflow (m=2,4,6) vs global(m=4) vs free_ode(m=4),
- flow-speed vs VIX correlation (stress-tracking sanity).

Run: `python -m experiments.E1_real_symmetry` (uses MPS; ~5 min, 5 trainings).
Interpret honestly — a weak/near-null result on real data is an expected and
reportable outcome, not a failure to hide.

No blockers otherwise. Env is set up (torch 2.10 + MPS, yfinance 1.5.1 installed
via `pip install -e '.[data]'`).

Open research threads (not blocking):
- The snapshot→regime negative implies the tradeable signal needs the observed
  *transition* / a short window, not instantaneous z_t. Worth a windowed causal
  head or endpoint-activation diagnostic.
- Perm-null and per-point VER are Python loops — fine now, vectorize before
  scaling up (they dominate runtime).

## 5. Frozen Decisions (do NOT re-litigate)

- **Framing**: approximate *local* (position-dependent) symmetry, measured not
  assumed. Never claim markets have exact symmetries. Null results ship.
- **Generators are position-dependent** `G_φ(z)` and **low-rank** (m ≪ k). The
  factorization `v = G_φ(z)·a` IS the inductive bias.
- **Contribution bar**: lieflow counts only if it beats BOTH `global` (locality)
  AND `free_ode` (symmetry factorization). Both ablations live in `lieflow.py`.
- **Gauge**: generators identifiable only up to GL(m); ALWAYS compare subspaces
  via principal angles (`frame_alignment`), never raw generator vectors.
- **Leakage discipline is non-negotiable**: footprint model + purge/embargo
  (`splits.py`), train-only preprocessing, frozen-reference-encoder for
  cross-epoch stability comparisons, final holdout touched once. The leakage
  tests (`test_transition_no_straddle`, `test_scaler_train_only`,
  `test_features_no_lookahead`) are the credibility artifact — keep them green.
- **Anti-collapse mandatory**: VICReg variance/cov + reconstruction; early-stop on
  **val VER_c**, NOT total loss (reconstruction dominates total loss).
- **Do NOT predict index returns as the primary target.** Primary = volatility /
  drawdown / regime-transition. Trading = defensive vol-timing; the real bar is
  beating plain vol-targeting net of costs, not beating buy-and-hold.
- **Device**: `pick_device` prefers CUDA→MPS→CPU. This machine = Apple MPS.
- **Baselines already speced** (docs): PCA/AE/VAE/TS2Vec/HMM/HAR/GARCH/Latent-SDE.
- **Data**: yfinance ETF proxies (SPY/TLT/GLD/HYG/UUP/^VIX), no survivorship
  handling (stated bias). Real macro/PIT vintages deferred.
- **τ-independent generators** are primary; time-dependent only as an ablation
  (adding τ-dependence to "win" weakens the symmetry claim — forbidden hack).

## Phase status (docs/PROJECT_PLAN.md)
Done/validated on synthetic: 0 (scaffold), 1 (splitter+gate), 5 (LieFlow+pipeline),
6 (symmetry metrics), 9 (stability). Real data ingest (part of 1/2) done.
Pending: baselines (3,4), real-market symmetry (E1, in-flight), prediction (7),
trading (8), write-up (10).

---

## Takeover Prompt (copy into fresh session)

```
You are a senior quant researcher + ML engineer continuing the "LieFlow Market-
State Symmetries" project at:
/Users/ethan/Documents/Duke Year 1/lie-flow-representation-learning

Read handoff.md first, then docs/PROJECT_PLAN.md and the three specs
(docs/symmetry_metrics.md, docs/model_spec.md, docs/data_splits.md). Do not
re-litigate anything under "Frozen Decisions" in handoff.md.

State: branch lieflow-foundation, 17 tests passing, method validated on synthetic
ground truth (planted generators recovered, ablations beaten, STAB 0.915). Real
market data is already pulled and cached at data/processed/{prices,features}.parquet
(4399 rows, 2007-2024, 38 features). Env ready: torch 2.10 + Apple MPS, yfinance
installed.

IMMEDIATE TASK: run `python -m experiments.E1_real_symmetry` (the first real-market
symmetry measurement; written but not yet run; ~5 min on MPS). Report VER_c/null-z
for lieflow(m=2,4,6) vs global vs free_ode, and flow-speed-vs-VIX. Interpret
HONESTLY — a near-null result on real data is expected and fully reportable, not a
failure. Then propose next step (likely: strengthen the real-data eval into proper
walk-forward via src/data/splits.py, or build baselines from PROJECT_PLAN phases
3-4 for comparison).

Constraints: leakage discipline is sacred (train-only fits, purge/embargo, keep
leakage tests green). Primary targets are volatility/drawdown/regime-transition,
never index return. Commit only when asked; branch off main; end commit messages
with the Claude co-author trailer. Caveman comms mode may be active — keep code and
commits in normal English regardless.
```
