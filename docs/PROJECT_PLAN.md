# Project Plan — Phased Milestones

Each phase ships a working artifact. Baselines land *before* LieFlow (discipline:
you must beat your own baselines, and having them first stops self-deception).
Ties to specs: [`model_spec.md`], [`symmetry_metrics.md`], [`data_splits.md`].

Legend: 🎯 deliverable · ✅ done-when.

---

## Phase 0 — Scaffold
Repo skeleton, `pyproject.toml`, Hydra config compose, CI running `pytest`.
🎯 `configs/config.yaml` composes; empty pipeline runs end-to-end on 1 asset.
✅ `pytest` green (even if trivial); one command runs skeleton.

## Phase 1 — Data + leakage-safe splitter
PIT multi-asset ingest, footprint model, purge+embargo, walk-forward folds.
🎯 splitter + the 7 leakage tests (`data_splits.md §7`).
✅ `test_transition_no_straddle`, `test_scaler_train_only` green. **Gate: no later
phase proceeds until these pass.**

## Phase 2 — Features + EDA
Stationary feature pipeline (returns, RV, corr-dispersion, factor loadings),
expanding z-score, stationarity report.
🎯 feature matrix + EDA notebook.
✅ ADF/variance checks logged; no NaN/lookahead; feature docs written.

## Phase 3 — Static-rep baselines + eval harness
PCA, AE, VAE, TS2Vec encoders; vol/drawdown/transition heads; metrics module
(prediction + trading). Shared harness all models plug into.
🎯 baseline prediction + trading tables (README placeholders filled).
✅ metrics + block-bootstrap CIs reproduce across seeds.

## Phase 4 — Econ baselines
HMM (2–4 states), K-means/GMM, HAR-RV, GARCH, constant vol-target strategy.
🎯 regime + vol + trading baselines benchmarked.
✅ HAR-RV QLIKE + HMM regimes reproduce known behavior (sanity vs literature).

## Phase 5 — LieFlow core
Encoder pretrain (`L_rec+L_var`), local generator field `G_φ(z)`, paired CFM loss,
regularizers, collapse guards, causal-head distillation.
🎯 trained model; generator vector-field figure.
✅ `val_VER_c` rises above null during training; `std_z`/`rank_G` healthy (no
collapse); early-stop on `val_VER_c` works.

## Phase 6 — Symmetry measurement (E1/E2)
VER curve, effective-dim PR, smoothness SI, temporal STAB, **permutation null**.
🎯 E1 table + real-vs-null violin + stability heatmap + latent-colored-by-VIX.
✅ decision rule evaluated (`symmetry_metrics.md §7`); result stated even if null.

## Phase 7 — Embedding prediction (E3) + key ablations (E6)
Extract `e_t=[z,a,flow]`, linear/GBM probes vs all baselines. Ablations:
global-generator, **free-form ODE**, Latent-SDE, embedding-block ablation.
🎯 E3 comparison table; ablation bar chart.
🎯 the pivotal answer: does LieFlow beat free-form ODE + global-gen?
✅ Diebold-Mariano / paired tests reported; contribution claim resolved (yes/no).

## Phase 8 — Strategy + backtest (E4)
Vol-timed defensive overlay, costs, turnover, walk-forward, bootstrap CIs.
🎯 tearsheet vs buy-hold / vol-target / HMM-timed, net of costs.
✅ **beats plain vol-targeting net of 5bps** or honestly reported as not.

## Phase 9 — Stability + crisis analysis (E5)
Generator stability across epochs, 2008/2020 OOS, crisis-trajectory hero figure,
Δ∈{1,5,21} sensitivity.
🎯 crisis trajectory + epoch×epoch STAB + horizon-sensitivity figures.
✅ frozen-ref-E vs per-fold-refit both reported.

## Phase 10 — Write-up + final holdout
README results filled, `docs/method`, blog post, `reproduce_all.sh`. **Final
untouched holdout evaluated once**, decision rule pre-registered by commit hash.
🎯 publishable repo + blog post; final-holdout numbers.
✅ full pipeline reproduces from clean clone; limitations section honest.

---

## Critical path / gates
- Phase 1 leakage tests gate everything.
- Phase 3–4 baselines gate Phase 7 claims (can't claim improvement without them).
- Phase 7 free-form-ODE ablation is the make-or-break result — design so a null
  there is still a clean, shippable finding.
- Final holdout touched exactly once (Phase 10), never before.

## Sequencing note
Phases 3–4 (baselines) intentionally precede 5–6 (LieFlow). Resist reordering —
building LieFlow first tempts you to tune against test and skip baselines.
