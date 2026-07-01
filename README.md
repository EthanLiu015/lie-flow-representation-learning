# Latent Market-State Symmetries via Flow Matching

Learning continuous market-regime structure with a LieFlow-style local generator
field, and testing whether it forecasts risk better than standard regime models —
without look-ahead and without fooling ourselves.

> **Thesis.** Financial markets are not expected to possess exact Lie-group
> symmetries. We investigate whether *approximate local symmetries* exist in
> latent market-state geometry, and whether representations derived from these
> learned transformations provide useful information for downstream forecasting.

---

## TL;DR

- Encode market state into a low-dim latent manifold.
- Learn a **position-dependent, low-rank velocity field** (LieFlow-style
  generators) describing how state *flows* between regimes — continuous, not
  discrete boxes.
- **Measure** how much approximate-symmetry structure actually exists (coverage,
  smoothness, temporal stability), each gated against a time-shuffle null.
- Feed the embedding to simple heads forecasting **volatility / drawdown /
  regime-transition**, and to a defensive vol-timed strategy.
- Benchmark honestly vs PCA / VAE / TS2Vec / HMM / HAR-RV / Latent-SDE, net of
  costs, with confidence intervals — including the null outcome.

This is a research probe, not a return-prediction machine. A rigorous null result
is a first-class deliverable.

---

## Why this is different

| Standard regime models | This project |
|---|---|
| Discrete boxes (HMM/K-means) | Continuous flow on a manifold |
| Hand-picked K states | Learned generators, measured dimensionality |
| Assume structure | **Measure** structure vs a shuffle null |
| Predict returns (mostly noise) | Predict risk/regime (actually doable) |
| Single Sharpe number | Walk-forward folds + bootstrap CIs |

The novelty is a **local** (position-dependent) generator field + an honest
**measurement protocol** for whether the symmetry claim holds at all.

---

## Pipeline

```
Raw multi-asset data ─► features (stationary, PIT) ─► market-state s_t
   ─► encoder E ─► latent z_t
   ─► LieFlow field G_φ(z): learn generators + activations a_t
   ─► embedding e_t = [z_t, a_t, flow-features]
   ─► heads: volatility / drawdown / transition
   ─► defensive vol-timed strategy ─► walk-forward backtest + eval
```

---

## Design docs (read these first)

| doc | question it answers |
|---|---|
| [`docs/symmetry_metrics.md`](docs/symmetry_metrics.md) | How do we measure approximate symmetry — and prove it's not noise? |
| [`docs/model_spec.md`](docs/model_spec.md) | What is the model and how is it trained (and how it silently fails)? |
| [`docs/data_splits.md`](docs/data_splits.md) | How do we guarantee no look-ahead / leakage? |

---

## Key result claims (populated as experiments land)

### Does approximate local symmetry exist? (E1)
| representation | VER_c(m*) | m* | SI | STAB | p_emp vs null |
|---|---|---|---|---|---|
| LieFlow (local) | _tbd_ | _tbd_ | _tbd_ | _tbd_ | _tbd_ |
| global-generator | _tbd_ | | | | |
| free-form ODE | _tbd_ | | | | |

### Does the embedding forecast better? (E3)
| embedding | Vol QLIKE ↓ | Drawdown AUC ↑ | Transition AUC ↑ |
|---|---|---|---|
| raw features | _tbd_ | | |
| PCA / VAE / TS2Vec | _tbd_ | | |
| HMM / HAR-RV | _tbd_ | | |
| Latent-SDE | _tbd_ | | |
| **LieFlow** | _tbd_ | | |

### Does it trade better, net of costs? (E4)
| strategy | Sharpe | Sortino | MaxDD | Turnover | net Sharpe (5bps) |
|---|---|---|---|---|---|
| buy & hold | _tbd_ | | | | |
| constant vol-target | _tbd_ | | | | |
| HMM-timed | _tbd_ | | | | |
| **LieFlow-timed** | _tbd_ | | | | |

All numbers with block-bootstrap CIs. Contribution holds **iff** LieFlow beats
*both* the global-generator and free-form-ODE ablations.

---

## Figures (hero images)

- Latent map colored by VIX/regime.
- **Generator vector field** (quiver) on the latent — the discovered symmetries.
- **Crisis trajectory** through latent space (2008 / 2020).
- Epoch×epoch stability heatmap (subspace angles).
- Real-vs-shuffle-null metric distributions.
- Equity curves + rolling exposure vs baselines.

---

## Reproduce

```bash
pip install -e .
python scripts/download_data.py            # PIT-aligned multi-asset
scripts/reproduce_all.sh                    # data → train → eval → figures
pytest tests/                              # leakage + splitter guarantees
```

Leakage tests (`tests/test_scaler_train_only.py`,
`tests/test_transition_no_straddle.py`, …) are part of the evidence — they prove
no future data leaks into training.

---

## Honest limitations

- Paired flow matching learns a **conditional mean drift**; markets are stochastic
  + non-Markov (hence the Latent-SDE baseline).
- ~20yr daily data = few independent regime episodes → weak statistics, reported
  with CIs, not hidden.
- "Local + approximate" is flexible enough to overfit — guarded by the mandatory
  time-shuffle permutation null.
- If LieFlow ties the free-form ODE, the symmetry inductive bias adds nothing —
  and we report exactly that.

## Status

Design phase. See [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) for phased
milestones.
