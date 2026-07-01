# Leakage-Safe Walk-Forward Splitter — Spec

Purpose: one splitter that every experiment (symmetry E1, prediction E3, trading
E4) uses, so leakage is impossible by construction, not by vigilance. Leakage is
the #1 killer of this project's credibility — a quant reviewer assumes it until
proven otherwise. This spec makes the proof mechanical.

Pairs with `docs/model_spec.md` (fit protocol per fold) and
`docs/symmetry_metrics.md` (OOS transitions, boundary embargo).

---

## 0. Sources of Leakage (what we defend against)

1. **Look-ahead in features** — feature at `t` uses data > `t` (rolling stat
   centered, future-fill, survivorship, revised macro).
2. **Look-ahead in targets** — target at `t` looks forward `h` days; if train
   includes `t` whose label window overlaps test region → train "saw" test.
3. **Overlapping-sample leakage** — window features (last `L` days) + horizon
   labels (next `h` days) make samples near a split boundary share rows across
   train/test. Classic López de Prado problem.
4. **Preprocessing leakage** — scaler/PCA/encoder fit on all data (incl. test).
5. **Model-selection leakage** — hyperparams / early-stop chosen on test.
6. **Transition-pair straddle** — a LieFlow transition `(z_t, z_{t+Δ})` where `t`
   in train and `t+Δ` in test (Δ-specific, easy to miss).

---

## 1. Time Grid & Sample Definition

- Bars indexed `t = 0..T` (trading days).
- Each **sample** `i` at anchor `t_i` has:
  - feature span `[t_i − L + 1, t_i]` (window length `L`, backward-only),
  - transition span `[t_i, t_i + Δ]` (LieFlow displacement horizon),
  - label span `[t_i + 1, t_i + h]` (forecast horizon `h`; vol/drawdown/transition).
- **Sample footprint** `F_i = [t_i − L + 1, t_i + max(Δ, h)]`. Two samples
  *overlap* iff footprints intersect. Overlap = shared information.

Everything below operates on footprints, not just anchors.

---

## 2. Purge + Embargo (per split boundary)

Given a train block `[a,b]` and a test block `[c,d]`, `c > b`:

- **Purge:** drop every train sample `i` whose footprint `F_i` reaches into the
  test region: remove `i` if `t_i + max(Δ,h) ≥ c − guard`. Removes label/transition
  overlap across the boundary (defends #2, #3, #6).
- **Embargo:** additionally drop test samples immediately after train whose
  features reach back into train, and impose a gap `g` (embargo length) so serial
  correlation doesn't smuggle info:
  ```
  g = max(L, Δ, h) + buffer      # buffer ≥ a few days for autocorr tail
  ```
  First usable test anchor: `t_i − L + 1 ≥ b + g` ⇒ `t_i ≥ b + g + L − 1`.

Result: no train footprint and no test footprint intersect, with a clean gap `g`.
Symmetric embargo also applied on the *far* side if test precedes another train
block (not needed for pure expanding-window, needed for CV variants).

Implement as `purge_embargo(train_idx, test_idx, L, Δ, h, buffer)` returning
filtered index arrays. Unit test asserts empty footprint intersection.

---

## 3. Walk-Forward Protocol (primary evaluation)

**Expanding-window walk-forward** (default; respects nonstationarity + uses all
history):

```
fold f: train [0, b_f]  →  (gap g)  →  test (b_f, b_f + w]
b_{f+1} = b_f + w        # roll forward by test width w
```
- `w` = test width (e.g. 126 or 252 days). ≥ 5 folds over the OOS era.
- **Rolling-window** variant (fixed train length) as ablation → tests whether old
  data helps or hurts (regime drift).
- Report metrics **per fold** + pooled (with block-bootstrap CI across folds).
  Never a single-number Sharpe.

Purge+embargo (§2) applied at each fold's train/test boundary.

---

## 4. Per-Fold Fit Protocol (no preprocessing leakage)

Everything data-dependent is fit on **that fold's train only**, then applied
forward frozen. Order per fold:

1. **Feature scalers / normalizers:** fit on train (expanding-window z-score uses
   only rows ≤ each point; batch scaler fit on train rows only). Apply to test.
2. **Encoder `E` + decoder:** train per §4 of model spec, train rows only.
3. **Generator field `G_φ`, activations `a_ψ`:** train rows only.
4. **Downstream head:** train rows only.
5. **Baselines (PCA/VAE/HMM/HAR):** all fit train-only, same fold.
6. **Extract embeddings + predictions on test rows**, score.

Encoder identifiability across folds: for cross-fold **symmetry stability**
(metrics §4), either (a) freeze a single reference `E` trained on the earliest
train block and reuse (cleanest comparison), or (b) refit `E` per fold + Procrustes-
align latents to reference before comparing subspaces. Document which; default (a)
for stability analysis, per-fold refit for prediction/trading realism. State the
distinction — they answer different questions.

---

## 5. Hyperparameter Selection (no test peeking)

- **Inner validation:** last slice of each fold's train block, purged+embargoed
  from the train fit exactly like the outer split (nested, time-respecting). Select
  `λ`, `m`, early-stop on inner-val `VER_c` / inner-val downstream metric.
- **Final untouched test:** reserve last `N` years (e.g. most recent 2–3, incl. a
  crisis if possible). Touched **once**, after all design frozen. Pre-register the
  primary metric + decision rule (metrics §7) in the repo *before* that run
  (commit hash = evidence).
- Log every trial config → deflated-Sharpe / selection-adjusted reporting. Number
  of configs tried is part of the results section.

---

## 6. Point-in-Time Data Rules

- **Macro (FRED etc.):** use vintage/ALFRED if available; else lag each series by
  its real publication delay (e.g. CPI ≥ 1 month, GDP ≥ 1 quarter). Never use the
  print on its reference date.
- **Index membership / universe:** point-in-time constituents; no survivorship. If
  unavailable, restrict to long-lived liquid instruments + state the bias.
- **Corporate actions:** adjusted series consistent across the sample; verify no
  future adjustment factor bleeds back.
- **Timezone / release timing:** feature at close `t` may only use info available
  at that close; overnight/next-open execution modeled in backtest, not features.

---

## 7. Tests (in `tests/`, must be green in CI)

- `test_footprint_no_overlap` — after purge+embargo, train∩test footprints empty.
- `test_scaler_train_only` — scaler stats unchanged if test rows perturbed.
- `test_no_future_timestamp` — no feature at `t` references index > `t`.
- `test_transition_no_straddle` — no `(z_t,z_{t+Δ})` with `t∈train, t+Δ∈test`.
- `test_label_horizon_purged` — no train label window enters test region.
- `test_embargo_gap` — first test anchor ≥ `b + g + L − 1`.
- `test_walkforward_monotonic` — fold train ends strictly increase, no reuse of
  future in earlier folds.

These tests are the credibility artifact — link them in README. A reviewer who
sees `test_scaler_train_only` + `test_transition_no_straddle` trusts the rest.

---

## 8. Defaults

| param | default | note |
|---|---|---|
| `L` window | 60 | feature lookback |
| `Δ` transition | 5 | matches model spec; sweep {1,5,21} |
| `h` label horizon | 5 / 21 | vol & drawdown heads |
| embargo buffer | 5 | autocorr tail |
| `g` gap | `max(L,Δ,h)+5` | derived |
| `w` test width | 252 | ~1yr per fold |
| folds | ≥5 | over OOS era |
| final holdout | last ~3yr | touched once |
