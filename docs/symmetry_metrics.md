# Approximate Local Symmetry — Metric Spec

Purpose: turn "approximate local symmetry in latent market-state geometry" into
measurable quantities. Every metric here is computed in `src/eval/symmetry.py`
and is a first-class experiment output (E1). Trading is downstream and separate.

---

## 0. Notation & Setup

- Encoder `E`: market state `s_t → z_t ∈ R^k` (latent). **Frozen** whenever
  symmetry metrics are compared across time/permutations (else latent spaces are
  not identifiable — see §6).
- Transition horizon `Δ` (days). Observed latent displacement:
  - Euclidean latent: `d_t = z_{t+Δ} − z_t`.
  - If latent lives on a manifold `M` with metric: `d_t = log_{z_t}(z_{t+Δ})`
    (Riemannian log map, tangent vector at `z_t`). Default: Euclidean.
- Generator field: network `G_φ(z) ∈ R^{k×m}`, columns `G_1(z),…,G_m(z)` are the
  `m` learned generators (local frame) at `z`. `m ≪ k`, small and **fixed**.
- Flow-matching model velocity: `v_θ(z, a) = G_φ(z) a`, `a ∈ R^m` activations.
  Predicted transition = integrate `dz/dτ = G_φ(z) a` over `τ∈[0,1]`.
- Linearized (instantaneous) approximation used for metrics:
  `d_t / Δ ≈ G_φ(z_t) a_t`.

Convention: before any angle/projection, orthonormalize generator columns per
point via QR: `G(z) = Q(z) R(z)`, `Q(z) ∈ R^{k×m}` orthonormal. Use `Q` for
subspaces, raw `G` for reconstruction.

---

## 1. Symmetry Coverage — Variance-Explained Ratio (VER)

Core question: how much of transition motion lives in the `m`-dim generator
subspace vs residual noise.

Best-fit activation per transition (least squares):
```
a_t = argmin_a || d_t/Δ − G(z_t) a ||²  =  G(z_t)^+ (d_t/Δ)
```
`G^+` = Moore–Penrose pseudoinverse. Residual:
```
r_t = d_t/Δ − G(z_t) a_t = (I − Q(z_t)Q(z_t)ᵀ)(d_t/Δ)
```
(projection onto orthogonal complement of the frame).

**VER (uncentered)** — fraction of displacement energy captured:
```
VER = 1 − ( Σ_t ||r_t||² ) / ( Σ_t ||d_t/Δ||² )
```

**VER (centered)** — controls for a constant drift `μ = mean_t(d_t/Δ)`:
```
VER_c = 1 − ( Σ_t ||r_t||² ) / ( Σ_t ||d_t/Δ − μ||² )
```
Report both. `VER` high but `VER_c` low ⇒ generators only captured mean drift, no
regime structure. Want both high.

**Coverage curve `VER(m)`**: sweep `m = 1..k`, plot. Evidence of low-dim symmetry
= sharp knee at small `m` (participation-ratio style). If `VER` rises linearly to
`m=k`, motion is full-rank → **no symmetry, report null**.

Acceptance (pre-registered): claim "approximate low-dim symmetry" only if
`VER_c(m*) ≥ 0.5` at some `m* ≤ 4` **and** exceeds permutation null (§5).

---

## 2. Effective Dimension of Motion (model-free sanity check)

Independent of learned `G`, measure intrinsic dim of local transitions. In each
kNN neighborhood `N(z)` collect displacements, form covariance `C(z)`, eigenvalues
`λ_1≥…≥λ_k`. **Participation ratio**:
```
PR(z) = ( Σ_i λ_i )² / ( Σ_i λ_i² )     ∈ [1, k]
```
Report `median_z PR(z)`. If model-free `PR ≈ m*` and generator VER knee ≈ `m*`,
the learned field matches intrinsic geometry (strong). If `PR ≈ k`, no
low-dim structure exists to discover — kills the thesis regardless of what `G`
fits (overfitting warning).

Also compare subspaces: local displacement-PCA basis `U_pca(z)` (top-m) vs frame
`Q(z)` via §4 principal angles. Small angle ⇒ generators recover the true local
motion subspace, not an arbitrary one.

---

## 3. Spatial Smoothness (is it a *field*, not per-point overfit)

Local symmetry requires `G(z)` slowly varying in `z`. Build kNN graph on `{z_t}`.

**Neighbor frame alignment.** For edge `(i,j)`, alignment via principal angles
(§4): `A(i,j) = (1/m) Σ_l cos θ_l( Q(z_i), Q(z_j) )` ∈ [0,1].

**Smoothness index:**
```
SI = mean_{(i,j)∈kNN} A(i,j)  −  mean_{(i,j)∈random pairs} A(i,j)
```
`SI → 1`: frame smooth (neighbors aligned, distant points not). `SI ≈ 0`: frame
random / overfit — the "symmetry" is noise fit per-point.

**Dirichlet energy (continuous version, optional):**
```
D(G) = (1/|E|) Σ_{(i,j)∈kNN} d_Gr( Q(z_i), Q(z_j) )² / ||z_i − z_j||²
```
`d_Gr` = Grassmann distance (§4). Lower = smoother. Report scale-normalized.

---

## 4. Temporal Stability (principal angles, Grassmann)

Split timeline into `P` disjoint epochs. **Encoder frozen** (§6). Refit generator
field per epoch → `G^{(p)}_φ`. Fields are position-dependent ⇒ must compare **at
the same points**. Fix an evaluation grid `Z_eval` (e.g. K cluster centroids of
pooled latents, or a held-out latent sample).

Principal angles between two orthonormal frames `Q_a, Q_b ∈ R^{k×m}`: singular
values of `Q_aᵀ Q_b` are `cos θ_1 ≥ … ≥ cos θ_m`, `θ_l ∈ [0, π/2]`.

- **Grassmann distance:** `d_Gr(Q_a,Q_b) = sqrt( Σ_l θ_l² )`.
- **Mean alignment:** `align = (1/m) Σ_l cos θ_l ∈ [0,1]`.

Stability across epochs, evaluated on grid:
```
STAB = mean_{z∈Z_eval}  mean_{p<q}  align( Q^{(p)}(z), Q^{(q)}(z) )
```
`STAB → 1`: same generators recur across time = real symmetry. Low: per-period
artifact. Report per-epoch-pair matrix (heatmap) — reveals regime breaks (e.g.
pre/post-2008 subspace rotation is itself a finding).

**Sign/permutation gauge:** generators identifiable only up to `GL(m)` mixing (any
invertible recombination spans same subspace). ⇒ compare **subspaces (angles)**,
never raw generator vectors. Do not report per-generator correlation.

---

## 5. Permutation Null (guard against unfalsifiability)

Flexible position-dependent fields can fit anything. Every metric above must beat
a null that destroys genuine temporal transition structure.

**Null A — full time shuffle.** Randomly permute the pairing: keep `{z_t}` marginal
but pair each `z_t` with a random other `z` for the displacement. Refit `G`,
recompute VER, SI, STAB. Breaks all dynamics.

**Null B — block/stationary bootstrap (preferred).** Preserve autocorrelation:
circular block-permute the transition series with block length ≈ dominant
autocorr scale (e.g. 21d). Prevents fake significance from trivial persistence.

Procedure: `B ≥ 200` permutations → null distribution per metric. Report:
```
z-score = (metric_real − mean(null)) / std(null)
p_emp   = (1 + #{null ≥ real}) / (B + 1)
```
**Hard gate:** report positive symmetry evidence only when `VER_c`, `SI`, `STAB`
each exceed Null B at `p_emp < 0.05`. If real ≈ null → "no approximate symmetry
beyond autocorrelation," which is a clean, publishable negative result.

---

## 6. Identifiability & Pitfalls (enforce in code)

- **Frozen encoder for comparisons.** Refitting `E` per epoch changes the latent
  chart → `z` not comparable → §4 meaningless. Train `E` once on train split;
  only refit `G` across epochs. If `E` must adapt, use Procrustes alignment of
  latents to a reference before comparing (document it).
- **Gauge freedom `GL(m)`.** Only subspaces are identifiable. All comparisons via
  principal angles. Never interpret individual generator directions without a
  fixed gauge (e.g. order by VER contribution + sign convention).
- **`Δ` sensitivity.** Report metrics for `Δ ∈ {1,5,21}`. Symmetry that only
  appears at one horizon is suspect.
- **Rank deficiency.** If `rank(G(z)) < m`, drop to effective rank in `VER`/angles;
  log frequency of deficiency.
- **Manifold metric.** If latent normalized to sphere/other, use log-map for `d_t`
  and Riemannian parallel transport when comparing frames across points; else
  Euclidean approx is fine for small neighborhoods — state assumption.
- **Leakage.** All fits (`E`, `G`) on train only; metrics on OOS transitions.
  Embargo `Δ` around split boundary so no train/test transition straddles it.

---

## 7. Reported Outputs (E1 artifact)

Table per `(representation, Δ)`:
`VER(m*)`, `VER_c(m*)`, `m*` (knee), model-free `PR`, `SI`, `STAB`, and for each:
`z-score` + `p_emp` vs Null B.

Figures:
- `VER(m)` coverage curves (LieFlow vs baselines).
- Generator quiver / frame field on 2D latent (**hero**).
- Epoch×epoch `STAB` heatmap.
- Null vs real metric distributions (violin).

Decision rule (pre-registered before touching test set): thesis "approximate local
symmetry exists" is SUPPORTED iff low `m*`, `VER_c ≥ 0.5`, `SI > 0`, `STAB` high,
all `p_emp < 0.05`. Otherwise report NULL — still ship it.
