# Local Generator Field + Flow-Matching — Model Spec

Defines the model that produces `E` (encoder), `G_φ(z)` (local generator field),
and the training objective. Pairs with `docs/symmetry_metrics.md` (that doc
consumes `z_t`, `G_φ`, activations `a_t`). Design goal: a **position-dependent,
low-rank velocity field** on the latent manifold whose shared basis = discovered
approximate-local-symmetry generators.

---

## 0. Objects

- Encoder `E_η : s_t → z_t ∈ R^k`. (TCN/MLP over feature window; §5 rep choice.)
- Decoder `D_ξ : z_t → ŝ_t` (reconstruction anchor; see §3 collapse guard).
- Generator field `G_φ : z → R^{k×m}`, columns = `m` generators at `z`. `m ≪ k`,
  small + fixed (default `m∈{2,3,4}`, `k∈{8,16,32}`).
- Activation net `a_ψ`: gives how much of each generator explains a transition.
  Two variants (ablate):
  - **Endpoint:** `a_ψ(z_t, z_{t+Δ}) ∈ R^m` (knows both ends — for training).
  - **Causal:** `a_ψ(z_t) ∈ R^m` (only present state — required for forecasting;
    the tradeable one). Train causal head to match endpoint head (distillation).

Velocity model (the constraint that encodes the symmetry prior):
```
v_θ(z, a) = G_φ(z) · a          # velocity lives in m-dim span of local frame
```
This factorization **is** the inductive bias. Free-form `v_θ(z)` (no `G·a` split)
= the neural-ODE ablation that isolates whether the symmetry structure helps.

---

## 1. Flow-Matching Objective (conditional, transition-coupled)

Coupling = empirical transition pairs `(z_t, z_{t+Δ})`. This is *paired* CFM
(the coupling is given by data, not random OT) — cheaper + directly meaningful.

Linear interpolant path between endpoints:
```
z(τ) = (1−τ) z_t + τ z_{t+Δ},     τ ~ U[0,1]
target velocity  u* = z_{t+Δ} − z_t        # constant along linear path
```
(If latent on manifold: geodesic interpolant + `u* = log_{z_t}(z_{t+Δ})` parallel-
transported; default Euclidean.)

Flow-matching loss — model velocity along the path must match displacement, **but
constrained to the generator span**:
```
a_t = a_ψ(z_t, z_{t+Δ})
L_fm = E_{t,τ} || G_φ(z(τ)) a_t − u* ||²
```
Note `G` evaluated at the *interpolated* point `z(τ)` (field must explain motion
all along the path, not just endpoints) → this is what forces spatial coherence,
not just endpoint fit. Amplitude `a_t` held fixed along path (transformation
identity constant; only position in the flow changes).

Optional **time-dependent generators** `G_φ(z, τ)`: more flexible but weakens the
"symmetry" claim (a symmetry generator shouldn't need explicit `τ`). Keep
`τ`-independent as primary; `τ`-dependent as ablation only.

---

## 2. Regularizers (shape the field toward *symmetry*, not arbitrary flow)

Total loss:
```
L = L_fm + λ_rec L_rec + λ_orth L_orth + λ_smooth L_smooth
      + λ_sparse L_sparse + λ_causal L_causal
```

- `L_rec = E ||D_ξ(E_η(s_t)) − s_t||²` — reconstruction anchor. **Prevents latent
  collapse** (see §3). Mandatory.
- `L_orth = E_z || G_φ(z)ᵀ G_φ(z) − I_m ||_F²` — keep generators near-orthonormal
  per point. Improves conditioning + identifiability (still `O(m)` gauge, handled
  by subspace-only metrics). Alternatively normalize columns and penalize only
  off-diagonal Gram.
- `L_smooth = E_{z, z'∈N(z)} d_Gr(Q(z), Q(z'))² / ||z−z'||²` — Dirichlet energy on
  the frame field (same quantity as smoothness metric §3 of metrics doc). Directly
  optimizes for the "local" in local-symmetry. kNN graph in-batch.
- `L_sparse = E ||a_t||_1` — encourage few generators active per transition →
  disentangled modes (one axis = vol expansion, another = rotation), better
  interpretability + the coverage knee. Tune carefully; too high kills VER.
- `L_causal = E ||a_ψ(z_t) − stopgrad a_ψ(z_t, z_{t+Δ})||²` — distill causal head
  from endpoint head so forecasting head reproduces the identified transformation
  from present state only.

Report the objective as a table of `λ` with the ablation sweep. `λ_smooth` and
`λ_orth` are the two that most define "is this a symmetry or just a flexible ODE."

---

## 3. Collapse & Degeneracy Guards (the ways this silently fails)

- **Encoder collapse** (`z_t ≈ const` → `u*≈0` → `L_fm→0` trivially). Guard:
  `L_rec` + a **variance/covariance term** (VICReg-style):
  `L_var = Σ_j max(0, γ − std(z_j))` and off-diagonal covariance penalty. Forces
  informative, non-degenerate latent. Monitor `std(z)` per dim in logs.
- **Generator collapse** (all `G_i` align → effective rank < m). Guard: `L_orth`
  + log per-batch `rank(G(z))` and singular-value spread.
- **Amplitude absorbing everything** (`a` huge, `G` arbitrary direction). Guard:
  orthonormal `G` bounds column norm; optionally bound `||a||`.
- **Shortcut via reconstruction only** (`z` encodes identity, flow ignored). Guard:
  monitor `L_fm` actually decreasing + VER on val rising; if VER≈null, model
  learned nothing dynamical regardless of low total loss.

Log every epoch: `L_fm`, `VER_c(val)`, `std(z)`, `rank(G)`, generator subspace
angle vs previous epoch (training-time stability).

---

## 4. Training Schedule

1. **Pretrain encoder+decoder** on `L_rec + L_var` only (a few epochs) → stable
   informative latent chart. Optionally freeze `E` here for cleanest
   identifiability (matches metrics §6 "frozen encoder"). Two modes:
   - **Frozen-E (primary):** clean identifiability, comparable across epochs.
   - **Joint (ablation):** train `E` with flow loss; richer latent but must
     Procrustes-align for cross-epoch metrics.
2. **Fit `G_φ, a_ψ`** with full `L` (encoder frozen or low-LR).
3. **Distill causal head** (`L_causal`) — can be joint or a final phase.
4. Early stop on **val `VER_c`** (not total loss — total loss dominated by
   reconstruction).

All fits train-split only. Walk-forward: refit per fold (see splitter spec).

---

## 5. Embedding Extraction (what feeds downstream heads)

Given trained `E, G_φ, a_ψ` and present state `s_t → z_t`:
- **Static:** `z_t`.
- **Activations (causal):** `a_t = a_ψ(z_t)` — motion decomposition, the novel
  coordinate.
- **Integrated flow features:** solve `dz/dτ = G_φ(z) a_t`, `τ∈[0,1]`, `z(0)=z_t`
  (RK4 or `torchdiffeq`) → predicted `ẑ_{t+Δ}`. Derived:
  - drift magnitude `||ẑ_{t+Δ} − z_t||`,
  - **local divergence** `∇·(G_φ(z)a_t)` (trace of Jacobian; autodiff) — state-
    space expansion = instability proxy, standalone risk signal,
  - distance to nearest field fixed point (`G_φ(z)a=0`) if computed.
- Final embedding `e_t = concat[z_t, a_t, flow-features]`. Ablate each block.

Downstream heads (vol/drawdown/transition) consume `e_t`; kept simple
(linear / GBM) so gains attribute to representation.

---

## 6. Baselines Sharing This Harness (drop-in swaps for `E`+`G`)

Same `L_fm` eval + same downstream, swap the model:
- **Global generators:** `G_φ(z) ≡ G` constant → tests whether *locality* matters.
- **Free-form neural ODE:** `v_θ(z)` unconstrained (no `G·a`) → tests whether the
  low-rank symmetry factorization matters. **Key baseline.**
- **Latent SDE:** add diffusion term → tests whether stochasticity beats
  deterministic flow. Possibly the real winner; keep honest.
- **VAE / AE / PCA / TS2Vec:** static-rep baselines, no dynamics (metrics doc §7).

Contribution claim is precise: LieFlow-style wins **iff** it beats *both* global-
generator and free-form-ODE ablations on downstream + shows higher `STAB`/`SI`.

---

## 7. Hyperparameters (starting grid)

| name | default | sweep |
|---|---|---|
| `k` latent dim | 16 | {8,16,32} |
| `m` generators | 3 | {2,3,4,6} |
| `Δ` horizon | 5 | {1,5,21} |
| `λ_rec` | 1.0 | {0.3,1,3} |
| `λ_orth` | 0.1 | {0,0.1,1} |
| `λ_smooth` | 0.1 | {0,0.05,0.1,0.5} |
| `λ_sparse` | 0.01 | {0,0.01,0.1} |
| `λ_causal` | 1.0 | {0.3,1,3} |
| encoder | TCN | {MLP,TCN} |
| E mode | frozen | {frozen,joint} |

Report seeds ≥5, CIs on all downstream metrics. `m` and `E mode` are the two
knobs most likely to change conclusions — sweep them fully.

---

## 8. Open Risks (state in README)

- Paired-CFM learns **conditional mean drift**; market next-state is stochastic +
  non-Markov. Latent SDE ablation directly addresses; don't oversell determinism.
- `τ`-independent orthonormal local frame is a strong prior — if it *underfits*
  vs free-form ODE, that's evidence markets lack the symmetry structure (report,
  don't hack around with `τ`-dependence until it "wins").
- Frozen-E identifiability vs joint-E expressiveness is a genuine tradeoff, not a
  bug — report both, they answer different questions.
