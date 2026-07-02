"""E1 (real data) - approximate local symmetry in market-state geometry.

WALK-FORWARD evaluation (promoted from the earlier single 70/30 split). Folds
come from src.data.splits.WalkForwardSplitter, so purge + embargo make leakage
impossible by construction. Per fold everything is fit train-only (scaler,
encoder, flow); metrics are on the held-out test block. Reporting the spread
across folds tells us whether the thin lieflow>null / lieflow>global edge is
stable or a single-split artifact.

Questions (now asked per fold, then aggregated):
  1. Does a low-rank flow explain held-out transitions beyond a block-shuffle
     null? (VER_c, z)
  2. Does local symmetry beat the global + free-form-ODE ablations, in every
     fold?
  3. Does flow speed track VIX (transitions accelerate in stress)?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.data.splits import SampleGeometry, WalkForwardSplitter
from src.eval.symmetry import permutation_null, variance_explained
from src.features.scaling import TrainOnlyScaler
from src.models.pipeline import train_pipeline

K, DELTA, L, H_LABEL = 16, 5, 63, 1  # L=63 = longest backward feature window
N_FOLDS, TEST_WIDTH, EMBARGO = 4, 252, 5
N_PERM = 200
MODES = [("free_ode", 4), ("global", 4), ("lieflow", 2), ("lieflow", 4),
         ("lieflow", 6)]


def load():
    feats = pd.read_parquet("data/processed/features.parquet")
    prices = pd.read_parquet("data/processed/prices.parquet")
    vix = prices["VIX"].reindex(feats.index)
    return feats, vix


def eval_mode(bundle, Z, te, mode, m):
    """VER_c on the test anchors; block-null z (None for free_ode). Also flow
    speed on test for lieflow m=4."""
    Z0 = Z[te]
    D = Z[te + DELTA] - Z[te]  # displacement over the transition horizon

    if mode == "free_ode":
        zt = torch.tensor(Z0, device=bundle.device)
        with torch.no_grad():
            v = bundle.field.velocity(zt, None).cpu().numpy()
        vn = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
        proj = (D * vn).sum(1, keepdims=True) * vn
        ver = 1 - np.sum((D - proj) ** 2) / np.sum((D - D.mean(0)) ** 2)
        return float(ver), None, None

    G = bundle.frames(Z0)  # (T,k,m) — one batched model call
    _, ver = variance_explained(Z0, D, G)
    rep = permutation_null(Z0, D, G, n_perm=N_PERM, seed=1)

    speed = None
    if mode == "lieflow" and m == 4:
        zt = torch.tensor(Z0, device=bundle.device)
        a = bundle.field.act_causal(zt)
        with torch.no_grad():
            speed = torch.linalg.norm(
                bundle.field.velocity(zt, a), dim=1
            ).cpu().numpy()
    return float(ver), rep.z_score, speed


def main() -> None:
    feats, vix = load()
    X = feats.values.astype(np.float32)
    n = len(X)
    vix_arr = vix.values

    geom = SampleGeometry(L=L, delta=DELTA, h=H_LABEL)
    splitter = WalkForwardSplitter(
        geom, n_folds=N_FOLDS, test_width=TEST_WIDTH,
        embargo_buffer=EMBARGO, scheme="expanding",
    )
    folds = splitter.split(n)

    print(f"real data: {n} rows  k={K} delta={DELTA} L={L}  "
          f"walk-forward: {N_FOLDS} folds x {TEST_WIDTH} test anchors  "
          f"n_perm={N_PERM}")

    # per-mode accumulators across folds
    vers = {(mo, m): [] for mo, m in MODES}
    zs = {(mo, m): [] for mo, m in MODES}
    speed_all, vix_all = [], []

    for fi, fold in enumerate(folds):
        last_train_row = int(fold.train.max()) + 1  # purged train boundary
        scaler = TrainOnlyScaler().fit(X[:last_train_row])
        Xs = scaler.transform(X).astype(np.float32)
        Xtr = Xs[:last_train_row]
        te = fold.test  # anchor row positions (t+DELTA guaranteed valid)

        print(f"\nfold {fi}: train_rows={last_train_row}  "
              f"test=[{fold.test_start},{fold.test_stop})  "
              f"train_anchors={len(fold.train)} test_anchors={len(te)}")
        print(f"  {'mode':<9} {'m':>2} {'VERc(te)':>9} {'z':>6}")

        for mode, m in MODES:
            b = train_pipeline(
                Xtr, delta=DELTA, k=K, m=m, mode=mode,
                encoder_mode="frozen", epochs_pretrain=120, epochs_flow=300,
                seed=0,
            )
            Z = b.encode(Xs)
            ver, z, speed = eval_mode(b, Z, te, mode, m)
            vers[(mode, m)].append(ver)
            if z is not None:
                zs[(mode, m)].append(z)
            zstr = f"{z:>6.1f}" if z is not None else f"{'':>6}"
            print(f"  {mode:<9} {m:>2} {ver:>9.3f} {zstr}", flush=True)
            if speed is not None:
                v = vix_arr[te]
                ok = np.isfinite(v) & np.isfinite(speed)
                speed_all.append(speed[ok])
                vix_all.append(v[ok])

    # ---- aggregate across folds --------------------------------------------
    print("\n" + "=" * 52)
    print("AGGREGATE (mean +/- std across folds)")
    print(f"{'mode':<9} {'m':>2} {'VERc':>14} {'z':>12}")
    print("-" * 52)
    for mode, m in MODES:
        v = np.array(vers[(mode, m)])
        vs = f"{v.mean():.3f}+/-{v.std():.3f}"
        if zs[(mode, m)]:
            z = np.array(zs[(mode, m)])
            zstr = f"{z.mean():.1f}+/-{z.std():.1f}"
        else:
            zstr = "-"
        print(f"{mode:<9} {m:>2} {vs:>14} {zstr:>12}")

    # contribution bar: lieflow(m=4) beats BOTH ablations, per fold
    lf = np.array(vers[("lieflow", 4)])
    gl = np.array(vers[("global", 4)])
    fo = np.array(vers[("free_ode", 4)])
    beats = (lf > gl) & (lf > fo)
    print(f"\nlieflow(m=4) > global AND free_ode: "
          f"{beats.sum()}/{len(beats)} folds")
    zlf = np.array(zs[("lieflow", 4)])
    print(f"lieflow(m=4) z>2 (above null): {(zlf > 2).sum()}/{len(zlf)} folds")

    # ---- VIX tracking, pooled over test folds ------------------------------
    if speed_all:
        speed = np.concatenate(speed_all)
        v = np.concatenate(vix_all)
        corr = np.corrcoef(speed, v)[0, 1]
        hi = v > np.nanpercentile(v, 80)
        print(f"\nflow speed vs VIX (pooled test): corr = {corr:+.3f}")
        print(f"  mean speed high-VIX(top20%) = {speed[hi].mean():.3f}  "
              f"rest = {speed[~hi].mean():.3f}")


if __name__ == "__main__":
    main()
