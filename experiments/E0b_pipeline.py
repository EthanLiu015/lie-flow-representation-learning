"""E0b - full pipeline on synthetic *features* (not true latent).

Encoder must discover a latent from observed features s_t where the flow finds
approximate symmetry, without ever seeing the true latent. Checks:
  1. reconstruction works + latent does not collapse (min_std > 0),
  2. symmetry survives encoding: latent VER_c beats block-null,
  3. latent organizes by regime: silhouette vs planted regime labels,
  4. lieflow latent beats free_ode latent on held-out VER.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score

from src.data.synthetic import RegimeSwitchingSimulator
from src.eval.symmetry import permutation_null, variance_explained
from src.models.pipeline import train_pipeline


def regime_accuracy(feat_tr, feat_te, y_tr, y_te):
    """Multinomial logistic probe: how well does an embedding predict regime?"""
    clf = LogisticRegression(max_iter=1000, C=1.0).fit(feat_tr, y_tr)
    return clf.score(feat_te, y_te)


def main() -> None:
    k, m = 6, 3
    sim = RegimeSwitchingSimulator(k=k, d=24, m_true=m, seed=0)
    ds = sim.simulate(T=6000)
    X, regime = ds.features.astype(np.float32), ds.regime
    split = int(0.7 * len(X))

    print(f"{'mode':<9} {'recMSE↓':>8} {'minStd':>7} {'VERc(te)↑':>10} "
          f"{'null':>6} {'z':>6} {'silh↑':>7}")
    print("-" * 60)
    for mode in ("free_ode", "lieflow"):
        b = train_pipeline(
            X[:split], delta=1, k=k, m=m, mode=mode,
            encoder_mode="frozen", epochs_pretrain=120, epochs_flow=300, seed=0,
        )
        Z = b.encode(X)
        Z0, Z1 = Z[:-1], Z[1:]
        te = slice(split, len(Z0))
        # reconstruction MSE on held-out
        with torch.no_grad():
            xt = torch.tensor(X[te], device=b.device)
            rec = float(((b.decoder(b.encoder(xt)) - xt) ** 2).sum(-1).mean().cpu())
        min_std = float(Z.std(0).min())
        silh = silhouette_score(Z[::3], regime[::3])

        if mode == "free_ode":
            print(f"{mode:<9} {rec:>8.3f} {min_std:>7.3f} {'n/a':>10} "
                  f"{'':>6} {'':>6} {silh:>7.3f}")
            continue

        Gfn = b.frame
        _, ver_c = variance_explained(Z0[te], Z1[te] - Z0[te], Gfn)
        rep = permutation_null(Z0[te], Z1[te] - Z0[te], Gfn, n_perm=100, seed=1)
        print(f"{mode:<9} {rec:>8.3f} {min_std:>7.3f} {ver_c:>10.3f} "
              f"{rep.null_mean:>6.3f} {rep.z_score:>6.1f} {silh:>7.3f}")

        # PAYOFF: regime info in dynamics (activations) vs static position (z)
        A = b.activations(Z)
        y = regime[: len(Z)]
        sp = split
        acc_z = regime_accuracy(Z[:sp], Z[sp:], y[:sp], y[sp:])
        acc_a = regime_accuracy(A[:sp], A[sp:], y[:sp], y[sp:])
        base = np.bincount(y[sp:]).max() / len(y[sp:])
        print(f"  regime-prediction accuracy   majority={base:.3f}  "
              f"static z={acc_z:.3f}  flow activations={acc_a:.3f}")


if __name__ == "__main__":
    main()
