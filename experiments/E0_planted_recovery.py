"""E0 — planted-generator recovery (pre-market validation).

Trains the flow field on synthetic data with KNOWN generators and asks:
  1. Does the learned frame recover the planted generator subspace?
     (mean principal-angle cosine vs G_true on a held-out eval grid)
  2. Does it explain held-out displacement variance? (VER_c)
  3. Does the low-rank symmetry model beat the free-form ODE + global ablations?

If yes, the method is validated before any market data is touched.
"""

from __future__ import annotations

import numpy as np
import torch

from src.data.synthetic import RegimeSwitchingSimulator
from src.eval.symmetry import frame_alignment, variance_explained
from src.models.lieflow import train_flow


def learned_frame_fn(model, device):
    def G(z: np.ndarray) -> np.ndarray:
        zt = torch.tensor(z[None].astype(np.float32), device=device)
        with torch.no_grad():
            return model.frame(zt)[0].cpu().numpy()

    return G


def main() -> None:
    k, m_true = 6, 3
    sim = RegimeSwitchingSimulator(k=k, d=24, m_true=m_true, seed=0)
    ds = sim.simulate(T=6000)

    Z = ds.latent.astype(np.float32)
    Z0, Z1 = Z[:-1], Z[1:]
    split = int(0.7 * len(Z0))
    tr = slice(0, split)
    te = slice(split, len(Z0))
    G_true = sim.true_generator_field(ds.generators)

    # held-out grid for recovery measurement
    grid = Z0[te][::5]

    print(f"{'mode':<10} {'recovery↑':>10} {'VER_c(te)↑':>11} {'device':>8}")
    print("-" * 44)
    for mode in ("free_ode", "global", "lieflow"):
        res = train_flow(
            Z0[tr], Z1[tr], k=k, m=m_true, mode=mode, epochs=400, seed=0
        )
        # held-out VER
        if mode == "free_ode":
            recovery = float("nan")
            # VER via velocity direction: project displacement onto unit velocity
            zt = torch.tensor(Z0[te], device=res.device)
            with torch.no_grad():
                v = res.model.velocity(zt, None).cpu().numpy()
            D = Z1[te] - Z0[te]
            vn = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
            proj = (D * vn).sum(1, keepdims=True) * vn
            ver_c = 1 - np.sum((D - proj) ** 2) / np.sum(
                (D - D.mean(0)) ** 2
            )
        else:
            Gfn = learned_frame_fn(res.model, res.device)
            recovery = np.mean(
                [frame_alignment(Gfn(z), G_true(z)) for z in grid]
            )
            _, ver_c = variance_explained(Z0[te], Z1[te] - Z0[te], Gfn)

        rec_s = "  n/a" if np.isnan(recovery) else f"{recovery:>10.3f}"
        print(f"{mode:<10} {rec_s:>10} {ver_c:>11.3f} {str(res.device):>8}")


if __name__ == "__main__":
    main()
