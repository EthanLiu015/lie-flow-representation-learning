"""E5 - temporal stability of learned generators.

On synthetic data the planted generators are the SAME across all time (only which
one is active switches), so a faithful method should report HIGH stability: the
generator subspace recurs across disjoint time epochs. This validates the STAB
metric before applying it to markets (where a low STAB would be a real finding —
regime structure that does not persist).
"""

from __future__ import annotations

import numpy as np

from src.data.synthetic import RegimeSwitchingSimulator
from src.eval.stability import temporal_stability


def main() -> None:
    k, m = 6, 3
    sim = RegimeSwitchingSimulator(k=k, d=24, m_true=m, seed=0)
    ds = sim.simulate(T=8000)
    rep = temporal_stability(ds.latent, k=k, m=m, n_epochs=4, epochs=250, seed=0)

    print(f"STAB (mean off-diagonal frame alignment) = {rep.stab:.3f}")
    print("pairwise alignment matrix:")
    with np.printoptions(precision=3, suppress=True):
        print(rep.matrix)


if __name__ == "__main__":
    main()
