"""STAB should be high when generators genuinely recur across time."""

from __future__ import annotations

from src.data.synthetic import RegimeSwitchingSimulator
from src.eval.stability import temporal_stability


def test_recurring_generators_are_stable():
    k, m = 6, 3
    sim = RegimeSwitchingSimulator(k=k, d=24, m_true=m, seed=0)
    ds = sim.simulate(T=4000)
    rep = temporal_stability(
        ds.latent, k=k, m=m, n_epochs=3, epochs=120, grid_size=100, seed=0
    )
    assert rep.stab > 0.55, f"planted-stable generators scored low STAB: {rep.stab:.3f}"
    assert rep.matrix.shape == (3, 3)
