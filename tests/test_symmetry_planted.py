"""Validate symmetry metrics against planted ground truth.

If the metric can't detect a symmetry we *planted*, it can't be trusted to find
one in markets. And it must reject the time-shuffle null.
"""

from __future__ import annotations

import numpy as np

from src.data.synthetic import RegimeSwitchingSimulator
from src.eval.symmetry import permutation_null, variance_explained


def _build():
    sim = RegimeSwitchingSimulator(k=6, d=24, m_true=3, seed=0)
    ds = sim.simulate(T=4000)
    Z = ds.latent[:-1]
    D = np.diff(ds.latent, axis=0)  # displacement d_t = z_{t+1} - z_t
    G_true = sim.true_generator_field(ds.generators)
    return Z, D, G_true, ds


def test_planted_symmetry_detected():
    """True generator field explains most centered displacement variance."""
    Z, D, G_true, _ = _build()
    _, ver_c = variance_explained(Z, D, G_true)
    assert ver_c > 0.5  # planted low-rank structure is recovered


def test_null_rejected():
    """VER_c beats the block-shuffle null with a large z-score."""
    Z, D, G_true, _ = _build()
    rep = permutation_null(Z, D, G_true, n_perm=100, block=21, seed=1)
    assert rep.z_score > 5.0
    assert rep.p_emp < 0.05
    assert rep.ver_c > rep.null_mean


def test_random_field_does_not_explain():
    """A random constant frame should not explain displacement (guards against
    the metric trivially returning high VER for any subspace)."""
    Z, D, _, _ = _build()
    rng = np.random.default_rng(3)
    Qrand = np.linalg.qr(rng.normal(size=(6, 3)))[0]
    G_rand = lambda z: Qrand  # noqa: E731  constant random frame
    _, ver_c = variance_explained(Z, D, G_rand)
    assert ver_c < 0.6  # markedly worse than planted (~ m/k baseline)
