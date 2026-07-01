"""Regime-switching simulator with planted generators.

Ground-truth testbed: latent state flows along one of ``m_true`` linear
generators, selected by a hidden Markov regime. Observed features are a nonlinear
decode of the latent. Because the transition structure is genuinely low-rank and
known, this lets us validate that:

  * the symmetry metrics detect planted structure and reject it under a time
    shuffle (see tests + src/eval/symmetry.py),
  * a learned LieFlow field recovers the planted generator subspace,
  * baselines that ignore dynamics do not.

This is the planted-symmetry sanity experiment, not a market model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SyntheticDataset:
    features: np.ndarray  # (T, d) observed
    latent: np.ndarray  # (T, k) true latent
    regime: np.ndarray  # (T,) active generator index
    generators: np.ndarray  # (m_true, k, k) planted linear operators A_i
    decoder: np.ndarray  # (d, k) linear part of decode


class RegimeSwitchingSimulator:
    """Latent SDE ``dz = A_{regime} z dt + sigma dW`` with Markov regime switching.

    Velocity at ``z`` under regime ``i`` is ``A_i z`` → the local generator
    directions at ``z`` are the columns ``A_i z``. Transitions therefore live in a
    low-dim, position-dependent subspace: exactly the object the metrics probe.
    """

    def __init__(
        self,
        k: int = 6,
        d: int = 24,
        m_true: int = 3,
        dt: float = 0.05,
        sigma: float = 0.02,
        switch_prob: float = 0.02,
        nonlinearity: str = "tanh",
        seed: int = 0,
    ) -> None:
        self.k, self.d, self.m_true = k, d, m_true
        self.dt, self.sigma, self.switch_prob = dt, sigma, switch_prob
        self.nonlinearity = nonlinearity
        self.rng = np.random.default_rng(seed)

    def _make_generators(self) -> np.ndarray:
        """Skew-ish generators → rotational/shearing flows, bounded orbits."""
        gens = []
        for _ in range(self.m_true):
            M = self.rng.normal(size=(self.k, self.k))
            A = (M - M.T) / 2.0  # skew-symmetric → norm-preserving rotation
            A += 0.15 * self.rng.normal(size=(self.k, self.k))  # mild non-normal
            gens.append(A)
        return np.stack(gens)

    def _phi(self, x: np.ndarray) -> np.ndarray:
        if self.nonlinearity == "tanh":
            return np.tanh(x)
        return x

    def simulate(self, T: int = 4000) -> SyntheticDataset:
        A = self._make_generators()
        W = self.rng.normal(size=(self.d, self.k)) / np.sqrt(self.k)

        z = self.rng.normal(size=self.k) * 0.5
        regime = 0
        Z = np.empty((T, self.k))
        R = np.empty(T, dtype=int)

        for t in range(T):
            if self.rng.random() < self.switch_prob:
                regime = int(self.rng.integers(self.m_true))
            drift = A[regime] @ z
            z = z + self.dt * drift + self.sigma * self.rng.normal(size=self.k)
            # soft radial clamp to keep orbits bounded
            r = np.linalg.norm(z)
            if r > 3.0:
                z *= 3.0 / r
            Z[t] = z
            R[t] = regime

        obs_noise = 0.01 * self.rng.normal(size=(T, self.d))
        X = self._phi(Z) @ W.T + obs_noise
        return SyntheticDataset(
            features=X, latent=Z, regime=R, generators=A, decoder=W
        )

    def true_generator_field(self, A: np.ndarray):
        """Return G(z) -> (k, m_true) with columns A_i z (planted local frame)."""

        def G(z: np.ndarray) -> np.ndarray:
            return np.stack([A_i @ z for A_i in A], axis=1)

        return G
