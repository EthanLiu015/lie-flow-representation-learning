"""Approximate-local-symmetry metrics (docs/symmetry_metrics.md §1, §5).

Model-agnostic: everything takes latents ``Z`` (T,k), displacements ``D`` (T,k),
and a generator field ``G(z) -> (k,m)``. Works for the planted field (validation)
or a learned LieFlow field (experiments).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _orthonormal_frame(Gz: np.ndarray) -> np.ndarray:
    """QR-orthonormalize generator columns; drop rank-deficient directions."""
    Q, R = np.linalg.qr(Gz)
    keep = np.abs(np.diag(R)) > 1e-10
    return Q[:, keep]


def variance_explained(Z: np.ndarray, D: np.ndarray, G, center: bool = True):
    """VER: fraction of displacement energy inside the generator subspace.

    Residual per t = (I - Q Qᵀ) d_t with Q an orthonormal frame at z_t. Returns
    (VER_uncentered, VER_centered).
    """
    Z = np.asarray(Z, float)
    D = np.asarray(D, float)
    resid_sq = 0.0
    for z_t, d_t in zip(Z, D):
        Q = _orthonormal_frame(G(z_t))
        if Q.shape[1] == 0:
            resid_sq += float(d_t @ d_t)
            continue
        proj = Q @ (Q.T @ d_t)
        r = d_t - proj
        resid_sq += float(r @ r)

    tot_unc = float(np.sum(D * D))
    Dc = D - D.mean(axis=0, keepdims=True)
    tot_cen = float(np.sum(Dc * Dc))
    ver_unc = 1.0 - resid_sq / (tot_unc + 1e-12)
    ver_cen = 1.0 - resid_sq / (tot_cen + 1e-12)
    return ver_unc, ver_cen


def frame_alignment(Ga: np.ndarray, Gb: np.ndarray) -> float:
    """Mean cosine of principal angles between two frames' column spans.

    1.0 = identical subspace, 0.0 = orthogonal. Basis of STAB (temporal
    stability) and of planted-generator recovery. Invariant to the GL(m) gauge
    (docs/symmetry_metrics.md §4) because it compares subspaces, not vectors.
    """
    Qa = _orthonormal_frame(Ga)
    Qb = _orthonormal_frame(Gb)
    if Qa.shape[1] == 0 or Qb.shape[1] == 0:
        return 0.0
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return float(np.clip(s, 0.0, 1.0).mean())


def _block_permute(D: np.ndarray, block: int, rng) -> np.ndarray:
    """Circular block permutation preserving local autocorrelation."""
    T = len(D)
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T, size=n_blocks)
    idx = np.concatenate([(np.arange(s, s + block) % T) for s in starts])[:T]
    return D[idx]


@dataclass
class SymmetryReport:
    ver_c: float
    null_mean: float
    null_std: float
    z_score: float
    p_emp: float


def permutation_null(
    Z: np.ndarray,
    D: np.ndarray,
    G,
    n_perm: int = 200,
    block: int = 21,
    seed: int = 0,
) -> SymmetryReport:
    """Gate VER_c against a block-shuffle null (docs/symmetry_metrics.md §5).

    Displacements are block-permuted (breaks the z→d pairing while keeping
    autocorrelation), so the null captures "structure explainable by persistence
    alone". Real must exceed it.
    """
    rng = np.random.default_rng(seed)
    _, ver_c = variance_explained(Z, D, G)
    null = np.empty(n_perm)
    for i in range(n_perm):
        Dp = _block_permute(D, block, rng)
        _, null[i] = variance_explained(Z, Dp, G)
    mu, sd = float(null.mean()), float(null.std() + 1e-12)
    p_emp = (1 + int(np.sum(null >= ver_c))) / (n_perm + 1)
    return SymmetryReport(
        ver_c=ver_c,
        null_mean=mu,
        null_std=sd,
        z_score=(ver_c - mu) / sd,
        p_emp=p_emp,
    )


def coverage_curve(Z, D, G_builder, m_values):
    """VER_c vs number of generators m. Sharp knee at small m = low-dim symmetry.

    ``G_builder(m)`` returns a generator field using the first m generators.
    """
    return {m: variance_explained(Z, D, G_builder(m))[1] for m in m_values}
