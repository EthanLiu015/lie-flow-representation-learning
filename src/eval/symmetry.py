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


def _frame_stack(Z: np.ndarray, G) -> np.ndarray:
    """Materialize the (T,k,m) generator stack from ``G``.

    ``G`` may be a callable ``z -> (k,m)`` (planted field or a per-point model
    wrapper) or an already-batched ``(T,k,m)`` array. Passing the array lets
    callers evaluate the model once, in a single batch, instead of T times.
    """
    if callable(G):
        return np.stack([np.asarray(G(z_t), float) for z_t in Z])
    Gs = np.asarray(G, float)
    if Gs.shape[0] != len(Z):
        raise ValueError(
            f"frame stack has {Gs.shape[0]} rows but Z has {len(Z)}"
        )
    return Gs


def _orthonormal_stack(Gs: np.ndarray) -> np.ndarray:
    """Batched QR with rank-deficient columns zeroed (drops them from the span).

    Returns Q (T,k,m) whose masked columns are exactly zero, so projecting with
    it reproduces the per-point column-dropping of ``_orthonormal_frame``: a zero
    column contributes nothing to either Qᵀd or Q(...)—identical to omitting it.
    """
    Q, R = np.linalg.qr(Gs)
    diag = np.abs(np.diagonal(R, axis1=1, axis2=2))  # (T,m)
    keep = diag > 1e-10
    return Q * keep[:, None, :]


def _resid_energy(Q: np.ndarray, D: np.ndarray) -> float:
    """Σ_t ‖(I - Q_t Q_tᵀ) d_t‖² for a zero-masked orthonormal stack Q."""
    coef = np.einsum("tkm,tk->tm", Q, D)  # Q_tᵀ d_t
    proj = np.einsum("tkm,tm->tk", Q, coef)  # Q_t (Q_tᵀ d_t)
    r = D - proj
    return float(np.sum(r * r))


def variance_explained(Z: np.ndarray, D: np.ndarray, G, center: bool = True):
    """VER: fraction of displacement energy inside the generator subspace.

    Residual per t = (I - Q Qᵀ) d_t with Q an orthonormal frame at z_t. Returns
    (VER_uncentered, VER_centered). ``G`` is a callable ``z -> (k,m)`` or a
    precomputed ``(T,k,m)`` stack (see :func:`_frame_stack`).
    """
    Z = np.asarray(Z, float)
    D = np.asarray(D, float)
    Q = _orthonormal_stack(_frame_stack(Z, G))
    resid_sq = _resid_energy(Q, D)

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
    Z = np.asarray(Z, float)
    D = np.asarray(D, float)

    # Frames depend on Z only; permutation shuffles D. Build the orthonormal
    # stack once, then every null draw is a pair of einsums (no model, no QR).
    Q = _orthonormal_stack(_frame_stack(Z, G))
    Dc = D - D.mean(axis=0, keepdims=True)
    tot_cen = float(np.sum(Dc * Dc)) + 1e-12
    ver_c = 1.0 - _resid_energy(Q, D) / tot_cen

    null = np.empty(n_perm)
    for i in range(n_perm):
        Dp = _block_permute(D, block, rng)
        Dpc = Dp - Dp.mean(axis=0, keepdims=True)
        tot = float(np.sum(Dpc * Dpc)) + 1e-12
        null[i] = 1.0 - _resid_energy(Q, Dp) / tot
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
