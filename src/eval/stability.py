"""Temporal stability of learned generators (docs/symmetry_metrics.md §4).

Refit the flow field on disjoint time epochs, then compare frames at the SAME
latent points (position-dependent fields are only comparable pointwise). High
mean alignment = the same generators recur across time = real approximate
symmetry, not a per-period artifact.

Encoder is held fixed across epochs (frozen reference) so latent charts are
comparable — otherwise the subspaces live in different coordinate systems.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.eval.symmetry import frame_alignment
from src.models.lieflow import train_flow


@dataclass
class StabilityReport:
    stab: float  # mean off-diagonal frame alignment across epoch pairs
    matrix: np.ndarray  # (n_epochs, n_epochs) pairwise alignment
    per_epoch_ver: list[float]


def temporal_stability(
    Z: np.ndarray,
    k: int,
    m: int,
    n_epochs: int = 4,
    delta: int = 1,
    grid_size: int = 200,
    mode: str = "lieflow",
    epochs: int = 250,
    seed: int = 0,
) -> StabilityReport:
    Z = np.asarray(Z, np.float32)
    bounds = np.linspace(0, len(Z), n_epochs + 1).astype(int)
    rng = np.random.default_rng(seed)
    grid = Z[rng.integers(0, len(Z) - delta, size=grid_size)]

    frame_fns = []
    per_ver: list[float] = []
    for e in range(n_epochs):
        lo, hi = bounds[e], bounds[e + 1]
        Ze = Z[lo:hi]
        res = train_flow(
            Ze[:-delta], Ze[delta:], k, m, mode=mode, epochs=epochs, seed=seed
        )
        model, dev = res.model, res.device

        import torch

        def make_fn(model=model, dev=dev):
            def G(z):
                zt = torch.tensor(z[None].astype(np.float32), device=dev)
                with torch.no_grad():
                    return model.frame(zt)[0].cpu().numpy()

            return G

        frame_fns.append(make_fn())

    # pairwise alignment on the shared grid
    M = np.eye(n_epochs)
    for i in range(n_epochs):
        for j in range(i + 1, n_epochs):
            al = np.mean(
                [frame_alignment(frame_fns[i](z), frame_fns[j](z)) for z in grid]
            )
            M[i, j] = M[j, i] = al
    off = M[~np.eye(n_epochs, dtype=bool)]
    return StabilityReport(stab=float(off.mean()), matrix=M, per_epoch_ver=per_ver)
