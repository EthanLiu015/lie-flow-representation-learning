"""Regression guard: LieFlow recovers planted generators + beats global ablation.

Small/fast config for CI. The full 3-way benchmark lives in
experiments/E0_planted_recovery.py.
"""

from __future__ import annotations

import numpy as np
import torch

from src.data.synthetic import RegimeSwitchingSimulator
from src.eval.symmetry import frame_alignment, variance_explained
from src.models.lieflow import train_flow


def _frame_fn(model, device):
    def G(z):
        zt = torch.tensor(z[None].astype(np.float32), device=device)
        with torch.no_grad():
            return model.frame(zt)[0].cpu().numpy()

    return G


def test_lieflow_recovers_and_beats_global():
    k, m = 6, 3
    sim = RegimeSwitchingSimulator(k=k, d=24, m_true=m, seed=0)
    ds = sim.simulate(T=2500)
    Z = ds.latent.astype(np.float32)
    Z0, Z1 = Z[:-1], Z[1:]
    split = int(0.7 * len(Z0))
    G_true = sim.true_generator_field(ds.generators)
    grid = Z0[split:][::5]

    res_lf = train_flow(Z0[:split], Z1[:split], k, m, "lieflow", epochs=150, seed=0)
    res_g = train_flow(Z0[:split], Z1[:split], k, m, "global", epochs=150, seed=0)

    Glf = _frame_fn(res_lf.model, res_lf.device)
    Gg = _frame_fn(res_g.model, res_g.device)

    _, ver_lf = variance_explained(Z0[split:], Z1[split:] - Z0[split:], Glf)
    _, ver_g = variance_explained(Z0[split:], Z1[split:] - Z0[split:], Gg)
    recovery = np.mean([frame_alignment(Glf(z), G_true(z)) for z in grid])

    assert ver_lf > 0.7, f"held-out VER too low: {ver_lf:.3f}"
    assert recovery > 0.5, f"planted recovery too low: {recovery:.3f}"
    assert ver_lf > ver_g + 0.05, f"lieflow {ver_lf:.3f} !> global {ver_g:.3f}"
