"""LieFlow local generator field + paired flow-matching training.

Implements docs/model_spec.md in latent space (encoder=identity for the planted-
recovery validation; a feature encoder is added in the full-pipeline phase).

Three modes (one module) so the ablations share code exactly:
  * "lieflow"  : v = G_phi(z) a   with position-dependent low-rank frame  (primary)
  * "global"   : v = G a          with a single constant generator matrix  (locality ablation)
  * "free_ode" : v = v_phi(z)      unconstrained velocity, no low-rank split (symmetry ablation)

Contribution holds iff "lieflow" beats both "global" and "free_ode".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from src.models.device import pick_device


def _mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 2):
        layers += [nn.Linear(sizes[i], sizes[i + 1]), nn.SiLU()]
    layers += [nn.Linear(sizes[-2], sizes[-1])]
    return nn.Sequential(*layers)


class LieFlowField(nn.Module):
    def __init__(
        self,
        k: int,
        m: int,
        mode: str = "lieflow",
        hidden: int = 128,
    ) -> None:
        super().__init__()
        if mode not in ("lieflow", "global", "free_ode"):
            raise ValueError(mode)
        self.k, self.m, self.mode = k, m, mode

        if mode == "lieflow":
            self.gen_net = _mlp([k, hidden, hidden, k * m])
        elif mode == "global":
            self.gen = nn.Parameter(torch.randn(k, m) / np.sqrt(k))
        else:  # free_ode
            self.vel_net = _mlp([k, hidden, hidden, k])

        if mode != "free_ode":
            # endpoint activation head a(z_t, z_{t+delta}); causal head a(z_t)
            self.act_endpoint = _mlp([2 * k, hidden, m])
            self.act_causal = _mlp([k, hidden, m])

    # -- generator frame ----------------------------------------------------
    def frame(self, z: torch.Tensor) -> torch.Tensor:
        """G(z) -> (B, k, m). Only defined for lieflow/global."""
        if self.mode == "lieflow":
            return self.gen_net(z).view(-1, self.k, self.m)
        if self.mode == "global":
            return self.gen.unsqueeze(0).expand(z.shape[0], -1, -1)
        raise RuntimeError("free_ode has no explicit frame")

    def velocity(self, z: torch.Tensor, a: torch.Tensor | None) -> torch.Tensor:
        if self.mode == "free_ode":
            return self.vel_net(z)
        G = self.frame(z)  # (B,k,m)
        return torch.bmm(G, a.unsqueeze(-1)).squeeze(-1)  # (B,k)

    # -- losses -------------------------------------------------------------
    def flow_loss(
        self,
        z0: torch.Tensor,
        z1: torch.Tensor,
        lambdas: dict,
    ) -> tuple[torch.Tensor, dict]:
        B = z0.shape[0]
        tau = torch.rand(B, 1, device=z0.device)
        z_tau = (1 - tau) * z0 + tau * z1
        u = z1 - z0  # target velocity (constant along linear path)

        if self.mode == "free_ode":
            v = self.velocity(z_tau, None)
            l_fm = ((v - u) ** 2).sum(-1).mean()
            return l_fm, {"L_fm": l_fm.item()}

        a = self.act_endpoint(torch.cat([z0, z1], dim=-1))
        v = self.velocity(z_tau, a)
        l_fm = ((v - u) ** 2).sum(-1).mean()

        # orthonormality of the frame (conditioning + identifiability)
        G = self.frame(z_tau)
        gram = torch.bmm(G.transpose(1, 2), G)  # (B,m,m)
        eye = torch.eye(self.m, device=z0.device).unsqueeze(0)
        l_orth = ((gram - eye) ** 2).sum((-1, -2)).mean()

        # sparsity of activations (few generators active -> disentangle)
        l_sparse = a.abs().sum(-1).mean()

        # local smoothness: frame should vary slowly in z (Dirichlet-style)
        eps = 0.05 * torch.randn_like(z_tau)
        G_pert = self.frame(z_tau + eps)
        l_smooth = ((G_pert - G) ** 2).sum((-1, -2)).mean()

        # causal head distilled from endpoint head (forecasting uses z_t only)
        a_causal = self.act_causal(z0)
        l_causal = ((a_causal - a.detach()) ** 2).sum(-1).mean()

        loss = (
            l_fm
            + lambdas.get("orth", 0.1) * l_orth
            + lambdas.get("sparse", 0.01) * l_sparse
            + lambdas.get("smooth", 0.1) * l_smooth
            + lambdas.get("causal", 1.0) * l_causal
        )
        logs = {
            "L_fm": l_fm.item(),
            "L_orth": l_orth.item(),
            "L_smooth": l_smooth.item(),
            "L_causal": l_causal.item(),
        }
        return loss, logs


@dataclass
class TrainResult:
    model: LieFlowField
    device: torch.device
    history: list[dict]


def train_flow(
    Z0: np.ndarray,
    Z1: np.ndarray,
    k: int,
    m: int,
    mode: str = "lieflow",
    epochs: int = 300,
    batch_size: int = 512,
    lr: float = 3e-4,
    lambdas: dict | None = None,
    device: str = "auto",
    seed: int = 0,
) -> TrainResult:
    """Train a flow field on transition pairs (z_t, z_{t+delta})."""
    torch.manual_seed(seed)
    dev = pick_device(device)
    lambdas = lambdas or {}
    model = LieFlowField(k, m, mode=mode).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    z0 = torch.tensor(np.asarray(Z0, np.float32), device=dev)
    z1 = torch.tensor(np.asarray(Z1, np.float32), device=dev)
    n = z0.shape[0]

    history: list[dict] = []
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        ep_logs: dict = {}
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            loss, logs = model.flow_loss(z0[idx], z1[idx], lambdas)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_logs = logs
        if ep % 50 == 0 or ep == epochs - 1:
            history.append({"epoch": ep, **ep_logs})
    return TrainResult(model=model, device=dev, history=history)
