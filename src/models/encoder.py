"""Market-state encoder/decoder + VICReg anti-collapse (docs/model_spec.md §3).

Maps observed features s_t -> latent z_t where the flow lives. Reconstruction
anchor + variance/covariance regularization stop the latent from collapsing to a
constant (which would make the flow loss trivially zero).
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 2):
        layers += [nn.Linear(sizes[i], sizes[i + 1]), nn.SiLU()]
    layers += [nn.Linear(sizes[-2], sizes[-1])]
    return nn.Sequential(*layers)


class MarketStateEncoder(nn.Module):
    """s_t (d,) -> z_t (k,). MLP over a single state vector (window flattening
    handled upstream)."""

    def __init__(self, d: int, k: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = _mlp([d, hidden, hidden, k])

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


class Decoder(nn.Module):
    def __init__(self, k: int, d: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = _mlp([k, hidden, hidden, d])

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def vicreg_loss(z: torch.Tensor, gamma: float = 1.0) -> tuple[torch.Tensor, dict]:
    """Variance hinge + off-diagonal covariance penalty (anti-collapse).

    var term pushes every latent dim to std >= gamma; cov term decorrelates dims.
    """
    std = torch.sqrt(z.var(dim=0) + 1e-6)
    l_var = torch.mean(torch.relu(gamma - std))

    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    l_cov = (off**2).sum() / z.shape[1]

    loss = l_var + l_cov
    return loss, {"L_var": l_var.item(), "L_cov": l_cov.item(), "min_std": std.min().item()}
