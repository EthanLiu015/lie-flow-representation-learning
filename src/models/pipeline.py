"""Full pipeline: features -> encoder -> latent -> LieFlow field.

Trains encoder+decoder with reconstruction + VICReg first (pretrain), then the
flow field on encoded transition pairs. Encoder either frozen (clean
identifiability) or trained jointly with the flow (docs/model_spec.md §4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.models.device import pick_device
from src.models.encoder import Decoder, MarketStateEncoder, vicreg_loss
from src.models.lieflow import LieFlowField


@dataclass
class PipelineBundle:
    encoder: MarketStateEncoder
    decoder: Decoder
    field: LieFlowField
    device: torch.device
    history: list[dict]

    @torch.no_grad()
    def encode(self, X: np.ndarray) -> np.ndarray:
        xt = torch.tensor(np.asarray(X, np.float32), device=self.device)
        return self.encoder(xt).cpu().numpy()

    @torch.no_grad()
    def frame(self, z: np.ndarray) -> np.ndarray:
        zt = torch.tensor(z[None].astype(np.float32), device=self.device)
        return self.field.frame(zt)[0].cpu().numpy()

    @torch.no_grad()
    def frames(self, Z: np.ndarray) -> np.ndarray:
        """Batched generator stack G(Z) -> (T,k,m) in one model call.

        Feed straight to symmetry.variance_explained / permutation_null instead
        of the per-point `frame` callable — one forward pass, not T."""
        zt = torch.tensor(np.asarray(Z, np.float32), device=self.device)
        return self.field.frame(zt).cpu().numpy()

    @torch.no_grad()
    def activations(self, Z: np.ndarray) -> np.ndarray:
        """Causal generator activations a(z_t) — the dynamical embedding.
        Only defined for modes with an activation head (not free_ode)."""
        zt = torch.tensor(np.asarray(Z, np.float32), device=self.device)
        return self.field.act_causal(zt).cpu().numpy()


def train_pipeline(
    X: np.ndarray,
    delta: int,
    k: int,
    m: int,
    mode: str = "lieflow",
    encoder_mode: str = "frozen",
    epochs_pretrain: int = 100,
    epochs_flow: int = 300,
    batch_size: int = 512,
    lr: float = 3e-4,
    lambdas: dict | None = None,
    device: str = "auto",
    seed: int = 0,
) -> PipelineBundle:
    torch.manual_seed(seed)
    dev = pick_device(device)
    lambdas = lambdas or {}
    X = np.asarray(X, np.float32)
    d = X.shape[1]

    enc = MarketStateEncoder(d, k).to(dev)
    dec = Decoder(k, d).to(dev)
    field = LieFlowField(k, m, mode=mode).to(dev)
    Xt = torch.tensor(X, device=dev)
    n = Xt.shape[0]
    history: list[dict] = []

    # --- Phase A: pretrain encoder+decoder on reconstruction + VICReg --------
    opt_ae = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr)
    for ep in range(epochs_pretrain):
        perm = torch.randperm(n, device=dev)
        logs = {}
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            z = enc(Xt[idx])
            rec = ((dec(z) - Xt[idx]) ** 2).sum(-1).mean()
            vic, vlogs = vicreg_loss(z, gamma=1.0)
            loss = lambdas.get("rec", 1.0) * rec + lambdas.get("var", 1.0) * vic
            opt_ae.zero_grad()
            loss.backward()
            opt_ae.step()
            logs = {"L_rec": rec.item(), **vlogs}
        if ep % 50 == 0 or ep == epochs_pretrain - 1:
            history.append({"phase": "pretrain", "epoch": ep, **logs})

    # --- Phase B: train flow field on encoded transition pairs ---------------
    if encoder_mode == "frozen":
        for p in enc.parameters():
            p.requires_grad_(False)
        enc.eval()
        params = list(field.parameters())
    elif encoder_mode == "joint":
        params = list(field.parameters()) + list(enc.parameters())
    else:
        raise ValueError(encoder_mode)

    opt = torch.optim.Adam(params, lr=lr)
    idx0 = np.arange(n - delta)
    for ep in range(epochs_flow):
        perm = np.random.default_rng(ep).permutation(idx0)
        logs = {}
        for s in range(0, len(perm), batch_size):
            b = perm[s : s + batch_size]
            bt = torch.tensor(b, device=dev)
            z0 = enc(Xt[bt])
            z1 = enc(Xt[bt + delta])
            if encoder_mode == "frozen":
                z0, z1 = z0.detach(), z1.detach()
            loss, logs = field.flow_loss(z0, z1, lambdas)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep % 50 == 0 or ep == epochs_flow - 1:
            history.append({"phase": "flow", "epoch": ep, **logs})

    return PipelineBundle(encoder=enc, decoder=dec, field=field, device=dev, history=history)
