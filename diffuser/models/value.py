"""Modèle de retour J_φ (§3.2, Annexe C.3).

J_φ(τⁱ, k) prédit le retour d'une fenêtre, même bruitée (k = i - 1 ∈ {0..N-1}),
pour guider l'échantillonnage par son gradient (étape 8).

Architecture (Annexe C.3) : « the first half of the U-Net used for the diffusion
model, with a final linear layer to produce a scalar output ».
Exemple (small.yaml, C = 14, H = 32) :
    [14->32, H=32] Down [32->64, H=16] Down [64->128, H=8] -> aplatir (128·8) -> Linear -> 1
"""

import torch
from torch import nn

from diffuser.diffusion.schedule import DiffusionSchedule
from diffuser.models.layers import Downsample1d, ResidualTemporalBlock, TimestepMLP


class ValueFunction(nn.Module):
    """(B, H, C), k (B,) -> (B,). H est fixé à la construction (couche linéaire finale)."""

    # ÉCART article/code : le code ajoute après la descente 2 blocs résiduels, 2 Down et un
    # MLP qui reçoit aussi l'embedding de k (refs/diffuser/diffuser/models/temporal.py:189-207).
    # On suit l'article : première moitié du U-Net puis une couche linéaire.
    def __init__(self, transition_dim: int, horizon: int, dim: int, dim_mults: tuple[int, ...],
                 kernel_size: int, n_groups: int):
        super().__init__()
        self.horizon = horizon
        channels = [transition_dim] + [dim * m for m in dim_mults]
        in_out = list(zip(channels[:-1], channels[1:]))
        self.time_mlp = TimestepMLP(dim)

        # Même descente que TemporalUnet (2 blocs, puis Down sauf au dernier niveau).
        self.downs = nn.ModuleList()
        length = horizon
        for level, (c_in, c_out) in enumerate(in_out):
            is_last = level == len(in_out) - 1
            self.downs.append(nn.ModuleList([
                ResidualTemporalBlock(c_in, c_out, dim, kernel_size, n_groups),
                ResidualTemporalBlock(c_out, c_out, dim, kernel_size, n_groups),
                nn.Identity() if is_last else Downsample1d(c_out),
            ]))
            if not is_last:
                length = (length + 1) // 2  # Conv1d(k=3, stride=2, padding=1) : ⌈H/2⌉

        self.final = nn.Linear(channels[-1] * length, 1)  # Annexe C.3 : « final linear layer »

    @classmethod
    def from_config(cls, model_cfg, transition_dim: int) -> "ValueFunction":
        return cls(transition_dim, model_cfg.horizon, model_cfg.dim, model_cfg.dim_mults,
                   model_cfg.kernel_size, model_cfg.n_groups)

    def forward(self, x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.horizon:
            raise ValueError(f"J_φ est construit pour H={self.horizon}, reçu H={x.shape[1]}")
        x = x.transpose(1, 2)  # (B, H, C) -> (B, C, H)
        emb = self.time_mlp(k)  # k = i - 1
        for block1, block2, down in self.downs:
            x = down(block2(block1(x, emb), emb))
        return self.final(x.flatten(start_dim=1)).squeeze(-1)


class ValueModel(nn.Module):
    """J_φ et sa perte : MSE entre J_φ(τⁱ, k) et le retour G de la fenêtre propre τ⁰."""

    def __init__(self, net: nn.Module, schedule: DiffusionSchedule, observation_dim: int):
        super().__init__()
        self.net = net
        self.schedule = schedule
        self.observation_dim = observation_dim

    @classmethod
    def from_config(cls, cfg, observation_dim: int, action_dim: int) -> "ValueModel":
        net = ValueFunction.from_config(cfg.model, observation_dim + action_dim)
        return cls(net, DiffusionSchedule.from_config(cfg.diffusion), observation_dim)

    def forward(self, x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """J_φ(τⁱ, k) : (B, H, C), (B,) -> (B,)."""
        return self.net(x, k)

    def loss(self, x0: torch.Tensor, target: torch.Tensor, k: torch.Tensor | None = None,
             noise: torch.Tensor | None = None) -> torch.Tensor:
        """MSE sur des fenêtres bruitées (refs/diffuser/diffuser/models/diffusion.py:237-246).

        §3.2 : J_φ prédit le retour de trajectoires τⁱ (bruitées), car son gradient est
        évalué pendant le débruitage. s₀ reste propre, comme à la planification.
        """
        if k is None:
            k = torch.randint(0, self.schedule.n_steps, (len(x0),), device=x0.device)
        x_noisy = self.schedule.q_sample(x0, k, noise)
        x_noisy = x_noisy.clone()
        x_noisy[:, 0, : self.observation_dim] = x0[:, 0, : self.observation_dim]  # s₀ propre
        return ((self(x_noisy, k) - target) ** 2).mean()
