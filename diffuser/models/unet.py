"""U-Net temporel de Diffuser (§3.1, Annexe C.1, Figure A1).

Entrée  : x (B, H, C), fenêtres τ bruitées (une ligne [s_t, a_t] par pas), et
          k (B,), indices de diffusion du code, k = i - 1 ∈ {0..N-1} (i = pas de l'article).
Sortie  : (B, H, C), même forme. Selon la config, c'est ε ou τ⁰ (étapes 4-5).

Exemple (small.yaml, C = 14, H = 32) :
    descente : [14->32, H=32] Down [32->64, H=16] Down [64->128, H=8]
    milieu   : [128->128, H=8]
    montée   : concat -> [256->64] Up (H=16), concat -> [128->32] Up (H=32)
    sortie   : Conv1dBlock(32->32) + Conv1d 1x1 (32->14)

Le réseau est entièrement convolutif : H n'est pas un paramètre du constructeur
(§4, « Variable-length plans »). Il doit seulement être divisible par
2^(len(dim_mults) - 1), car chaque Down divise H par 2.

Structure reprise de refs/diffuser/diffuser/models/temporal.py:49-146.
"""

import torch
from torch import nn

from diffuser.models.layers import (
    Conv1dBlock,
    Downsample1d,
    ResidualTemporalBlock,
    TimestepMLP,
    Upsample1d,
)


class TemporalUnet(nn.Module):
    """U-Net 1D sur l'axe du temps, conditionné par le pas de diffusion i."""

    # ÉCART article/code : l'Annexe C.1 parle de « 6 repeated residual blocks » ; le code
    # en construit 2 par niveau en descente, 2 au milieu, 2 par niveau en montée sauf le
    # 1er (16 pour dim_mults de longueur 4). On suit le code.
    def __init__(self, transition_dim: int, dim: int, dim_mults: tuple[int, ...],
                 kernel_size: int, n_groups: int):
        super().__init__()
        n_levels = len(dim_mults)
        self.horizon_multiple = 2 ** (n_levels - 1)  # chaque Down divise H par 2

        channels = [transition_dim] + [dim * m for m in dim_mults]
        in_out = list(zip(channels[:-1], channels[1:]))  # ex. [(14, 32), (32, 64), (64, 128)]

        def block(c_in, c_out):
            return ResidualTemporalBlock(c_in, c_out, dim, kernel_size, n_groups)

        # Embedding de i, de taille dim, partagé par tous les blocs (étape 2).
        self.time_mlp = TimestepMLP(dim)

        # Descente : 2 blocs puis Down (sauf au dernier niveau) - temporal.py:79-87.
        self.downs = nn.ModuleList()
        for level, (c_in, c_out) in enumerate(in_out):
            is_last = level == n_levels - 1
            self.downs.append(nn.ModuleList([
                block(c_in, c_out),
                block(c_out, c_out),
                nn.Identity() if is_last else Downsample1d(c_out),
            ]))

        # Milieu : 2 blocs à la plus basse résolution - temporal.py:92-95.
        mid = channels[-1]
        self.mid = nn.ModuleList([block(mid, mid), block(mid, mid)])

        # Montée : concaténation du raccourci (2 x c_out canaux), 2 blocs, puis Up
        # - temporal.py:97-105.
        # ÉCART article/code : comme le code, on ne remonte que n_levels - 1 niveaux
        # (reversed(in_out[1:])) : le raccourci du 1er niveau, à pleine résolution,
        # est calculé mais jamais utilisé. Reproduit tel quel.
        self.ups = nn.ModuleList()
        for c_in, c_out in reversed(in_out[1:]):
            self.ups.append(nn.ModuleList([
                block(c_out * 2, c_in),
                block(c_in, c_in),
                Upsample1d(c_in),
            ]))

        # ÉCART article/code : couche finale absente de l'article, reprise de temporal.py:110-113.
        self.final = nn.Sequential(
            Conv1dBlock(dim, dim, kernel_size, n_groups),
            nn.Conv1d(dim, transition_dim, 1),
        )

    @classmethod
    def from_config(cls, model_cfg, transition_dim: int) -> "TemporalUnet":
        """Construit le réseau depuis la section `model` de la config."""
        return cls(transition_dim, model_cfg.dim, model_cfg.dim_mults,
                   model_cfg.kernel_size, model_cfg.n_groups)

    # ÉCART article/code : le code a la signature forward(x, cond, time) mais n'utilise
    # jamais `cond` ; les contraintes (s₀, but) sont imposées par inpainting (étape 6).
    def forward(self, x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        horizon = x.shape[1]
        if horizon % self.horizon_multiple != 0:
            raise ValueError(
                f"H={horizon} doit être divisible par 2^(len(dim_mults)-1)={self.horizon_multiple}"
            )

        x = x.transpose(1, 2)  # (B, H, C) -> (B, C, H) pour Conv1d
        emb = self.time_mlp(k)  # (B, dim), k = i - 1

        skips = []
        for block1, block2, down in self.downs:
            x = block2(block1(x, emb), emb)
            skips.append(x)  # raccourci avant le Down
            x = down(x)

        for block in self.mid:
            x = block(x, emb)

        for block1, block2, up in self.ups:
            x = torch.cat([x, skips.pop()], dim=1)  # même résolution H
            x = block2(block1(x, emb), emb)
            x = up(x)
        # skips contient encore le raccourci du 1er niveau, inutilisé (voir __init__).

        x = self.final(x)
        return x.transpose(1, 2)  # (B, C, H) -> (B, H, C)
