"""Couches du U-Net temporel (Annexe C.1, Figure A1).

Toutes les couches temporelles travaillent sur des tenseurs (B, C, H) :
B trajectoires, C canaux (au départ ds + da), H pas de temps.

Convention des indices de diffusion : l'article numérote les pas i ∈ {1..N} ;
le code utilise k = i - 1 ∈ {0..N-1} (comme refs/diffuser, où t ∈ {0..N-1}).
Les embeddings reçoivent k.

Écrit avec torch.nn seul : le code officiel utilise einops (dépendance non autorisée).
"""

import math

import torch
from torch import nn


class SinusoidalEmbedding(nn.Module):
    """Indice k = i - 1 (B,) -> vecteur (B, dim) : [sin(k·f_j), cos(k·f_j)].

    Exemple : dim = 32 -> 16 fréquences f_j = exp(-j · log(10000) / 15), j = 0..15.
    k = 0 donne 16 zéros (sinus) puis 16 uns (cosinus).
    """

    # ÉCART article/code : l'article ne décrit pas l'embedding de i ; on reprend
    # refs/diffuser/diffuser/models/helpers.py:16-28 (fréquences en log(10000)/(dim/2 - 1)).
    def __init__(self, dim: int):
        super().__init__()
        if dim % 2 != 0 or dim < 4:
            raise ValueError(f"dim doit être pair et >= 4, reçu {dim}")
        half = dim // 2
        freqs = torch.exp(-math.log(10000) / (half - 1) * torch.arange(half, dtype=torch.float32))
        self.register_buffer("freqs", freqs, persistent=False)  # suit .to(device)

    def forward(self, k: torch.Tensor) -> torch.Tensor:
        angles = k.to(self.freqs.dtype)[:, None] * self.freqs[None, :]  # (B, dim/2)
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


class TimestepMLP(nn.Sequential):
    """Embedding de i partagé par tous les blocs : sinusoïdes -> Linear -> Mish -> Linear.

    (B,) indices k = i - 1 ∈ {0..N-1} -> (B, dim).
    """

    # ÉCART article/code : l'Annexe C.1 ne mentionne qu'une couche linéaire par bloc
    # (voir ResidualTemporalBlock) ; ce MLP partagé vient de
    # refs/diffuser/diffuser/models/temporal.py:67-71.
    def __init__(self, dim: int):
        super().__init__(
            SinusoidalEmbedding(dim),
            nn.Linear(dim, dim * 4),
            nn.Mish(),
            nn.Linear(dim * 4, dim),
        )


class Conv1dBlock(nn.Module):
    """Conv1d -> GroupNorm -> Mish (Annexe C.1). La longueur H est conservée.

    La convolution est temporelle : la sortie au pas t ne voit que les entrées
    t - k//2 .. t + k//2 (champ réceptif local, Figure 2).
    """

    def __init__(self, c_in: int, c_out: int, kernel_size: int, n_groups: int):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size doit être impair pour conserver H, reçu {kernel_size}")
        if c_out % n_groups != 0:
            raise ValueError(f"c_out={c_out} doit être divisible par n_groups={n_groups}")
        # ÉCART article/code : noyau (5) et nombre de groupes (8) absents de l'article,
        # repris de temporal.py:20 et helpers.py:51 (valeurs dans la config).
        self.conv = nn.Conv1d(c_in, c_out, kernel_size, padding=kernel_size // 2)
        self.norm = nn.GroupNorm(n_groups, c_out)
        self.act = nn.Mish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResidualTemporalBlock(nn.Module):
    """Bloc résiduel de la Figure A1 : (B, c_in, H), emb (B, embed_dim) -> (B, c_out, H).

    out = Conv1dBlock_2( Conv1dBlock_1(x) + proj(emb) ) + raccourci(x)
    où proj(emb), de forme (B, c_out, 1), est ajouté à tous les pas de temps.
    """

    def __init__(self, c_in: int, c_out: int, embed_dim: int, kernel_size: int, n_groups: int):
        super().__init__()
        self.blocks = nn.ModuleList([
            Conv1dBlock(c_in, c_out, kernel_size, n_groups),
            Conv1dBlock(c_out, c_out, kernel_size, n_groups),
        ])
        # Annexe C.1 : « produced by a single fully-connected layer » ; le Mish devant
        # vient de temporal.py:28-32.
        self.time_proj = nn.Sequential(nn.Mish(), nn.Linear(embed_dim, c_out))
        # Raccourci : identité si les canaux sont égaux, convolution 1x1 sinon (temporal.py:34-35).
        self.residual = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        # ÉCART article: la Figure A1 et l'Annexe C.1 ajoutent l'embedding juste après la
        # 1re convolution, AVANT GroupNorm + Mish. La GroupNorm retirerait alors la part
        # moyenne de l'embedding dans chaque groupe. On suit le code (temporal.py:44) :
        # ajout APRÈS le 1er Conv1dBlock complet.
        out = self.blocks[0](x) + self.time_proj(emb)[:, :, None]
        out = self.blocks[1](out)
        return out + self.residual(x)


class Downsample1d(nn.Module):
    """Divise H par 2 : Conv1d(k=3, stride=2, padding=1) (helpers.py:30-36)."""

    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample1d(nn.Module):
    """Multiplie H par 2 : ConvTranspose1d(k=4, stride=2, padding=1) (helpers.py:38-44)."""

    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.ConvTranspose1d(dim, dim, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)
