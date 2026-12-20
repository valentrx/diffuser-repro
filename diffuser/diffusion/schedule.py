"""Schéma cosinus et processus direct q(τⁱ | τ⁰) (§2.2 et §3.1).

Convention des indices : l'article numérote les pas i ∈ {1..N} (i = 0 : données
propres τ⁰). Les tableaux ci-dessous sont indexés par k = i - 1 ∈ {0..N-1} :
`alphas_cumprod[k]` est ᾱ du pas i = k + 1 de l'article.

Exemple (N = 20) :
    i = 1  : ᾱ ≈ 0.992  -> τ¹  ≈ 0.996 τ⁰ + 0.09 ε   (presque propre)
    i = 10 : ᾱ ≈ 0.494  -> τ¹⁰ ≈ 0.70 τ⁰  + 0.71 ε   (à moitié bruité)
    i = 20 : ᾱ ≈ 6e-6   -> τ²⁰ ≈ 0.002 τ⁰ + 1.00 ε  (bruit pur)
"""

import math

import torch
from torch import nn

from diffuser.utils.device import DTYPE


def cosine_beta_schedule(n_steps: int, s: float = 0.008, max_beta: float = 0.999) -> torch.Tensor:
    """βᵢ du schéma cosinus, de forme (N,), en float32 ; l'entrée k correspond à i = k + 1.

    §3.1 : « Reverse process covariances Σⁱ follow the cosine schedule of Nichol &
    Dhariwal (2021) ». Leur formule :
        ᾱ(i) = f(i) / f(0),   f(i) = cos²((i/N + s) / (1 + s) · π/2),
        βᵢ = 1 - ᾱ(i) / ᾱ(i-1), plafonné à max_beta.
    s = 0.008 et max_beta = 0.999 sont les valeurs de Nichol & Dhariwal, reprises
    dans refs/diffuser/diffuser/models/helpers.py:129-140.
    Sans plafond, β_N vaudrait 1 (f(N) = cos²(π/2) = 0) et ᾱ_N serait nul.
    """
    # Calcul direct en float32 (le code officiel passe par float64 numpy) : écart < 1e-6.
    i = torch.arange(n_steps + 1, dtype=DTYPE)  # i = 0..N
    f = torch.cos((i / n_steps + s) / (1 + s) * math.pi / 2) ** 2
    betas = 1 - f[1:] / f[:-1]  # βᵢ pour i = 1..N
    return betas.clamp(max=max_beta)


class DiffusionSchedule(nn.Module):
    """Constantes du processus direct, stockées en buffers (suivent `.to(device)`).

    Buffers (forme (N,), indice k = i - 1) :
        betas                          βᵢ
        alphas                         αᵢ = 1 - βᵢ
        alphas_cumprod                 ᾱᵢ = α₁ · ... · αᵢ
        sqrt_alphas_cumprod            √ᾱᵢ
        sqrt_one_minus_alphas_cumprod  √(1 - ᾱᵢ)
    """

    def __init__(self, n_steps: int):
        super().__init__()
        self.n_steps = n_steps
        betas = cosine_beta_schedule(n_steps)
        alphas = 1 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", alphas_cumprod.sqrt())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1 - alphas_cumprod).sqrt())

        # --- processus inverse (étape 6), refs/diffuser/diffuser/models/diffusion.py:70-87 ---
        # ᾱ du pas précédent ; ᾱ₀ = 1 (τ⁰ non bruité) pour k = 0.
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=DTYPE), alphas_cumprod[:-1]])
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        # τ̂⁰ = √(1/ᾱ) τⁱ - √(1/ᾱ - 1) ε  (inverse de q_sample)
        self.register_buffer("sqrt_recip_alphas_cumprod", (1 / alphas_cumprod).sqrt())
        self.register_buffer("sqrt_recipm1_alphas_cumprod", (1 / alphas_cumprod - 1).sqrt())
        # Loi a posteriori q(τⁱ⁻¹ | τⁱ, τ⁰) = N(c₁ τ⁰ + c₂ τⁱ, β̃ᵢ I) (Ho et al. 2020, éq. 6-7).
        # β̃ vaut 0 pour k = 0 : le dernier pas est déterministe.
        self.register_buffer("posterior_variance",
                             betas * (1 - alphas_cumprod_prev) / (1 - alphas_cumprod))
        self.register_buffer("posterior_mean_coef1",
                             betas * alphas_cumprod_prev.sqrt() / (1 - alphas_cumprod))
        self.register_buffer("posterior_mean_coef2",
                             (1 - alphas_cumprod_prev) * alphas.sqrt() / (1 - alphas_cumprod))

    @classmethod
    def from_config(cls, diffusion_cfg) -> "DiffusionSchedule":
        """Construit le schéma depuis la section `diffusion` de la config."""
        return cls(diffusion_cfg.n_diffusion_steps)

    @staticmethod
    def per_row(values: torch.Tensor, k: torch.Tensor, ndim: int) -> torch.Tensor:
        """values[k], remis en forme (B, 1, 1, ...) pour multiplier un tenseur à `ndim` dims.

        Équivalent de `extract` dans refs/diffuser/diffuser/models/helpers.py:124-127.
        """
        return values[k].reshape(-1, *([1] * (ndim - 1)))

    def q_sample(self, x0: torch.Tensor, k: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        """Tire τⁱ ~ q(τⁱ | τ⁰) = N(√ᾱᵢ τ⁰, (1 - ᾱᵢ) I) (Ho et al. 2020, §2.2).

        Args:
            x0: τ⁰ normalisé, forme (B, H, C).
            k: (B,) indices k = i - 1 ∈ {0..N-1}, un par trajectoire.
            noise: ε de même forme que x0 ; tiré selon N(0, I) si None.
        """
        if noise is None:
            noise = torch.randn_like(x0)
        return (
            self.per_row(self.sqrt_alphas_cumprod, k, x0.ndim) * x0
            + self.per_row(self.sqrt_one_minus_alphas_cumprod, k, x0.ndim) * noise
        )
