"""Échantillonneur DDIM (Song, Meng & Ermon, ICLR 2021), EN PLUS du DDPM (étape 11).

Même réseau ε_θ, même entraînement : seule la boucle d'échantillonnage change. On ne visite
qu'une sous-suite de S niveaux de bruit parmi les N (DDIM, §4.2).

Notation : le α_t de l'article DDIM est notre ᾱ (`alphas_cumprod`) ; voir leur Annexe C
(« we have used the notation αt to represent the variable ᾱt in Ho et al. »). Indices du code :
k = i - 1 ∈ {0..N-1} ; après le dernier pas, ᾱ = 1 (DDIM : « we define α0 := 1 »).

Un pas de k_c (courant) vers k_p (suivant dans la sous-suite), éq. (12) et (16) :
    τ̂⁰ = (τ - √(1-ᾱ_c) ε̂) / √ᾱ_c                              « predicted x0 »
    σ  = η √((1-ᾱ_p)/(1-ᾱ_c)) √(1 - ᾱ_c/ᾱ_p)                  éq. (16)
    τ' = √ᾱ_p τ̂⁰ + √(1-ᾱ_p-σ²) ε̂ + σ z                        éq. (12)
η = 0 : DDIM déterministe ; η = 1 et S = N : même loi que notre DDPM avec β̃ (test_step11).

Exemple (N = 20, S = 5) : niveaux k = 19, 14, 10, 5, 0, soit 5 appels au réseau au lieu de 20.
"""

import torch

from diffuser.diffusion.model import GaussianDiffusion
from diffuser.utils.device import DTYPE


def ddim_timesteps(start_k: int, n_steps: int) -> list[int]:
    """Sous-suite décroissante de n_steps indices k, de start_k à 0 inclus.

    Exemple : ddim_timesteps(19, 5) = [19, 14, 10, 5, 0].
    # ÉCART article : variante de la sélection « linéaire » de DDIM (Annexe D.2, τᵢ = ⌊c·i⌋) :
    # on arrondit un linspace pour contenir TOUJOURS le bruit pur (start_k) et k = 0.
    """
    if not 1 <= n_steps <= start_k + 1:
        raise ValueError(f"n_steps doit être dans [1, {start_k + 1}], reçu {n_steps}")
    if n_steps == 1:
        return [start_k]
    # Écart entre deux valeurs ≥ 1, donc les arrondis sont distincts et décroissants.
    return [round(start_k - j * start_k / (n_steps - 1)) for j in range(n_steps)]


def _alpha_bar(diffusion: GaussianDiffusion, k: torch.Tensor, ndim: int) -> torch.Tensor:
    """ᾱ[k] remis en forme (B, 1, 1) ; vaut 1 pour k = -1 (après le dernier pas)."""
    abar = diffusion.schedule.alphas_cumprod
    values = torch.where(k >= 0, abar[k.clamp(min=0)], torch.ones_like(abar[0]))
    return values.reshape(-1, *([1] * (ndim - 1)))


def ddim_mean_std(diffusion: GaussianDiffusion, x: torch.Tensor, k_c: torch.Tensor, k_p: torch.Tensor,
                  eta: float, guide=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Moyenne (B, H, C) et écart-type σ (B, 1, 1) du pas DDIM τ^{k_c} -> τ^{k_p} (éq. 12, 16)."""
    a_c = _alpha_bar(diffusion, k_c, x.ndim)
    a_p = _alpha_bar(diffusion, k_p, x.ndim)
    output = diffusion.model(x, k_c)
    if diffusion.predict_epsilon:
        eps = output
    else:  # le réseau prédit τ⁰ : on en déduit ε̂ (inverse de q_sample)
        eps = (x - a_c.sqrt() * output) / (1 - a_c).sqrt()
    if guide is not None:
        # Guidage par le bruit (Dhariwal & Nichol 2021, §4.2) : ε̂ ← ε̂ - α √(1-ᾱ_c) ∇J.
        eps = guide.guide_epsilon(eps, x, k_c, a_c)
    x0_hat = (x - (1 - a_c).sqrt() * eps) / a_c.sqrt()  # « predicted x0 », éq. (12)
    if diffusion.clip_denoised:
        x0_hat = x0_hat.clamp(-1.0, 1.0)  # comme le DDPM (model.py, p_mean_variance)
        # ε̂ recalculé depuis τ̂⁰ coupé : le pas reste celui du DDPM pour η = 1 (même identité).
        eps = (x - a_c.sqrt() * x0_hat) / (1 - a_c).sqrt()
    sigma = eta * ((1 - a_p) / (1 - a_c)).sqrt() * (1 - a_c / a_p).sqrt()  # éq. (16)
    direction = (1 - a_p - sigma**2).clamp(min=0.0).sqrt() * eps  # « direction pointing to x_t »
    return a_p.sqrt() * x0_hat + direction, sigma


@torch.no_grad()
def ddim_sample(diffusion: GaussianDiffusion, s0: torch.Tensor, horizon: int, batch_size: int = 1,
                goal=None, n_steps: int = 20, eta: float = 0.0, guide=None, x_start=None,
                start_step=None, return_chain: bool = False):
    """Plans (B, H, C) normalisés par DDIM, avec inpainting de s₀ (et du but) après chaque pas.

    Args:
        s0, goal: comme GaussianDiffusion.sample (NORMALISÉS).
        n_steps: S, nombre de pas DDIM (1 ≤ S ≤ N).
        eta: η ∈ [0, 1] (0 = déterministe, 1 = bruit du DDPM).
        guide: ValueGuide optionnel ; guidage par le bruit (guide_epsilon).
        x_start, start_step: warm-start (étape 10) ; les S pas sont pris parmi les K niveaux,
            soit min(S, K) pas.
        return_chain: renvoyer aussi la chaîne (B, pas + 1, H, C).
    """
    if not 0.0 <= eta <= 1.0:
        raise ValueError(f"eta doit être dans [0, 1], reçu {eta}")
    values = diffusion._condition_values(s0, goal, batch_size, horizon)
    device = diffusion.schedule.betas.device
    # Départ : τᴺ ~ N(0, I), ou plans précédents re-bruités au niveau K (warm-start).
    x, n_levels = diffusion._initial_plans(batch_size, horizon, x_start, start_step)
    x = diffusion.apply_conditioning(x, values)
    chain = [x] if return_chain else None

    ks = ddim_timesteps(n_levels - 1, min(n_steps, n_levels))
    for j, k in enumerate(ks):
        k_next = ks[j + 1] if j + 1 < len(ks) else -1  # -1 : après le dernier pas, ᾱ = 1
        k_c = torch.full((batch_size,), k, dtype=torch.long, device=device)
        k_p = torch.full((batch_size,), k_next, dtype=torch.long, device=device)
        mean, sigma = ddim_mean_std(diffusion, x, k_c, k_p, eta, guide)
        # η = 0 : aucun bruit tiré (DDIM déterministe) ; σ = 0 aussi au dernier pas.
        x = mean + sigma * torch.randn_like(x) if eta > 0 else mean
        x = diffusion.apply_conditioning(x, values)  # Algorithme 1, ligne 10 ; §3.3
        if return_chain:
            chain.append(x)
    x = x.to(DTYPE)
    if return_chain:
        return x, torch.stack(chain, dim=1)
    return x
