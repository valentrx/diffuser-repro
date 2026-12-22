"""Guidage de l'échantillonnage par le gradient du retour J_φ (§3.2, Algorithme 1, ligne 8).

Éq. (3) : p_θ(τⁱ⁻¹ | τⁱ, O_{1:T}) ≈ N(τⁱ⁻¹ ; μ + Σ g, Σ), g = ∇_τ J(μ).
Algorithme 1, ligne 8 : τⁱ⁻¹ ~ N(μ + α Σ ∇J(μ), Σⁱ).

On MAXIMISE J : le gradient est AJOUTÉ (+ α Σ ∇J). Exemple : si J_φ préfère les
vitesses élevées, chaque pas décale un peu la vitesse planifiée vers le haut ; la
poussée est proportionnelle à Σⁱ, donc nulle au dernier pas (β̃₁ = 0).
"""

import torch
from torch import nn

from diffuser.diffusion.model import GaussianDiffusion


class ValueGuide:
    """Applique μ ← μ + α Σⁱ ∇J(μ, k), n_guide_steps fois, pour les pas k ≥ t_stopgrad."""

    # ÉCART article/code : le code évalue le gradient en τⁱ (bruité) et modifie τⁱ AVANT de
    # calculer μ (refs/diffuser/diffuser/sampling/functions.py:17-29). On suit l'Algorithme 1 :
    # gradient en μ, ajouté à μ. n_guide_steps et t_stopgrad viennent du code (2 et 2,
    # config/locomotion.py:119-121) ; les YAML gardent 1 et 0, valeurs de l'Algorithme 1.
    def __init__(self, value_model: nn.Module, scale: float, n_guide_steps: int, t_stopgrad: int):
        """
        Args:
            value_model: J_φ, appelé comme value_model(τ (B, H, C), k (B,)) -> (B,).
            scale: α (Annexe C.7 : 0.1).
            n_guide_steps: nombre de pas de gradient par pas de débruitage.
            t_stopgrad: pas de guidage quand k < t_stopgrad (k = i - 1).
        """
        self.value_model = value_model
        self.scale = scale
        self.n_guide_steps = n_guide_steps
        self.t_stopgrad = t_stopgrad

    @classmethod
    def from_config(cls, value_model: nn.Module, guidance_cfg) -> "ValueGuide":
        return cls(value_model, guidance_cfg.scale, guidance_cfg.n_guide_steps, guidance_cfg.t_stopgrad)

    def gradient(self, x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """∇_τ J(τ, k), sans toucher aux poids de J_φ."""
        with torch.enable_grad():  # sample() est sous no_grad
            x = x.detach().requires_grad_(True)
            (grad,) = torch.autograd.grad(self.value_model(x, k).sum(), x)
        return grad

    def guide_mean(self, mean: torch.Tensor, variance: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """μ + α Σⁱ ∇J(μ) (Algorithme 1, ligne 8), ligne par ligne du batch."""
        active = (k >= self.t_stopgrad).to(mean.dtype).reshape(-1, *([1] * (mean.ndim - 1)))
        for _ in range(self.n_guide_steps):
            # Signe + : on maximise J (CLAUDE.md, « Pièges à surveiller »).
            mean = mean + active * self.scale * variance * self.gradient(mean, k)
        return mean.detach()

    def guide_epsilon(self, eps: torch.Tensor, x: torch.Tensor, k: torch.Tensor,
                      alpha_bar: torch.Tensor) -> torch.Tensor:
        """ε̂ - α √(1-ᾱ) ∇J(τ, k) : guidage du DDIM (étape 11), pour les pas k ≥ t_stopgrad.

        Retirer du bruit prédit revient à augmenter τ̂⁰ = (τ - √(1-ᾱ) ε̂)/√ᾱ dans la direction
        de ∇J : on MAXIMISE bien J. Avec η = 0 le DDIM n'a pas de variance Σⁱ, donc la forme
        μ + α Σⁱ ∇J de l'Algorithme 1 ne guiderait plus rien.
        """
        # ÉCART article : guidage absent de Diffuser et de DDIM ; forme de Dhariwal & Nichol
        # (2021, §4.2), gradient évalué en τⁱ (et non en μ comme l'Algorithme 1). Un seul pas
        # de gradient : n_guide_steps ne s'applique qu'au DDPM (guide_mean).
        active = (k >= self.t_stopgrad).to(eps.dtype).reshape(-1, *([1] * (eps.ndim - 1)))
        eps = eps - active * self.scale * (1 - alpha_bar).sqrt() * self.gradient(x, k)
        return eps.detach()

    @torch.no_grad()
    def values(self, plans: torch.Tensor) -> torch.Tensor:
        """J_φ(τ⁰, k = 0) de chaque plan (B,)."""
        k = torch.zeros(len(plans), dtype=torch.long, device=plans.device)
        return self.value_model(plans, k)


def sort_plans(guide: ValueGuide, plans: torch.Tensor):
    """Plans (B, H, C) et valeurs J_φ (B,), triés par valeur décroissante (sort_by_values,
    refs/diffuser/diffuser/models/diffusion.py:179). Sert au DDPM comme au DDIM."""
    values = guide.values(plans)
    order = torch.argsort(values, descending=True)
    return plans[order], values[order]


def guided_sample(diffusion: GaussianDiffusion, guide: ValueGuide, s0: torch.Tensor, horizon: int,
                  batch_size: int, goal=None, x_start=None, start_step=None):
    """Plans guidés (B, H, C) et leurs valeurs (B,), triés par valeur décroissante.

    Le premier plan est celui dont le retour prédit est le plus élevé ; c'est celui que le
    Planner exécute (refs/diffuser/diffuser/models/diffusion.py:179, sort_by_values).
    x_start et start_step : warm-start (étape 10), transmis à diffusion.sample.
    """
    plans = diffusion.sample(s0, horizon=horizon, batch_size=batch_size, goal=goal, guide=guide,
                             x_start=x_start, start_step=start_step)
    return sort_plans(guide, plans)
