"""Modèle de diffusion : U-Net + schéma de bruit + perte simplifiée (§3.1).

Un pas de la perte (§3.1, Ho et al. 2020) :
    k ~ U{0..N-1}  (k = i - 1, i ~ U{1..N})      ε ~ N(0, I)
    τⁱ = √ᾱᵢ τ⁰ + √(1 - ᾱᵢ) ε                     (étape 4)
    L(θ) = ‖ε - ε_θ(τⁱ, k)‖²                       (ou ‖τ⁰ - τ⁰_θ‖² si predict_epsilon = False)

Exemple : H = 32, Hopper (ds = 11, da = 3). Les cases imposées (s₀, et le but
si goal_conditioning) restent propres dans l'entrée du réseau et ont un poids 0.

Échantillonnage (Algorithme 1 sans guidage, étape 6) : de τᴺ ~ N(0, I) à τ⁰,
pour k = N-1, ..., 0 :
    τ̂⁰ = √(1/ᾱ) τⁱ - √(1/ᾱ - 1) ε_θ(τⁱ, k)                (ou τ̂⁰ = sortie du réseau)
    μ  = c₁ τ̂⁰ + c₂ τⁱ                                     (Algorithme 1, ligne 6)
    τⁱ⁻¹ ~ N(μ, Σⁱ), sans bruit au dernier pas            (ligne 8, sans guidage)
    cases imposées (s₀, but) <- valeurs propres            (ligne 10, §3.3)
"""

import torch
from torch import nn

from diffuser.diffusion.schedule import DiffusionSchedule
from diffuser.models.unet import TemporalUnet
from diffuser.utils.device import DTYPE


class GaussianDiffusion(nn.Module):
    """Regroupe le réseau ε_θ (ou τ⁰_θ) et le DiffusionSchedule.

    Les fenêtres τ ont la forme (B, H, C), C = ds + da, chaque ligne valant
    [s_t, a_t] (éq. 2) : l'état occupe les colonnes [0, ds), l'action [ds, C).
    """

    def __init__(self, model: nn.Module, schedule: DiffusionSchedule, observation_dim: int,
                 action_dim: int, predict_epsilon: bool, action_weight: float,
                 goal_conditioning: bool, goal_dims: tuple[int, ...] | None,
                 clip_denoised: bool, reverse_variance: str):
        super().__init__()
        self.model = model
        self.schedule = schedule
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.transition_dim = observation_dim + action_dim
        self.predict_epsilon = predict_epsilon
        self.action_weight = action_weight
        self.goal_conditioning = goal_conditioning
        self.goal_dims = None if goal_dims is None else tuple(int(d) for d in goal_dims)
        self.clip_denoised = clip_denoised
        self.reverse_variance = reverse_variance

    @classmethod
    def from_config(cls, cfg, observation_dim: int, action_dim: int,
                    goal_dims=None) -> "GaussianDiffusion":
        """Construit U-Net et schéma depuis la config complète."""
        model = TemporalUnet.from_config(cfg.model, observation_dim + action_dim)
        schedule = DiffusionSchedule.from_config(cfg.diffusion)
        return cls(model, schedule, observation_dim, action_dim,
                   cfg.diffusion.predict_epsilon, cfg.diffusion.action_weight,
                   cfg.diffusion.goal_conditioning, goal_dims,
                   cfg.diffusion.clip_denoised, cfg.diffusion.reverse_variance)

    # ------------------------------------------------------------ cases imposées

    def condition_mask(self, horizon: int) -> torch.Tensor:
        """Booléen (H, C) : True sur les cases imposées par inpainting (§3.3).

        - s₀ : tout l'état au pas 0 (Algorithme 1, ligne 10) ;
        - si goal_conditioning : l'état final s_{H-1} sur goal_dims, ou sur tout
          l'état si goal_dims vaut None (branche maze2d, GoalDataset, sequence.py:94-103).
        """
        mask = torch.zeros(horizon, self.transition_dim, dtype=torch.bool,
                           device=self.schedule.betas.device)
        mask[0, : self.observation_dim] = True
        if self.goal_conditioning:
            dims = range(self.observation_dim) if self.goal_dims is None else self.goal_dims
            mask[horizon - 1, list(dims)] = True
        return mask

    def apply_conditioning(self, x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Remplace les cases imposées de x par celles de `values` (mêmes formes (B, H, C))."""
        return torch.where(self.condition_mask(x.shape[1]), values, x)

    def loss_weights(self, horizon: int) -> torch.Tensor:
        """Poids (H, C) de l'erreur quadratique.

        - 1 partout (§3.1) ;
        - action_weight sur a₀ ;
        - 0 sur les cases imposées.
        """
        weights = torch.ones(horizon, self.transition_dim, dtype=DTYPE,
                             device=self.schedule.betas.device)
        # ÉCART article/code : l'article ne pondère pas ; le code multiplie l'erreur
        # sur a₀ par action_weight (refs/diffuser/diffuser/models/diffusion.py:118-119).
        weights[0, self.observation_dim:] = self.action_weight
        # ÉCART article/code : les cases imposées sont propres dans l'entrée du réseau
        # (comme diffusion.py:212) mais, au lieu de les recopier dans la sortie
        # (diffusion.py:215, qui n'a de sens que si le réseau prédit τ⁰), on les
        # retire de la perte : leur bruit ε n'est pas visible par le réseau.
        weights[self.condition_mask(horizon)] = 0.0
        return weights

    # ------------------------------------------------------------ perte

    def loss(self, x0: torch.Tensor, k: torch.Tensor | None = None,
             noise: torch.Tensor | None = None) -> torch.Tensor:
        """Perte simplifiée de §3.1 sur un batch τ⁰ normalisé de forme (B, H, C).

        Args:
            x0: τ⁰ normalisé.
            k: (B,) indices k = i - 1 ; tirés uniformément dans {0..N-1} si None.
            noise: ε ; tiré selon N(0, I) si None.
        """
        batch, horizon, _ = x0.shape
        if k is None:
            # §3.1 : i ~ U{1..N}, soit k = i - 1 ~ U{0..N-1}.
            k = torch.randint(0, self.schedule.n_steps, (batch,), device=x0.device)
        if noise is None:
            noise = torch.randn_like(x0)

        x_noisy = self.schedule.q_sample(x0, k, noise)  # τⁱ (étape 4)
        x_noisy = self.apply_conditioning(x_noisy, x0)  # s₀ (et le but) propres
        prediction = self.model(x_noisy, k)

        target = noise if self.predict_epsilon else x0
        # Moyenne sur tous les éléments, comme helpers.py:165 ; l'article écrit ‖·‖²
        # (une somme) : les deux ne diffèrent que du facteur constant H·C.
        return (self.loss_weights(horizon) * (prediction - target) ** 2).mean()

    # ------------------------------------------------------------ échantillonnage (étape 6)

    def predict_x0(self, x: torch.Tensor, k: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """Estimation τ̂⁰ à partir de la sortie du réseau (diffusion.py:124-135).

        Mode ε : τ̂⁰ = √(1/ᾱᵢ) τⁱ - √(1/ᾱᵢ - 1) ε_θ  (inverse de q_sample) ; mode τ⁰ : la sortie.
        """
        if not self.predict_epsilon:
            return output
        s = self.schedule
        return (s.per_row(s.sqrt_recip_alphas_cumprod, k, x.ndim) * x
                - s.per_row(s.sqrt_recipm1_alphas_cumprod, k, x.ndim) * output)

    def p_mean_variance(self, x: torch.Tensor, k: torch.Tensor):
        """Moyenne μ (B, H, C) et variance Σⁱ (B, 1, 1) de p_θ(τⁱ⁻¹ | τⁱ) (Algorithme 1, ligne 6).

        L'étape 8 (guidage) ajoutera α Σ ∇J à cette moyenne.
        """
        s = self.schedule
        x0_hat = self.predict_x0(x, k, self.model(x, k))
        if self.clip_denoised:
            # Seulement avec le normaliseur limits (données dans [-1, 1]), vérifié par la config.
            x0_hat = x0_hat.clamp(-1.0, 1.0)  # diffusion.py:149-150
        mean = (s.per_row(s.posterior_mean_coef1, k, x.ndim) * x0_hat
                + s.per_row(s.posterior_mean_coef2, k, x.ndim) * x)
        # ÉCART article/code : l'article dit seulement que Σⁱ « suit le schéma cosinus ».
        # Le code prend la variance a posteriori β̃ᵢ (diffusion.py:77-83) ; "beta" prend βᵢ.
        variances = s.posterior_variance if self.reverse_variance == "beta_tilde" else s.betas
        return mean, s.per_row(variances, k, x.ndim)

    def p_sample(self, x: torch.Tensor, k: torch.Tensor, guide=None) -> torch.Tensor:
        """Un pas τⁱ -> τⁱ⁻¹ ~ N(μ, Σⁱ) (Algorithme 1, ligne 8).

        Avec un guide (étape 8) : μ est remplacé par guide.guide_mean(μ, Σⁱ, k) = μ + α Σⁱ ∇J(μ).
        """
        mean, variance = self.p_mean_variance(x, k)
        if guide is not None:
            mean = guide.guide_mean(mean, variance, k)
        # Pas de bruit au dernier pas, k = 0 (i = 1) : diffusion.py:24-26.
        not_last = (k > 0).to(x.dtype).reshape(-1, *([1] * (x.ndim - 1)))
        return mean + not_last * variance.sqrt() * torch.randn_like(x)

    def _condition_values(self, s0: torch.Tensor, goal, batch_size: int, horizon: int) -> torch.Tensor:
        """Tenseur (B, H, C) portant s₀ (pas 0) et le but (pas H-1) aux cases imposées."""
        if goal is not None and not self.goal_conditioning:
            raise ValueError("but fourni, mais le modèle est sans goal_conditioning")
        if goal is None and self.goal_conditioning:
            raise ValueError("goal_conditioning est actif : un but doit être fourni")
        values = torch.zeros(batch_size, horizon, self.transition_dim, dtype=DTYPE,
                             device=self.schedule.betas.device)
        values[:, 0, : self.observation_dim] = s0
        if goal is not None:
            values[:, horizon - 1, : self.observation_dim] = goal  # seules les cases du masque comptent
        return values

    def _initial_plans(self, batch_size: int, horizon: int, x_start, start_step) -> tuple[torch.Tensor, int]:
        """Point de départ du débruitage et nombre de pas à faire.

        - Sans x_start : τᴺ ~ N(0, I) et N pas (Algorithme 1, ligne 3).
        - Avec x_start (warm-start, §5.4) : τᴷ ~ q(τᴷ | x_start) et K = start_step pas.
          Le pas K de l'article correspond à k = K - 1 dans le code.
        """
        device = self.schedule.betas.device
        if x_start is None:
            if start_step is not None:
                raise ValueError("start_step exige x_start (plans à re-bruiter)")
            noise = torch.randn(batch_size, horizon, self.transition_dim, dtype=DTYPE, device=device)
            return noise, self.schedule.n_steps
        if start_step is None or not 1 <= start_step <= self.schedule.n_steps:
            raise ValueError(f"start_step doit être dans [1, {self.schedule.n_steps}], reçu {start_step}")
        if x_start.shape != (batch_size, horizon, self.transition_dim):
            raise ValueError(f"x_start de forme {tuple(x_start.shape)}, "
                             f"attendu {(batch_size, horizon, self.transition_dim)}")
        # §5.4 : « run a limited number of forward diffusion steps from a previously generated plan ».
        k = torch.full((batch_size,), start_step - 1, dtype=torch.long, device=device)
        return self.schedule.q_sample(x_start.to(DTYPE), k), start_step

    @torch.no_grad()
    def sample(self, s0: torch.Tensor, horizon: int, batch_size: int = 1, goal=None,
               return_chain: bool = False, guide=None, x_start=None, start_step=None):
        """Échantillonne des plans (B, H, C) normalisés, avec inpainting de s₀ (et du but).

        Args:
            s0: état initial NORMALISÉ, (ds,) ou (B, ds).
            horizon: H (multiple de 2^(len(dim_mults) - 1)).
            batch_size: nombre de plans B.
            goal: état but NORMALISÉ (ds,) ou (B, ds), seulement si goal_conditioning ;
                seules les dimensions goal_dims sont imposées.
            return_chain: renvoyer aussi la chaîne (B, K+1, H, C), du départ à τ⁰ (K = N sans warm-start).
            guide: ValueGuide optionnel (étape 8) ; None = échantillonnage non guidé.
            x_start: plans NORMALISÉS (B, H, C) à re-bruiter (warm-start, étape 10) ; None = bruit pur.
            start_step: K ∈ {1..N}, nombre de pas de débruitage depuis x_start.
        """
        values = self._condition_values(s0, goal, batch_size, horizon)
        device = self.schedule.betas.device
        # Algorithme 1, ligne 3 : τᴺ ~ N(0, I) (ou τᴷ re-bruité), puis inpainting (diffusion.py:163-164).
        x, n_steps = self._initial_plans(batch_size, horizon, x_start, start_step)
        x = self.apply_conditioning(x, values)
        chain = [x] if return_chain else None
        # Algorithme 1, ligne 4 : i = N, ..., 1, soit k = i - 1 = N-1, ..., 0 (K-1, ..., 0 en warm-start).
        for k in reversed(range(n_steps)):
            steps = torch.full((batch_size,), k, dtype=torch.long, device=device)
            x = self.p_sample(x, steps, guide)
            x = self.apply_conditioning(x, values)  # Algorithme 1, ligne 10 ; §3.3
            if return_chain:
                chain.append(x)
        if return_chain:
            return x, torch.stack(chain, dim=1)
        return x
