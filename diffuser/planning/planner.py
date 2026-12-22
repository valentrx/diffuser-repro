"""Planner : interface figée avec le binôme (CLAUDE.md, « Interfaces avec le binôme »).

    planner = Planner.from_checkpoints("runs/hopper/checkpoint.pt", "runs/hopper_value/checkpoint.pt")
    planner.reset()                       # début d'épisode
    action = planner.plan(state, None)    # état brut (ds,) -> action brute (da,), float32

Algorithme 1 (boucle « while not done ») : à chaque appel en mode receding,
    1. normaliser l'état observé s ;
    2. échantillonner `batch_size` plans avec s₀ = s imposé (ligne 10), guidés par J_φ (ligne 8) ;
    3. garder le plan de plus grand retour prédit ;
    4. dé-normaliser et renvoyer sa première action (ligne 11).

Modes (planning.mode) :
    receding  : re-planifie à chaque appel (Algorithme 1) ;
    open_loop : planifie une fois puis renvoie a₀, a₁, ... ; re-planifie après H actions ou reset() ;
    warm_start: comme receding, mais chaque appel (sauf le 1er et après reset()) part des plans
                précédents décalés d'un pas et re-bruités au niveau K : K pas au lieu de N (§5.4).

Échantillonneur (planning.sampler), indépendant du mode :
    ddpm : Algorithme 1 (N pas, ou K en warm-start) ;
    ddim : Song et al. 2021 (S = n_sampling_steps pas, ou min(S, K) en warm-start), étape 11.
"""

import dataclasses
from pathlib import Path

import numpy as np
import torch

from diffuser.data.normalization import DatasetNormalizer
from diffuser.diffusion.ddim import ddim_sample
from diffuser.diffusion.model import GaussianDiffusion
from diffuser.planning.guidance import ValueGuide, sort_plans
from diffuser.training.checkpoint import load_diffusion, load_value
from diffuser.utils.device import NP_DTYPE


class Planner:
    """Planificateur Diffuser : états et actions NON normalisés, en float32."""

    def __init__(self, diffusion: GaussianDiffusion, normalizer: DatasetNormalizer, cfg,
                 value_model=None):
        """
        Args:
            diffusion: modèle de diffusion (poids EMA, mode eval) ; voir load_diffusion.
            normalizer: statistiques des données d'entraînement.
            cfg: Config ; utilise model.horizon, planning et guidance.
            value_model: J_φ (load_value) ; None = plans non guidés.
        """
        self.diffusion = diffusion
        self.normalizer = normalizer
        self.cfg = cfg
        self.horizon = cfg.model.horizon
        self.mode = cfg.planning.mode
        self.batch_size = cfg.planning.batch_size
        self.warm_start_steps = cfg.planning.warm_start_steps
        self.warm_start_source = cfg.planning.warm_start_source
        self.sampler = cfg.planning.sampler
        self.n_sampling_steps = cfg.planning.n_sampling_steps
        self.eta = cfg.planning.eta
        self.device = diffusion.schedule.betas.device
        self.guide = None if value_model is None else ValueGuide.from_config(value_model, cfg.guidance)
        self.reset()

    @classmethod
    def from_checkpoints(cls, diffusion_path: str | Path, value_path: str | Path | None = None,
                         device=None, cfg=None) -> "Planner":
        """Construit le Planner depuis les checkpoints (poids EMA, CLAUDE.md).

        Args:
            cfg: Config optionnelle dont les sections `planning` et `guidance` remplacent
                celles du checkpoint (régler α ou le mode sans réentraîner).
        """
        loaded = load_diffusion(diffusion_path, device=device)
        base = loaded.cfg
        if cfg is not None:
            base = dataclasses.replace(base, planning=cfg.planning, guidance=cfg.guidance)
        value_model = None
        if value_path is not None:
            device = loaded.diffusion.schedule.betas.device
            loaded_value = load_value(value_path, device=device)
            if loaded_value.cfg.model.horizon != base.model.horizon:
                raise ValueError("J_φ et le modèle de diffusion doivent avoir le même horizon H")
            value_model = loaded_value.model
        return cls(loaded.diffusion, loaded.normalizer, base, value_model)

    # ------------------------------------------------------------ interface figée

    def reset(self) -> None:
        """Début d'épisode : oublie le plan en cours."""
        self._actions = None  # actions brutes du plan en cours (open_loop)
        self._cursor = 0
        self._prev_plans = None  # plans NORMALISÉS (B, H, C) du dernier appel (warm_start)
        self.last_plan = None  # {"observations" (H, ds), "actions" (H, da), "value"} bruts
        self.last_values = None  # valeurs J_φ des plans du dernier batch (triées)

    def plan(self, state: np.ndarray, goal: np.ndarray | None = None) -> np.ndarray:
        """Action brute (da,) float32 pour l'état brut `state` (ds,).

        Args:
            goal: but brut, (k,) sur goal_dims ou état complet (ds,) ; seulement si le
                modèle a été entraîné avec goal_conditioning.
        """
        state = self._check_state(state)
        if self.mode == "receding":
            return self._make_plan(state, goal)[0]
        if self.mode == "open_loop":
            if self._actions is None or self._cursor >= len(self._actions):
                self._actions, self._cursor = self._make_plan(state, goal), 0
            action = self._actions[self._cursor]
            self._cursor += 1
            return action
        # warm_start (la config n'accepte pas d'autre mode)
        return self._make_plan(state, goal, warm=True)[0]

    # ------------------------------------------------------------ détails

    def _check_state(self, state) -> np.ndarray:
        state = np.asarray(state, dtype=NP_DTYPE)
        if state.shape != (self.diffusion.observation_dim,):
            raise ValueError(f"état de forme {state.shape}, attendu ({self.diffusion.observation_dim},)")
        if not np.isfinite(state).all():
            raise ValueError("l'état contient des valeurs non finies")
        return state

    def _normalized_goal(self, goal):
        """But normalisé (ds,) en tenseur, ou None ; seules les cases goal_dims comptent."""
        if goal is None:
            if self.diffusion.goal_conditioning:
                raise ValueError("le modèle a été entraîné avec goal_conditioning : un but est requis")
            return None
        if not self.diffusion.goal_conditioning:
            raise ValueError("but fourni, mais le modèle a été entraîné sans goal_conditioning")
        ds = self.diffusion.observation_dim
        dims = list(range(ds)) if self.diffusion.goal_dims is None else list(self.diffusion.goal_dims)
        goal = np.asarray(goal, dtype=NP_DTYPE)
        if goal.shape == (ds,):
            full = goal
        elif goal.shape == (len(dims),):
            full = np.zeros(ds, dtype=NP_DTYPE)
            full[dims] = goal
        else:
            raise ValueError(f"but de forme {goal.shape}, attendu ({len(dims)},) ou ({ds},)")
        # Normalisation dimension par dimension : les cases hors but n'influent pas.
        normed = self.normalizer.normalize(full[None], "observations")[0]
        return torch.from_numpy(normed).to(self.device)

    def _warm_start_plans(self) -> torch.Tensor:
        """Point de départ du warm-start : plans précédents décalés d'un pas (B, H, C), normalisés.

        L'ancien plan commence à l'état d'il y a un pas : on retire sa 1re ligne et on
        duplique la dernière pour garder H lignes. s₀ sera ensuite réimposé par inpainting.
        """
        # ÉCART article : §5.4 dit seulement « reuse previously generated plans ». Le décalage
        # d'un pas et la duplication de la dernière ligne sont un choix projet (pas de code officiel).
        shifted = torch.cat([self._prev_plans[:, 1:], self._prev_plans[:, -1:]], dim=1)
        if self.warm_start_source == "best":
            # plans triés par valeur décroissante (étape 8) : le 1er est le plan exécuté
            shifted = shifted[:1].expand_as(shifted).clone()
        return shifted

    def _sample(self, s0: torch.Tensor, goal_t, start: dict) -> torch.Tensor:
        """B plans normalisés (B, H, C), guidés si J_φ est fourni, par l'échantillonneur choisi."""
        if self.sampler == "ddim":
            # Étape 11 : S pas DDIM au lieu de N, guidage par le bruit (guide_epsilon).
            return ddim_sample(self.diffusion, s0, self.horizon, self.batch_size, goal=goal_t,
                               n_steps=self.n_sampling_steps, eta=self.eta, guide=self.guide, **start)
        # DDPM, Algorithme 1 (guidage guide_mean dans p_sample).
        return self.diffusion.sample(s0, horizon=self.horizon, batch_size=self.batch_size,
                                     goal=goal_t, guide=self.guide, **start)

    def _make_plan(self, state: np.ndarray, goal, warm: bool = False) -> np.ndarray:
        """Échantillonne un batch de plans, garde le meilleur ; renvoie ses actions brutes (H, da).

        warm=True (mode warm_start) : part des plans précédents s'il y en a (§5.4).
        """
        s0 = torch.from_numpy(self.normalizer.normalize(state[None], "observations")[0]).to(self.device)
        goal_t = self._normalized_goal(goal)
        start = {}
        if warm and self._prev_plans is not None:
            start = {"x_start": self._warm_start_plans(), "start_step": self.warm_start_steps}
        plans = self._sample(s0, goal_t, start)
        if self.guide is not None:
            # Algorithme 1, ligne 8 : plans guidés, triés par valeur décroissante (étape 8).
            plans, values = sort_plans(self.guide, plans)
            self.last_values = values.cpu().numpy()
        else:
            self.last_values = None
        if warm:
            self._prev_plans = plans  # normalisés, sur le device, triés si guidés

        best = plans[0].cpu().numpy()
        ds = self.diffusion.observation_dim
        # Dé-normaliser avant de renvoyer (CLAUDE.md, « Pièges à surveiller »).
        actions = self.normalizer.unnormalize(best[:, ds:], "actions")
        # ÉCART article/code : en Maze2D, le code suit les ÉTATS planifiés avec un contrôleur
        # propre à l'environnement (branche maze2d, scripts/plan_maze2d.py) ; on renvoie les
        # actions du plan, et last_plan donne les états pour écrire ce contrôleur si besoin.
        self.last_plan = {
            "observations": self.normalizer.unnormalize(best[:, :ds], "observations"),
            "actions": actions,
            "value": None if self.last_values is None else float(self.last_values[0]),
        }
        return actions
