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
    warm_start: étape 10 (option), pas encore implémenté.
"""

import dataclasses
from pathlib import Path

import numpy as np
import torch

from diffuser.data.normalization import DatasetNormalizer
from diffuser.diffusion.model import GaussianDiffusion
from diffuser.planning.guidance import ValueGuide, guided_sample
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
        raise NotImplementedError("planning.mode = warm_start : étape 10 (option), pas encore implémentée")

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

    def _make_plan(self, state: np.ndarray, goal) -> np.ndarray:
        """Échantillonne un batch de plans, garde le meilleur ; renvoie ses actions brutes (H, da)."""
        s0 = torch.from_numpy(self.normalizer.normalize(state[None], "observations")[0]).to(self.device)
        goal_t = self._normalized_goal(goal)
        if self.guide is not None:
            # Algorithme 1, ligne 8 : plans guidés, triés par valeur décroissante (étape 8).
            plans, values = guided_sample(self.diffusion, self.guide, s0, self.horizon,
                                          self.batch_size, goal=goal_t)
            self.last_values = values.cpu().numpy()
        else:
            plans = self.diffusion.sample(s0, horizon=self.horizon, batch_size=self.batch_size, goal=goal_t)
            self.last_values = None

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
