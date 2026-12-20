"""Rechargement d'un modèle entraîné pour échantillonner ou planifier.

Par défaut on recharge les poids EMA : on planifie avec θ_EMA, pas avec les
poids bruts (CLAUDE.md, « Pièges à surveiller »).

Exemple :
    loaded = load_diffusion("runs/hopper_small/checkpoint.pt")
    s0 = torch.from_numpy(loaded.normalizer.normalize(state, "observations"))
    plans = loaded.diffusion.sample(s0.to(device), horizon=loaded.cfg.model.horizon)
"""

from pathlib import Path
from typing import NamedTuple

import torch

from diffuser.data.normalization import DatasetNormalizer
from diffuser.diffusion.model import GaussianDiffusion
from diffuser.models.value import ValueModel
from diffuser.utils.config import Config, config_from_dict
from diffuser.utils.device import get_device


def _read(path, device, expected_kind: str):
    """Lit le checkpoint, vérifie son type et reconstruit la config."""
    # weights_only=False : le checkpoint contient des tableaux numpy (normaliseur) ;
    # ne charger que nos propres fichiers.
    state = torch.load(path, map_location="cpu", weights_only=False)
    kind = state.get("kind", "diffusion")
    if kind != expected_kind:
        raise ValueError(f"{path} : checkpoint de type {kind!r}, attendu {expected_kind!r}")
    cfg = config_from_dict(state["config"], name=Path(path).name)
    device = get_device(cfg.run.device) if device is None else torch.device(device)
    return state, cfg, device


class LoadedModel(NamedTuple):
    diffusion: GaussianDiffusion  # en mode eval, sans gradient
    normalizer: DatasetNormalizer  # statistiques des données d'entraînement
    cfg: Config


def load_diffusion(path: str | Path, device=None, use_ema: bool = True) -> LoadedModel:
    """Recharge modèle, normaliseur et config depuis un checkpoint de Trainer.save.

    Args:
        path: fichier checkpoint.pt.
        device: device de calcul ; par défaut cfg.run.device (automatique si None).
        use_ema: True (par défaut) pour les poids EMA, False pour les poids bruts.
    """
    state, cfg, device = _read(path, device, expected_kind="diffusion")
    dims = state["dims"]
    diffusion = GaussianDiffusion.from_config(
        cfg, dims["observation_dim"], dims["action_dim"], dims["goal_dims"]
    )
    diffusion.load_state_dict(state["ema" if use_ema else "model"])
    diffusion.to(device).eval().requires_grad_(False)
    return LoadedModel(diffusion, DatasetNormalizer.from_state_dict(state["normalizer"]), cfg)


class LoadedValue(NamedTuple):
    model: ValueModel  # J_φ en mode eval, sans gradient
    cfg: Config


def load_value(path: str | Path, device=None, use_ema: bool = True) -> LoadedValue:
    """Recharge J_φ (poids EMA par défaut) depuis un checkpoint de ValueTrainer.save."""
    state, cfg, device = _read(path, device, expected_kind="value")
    dims = state["dims"]
    model = ValueModel.from_config(cfg, dims["observation_dim"], dims["action_dim"])
    model.load_state_dict(state["ema" if use_ema else "model"])
    model.to(device).eval().requires_grad_(False)
    return LoadedValue(model, cfg)
