"""Normalisation des états et des actions, dimension par dimension.

L'article ne précise pas la normalisation. On reprend les deux variantes du code
officiel (refs/diffuser/diffuser/datasets/normalization.py) :
- "gaussian" (locomotion, config/locomotion.py:37) : x̃ = (x - μ) / σ ;
- "limits"   (Maze2D, branche maze2d)              : [min, max] -> [-1, 1].

Exemple (gaussian) : une vitesse de moyenne 3 et d'écart-type 5 devient
x̃ = (8 - 3) / 5 = 1 pour x = 8, et unnormalize(1) redonne 8.

Les statistiques sont calculées sur les M pas réels du .npz. Le Planner
dé-normalise l'action avec les mêmes statistiques (state_dict / from_state_dict).
Tout reste en float32 (numpy) ; le passage aux tenseurs torch se fait ailleurs.
"""

import numpy as np

from diffuser.utils.device import NP_DTYPE

NORMALIZERS = ("gaussian", "limits")
FIELDS = ("observations", "actions")

# En dessous de cet écart, une dimension est considérée comme constante.
_CONSTANT_EPS = 1e-6


class GaussianNormalizer:
    """Centre et réduit chaque dimension : x̃ = (x - μ) / σ."""

    kind = "gaussian"

    def __init__(self, means: np.ndarray, stds: np.ndarray):
        self.means = np.asarray(means, dtype=NP_DTYPE)
        self.stds = np.asarray(stds, dtype=NP_DTYPE)

    @classmethod
    def fit(cls, x: np.ndarray) -> "GaussianNormalizer":
        """Calcule μ et σ par dimension sur x de forme (M, d)."""
        stds = x.std(axis=0)
        # ÉCART article/code : le code officiel divise par σ = 0 pour une dimension
        # constante (normalization.py:146). On prend σ = 1 sur cette dimension seulement.
        stds = np.where(stds < _CONSTANT_EPS, 1.0, stds)
        return cls(x.mean(axis=0), stds)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.means) / self.stds).astype(NP_DTYPE)

    def unnormalize(self, x: np.ndarray) -> np.ndarray:
        return (x * self.stds + self.means).astype(NP_DTYPE)

    def state_dict(self) -> dict:
        return {"kind": self.kind, "means": self.means, "stds": self.stds}


class LimitsNormalizer:
    """Ramène chaque dimension de [min, max] vers [-1, 1]."""

    kind = "limits"

    def __init__(self, mins: np.ndarray, maxs: np.ndarray):
        self.mins = np.asarray(mins, dtype=NP_DTYPE)
        self.maxs = np.asarray(maxs, dtype=NP_DTYPE)

    @classmethod
    def fit(cls, x: np.ndarray) -> "LimitsNormalizer":
        """Calcule min et max par dimension sur x de forme (M, d)."""
        mins, maxs = x.min(axis=0), x.max(axis=0)
        # ÉCART article/code : SafeLimitsNormalizer élargit TOUTES les dimensions
        # dès qu'une seule est constante (normalization.py:184-191). On élargit
        # [c, c] en [c - 1, c + 1] sur la dimension constante seulement (c -> 0).
        constant = (maxs - mins) < _CONSTANT_EPS
        return cls(np.where(constant, mins - 1.0, mins), np.where(constant, maxs + 1.0, maxs))

    def normalize(self, x: np.ndarray) -> np.ndarray:
        unit = (x - self.mins) / (self.maxs - self.mins)  # [min, max] -> [0, 1]
        return (2.0 * unit - 1.0).astype(NP_DTYPE)  # [0, 1] -> [-1, 1]

    def unnormalize(self, x: np.ndarray) -> np.ndarray:
        # Pas de clip ici, contrairement à normalization.py:168-170 : la contrainte
        # de rester dans [-1, 1] sera traitée à l'échantillonnage (étape 6).
        unit = (x + 1.0) / 2.0
        return (unit * (self.maxs - self.mins) + self.mins).astype(NP_DTYPE)

    def state_dict(self) -> dict:
        return {"kind": self.kind, "mins": self.mins, "maxs": self.maxs}


_CLASSES = {cls.kind: cls for cls in (GaussianNormalizer, LimitsNormalizer)}


def _normalizer_class(kind: str):
    if kind not in _CLASSES:
        raise ValueError(f"Normaliseur inconnu : {kind!r} (attendu : {', '.join(NORMALIZERS)})")
    return _CLASSES[kind]


class DatasetNormalizer:
    """Un normaliseur par champ : "observations" et "actions"."""

    def __init__(self, normalizers: dict):
        self.normalizers = normalizers

    @classmethod
    def fit(cls, observations: np.ndarray, actions: np.ndarray, kind: str) -> "DatasetNormalizer":
        norm_cls = _normalizer_class(kind)
        return cls({"observations": norm_cls.fit(observations), "actions": norm_cls.fit(actions)})

    def normalize(self, x: np.ndarray, key: str) -> np.ndarray:
        return self.normalizers[key].normalize(x)

    def unnormalize(self, x: np.ndarray, key: str) -> np.ndarray:
        return self.normalizers[key].unnormalize(x)

    def state_dict(self) -> dict:
        """Dictionnaire de tableaux numpy, sauvegardable avec le checkpoint."""
        return {key: norm.state_dict() for key, norm in self.normalizers.items()}

    @classmethod
    def from_state_dict(cls, state: dict) -> "DatasetNormalizer":
        normalizers = {}
        for key in FIELDS:
            params = dict(state[key])
            norm_cls = _normalizer_class(params.pop("kind"))
            normalizers[key] = norm_cls(**params)
        return cls(normalizers)
