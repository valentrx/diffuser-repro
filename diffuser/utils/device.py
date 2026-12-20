"""Choix du device de calcul, graine aléatoire et type flottant par défaut.

Exemple :
    >>> device = get_device()          # cuda si présent, sinon mps (Mac), sinon cpu
    >>> x = torch.zeros(4, dtype=DTYPE, device=device)

Note MPS (Mac) : si une opération PyTorch n'est pas implémentée sur MPS, PyTorch
lève une erreur. On peut alors la faire calculer sur CPU en lançant le script avec
la variable d'environnement ``PYTORCH_ENABLE_MPS_FALLBACK=1``. Toute opération
concernée doit être signalée dans le code à l'endroit où elle apparaît.
"""

import random

import numpy as np
import torch

# float32 partout : MPS ne gère pas float64 (voir CLAUDE.md, « Contraintes matérielles »).
DTYPE = torch.float32
NP_DTYPE = np.float32

_VALID_TYPES = ("cuda", "mps", "cpu")


def _is_available(device_type: str) -> bool:
    """Indique si un type de device ('cuda', 'mps' ou 'cpu') est utilisable ici."""
    if device_type == "cuda":
        return torch.cuda.is_available()
    if device_type == "mps":
        return torch.backends.mps.is_available()
    return device_type == "cpu"


def get_device(name: str | None = None) -> torch.device:
    """Renvoie le device de calcul.

    Args:
        name: None pour le choix automatique (cuda > mps > cpu), ou un nom
            explicite comme "cpu", "mps", "cuda" ou "cuda:1".

    Raises:
        ValueError: si le device demandé est inconnu ou indisponible. On ne
            replie jamais en silence sur un autre device.
    """
    if name is None:
        for device_type in _VALID_TYPES:
            if _is_available(device_type):
                return torch.device(device_type)

    device = torch.device(name)
    if device.type not in _VALID_TYPES:
        raise ValueError(f"Device inconnu : {name!r} (attendu : {', '.join(_VALID_TYPES)})")
    if not _is_available(device.type):
        raise ValueError(f"Device {name!r} demandé mais indisponible sur cette machine")
    return device


def set_seed(seed: int) -> None:
    """Fixe la graine des générateurs aléatoires de Python, NumPy et PyTorch.

    ``torch.manual_seed`` initialise aussi les générateurs CUDA et MPS.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
