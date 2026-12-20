"""Chargement du fichier .npz fourni par le binôme et découpage en épisodes.

Interface figée (CLAUDE.md) : M pas de temps mis bout à bout,
    observations (M, ds) float32     actions   (M, da) float32
    rewards      (M,)    float32     terminals (M,)    bool
    timeouts     (M,)    bool        goal_dims (k,)    int, optionnel
L'épisode se termine au pas t si terminals[t] or timeouts[t] (t inclus).

Exemple : terminals[4] = True et timeouts[7] = True avec M = 8 donnent
deux épisodes, t = 0..4 et t = 5..7, soit les bornes [(0, 5), (5, 8)].
"""

from pathlib import Path

import numpy as np

# clé -> (nombre de dimensions, dtype attendu)
_FIELDS = {
    "observations": (2, np.float32),
    "actions": (2, np.float32),
    "rewards": (1, np.float32),
    "terminals": (1, np.bool_),
    "timeouts": (1, np.bool_),
}


def _check_field(name: str, array: np.ndarray, ndim: int, dtype) -> None:
    """Vérifie la forme et le dtype d'un champ ; lève ValueError sinon."""
    if array.ndim != ndim:
        raise ValueError(f"{name} : {ndim} dimension(s) attendue(s), reçu la forme {array.shape}")
    # Pas de conversion silencieuse : un float64 du binôme est une erreur d'interface.
    if array.dtype != dtype:
        raise ValueError(f"{name} : dtype {np.dtype(dtype).name} attendu, reçu {array.dtype}")


def _check_goal_dims(goal_dims: np.ndarray, ds: int) -> np.ndarray:
    """Vérifie que goal_dims est un vecteur d'indices valides de l'état."""
    if goal_dims.ndim != 1 or not np.issubdtype(goal_dims.dtype, np.integer):
        raise ValueError(f"goal_dims : vecteur d'entiers attendu, reçu {goal_dims.dtype} {goal_dims.shape}")
    if goal_dims.size and (goal_dims.min() < 0 or goal_dims.max() >= ds):
        raise ValueError(f"goal_dims : indices hors de [0, {ds}) : {goal_dims}")
    return goal_dims.astype(np.int64)  # indices (pas des données de tenseur flottant)


def load_npz(path: str | Path) -> dict:
    """Lit et vérifie le .npz. Renvoie un dict des 5 champs + "goal_dims" (ou None)."""
    with np.load(path) as f:
        missing = set(_FIELDS) - set(f.files)
        if missing:
            raise ValueError(f"{Path(path).name} : clé(s) manquante(s) {sorted(missing)}")
        data = {name: f[name] for name in _FIELDS}
        goal_dims = f["goal_dims"] if "goal_dims" in f.files else None

    for name, (ndim, dtype) in _FIELDS.items():
        _check_field(name, data[name], ndim, dtype)

    lengths = {name: len(array) for name, array in data.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Tous les champs doivent avoir la même longueur M : {lengths}")

    ds = data["observations"].shape[1]
    data["goal_dims"] = None if goal_dims is None else _check_goal_dims(goal_dims, ds)
    return data


def split_episodes(terminals: np.ndarray, timeouts: np.ndarray) -> list[tuple[int, int]]:
    """Bornes [début, fin) de chaque épisode.

    Le pas t où terminals[t] or timeouts[t] est le DERNIER pas de son épisode
    (comme refs/diffuser/diffuser/datasets/d4rl.py:88-92).
    """
    done = np.logical_or(terminals, timeouts)
    ends = [int(t) + 1 for t in np.flatnonzero(done)]
    # ÉCART article/code : le code officiel abandonne les derniers pas s'ils ne
    # se terminent ni par terminals ni par timeouts (d4rl.py:92-100). On les garde
    # comme un épisode à part entière : ce sont des pas réels et contigus.
    if not ends or ends[-1] != len(done):
        ends.append(len(done))
    starts = [0] + ends[:-1]
    return list(zip(starts, ends))
