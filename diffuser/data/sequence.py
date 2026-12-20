"""Dataset de fenêtres de H pas consécutifs, prises dans un seul épisode.

Chaque élément est un tableau τ de l'éq. (2), normalisé, stocké avec une LIGNE
par pas de temps : forme (H, ds + da), chaque ligne valant [s_t, a_t].
(Le U-Net transposera en (ds + da, H) pour Conv1d, étape 3.)

Exemple : épisodes de 5 et 3 pas, H = 3 -> fenêtres débutant aux pas 0, 1, 2
du premier épisode et au pas 0 du second. Aucune fenêtre ne chevauche deux épisodes.
"""

from pathlib import Path

import numpy as np
import torch

from diffuser.data.normalization import DatasetNormalizer
from diffuser.data.npz import load_npz, split_episodes
from diffuser.utils.device import DTYPE, NP_DTYPE


def window_starts(episodes: list[tuple[int, int]], horizon: int, use_padding: bool) -> np.ndarray:
    """Liste des fenêtres (début, fin de l'épisode), en indices globaux dans [0, M).

    Sans padding : débuts e0 .. e1 - H, la dernière fenêtre réelle incluse.
    # ÉCART article/code : le code officiel s'arrête une fenêtre trop tôt,
    # car range(max_start) exclut max_start (refs/diffuser/diffuser/datasets/sequence.py:67).

    Avec padding (comme le code officiel en locomotion, sequence.py:64-67) :
    débuts e0 .. e1 - 2 ; la fenêtre peut dépasser la fin de l'épisode.
    """
    windows = []
    for e0, e1 in episodes:
        last_start = e1 - 2 if use_padding else e1 - horizon
        windows.extend((start, e1) for start in range(e0, last_start + 1))
    return np.array(windows, dtype=np.int64).reshape(-1, 2)


class SequenceDataset(torch.utils.data.Dataset):
    """Fenêtres normalisées de longueur H, au format [s, a] de l'éq. (2)."""

    def __init__(self, data: dict, horizon: int, normalizer: str, use_padding: bool):
        """
        Args:
            data: dict renvoyé par load_npz (ou de même format).
            horizon: H, longueur des fenêtres.
            normalizer: "gaussian" ou "limits".
            use_padding: autoriser les fenêtres qui dépassent la fin d'un épisode.
        """
        self.horizon = horizon
        self.observation_dim = data["observations"].shape[1]
        self.action_dim = data["actions"].shape[1]
        self.goal_dims = data.get("goal_dims")
        self.rewards = data["rewards"]  # utilisés à l'étape 7 (J_φ)
        self.terminals = data["terminals"]  # pénalité de terminaison, étape 7

        self.episodes = split_episodes(data["terminals"], data["timeouts"])
        min_length = 2 if use_padding else horizon
        self.n_short_episodes = sum(e1 - e0 < min_length for e0, e1 in self.episodes)
        if self.n_short_episodes:
            print(f"[data] {self.n_short_episodes} épisode(s) trop court(s) pour H={horizon} : ignoré(s)")

        # Statistiques sur les M pas réels, épisodes courts compris.
        self.normalizer = DatasetNormalizer.fit(data["observations"], data["actions"], normalizer)
        self.normed = self._normalize_rows(data["observations"], data["actions"])
        self.windows = window_starts(self.episodes, horizon, use_padding)

        # ÉCART article/code : le pas ajouté par le padding vaut l'état et l'action
        # bruts 0, comme les zéros du buffer officiel (refs/diffuser/diffuser/datasets/buffer.py:61).
        zeros_s = np.zeros((1, self.observation_dim), dtype=NP_DTYPE)
        zeros_a = np.zeros((1, self.action_dim), dtype=NP_DTYPE)
        self.pad_row = self._normalize_rows(zeros_s, zeros_a)

    @classmethod
    def from_npz(cls, path: str | Path, horizon: int, data_cfg) -> "SequenceDataset":
        """Construit le dataset depuis le .npz et la section `data` de la config."""
        return cls(load_npz(path), horizon, data_cfg.normalizer, data_cfg.use_padding)

    def _normalize_rows(self, observations: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Lignes normalisées [s_t, a_t] : ordre de l'éq. (2), état puis action."""
        s = self.normalizer.normalize(observations, "observations")
        a = self.normalizer.normalize(actions, "actions")
        return np.concatenate([s, a], axis=1)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> torch.Tensor:
        start, episode_end = self.windows[idx]
        end = min(start + self.horizon, episode_end)  # jamais au-delà de l'épisode
        rows = self.normed[start:end]
        n_pad = self.horizon - len(rows)
        if n_pad:
            rows = np.concatenate([rows, np.repeat(self.pad_row, n_pad, axis=0)], axis=0)
        return torch.from_numpy(rows).to(DTYPE)


def discounted_returns(rewards: np.ndarray, terminals: np.ndarray, timeouts: np.ndarray,
                       discount: float, termination_penalty: float) -> np.ndarray:
    """Retour actualisé jusqu'à la fin de l'épisode, pour chaque pas t : (M,) float32.

        G_t = r_t + γ r_{t+1} + γ² r_{t+2} + ...   (jusqu'au dernier pas de l'épisode de t)

    Exemple (γ = 0.5, épisode [1, 2, 3] terminé par une chute, pénalité -100) :
        r devient [1, 2, -97] ; G = [1 + 0.5·2 + 0.25·(-97), 2 + 0.5·(-97), -97].

    # ÉCART article/code : §3.2 parle seulement de « cumulative rewards ». Comme le code
    # (refs/diffuser/diffuser/datasets/sequence.py:138-146), on prend le retour actualisé
    # jusqu'à la fin de l'épisode, au-delà de la fenêtre.
    # ÉCART article/code : pénalité ajoutée à la dernière récompense d'un épisode terminé
    # par `terminals` (chute), pas par `timeouts` (buffer.py:78-80, config/locomotion.py:76).
    """
    returns = np.zeros(len(rewards), dtype=NP_DTYPE)
    for e0, e1 in split_episodes(terminals, timeouts):
        r = rewards[e0:e1].astype(NP_DTYPE)  # copie : on ne modifie pas les données
        if terminals[e1 - 1] and not timeouts[e1 - 1]:
            r[-1] += termination_penalty
        running = NP_DTYPE(0.0)
        for t in range(e1 - e0 - 1, -1, -1):  # de la fin vers le début : G_t = r_t + γ G_{t+1}
            running = r[t] + NP_DTYPE(discount) * running
            returns[e0 + t] = running
    return returns


class ValueDataset(SequenceDataset):
    """Fenêtres normalisées et leur retour cible : éléments (τ⁰ (H, C), G scalaire).

    La cible de la fenêtre débutant au pas t est G_t (discounted_returns), non normalisée
    (comme le code, `normed: False`, config/locomotion.py:77).
    """

    def __init__(self, data: dict, horizon: int, normalizer: str, use_padding: bool,
                 discount: float, termination_penalty: float):
        super().__init__(data, horizon, normalizer, use_padding)
        self.discount = discount
        self.returns = discounted_returns(data["rewards"], data["terminals"], data["timeouts"],
                                          discount, termination_penalty)

    @classmethod
    def from_npz(cls, path: str | Path, horizon: int, data_cfg, value_cfg) -> "ValueDataset":
        """Construit le dataset depuis le .npz et les sections `data` et `value` de la config."""
        return cls(load_npz(path), horizon, data_cfg.normalizer, data_cfg.use_padding,
                   value_cfg.discount, value_cfg.termination_penalty)

    def __getitem__(self, idx: int):
        start = self.windows[idx][0]
        return super().__getitem__(idx), torch.tensor(self.returns[start], dtype=DTYPE)
