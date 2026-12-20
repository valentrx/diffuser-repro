"""Boucles d'entraînement : modèle de diffusion (§3.1, Annexe C.2) et modèle de retour J_φ (§3.2).

Chaque pas : un batch -> perte -> un pas d'Adam -> mise à jour de l'EMA.
- Trainer      : fenêtres τ⁰ normalisées, perte GaussianDiffusion.loss ;
- ValueTrainer : couples (τ⁰, retour G), perte ValueModel.loss (étape 7).

Checkpoint (`checkpoint.pt`) : poids bruts, poids EMA, optimiseur, pas, statistiques
du normaliseur (pour dé-normaliser au planning) et config complète.
"""

import dataclasses
import time
from pathlib import Path

import torch

from diffuser.data.sequence import SequenceDataset
from diffuser.diffusion.model import GaussianDiffusion
from diffuser.models.value import ValueModel
from diffuser.training.ema import EMA
from diffuser.utils.device import get_device

CHECKPOINT_NAME = "checkpoint.pt"


def _cycle(loader):
    """Parcourt le DataLoader sans fin (une nouvelle permutation à chaque passage)."""
    while True:
        yield from loader


def _to_device(batch, device):
    """Déplace un tenseur ou un tuple de tenseurs sur le device."""
    if isinstance(batch, (tuple, list)):
        return tuple(b.to(device) for b in batch)
    return batch.to(device)


class Trainer:
    """Entraîne un GaussianDiffusion sur un SequenceDataset."""

    kind = "diffusion"  # enregistré dans le checkpoint

    def __init__(self, cfg, dataset: SequenceDataset, device=None, out_dir=None):
        """
        Args:
            cfg: Config complète (load_config).
            dataset: fenêtres normalisées (étape 1).
            device: torch.device ou nom ; par défaut cfg.run.device (automatique si None).
            out_dir: dossier des checkpoints ; None = pas de sauvegarde automatique.
        """
        self.cfg = cfg
        self.dataset = dataset
        self.device = get_device(cfg.run.device) if device is None else torch.device(device)
        self.out_dir = None if out_dir is None else Path(out_dir)

        self.model = self.build_model().to(self.device)

        train_cfg = cfg.training
        learning_rate, batch_size = self.optim_settings()
        # ÉCART article/code : le code accumule 2 batches par pas (batch effectif 64,
        # config/locomotion.py:54) ; on suit l'article, sans accumulation.
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.ema = EMA(self.model, train_cfg.ema_decay, train_cfg.ema_start_step,
                       train_cfg.ema_update_every)
        # num_workers = 0 : les données tiennent en mémoire, et c'est le plus sûr sur Mac.
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.batches = _cycle(loader)
        self.step = 0

    @property
    def diffusion(self):
        """Le modèle entraîné (nom historique, étapes 5-6)."""
        return self.model

    def build_model(self):
        goal_dims = None if self.dataset.goal_dims is None else tuple(self.dataset.goal_dims.tolist())
        return GaussianDiffusion.from_config(
            self.cfg, self.dataset.observation_dim, self.dataset.action_dim, goal_dims
        )

    def optim_settings(self) -> tuple[float, int]:
        """(taux d'apprentissage, taille de batch) : Annexe C.2, Adam, lr 4e-5, batch 32."""
        return self.cfg.training.learning_rate, self.cfg.training.batch_size

    def compute_loss(self, batch) -> torch.Tensor:
        return self.model.loss(batch)

    def train(self, n_steps: int) -> list[float]:
        """Fait n_steps pas d'optimisation ; renvoie la perte de chaque pas."""
        train_cfg = self.cfg.training
        losses = []
        start = time.perf_counter()
        for _ in range(n_steps):
            batch = _to_device(next(self.batches), self.device)
            loss = self.compute_loss(batch)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.ema.update(self.step)  # après le pas d'optimisation, comme training.py:114-118

            losses.append(loss.item())
            if self.step % train_cfg.log_every == 0:
                elapsed = time.perf_counter() - start
                print(f"[{self.kind}] pas {self.step:>7d} | perte {losses[-1]:.4f} | {elapsed:7.1f} s", flush=True)
            self.step += 1
            if self.out_dir is not None and self.step % train_cfg.save_every == 0:
                self.save()

        if self.out_dir is not None:
            self.save()
        return losses

    def save(self, path=None) -> Path:
        """Écrit le checkpoint (par défaut out_dir/checkpoint.pt) et renvoie son chemin."""
        path = Path(path) if path is not None else self.out_dir / CHECKPOINT_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "kind": self.kind,
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step": self.step,
            "normalizer": self.dataset.normalizer.state_dict(),
            "config": dataclasses.asdict(self.cfg),
            "dims": {
                "observation_dim": self.dataset.observation_dim,
                "action_dim": self.dataset.action_dim,
                "goal_dims": getattr(self.model, "goal_dims", None),
            },
        }, path)
        return path

    def load(self, path) -> None:
        """Recharge poids, EMA, optimiseur et pas (même config et même dataset attendus)."""
        # weights_only=False : le checkpoint contient des tableaux numpy (normaliseur) ;
        # ne charger que nos propres fichiers.
        state = torch.load(path, map_location=self.device, weights_only=False)
        if state.get("kind", "diffusion") != self.kind:
            raise ValueError(f"checkpoint de type {state.get('kind')!r}, attendu {self.kind!r}")
        self.model.load_state_dict(state["model"])
        self.ema.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = state["step"]


class ValueTrainer(Trainer):
    """Entraîne J_φ (ValueModel) sur un ValueDataset : éléments (τ⁰, G)."""

    kind = "value"

    def build_model(self):
        return ValueModel.from_config(self.cfg, self.dataset.observation_dim, self.dataset.action_dim)

    def optim_settings(self) -> tuple[float, int]:
        # ÉCART article/code : l'article ne donne pas l'entraînement de J_φ ; valeurs du
        # code (config/locomotion.py:94-96), dans la section `value` de la config.
        return self.cfg.value.learning_rate, self.cfg.value.batch_size

    def compute_loss(self, batch) -> torch.Tensor:
        x0, target = batch
        return self.model.loss(x0, target)
