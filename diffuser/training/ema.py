"""Moyenne glissante exponentielle (EMA) des poids.

ÉCART article/code : l'EMA n'est pas décrite dans l'article ; elle vient de
refs/diffuser/diffuser/utils/training.py:17-33 et 89-96 (valeurs dans la config).

Exemple (decay = 0.995, update_every = 10, start_step = 2000) :
    pas < 2000, multiple de 10 : θ_EMA ← θ                   (simple copie)
    pas ≥ 2000, multiple de 10 : θ_EMA ← 0.995 θ_EMA + 0.005 θ
    autres pas                  : θ_EMA inchangé
Le planificateur utilise θ_EMA, moins bruité que θ (CLAUDE.md).
"""

import copy

import torch
from torch import nn


class EMA:
    """Tient `self.model`, une copie sans gradient du modèle suivi, mise à jour par `update`."""

    def __init__(self, model: nn.Module, decay: float, start_step: int, update_every: int):
        self.source = model
        self.decay = decay
        self.start_step = start_step
        self.update_every = update_every
        self.model = copy.deepcopy(model)
        self.model.requires_grad_(False)

    @torch.no_grad()
    def update(self, step: int) -> None:
        """À appeler après chaque pas d'optimisation `step` (0, 1, 2, ...)."""
        if step % self.update_every != 0:  # training.py:117
            return
        if step < self.start_step:  # training.py:93-95
            self.model.load_state_dict(self.source.state_dict())
            return
        for ema_p, p in zip(self.model.parameters(), self.source.parameters()):
            # θ_EMA ← decay · θ_EMA + (1 - decay) · θ   (training.py:33)
            ema_p.lerp_(p, 1.0 - self.decay)
        for ema_b, b in zip(self.model.buffers(), self.source.buffers()):
            ema_b.copy_(b)  # buffers (schéma de bruit) : constants, simple copie

    def state_dict(self) -> dict:
        return self.model.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.model.load_state_dict(state)
