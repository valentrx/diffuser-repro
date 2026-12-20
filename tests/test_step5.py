"""Étape 5 : perte simplifiée (§3.1), EMA, boucle d'entraînement, checkpoint, script."""

import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from diffuser.data.sequence import SequenceDataset
from diffuser.diffusion.model import GaussianDiffusion
from diffuser.diffusion.schedule import DiffusionSchedule
from diffuser.training.ema import EMA
from diffuser.training.trainer import Trainer
from diffuser.utils.config import load_config
from diffuser.utils.device import DTYPE, get_device, set_seed

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DEVICE = get_device()
DS, DA, H, N = 2, 1, 16, 20


@pytest.fixture(autouse=True)
def _seed():
    set_seed(0)


class StubNet(nn.Module):
    """Faux réseau : enregistre ses entrées et renvoie des zéros."""

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(()))
        self.inputs = []

    def forward(self, x, k):
        self.inputs.append((x.detach().clone(), k.detach().clone()))
        return torch.zeros_like(x) + 0 * self.dummy


def make_diffusion(net=None, **overrides):
    kwargs = dict(
        observation_dim=DS, action_dim=DA, predict_epsilon=True,
        action_weight=10.0, goal_conditioning=False, goal_dims=None,
        clip_denoised=False, reverse_variance="beta_tilde",
    )
    kwargs.update(overrides)
    return GaussianDiffusion(net or StubNet(), DiffusionSchedule(N), **kwargs).to(DEVICE)


def sine_data(n_episodes=20, length=64, seed=0):
    """Trajectoires simples : s_t = [sin(ωt+φ), cos(ωt+φ)], a_t = cos(ωt+φ)."""
    rng = np.random.default_rng(seed)
    obs, act, terminals = [], [], []
    for _ in range(n_episodes):
        w, phi = rng.uniform(0.1, 0.3), rng.uniform(0, 2 * np.pi)
        t = np.arange(length)
        obs.append(np.stack([np.sin(w * t + phi), np.cos(w * t + phi)], axis=1))
        act.append(np.cos(w * t + phi)[:, None])
        done = np.zeros(length, dtype=bool)
        done[-1] = True
        terminals.append(done)
    m = n_episodes * length
    return {
        "observations": np.concatenate(obs).astype(np.float32),
        "actions": np.concatenate(act).astype(np.float32),
        "rewards": np.zeros(m, dtype=np.float32),
        "terminals": np.concatenate(terminals),
        "timeouts": np.zeros(m, dtype=bool),
    }


def tiny_config(**training):
    """small.yaml réduit pour des tests rapides (H = 16, 2 niveaux, dim = 16)."""
    cfg = load_config(CONFIGS / "small.yaml")
    model = dataclasses.replace(cfg.model, horizon=H, dim=16, dim_mults=(1, 2))
    train = dataclasses.replace(cfg.training, learning_rate=1e-3, log_every=1000, **training)
    return dataclasses.replace(cfg, model=model, training=train)


# ---------------------------------------------------------------- poids et perte


def test_loss_weights():
    w = make_diffusion().loss_weights(H)
    assert w.shape == (H, DS + DA)
    assert (w[0, DS:] == 10.0).all()  # a₀ (ligne 0, colonnes d'action)
    assert (w[0, :DS] == 0.0).all()  # s₀ imposé : hors de la perte
    assert (w[1:] == 1.0).all()


def test_loss_weights_with_goal_conditioning():
    w = make_diffusion(goal_conditioning=True, goal_dims=(0,)).loss_weights(H)
    assert w[H - 1, 0] == 0.0 and w[H - 1, 1] == 1.0  # seule la dim. de but est imposée
    w_all = make_diffusion(goal_conditioning=True, goal_dims=None).loss_weights(H)
    assert (w_all[H - 1, :DS] == 0.0).all()  # sans goal_dims : tout l'état final


@pytest.mark.parametrize("predict_epsilon", [True, False])
def test_loss_value_with_zero_network(predict_epsilon):
    diffusion = make_diffusion(predict_epsilon=predict_epsilon)
    x0 = torch.randn(4, H, DS + DA, dtype=DTYPE, device=DEVICE)
    noise = torch.randn_like(x0)
    k = torch.tensor([0, 3, 10, 19], device=DEVICE)
    loss = diffusion.loss(x0, k=k, noise=noise)
    target = noise if predict_epsilon else x0
    expected = (diffusion.loss_weights(H) * target**2).mean()
    torch.testing.assert_close(loss, expected)


def test_network_input_has_clean_conditions():
    net = StubNet()
    diffusion = make_diffusion(net, goal_conditioning=True, goal_dims=(0,))
    x0 = torch.randn(4, H, DS + DA, dtype=DTYPE, device=DEVICE)
    diffusion.loss(x0, k=torch.full((4,), N - 1, device=DEVICE))
    x_in, _ = net.inputs[-1]
    torch.testing.assert_close(x_in[:, 0, :DS], x0[:, 0, :DS])  # s₀ propre
    torch.testing.assert_close(x_in[:, H - 1, 0], x0[:, H - 1, 0])  # but propre
    assert not torch.allclose(x_in[:, H - 1, 1], x0[:, H - 1, 1])  # le reste est bruité
    assert not torch.allclose(x_in[:, 1:-1], x0[:, 1:-1])


def test_diffusion_steps_cover_range():
    net = StubNet()
    diffusion = make_diffusion(net)
    diffusion.loss(torch.zeros(4000, H, DS + DA, dtype=DTYPE, device=DEVICE))
    _, k = net.inputs[-1]
    assert k.min() == 0 and k.max() == N - 1  # k = i - 1, i ~ U{1..N}
    assert len(torch.unique(k)) == N


# ---------------------------------------------------------------- EMA


def test_ema_schedule_and_formula():
    model = nn.Linear(3, 2)
    ema = EMA(model, decay=0.9, start_step=4, update_every=2)
    assert all(not p.requires_grad for p in ema.model.parameters())

    def shift_weights(value):
        with torch.no_grad():
            for p in model.parameters():
                p.add_(value)

    shift_weights(1.0)
    ema.update(step=1)  # pas multiple de 2 : rien
    assert not torch.equal(ema.model.weight, model.weight)
    ema.update(step=2)  # avant start_step : copie exacte
    assert torch.equal(ema.model.weight, model.weight)

    old = ema.model.weight.clone()
    shift_weights(1.0)
    ema.update(step=4)  # θ_EMA ← 0.9 θ_EMA + 0.1 θ
    torch.testing.assert_close(ema.model.weight, 0.9 * old + 0.1 * model.weight)


# ---------------------------------------------------------------- entraînement


def test_training_reduces_loss():
    cfg = tiny_config()
    trainer = Trainer(cfg, SequenceDataset(sine_data(), H, "gaussian", False), device=DEVICE)
    losses = trainer.train(300)
    assert len(losses) == 300 and trainer.step == 300
    assert np.mean(losses[-50:]) < 0.7 * np.mean(losses[:50]), (losses[:5], losses[-5:])


def test_same_seed_same_losses_on_cpu():
    runs = []
    for _ in range(2):
        set_seed(123)
        trainer = Trainer(tiny_config(), SequenceDataset(sine_data(), H, "gaussian", False), device="cpu")
        runs.append(trainer.train(5))
    assert runs[0] == runs[1]


def test_checkpoint_roundtrip(tmp_path):
    cfg = tiny_config()
    dataset = SequenceDataset(sine_data(), H, "gaussian", False)
    trainer = Trainer(cfg, dataset, device=DEVICE, out_dir=tmp_path)
    trainer.train(3)
    path = trainer.save()
    assert path.exists()

    other = Trainer(cfg, dataset, device=DEVICE)
    other.load(path)
    assert other.step == 3
    for a, b in [(trainer.diffusion, other.diffusion), (trainer.ema.model, other.ema.model)]:
        for (name, p), q in zip(a.state_dict().items(), b.state_dict().values()):
            torch.testing.assert_close(p, q, msg=name)
    saved = torch.load(path, weights_only=False)
    np.testing.assert_array_equal(
        saved["normalizer"]["actions"]["means"], dataset.normalizer.normalizers["actions"].means
    )
    assert saved["config"]["model"]["horizon"] == H
    other.train(1)  # la reprise fonctionne
    assert other.step == 4


# ---------------------------------------------------------------- script et config


def test_train_script_writes_checkpoint(tmp_path):
    data_path = tmp_path / "sine.npz"
    np.savez(data_path, **sine_data(n_episodes=4))
    spec = importlib.util.spec_from_file_location("train_script", ROOT / "scripts" / "train.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out = tmp_path / "run"
    script.main([
        "--config", str(CONFIGS / "small.yaml"), "--data", str(data_path),
        "--out", str(out), "--steps", "2", "--device", "cpu",
    ])
    assert (out / "checkpoint.pt").exists()


@pytest.mark.parametrize("name", ["default.yaml", "small.yaml"])
def test_yaml_training_fields(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.diffusion.action_weight == 10.0
    assert cfg.diffusion.goal_conditioning is False
    assert cfg.training.log_every > 0 and cfg.training.save_every > 0
