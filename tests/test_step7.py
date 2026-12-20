"""Étape 7 : modèle de retour J_φ (§3.2, Annexe C.3 et C.8)."""

import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from diffuser.data.sequence import ValueDataset, discounted_returns
from diffuser.diffusion.schedule import DiffusionSchedule
from diffuser.models.layers import Downsample1d, ResidualTemporalBlock, Upsample1d
from diffuser.models.value import ValueFunction, ValueModel
from diffuser.training.checkpoint import load_value
from diffuser.training.trainer import ValueTrainer
from diffuser.utils.config import load_config
from diffuser.utils.device import DTYPE, get_device, set_seed

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DEVICE = get_device()
DS, DA, H = 2, 1, 16
C = DS + DA


@pytest.fixture(autouse=True)
def _seed():
    set_seed(0)


def make_data(lengths, rewards=None, ends=None):
    """Épisodes bout à bout ; ends[e] = "terminal", "timeout" ou None (segment final ouvert)."""
    m = sum(lengths)
    rng = np.random.default_rng(0)
    terminals, timeouts = np.zeros(m, dtype=bool), np.zeros(m, dtype=bool)
    pos = 0
    for e, length in enumerate(lengths):
        kind = "terminal" if ends is None else ends[e]
        if kind == "terminal":
            terminals[pos + length - 1] = True
        elif kind == "timeout":
            timeouts[pos + length - 1] = True
        pos += length
    return {
        "observations": rng.normal(size=(m, DS)).astype(np.float32),
        "actions": rng.normal(size=(m, DA)).astype(np.float32),
        "rewards": (np.ones(m) if rewards is None else rewards).astype(np.float32),
        "terminals": terminals, "timeouts": timeouts,
    }


# ---------------------------------------------------------------- cibles


def test_discounted_returns_by_hand():
    # Épisode A (3 pas, terminal, pénalité -100) puis B (2 pas, timeout : pas de pénalité).
    data = make_data([3, 2], rewards=np.array([1, 2, 3, 4, 5]), ends=["terminal", "timeout"])
    g = 0.5
    returns = discounted_returns(data["rewards"], data["terminals"], data["timeouts"],
                                 discount=g, termination_penalty=-100.0)
    a_last = 3 - 100  # r₂ + pénalité de chute
    expected = [1 + g * 2 + g**2 * a_last, 2 + g * a_last, a_last, 4 + g * 5, 5]
    np.testing.assert_allclose(returns, expected, rtol=1e-6)
    assert returns.dtype == np.float32


def test_open_trailing_segment_is_not_penalized():
    data = make_data([2, 2], rewards=np.array([1, 1, 1, 1]), ends=["terminal", None])
    returns = discounted_returns(data["rewards"], data["terminals"], data["timeouts"],
                                 discount=1.0, termination_penalty=-100.0)
    np.testing.assert_allclose(returns, [-98, -99, 2, 1])


def test_value_dataset_items():
    data = make_data([20, 20], rewards=np.arange(40))
    ds = ValueDataset(data, horizon=4, normalizer="gaussian", use_padding=False,
                      discount=0.9, termination_penalty=0.0)
    assert len(ds) == 2 * (20 - 4 + 1)
    x, value = ds[0]
    assert x.shape == (4, C) and x.dtype == DTYPE
    assert value.shape == () and value.dtype == DTYPE
    # Fenêtre 0 = début de l'épisode 0 : retour sur tout l'épisode, au-delà de la fenêtre.
    expected = sum(0.9**t * t for t in range(20))
    assert value.item() == pytest.approx(expected, rel=1e-5)


# ---------------------------------------------------------------- réseau


def make_net(horizon=H, dim_mults=(1, 2)):
    return ValueFunction(C, horizon, dim=16, dim_mults=dim_mults, kernel_size=5, n_groups=8).to(DEVICE)


def test_value_function_shape_and_structure():
    net = make_net(horizon=32, dim_mults=(1, 2, 4))
    out = net(torch.randn(5, 32, C, device=DEVICE), torch.randint(0, 20, (5,), device=DEVICE))
    assert out.shape == (5,) and out.dtype == DTYPE
    # Annexe C.3 : première moitié du U-Net (2 blocs par niveau, Down sauf au dernier), pas de montée.
    assert sum(isinstance(m, ResidualTemporalBlock) for m in net.modules()) == 6
    assert sum(isinstance(m, Downsample1d) for m in net.modules()) == 2
    assert not any(isinstance(m, Upsample1d) for m in net.modules())
    assert isinstance(net.final, torch.nn.Linear) and net.final.out_features == 1


def test_value_function_horizon_is_fixed():
    with pytest.raises(ValueError):
        make_net(horizon=H)(torch.randn(2, 2 * H, C, device=DEVICE), torch.zeros(2, dtype=torch.long, device=DEVICE))


def test_value_depends_on_step_and_has_input_gradient():
    net = make_net()
    x = torch.randn(1, H, C, device=DEVICE, requires_grad=True)
    v0 = net(x, torch.tensor([0], device=DEVICE))
    v9 = net(x, torch.tensor([9], device=DEVICE))
    assert not torch.allclose(v0, v9)
    (grad,) = torch.autograd.grad(v0.sum(), x)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


class Recorder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(()))
        self.inputs = []

    def forward(self, x, k):
        self.inputs.append(x.detach().clone())
        return x.sum(dim=(1, 2)) * 0 + self.w


def test_value_loss_uses_noisy_input_with_clean_s0():
    rec = Recorder()
    model = ValueModel(rec, DiffusionSchedule(20), observation_dim=DS).to(DEVICE)
    x0 = torch.randn(4, H, C, device=DEVICE)
    target = torch.tensor([1.0, 2.0, 3.0, 4.0], device=DEVICE)
    loss = model.loss(x0, target, k=torch.full((4,), 19, device=DEVICE))
    torch.testing.assert_close(loss, (target**2).mean())  # réseau nul : MSE = moyenne des cibles²
    x_in = rec.inputs[-1]
    torch.testing.assert_close(x_in[:, 0, :DS], x0[:, 0, :DS])
    assert not torch.allclose(x_in[:, 1:], x0[:, 1:])


# ---------------------------------------------------------------- entraînement


def tiny_config():
    cfg = load_config(CONFIGS / "small.yaml")
    return dataclasses.replace(
        cfg,
        model=dataclasses.replace(cfg.model, horizon=H, dim=16, dim_mults=(1, 2)),
        value=dataclasses.replace(cfg.value, learning_rate=1e-3, discount=0.9),
        training=dataclasses.replace(cfg.training, log_every=1000, ema_start_step=0, ema_update_every=1),
    )


def learnable_data():
    """Récompense = première coordonnée de l'état : le retour dépend de la fenêtre."""
    rng = np.random.default_rng(1)
    lengths, obs = [], []
    for _ in range(30):
        level = rng.uniform(-1, 1)
        obs.append(np.stack([np.full(40, level), rng.normal(size=40) * 0.1], axis=1))
        lengths.append(40)
    obs = np.concatenate(obs).astype(np.float32)
    data = make_data(lengths, rewards=obs[:, 0], ends=["timeout"] * 30)
    data["observations"] = obs
    return data


def test_value_training_reduces_loss():
    cfg = tiny_config()
    ds = ValueDataset(learnable_data(), H, "gaussian", False, discount=0.9, termination_penalty=0.0)
    trainer = ValueTrainer(cfg, ds, device=DEVICE)
    losses = trainer.train(300)
    assert np.mean(losses[-50:]) < 0.3 * np.mean(losses[:50]), (losses[:3], losses[-3:])


def test_value_checkpoint_and_script(tmp_path):
    cfg = tiny_config()
    ds = ValueDataset(learnable_data(), H, "gaussian", False, discount=0.9, termination_penalty=0.0)
    trainer = ValueTrainer(cfg, ds, device=DEVICE, out_dir=tmp_path)
    trainer.train(3)
    path = trainer.save()
    loaded = load_value(path, device=DEVICE)
    assert loaded.cfg == cfg
    assert not loaded.model.training
    ema = dict(trainer.ema.model.named_parameters())
    for name, p in loaded.model.named_parameters():
        torch.testing.assert_close(p, ema[name])
        assert not p.requires_grad
    # Le script entraîne J_φ avec --model value.
    data_path = tmp_path / "data.npz"
    np.savez(data_path, **learnable_data())
    spec = importlib.util.spec_from_file_location("train_script", ROOT / "scripts" / "train.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    script.main(["--config", str(CONFIGS / "small.yaml"), "--data", str(data_path),
                 "--out", str(tmp_path / "value_run"), "--steps", "2", "--device", "cpu",
                 "--model", "value"])
    assert load_value(tmp_path / "value_run" / "checkpoint.pt", device="cpu").model is not None


@pytest.mark.parametrize("name", ["default.yaml", "small.yaml"])
def test_yaml_value_fields(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.value.discount == pytest.approx(0.997)
    assert cfg.value.termination_penalty == -100.0
    assert cfg.value.learning_rate == pytest.approx(2e-4)
    assert cfg.value.batch_size == 32 and cfg.value.n_train_steps > 0
