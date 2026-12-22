"""Étape 9 : Planner à horizon glissant (Algorithme 1), interface figée avec le binôme.

Planner.reset() ; Planner.plan(state, goal) -> action, entrées et sortie NON normalisées, float32.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from diffuser.data.normalization import DatasetNormalizer
from diffuser.data.sequence import SequenceDataset, ValueDataset
from diffuser.diffusion.model import GaussianDiffusion
from diffuser.diffusion.schedule import DiffusionSchedule
from diffuser.models.unet import TemporalUnet
from diffuser.planning.planner import Planner
from diffuser.training.trainer import Trainer, ValueTrainer
from diffuser.utils.config import load_config
from diffuser.utils.device import get_device, set_seed

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DEVICE = get_device()
DS, DA, H, N = 2, 1, 16, 20
C = DS + DA


@pytest.fixture(autouse=True)
def _seed():
    set_seed(0)


def config(mode="receding", batch_size=4, scale=0.1):
    cfg = load_config(CONFIGS / "small.yaml")
    return dataclasses.replace(
        cfg,
        model=dataclasses.replace(cfg.model, horizon=H, dim=16, dim_mults=(1, 2)),
        planning=dataclasses.replace(cfg.planning, mode=mode, batch_size=batch_size),
        guidance=dataclasses.replace(cfg.guidance, scale=scale),
        training=dataclasses.replace(cfg.training, log_every=1000, ema_start_step=0, ema_update_every=1),
    )


def make_normalizer():
    rng = np.random.default_rng(0)
    obs = rng.normal(3.0, 2.0, size=(500, DS)).astype(np.float32)
    act = rng.normal(-1.0, 0.5, size=(500, DA)).astype(np.float32)
    return DatasetNormalizer.fit(obs, act, "gaussian")


class PointOracle(nn.Module):
    """Prédicteur ε exact quand toutes les données valent la trajectoire normalisée c."""

    def __init__(self, schedule, c):
        super().__init__()
        self.schedule, self.c = schedule, c

    def forward(self, x, k):
        a = self.schedule.alphas_cumprod[k].reshape(-1, 1, 1)
        return (x - a.sqrt() * self.c) / (1 - a).sqrt()


def diffusion_with(net, schedule=None, **overrides):
    kwargs = dict(predict_epsilon=True, action_weight=10.0, goal_conditioning=False, goal_dims=None,
                  clip_denoised=False, reverse_variance="beta_tilde")
    kwargs.update(overrides)
    return GaussianDiffusion(net, schedule or DiffusionSchedule(N), DS, DA, **kwargs).to(DEVICE)


def oracle_planner(mode="receding"):
    """Planner dont le plan est connu : c (normalisé) ; renvoie (planner, c, normalizer)."""
    schedule = DiffusionSchedule(N).to(DEVICE)
    c = torch.randn(1, H, C, device=DEVICE)
    normalizer = make_normalizer()
    planner = Planner(diffusion_with(PointOracle(schedule, c), schedule), normalizer, config(mode))
    return planner, c[0].cpu().numpy(), normalizer


def raw_state(c, normalizer):
    return normalizer.unnormalize(c[0, :DS], "observations")


def tiny_unet():
    return TemporalUnet(C, dim=16, dim_mults=(1, 2), kernel_size=5, n_groups=8)


# ---------------------------------------------------------------- dé-normalisation et modes


def test_receding_returns_unnormalized_first_action():
    planner, c, normalizer = oracle_planner("receding")
    action = planner.plan(raw_state(c, normalizer))
    assert action.shape == (DA,) and action.dtype == np.float32
    expected = normalizer.unnormalize(c[0, DS:], "actions")
    np.testing.assert_allclose(action, expected, atol=1e-3)
    np.testing.assert_allclose(planner.last_plan["observations"],
                               normalizer.unnormalize(c[:, :DS], "observations"), atol=1e-3)


def count_samples(planner, monkeypatch):
    calls = {"n": 0}
    original = planner.diffusion.sample

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(planner.diffusion, "sample", counting)
    return calls


def test_receding_replans_every_call(monkeypatch):
    planner, c, normalizer = oracle_planner("receding")
    calls = count_samples(planner, monkeypatch)
    for _ in range(3):
        planner.plan(raw_state(c, normalizer))
    assert calls["n"] == 3


def test_open_loop_follows_plan_then_replans(monkeypatch):
    planner, c, normalizer = oracle_planner("open_loop")
    calls = count_samples(planner, monkeypatch)
    state = raw_state(c, normalizer)
    actions = [planner.plan(state) for _ in range(H)]
    assert calls["n"] == 1  # un seul plan pour H actions
    np.testing.assert_allclose(np.stack(actions), normalizer.unnormalize(c[:, DS:], "actions"), atol=1e-3)
    planner.plan(state)
    assert calls["n"] == 2  # plan épuisé : nouveau plan
    planner.reset()
    planner.plan(state)
    assert calls["n"] == 3  # reset : nouveau plan


def test_warm_start_mode_returns_action():
    # Étape 10 : warm_start est implémenté (détails dans tests/test_step10.py).
    planner, c, normalizer = oracle_planner("warm_start")
    action = planner.plan(raw_state(c, normalizer))
    assert action.shape == (DA,) and action.dtype == np.float32


@pytest.mark.parametrize("state", [np.zeros(DS + 1, dtype=np.float32), np.array([np.nan, 0.0], dtype=np.float32)])
def test_invalid_state_raises(state):
    planner, _, _ = oracle_planner()
    with pytest.raises(ValueError):
        planner.plan(state)


# ---------------------------------------------------------------- but


def goal_planner():
    diffusion = diffusion_with(tiny_unet(), goal_conditioning=True, goal_dims=(1,))
    return Planner(diffusion, make_normalizer(), config()), make_normalizer()


@pytest.mark.parametrize("goal", [np.array([7.5], dtype=np.float32), np.array([0.0, 7.5], dtype=np.float32)])
def test_goal_is_inpainted_at_last_step(goal):
    planner, _ = goal_planner()
    planner.plan(np.array([3.0, 3.0], dtype=np.float32), goal)
    # goal (k,) sur goal_dims = (1,), ou état complet (ds,) dont seule la dim. 1 compte.
    assert planner.last_plan["observations"][H - 1, 1] == pytest.approx(7.5, abs=1e-4)


def test_goal_errors():
    planner, _ = goal_planner()
    state = np.zeros(DS, dtype=np.float32)
    with pytest.raises(ValueError):
        planner.plan(state)  # but manquant
    with pytest.raises(ValueError):
        planner.plan(state, np.zeros(3, dtype=np.float32))  # mauvaise forme
    plain = Planner(diffusion_with(tiny_unet()), make_normalizer(), config())
    with pytest.raises(ValueError):
        plain.plan(state, np.zeros(DS, dtype=np.float32))  # modèle sans but


# ---------------------------------------------------------------- guidage


class LinearValue(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.register_buffer("w", w)

    def forward(self, x, k):
        return (x * self.w).sum(dim=(1, 2))


def test_guided_planner_executes_best_plan():
    value = LinearValue(torch.randn(H, C, device=DEVICE))
    planner = Planner(diffusion_with(tiny_unet()), make_normalizer(), config(batch_size=8), value_model=value)
    action = planner.plan(np.array([3.0, 3.0], dtype=np.float32))
    assert planner.last_values.shape == (8,)
    assert planner.last_plan["value"] == pytest.approx(planner.last_values.max())
    np.testing.assert_allclose(action, planner.last_plan["actions"][0])


# ---------------------------------------------------------------- de bout en bout


def sine_data(n_episodes=8, length=40):
    rng = np.random.default_rng(0)
    t = np.arange(length)
    obs, act = [], []
    for _ in range(n_episodes):
        phi = rng.uniform(0, 2 * np.pi)
        obs.append(np.stack([np.sin(0.2 * t + phi), np.cos(0.2 * t + phi)], axis=1))
        act.append(np.cos(0.2 * t + phi)[:, None])
    obs = np.concatenate(obs).astype(np.float32)
    m = len(obs)
    timeouts = np.zeros(m, dtype=bool)
    timeouts[length - 1 :: length] = True
    return {"observations": obs, "actions": np.concatenate(act).astype(np.float32),
            "rewards": obs[:, 0].copy(), "terminals": np.zeros(m, dtype=bool), "timeouts": timeouts}


def test_from_checkpoints_end_to_end(tmp_path):
    cfg = config(batch_size=4)
    data = sine_data()
    diff_trainer = Trainer(cfg, SequenceDataset(data, H, "gaussian", False), device=DEVICE,
                           out_dir=tmp_path / "diffusion")
    diff_trainer.train(3)
    value_trainer = ValueTrainer(cfg, ValueDataset(data, H, "gaussian", False, 0.997, -100.0),
                                 device=DEVICE, out_dir=tmp_path / "value")
    value_trainer.train(3)

    open_loop = dataclasses.replace(cfg, planning=dataclasses.replace(cfg.planning, mode="open_loop"))
    planner = Planner.from_checkpoints(tmp_path / "diffusion" / "checkpoint.pt",
                                       tmp_path / "value" / "checkpoint.pt", device=DEVICE, cfg=open_loop)
    assert planner.mode == "open_loop"  # la config fournie remplace planning / guidance
    action = planner.plan(data["observations"][0])
    assert action.shape == (DA,) and action.dtype == np.float32 and np.isfinite(action).all()
    ema = dict(diff_trainer.ema.model.named_parameters())
    for name, p in planner.diffusion.named_parameters():  # planification avec les poids EMA
        torch.testing.assert_close(p, ema[name])


@pytest.mark.parametrize("name", ["default.yaml", "small.yaml"])
def test_yaml_planning_fields(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.planning.mode == "receding"
    assert cfg.planning.batch_size == 64
