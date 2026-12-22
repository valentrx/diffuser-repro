"""Étape 10 : warm-start du Planner (§5.4, Figure 7).

Au lieu de repartir du bruit pur (N pas), on re-bruite le plan précédent, décalé d'un pas,
jusqu'au niveau K, puis on ne fait que K pas de débruitage (k = K-1, ..., 0).
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from diffuser.data.normalization import DatasetNormalizer
from diffuser.diffusion.model import GaussianDiffusion
from diffuser.diffusion.schedule import DiffusionSchedule
from diffuser.models.unet import TemporalUnet
from diffuser.planning.planner import Planner
from diffuser.utils.config import config_from_dict, load_config
from diffuser.utils.device import DTYPE, get_device, set_seed

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DEVICE = get_device()
DS, DA, H, N = 2, 1, 16, 20
C = DS + DA


@pytest.fixture(autouse=True)
def _seed():
    set_seed(0)


class Counting(nn.Module):
    """Enveloppe un réseau et compte ses appels (un appel = un pas de débruitage)."""

    def __init__(self, net):
        super().__init__()
        self.net, self.calls = net, 0

    def forward(self, x, k):
        self.calls += 1
        return self.net(x, k)


class PointOracle(nn.Module):
    """Prédicteur ε exact quand toutes les données valent la trajectoire normalisée c."""

    def __init__(self, schedule, c):
        super().__init__()
        self.schedule, self.c = schedule, c

    def forward(self, x, k):
        a = self.schedule.alphas_cumprod[k].reshape(-1, 1, 1)
        return (x - a.sqrt() * self.c) / (1 - a).sqrt()


def tiny_unet():
    return TemporalUnet(C, dim=16, dim_mults=(1, 2), kernel_size=5, n_groups=8)


def diffusion_with(net, schedule=None):
    return GaussianDiffusion(net, schedule or DiffusionSchedule(N), DS, DA, predict_epsilon=True,
                             action_weight=10.0, goal_conditioning=False, goal_dims=None,
                             clip_denoised=False, reverse_variance="beta_tilde").to(DEVICE)


def make_normalizer():
    rng = np.random.default_rng(0)
    obs = rng.normal(3.0, 2.0, size=(500, DS)).astype(np.float32)
    act = rng.normal(-1.0, 0.5, size=(500, DA)).astype(np.float32)
    return DatasetNormalizer.fit(obs, act, "gaussian")


def config(mode="warm_start", batch_size=4, warm_start_steps=2, warm_start_source="all"):
    cfg = load_config(CONFIGS / "small.yaml")
    return dataclasses.replace(
        cfg,
        model=dataclasses.replace(cfg.model, horizon=H, dim=16, dim_mults=(1, 2)),
        planning=dataclasses.replace(cfg.planning, mode=mode, batch_size=batch_size,
                                     warm_start_steps=warm_start_steps,
                                     warm_start_source=warm_start_source),
    )


def counting_planner(**cfg_kwargs):
    net = Counting(tiny_unet())
    return Planner(diffusion_with(net), make_normalizer(), config(**cfg_kwargs)), net


STATE = np.array([3.0, 2.0], dtype=np.float32)


# ---------------------------------------------------------------- GaussianDiffusion.sample


def test_sample_with_start_does_only_k_steps():
    net = Counting(tiny_unet())
    diffusion = diffusion_with(net)
    s0 = torch.zeros(DS, device=DEVICE)
    diffusion.sample(s0, horizon=H, batch_size=3)
    assert net.calls == N  # départ du bruit pur : N pas
    net.calls = 0
    start = torch.randn(3, H, C, device=DEVICE)
    out = diffusion.sample(s0, horizon=H, batch_size=3, x_start=start, start_step=5)
    assert net.calls == 5  # warm-start : K pas seulement
    assert out.shape == (3, H, C) and out.dtype == DTYPE
    assert (out[:, 0, :DS] == s0).all()  # inpainting de s₀ conservé


def test_sample_without_start_is_unchanged():
    """Sans x_start, sample() est la boucle de l'étape 6 : comparaison à une boucle écrite à la main."""
    diffusion = diffusion_with(tiny_unet())
    s0 = torch.tensor([0.3, -0.5], device=DEVICE)
    set_seed(3)
    out = diffusion.sample(s0, horizon=H, batch_size=2)

    set_seed(3)
    values = diffusion._condition_values(s0, None, 2, H)
    x = diffusion.apply_conditioning(torch.randn(2, H, C, dtype=DTYPE, device=DEVICE), values)
    with torch.no_grad():
        for k in reversed(range(N)):
            x = diffusion.p_sample(x, torch.full((2,), k, dtype=torch.long, device=DEVICE))
            x = diffusion.apply_conditioning(x, values)
    torch.testing.assert_close(out, x)


def test_warm_start_from_wrong_plan_recovers_oracle_point():
    # Avec un prédicteur exact, τ̂⁰ = c dès le 1er pas : on retrouve c même en partant d'un mauvais plan.
    schedule = DiffusionSchedule(N).to(DEVICE)
    c = torch.randn(1, H, C, device=DEVICE)
    diffusion = diffusion_with(PointOracle(schedule, c), schedule)
    start = torch.randn(4, H, C, device=DEVICE) * 3
    out = diffusion.sample(c[0, 0, :DS], horizon=H, batch_size=4, x_start=start, start_step=2)
    torch.testing.assert_close(out, c.expand(4, H, C), atol=1e-4, rtol=0)


@pytest.mark.parametrize("kwargs", [
    {"start_step": 2},  # start_step sans x_start
    {"x_start": "plans"},  # x_start sans start_step
    {"x_start": "plans", "start_step": 0},
    {"x_start": "plans", "start_step": N + 1},
    {"x_start": "wrong_batch", "start_step": 2},
])
def test_sample_start_arguments_are_checked(kwargs):
    diffusion = diffusion_with(tiny_unet())
    shapes = {"plans": (3, H, C), "wrong_batch": (5, H, C)}
    if "x_start" in kwargs:
        kwargs = dict(kwargs, x_start=torch.zeros(*shapes[kwargs["x_start"]], device=DEVICE))
    with pytest.raises(ValueError):
        diffusion.sample(torch.zeros(DS, device=DEVICE), horizon=H, batch_size=3, **kwargs)


# ---------------------------------------------------------------- Planner


def test_planner_full_plan_then_warm_then_full_after_reset():
    planner, net = counting_planner(warm_start_steps=3)
    action = planner.plan(STATE)
    assert net.calls == N  # 1er appel : plan complet
    assert action.shape == (DA,) and action.dtype == np.float32
    net.calls = 0
    planner.plan(STATE)
    assert net.calls == 3  # ensuite : K pas
    planner.reset()
    net.calls = 0
    planner.plan(STATE)
    assert net.calls == N  # après reset : plan complet


def capture_starts(planner, monkeypatch):
    starts = []
    original = planner.diffusion.sample

    def recording(*args, **kwargs):
        starts.append(kwargs.get("x_start"))
        return original(*args, **kwargs)

    monkeypatch.setattr(planner.diffusion, "sample", recording)
    return starts


@pytest.mark.parametrize("source", ["all", "best"])
def test_start_is_previous_plans_shifted_by_one_step(source, monkeypatch):
    planner, _ = counting_planner(warm_start_source=source)
    starts = capture_starts(planner, monkeypatch)
    planner.plan(STATE)
    previous = planner._prev_plans.clone()  # plans normalisés du 1er appel (B, H, C)
    planner.plan(STATE)
    assert starts[0] is None  # 1er appel : bruit pur
    start = starts[1]
    expected = torch.cat([previous[:, 1:], previous[:, -1:]], dim=1)  # décalage d'un pas
    if source == "best":
        expected = expected[:1].expand_as(expected)
    torch.testing.assert_close(start, expected)


def test_planner_warm_start_with_oracle_returns_unnormalized_action():
    schedule = DiffusionSchedule(N).to(DEVICE)
    c = torch.randn(1, H, C, device=DEVICE)
    normalizer = make_normalizer()
    planner = Planner(diffusion_with(PointOracle(schedule, c), schedule), normalizer, config())
    state = normalizer.unnormalize(c[0, 0, :DS].cpu().numpy(), "observations")
    planner.plan(state)
    action = planner.plan(state)  # 2e appel : warm-start
    np.testing.assert_allclose(action, normalizer.unnormalize(c[0, 0, DS:].cpu().numpy(), "actions"),
                               atol=1e-3)


def test_receding_mode_keeps_no_previous_plan():
    planner, net = counting_planner(mode="receding")
    planner.plan(STATE)
    net.calls = 0
    planner.plan(STATE)
    assert net.calls == N and planner._prev_plans is None


# ---------------------------------------------------------------- config


def _raw_small():
    with (CONFIGS / "small.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize("key, value", [
    ("warm_start_steps", 0),
    ("warm_start_steps", 21),  # > N = 20
    ("warm_start_source", "autre"),
])
def test_invalid_warm_start_config_raises(key, value):
    raw = _raw_small()
    raw["planning"][key] = value
    with pytest.raises(ValueError):
        config_from_dict(raw)


@pytest.mark.parametrize("name", ["default.yaml", "small.yaml"])
def test_yaml_warm_start_fields(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.planning.warm_start_steps == 2  # §5.4 : un dixième de N = 20
    assert cfg.planning.warm_start_source == "all"
