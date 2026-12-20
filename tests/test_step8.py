"""Étape 8 : guidage par le gradient du retour (Algorithme 1, ligne 8 ; éq. 3).

On MAXIMISE J : μ ← μ + α Σⁱ ∇J(μ).
"""

from pathlib import Path

import pytest
import torch
from torch import nn

from diffuser.diffusion.model import GaussianDiffusion
from diffuser.diffusion.schedule import DiffusionSchedule
from diffuser.models.unet import TemporalUnet
from diffuser.models.value import ValueFunction, ValueModel
from diffuser.planning.guidance import ValueGuide, guided_sample
from diffuser.utils.config import load_config
from diffuser.utils.device import DTYPE, get_device, set_seed

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DEVICE = get_device()
DS, DA, H, N = 2, 1, 16, 20
C = DS + DA


@pytest.fixture(autouse=True)
def _seed():
    set_seed(0)


def make_diffusion():
    net = TemporalUnet(C, dim=16, dim_mults=(1, 2), kernel_size=5, n_groups=8)
    return GaussianDiffusion(net, DiffusionSchedule(N), DS, DA, predict_epsilon=True,
                             action_weight=10.0, goal_conditioning=False, goal_dims=None,
                             clip_denoised=False, reverse_variance="beta_tilde").to(DEVICE)


class LinearValue(nn.Module):
    """J(τ) = Σ w·τ : gradient constant w."""

    def __init__(self, w):
        super().__init__()
        self.register_buffer("w", w)

    def forward(self, x, k):
        return (x * self.w).sum(dim=(1, 2))


class TargetValue(nn.Module):
    """J(τ) = -‖τ - cible‖² : maximal quand τ = cible."""

    def __init__(self, target):
        super().__init__()
        self.register_buffer("target", target)

    def forward(self, x, k):
        return -((x - self.target) ** 2).sum(dim=(1, 2))


def test_guide_mean_formula_and_stopgrad():
    w = torch.randn(H, C, device=DEVICE)
    mean = torch.randn(3, H, C, device=DEVICE)
    variance = torch.tensor([0.5, 0.2, 0.1], device=DEVICE).reshape(3, 1, 1)
    k = torch.tensor([5, 1, 0], device=DEVICE)

    guide = ValueGuide(LinearValue(w), scale=0.1, n_guide_steps=1, t_stopgrad=0)
    torch.testing.assert_close(guide.guide_mean(mean, variance, k), mean + 0.1 * variance * w)

    guide2 = ValueGuide(LinearValue(w), scale=0.1, n_guide_steps=2, t_stopgrad=2)
    out = guide2.guide_mean(mean, variance, k)
    torch.testing.assert_close(out[0], mean[0] + 2 * 0.1 * variance[0] * w)  # k = 5 ≥ 2 : guidé
    torch.testing.assert_close(out[1:], mean[1:])  # k < t_stopgrad : non guidé


def test_guidance_moves_plans_toward_higher_value():
    # Signe : on maximise J = -‖τ - cible‖², les plans guidés se rapprochent de la cible.
    diffusion = make_diffusion()
    target = torch.full((H, C), 3.0, device=DEVICE)
    s0 = torch.full((DS,), 3.0, device=DEVICE)
    set_seed(1)
    free = diffusion.sample(s0, horizon=H, batch_size=16)
    set_seed(1)
    guided, values = guided_sample(diffusion, ValueGuide(TargetValue(target), scale=1.0, n_guide_steps=1,
                                                         t_stopgrad=0), s0, horizon=H, batch_size=16)
    dist = lambda x: ((x - target) ** 2).sum(dim=(1, 2)).mean()
    assert dist(guided) < 0.5 * dist(free), (dist(guided).item(), dist(free).item())


def test_zero_scale_only_reorders_plans():
    diffusion = make_diffusion()
    value = LinearValue(torch.randn(H, C, device=DEVICE))
    s0 = torch.zeros(DS, device=DEVICE)
    set_seed(2)
    free = diffusion.sample(s0, horizon=H, batch_size=8)
    set_seed(2)
    guided, values = guided_sample(diffusion, ValueGuide(value, scale=0.0, n_guide_steps=1, t_stopgrad=0),
                                   s0, horizon=H, batch_size=8)
    order = torch.argsort(value(free, torch.zeros(8, dtype=torch.long, device=DEVICE)), descending=True)
    torch.testing.assert_close(guided, free[order])


def test_plans_sorted_by_value_and_inpainting_kept():
    diffusion = make_diffusion()
    value = LinearValue(torch.randn(H, C, device=DEVICE))
    s0 = torch.tensor([0.4, -0.7], device=DEVICE)
    plans, values = guided_sample(diffusion, ValueGuide(value, scale=0.1, n_guide_steps=2, t_stopgrad=0),
                                  s0, horizon=H, batch_size=6)
    assert plans.shape == (6, H, C) and values.shape == (6,)
    assert (values[:-1] >= values[1:]).all()  # ordre décroissant : le meilleur plan en tête
    torch.testing.assert_close(values, value(plans, torch.zeros(6, dtype=torch.long, device=DEVICE)))
    assert (plans[:, 0, :DS] == s0).all()


def test_real_value_model_no_gradient_leak():
    diffusion = make_diffusion()
    net = ValueFunction(C, H, dim=16, dim_mults=(1, 2), kernel_size=5, n_groups=8)
    value = ValueModel(net, DiffusionSchedule(N), DS).to(DEVICE).eval().requires_grad_(False)
    plans, values = guided_sample(diffusion, ValueGuide(value, scale=0.1, n_guide_steps=1, t_stopgrad=0),
                                  torch.zeros(DS, device=DEVICE), horizon=H, batch_size=4)
    assert plans.dtype == DTYPE and torch.isfinite(plans).all()
    assert not plans.requires_grad and not values.requires_grad
    assert all(p.grad is None for p in list(diffusion.parameters()) + list(value.parameters()))


@pytest.mark.parametrize("name", ["default.yaml", "small.yaml"])
def test_yaml_guidance_fields(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.guidance.scale == pytest.approx(0.1)
    assert cfg.guidance.n_guide_steps == 1 and cfg.guidance.t_stopgrad == 0
