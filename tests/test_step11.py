"""Étape 11 : échantillonneur DDIM (Song et al. 2021), EN PLUS du DDPM, pour des comparatifs.

Notation : le α_t de l'article DDIM est notre ᾱ (alphas_cumprod). Un pas de k_c vers k_p (éq. 12, 16) :
    τ̂⁰ = (τ - √(1-ᾱ_c) ε̂) / √ᾱ_c
    σ  = η √((1-ᾱ_p)/(1-ᾱ_c)) √(1 - ᾱ_c/ᾱ_p)
    τ' = √ᾱ_p τ̂⁰ + √(1-ᾱ_p-σ²) ε̂ + σ z        (ᾱ_p = 1 après le dernier pas)
Guidage (Dhariwal & Nichol 2021, §4.2) : ε̂ ← ε̂ - α √(1-ᾱ_c) ∇J(τ, k_c).
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from diffuser.data.normalization import DatasetNormalizer
from diffuser.diffusion.ddim import ddim_mean_std, ddim_sample, ddim_timesteps
from diffuser.diffusion.model import GaussianDiffusion
from diffuser.diffusion.schedule import DiffusionSchedule
from diffuser.models.unet import TemporalUnet
from diffuser.planning.guidance import ValueGuide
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


# ---------------------------------------------------------------- outils


class Counting(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net, self.calls = net, 0

    def forward(self, x, k):
        self.calls += 1
        return self.net(x, k)


class Oracle(nn.Module):
    """Prédicteur ε exact pour des données N(mean, sigma²) indépendantes par élément (sigma = 0 : un point)."""

    def __init__(self, schedule, mean, sigma=0.0):
        super().__init__()
        self.schedule, self.mean, self.sigma = schedule, mean, sigma

    def forward(self, x, k):
        a = self.schedule.alphas_cumprod[k].reshape(-1, 1, 1)
        return (1 - a).sqrt() * (x - a.sqrt() * self.mean) / (a * self.sigma**2 + 1 - a)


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


def tiny_unet():
    return TemporalUnet(C, dim=16, dim_mults=(1, 2), kernel_size=5, n_groups=8)


def make_diffusion(net=None, schedule=None, n_steps=N, **overrides):
    kwargs = dict(predict_epsilon=True, action_weight=10.0, goal_conditioning=False, goal_dims=None,
                  clip_denoised=False, reverse_variance="beta_tilde")
    kwargs.update(overrides)
    return GaussianDiffusion(net or tiny_unet(), schedule or DiffusionSchedule(n_steps), DS, DA,
                             **kwargs).to(DEVICE)


def make_normalizer():
    rng = np.random.default_rng(0)
    obs = rng.normal(3.0, 2.0, size=(500, DS)).astype(np.float32)
    act = rng.normal(-1.0, 0.5, size=(500, DA)).astype(np.float32)
    return DatasetNormalizer.fit(obs, act, "gaussian")


def config(mode="receding", sampler="ddim", n_sampling_steps=5, eta=0.0, batch_size=4, warm_start_steps=2):
    cfg = load_config(CONFIGS / "small.yaml")
    return dataclasses.replace(
        cfg,
        model=dataclasses.replace(cfg.model, horizon=H, dim=16, dim_mults=(1, 2)),
        planning=dataclasses.replace(cfg.planning, mode=mode, batch_size=batch_size, sampler=sampler,
                                     n_sampling_steps=n_sampling_steps, eta=eta,
                                     warm_start_steps=warm_start_steps),
    )


# ---------------------------------------------------------------- sous-suite de pas


def test_timesteps_example_and_bounds():
    assert ddim_timesteps(N - 1, 5) == [19, 14, 10, 5, 0]  # variante « linéaire », Annexe D.2 de DDIM
    assert ddim_timesteps(N - 1, N) == list(range(N - 1, -1, -1))  # S = N : tous les pas
    assert ddim_timesteps(N - 1, 1) == [19]
    assert ddim_timesteps(1, 2) == [1, 0]  # warm-start K = 2


@pytest.mark.parametrize("start, n", [(N - 1, 0), (N - 1, N + 1), (1, 3)])
def test_timesteps_invalid(start, n):
    with pytest.raises(ValueError):
        ddim_timesteps(start, n)


# ---------------------------------------------------------------- formules


def test_eta1_all_steps_equals_ddpm_mean_and_variance():
    """η = 1 et S = N : le pas DDIM a la moyenne μ et la variance β̃ du DDPM (DDIM, §4.1)."""
    diffusion = make_diffusion()
    x = torch.randn(N, H, C, device=DEVICE)
    k = torch.arange(N, device=DEVICE)  # un k différent par ligne du batch, k_p = k - 1
    with torch.no_grad():
        mean, std = ddim_mean_std(diffusion, x, k, k - 1, eta=1.0)
        ddpm_mean, ddpm_var = diffusion.p_mean_variance(x, k)
    torch.testing.assert_close(mean, ddpm_mean, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(std**2, ddpm_var, atol=1e-5, rtol=1e-4)


def test_guide_epsilon_formula_and_stopgrad():
    w = torch.randn(H, C, device=DEVICE)
    eps = torch.randn(3, H, C, device=DEVICE)
    x = torch.randn(3, H, C, device=DEVICE)
    k = torch.tensor([5, 1, 0], device=DEVICE)
    alpha_bar = torch.tensor([0.5, 0.9, 0.99], device=DEVICE).reshape(3, 1, 1)
    guide = ValueGuide(LinearValue(w), scale=0.1, n_guide_steps=1, t_stopgrad=0)
    torch.testing.assert_close(guide.guide_epsilon(eps, x, k, alpha_bar),
                               eps - 0.1 * (1 - alpha_bar).sqrt() * w)
    stop = ValueGuide(LinearValue(w), scale=0.1, n_guide_steps=1, t_stopgrad=2)
    out = stop.guide_epsilon(eps, x, k, alpha_bar)
    torch.testing.assert_close(out[1:], eps[1:])  # k < t_stopgrad : non guidé


# ---------------------------------------------------------------- échantillonnage


def test_network_called_once_per_step():
    net = Counting(tiny_unet())
    diffusion = make_diffusion(net)
    out = ddim_sample(diffusion, torch.zeros(DS, device=DEVICE), H, batch_size=3, n_steps=5, eta=0.0)
    assert net.calls == 5
    assert out.shape == (3, H, C) and out.dtype == DTYPE
    net.calls = 0  # warm-start : K = 2 niveaux, au plus min(S, K) pas
    ddim_sample(diffusion, torch.zeros(DS, device=DEVICE), H, batch_size=3, n_steps=5, eta=0.0,
                x_start=torch.randn(3, H, C, device=DEVICE), start_step=2)
    assert net.calls == 2


@pytest.mark.parametrize("eta", [0.0, 1.0])
def test_oracle_on_point_data_returns_the_point(eta):
    schedule = DiffusionSchedule(N).to(DEVICE)
    c = torch.randn(1, H, C, device=DEVICE)
    diffusion = make_diffusion(Oracle(schedule, c), schedule)
    out = ddim_sample(diffusion, c[0, 0, :DS], H, batch_size=4, n_steps=5, eta=eta)
    torch.testing.assert_close(out, c.expand(4, H, C), atol=1e-4, rtol=0)


def theoretical_mean_std(eta, n_steps, mu, sigma, n=100):
    """Moyenne et écart-type EXACTS de la sortie DDIM avec l'oracle gaussien (calcul en float64).

    Avec des données N(μ, σ²) et le prédicteur exact, un pas DDIM est affine en τ :
        τ' = √ᾱ_p μ + g (τ - √ᾱ_c μ) + σ_η z,
        g = (√(ᾱ_p ᾱ_c) σ² + √(1-ᾱ_p-σ_η²) √(1-ᾱ_c)) / (ᾱ_c σ² + 1 - ᾱ_c),
    donc moyenne et variance se propagent exactement, depuis τ ~ N(0, 1).
    """
    abar = DiffusionSchedule(n).alphas_cumprod.double().tolist()
    ks = ddim_timesteps(n - 1, n_steps)
    m, v = 0.0, 1.0
    for j, k in enumerate(ks):
        ac, ap = abar[k], (abar[ks[j + 1]] if j + 1 < len(ks) else 1.0)
        s2 = eta**2 * (1 - ap) / (1 - ac) * (1 - ac / ap)
        g = (np.sqrt(ap * ac) * sigma**2 + np.sqrt(max(1 - ap - s2, 0.0)) * np.sqrt(1 - ac)) \
            / (ac * sigma**2 + 1 - ac)
        m, v = np.sqrt(ap) * mu + g * (m - np.sqrt(ac) * mu), g * g * v + s2
    return m, np.sqrt(v)


@pytest.mark.parametrize("eta, n_steps", [(0.0, 100), (0.0, 10), (0.5, 10), (1.0, 100), (1.0, 10)])
def test_oracle_on_gaussian_data_matches_exact_statistics(eta, n_steps):
    # Écart-type exact (données : 0.5) : 0.492 (η=0, S=100), 0.425 (η=0, S=10), 0.482 (η=1, S=100,
    # = DDPM β̃ de test_step6). Avec peu de pas, DDIM SOUS-ESTIME la dispersion (biais de discrétisation).
    mu, sigma = 0.7, 0.5
    schedule = DiffusionSchedule(100).to(DEVICE)
    diffusion = make_diffusion(Oracle(schedule, mu, sigma), schedule)
    s0 = torch.full((DS,), mu, dtype=DTYPE, device=DEVICE)
    out = ddim_sample(diffusion, s0, horizon=4, batch_size=20_000, n_steps=n_steps, eta=eta)
    free = out[:, 1:]  # hors de s₀ imposé
    mean, std = theoretical_mean_std(eta, n_steps, mu, sigma)
    assert abs(free.mean().item() - mean) < 0.01
    assert abs(free.std().item() - std) < 0.005, (free.std().item(), std)


def test_eta0_uses_no_noise_after_the_start(monkeypatch):
    diffusion = make_diffusion()
    s0 = torch.zeros(DS, device=DEVICE)
    set_seed(4)
    ref = ddim_sample(diffusion, s0, H, batch_size=2, n_steps=5, eta=0.0)
    set_seed(4)
    monkeypatch.setattr(torch, "randn_like", lambda x: torch.full_like(x, 1e6))
    out = ddim_sample(diffusion, s0, H, batch_size=2, n_steps=5, eta=0.0)
    torch.testing.assert_close(out, ref)  # déterministe : seul le bruit initial compte


def test_inpainting_holds_at_every_step():
    diffusion = make_diffusion(goal_conditioning=True, goal_dims=(0,))
    s0 = torch.tensor([0.3, -1.2], device=DEVICE)
    goal = torch.tensor([2.0, 0.0], device=DEVICE)
    _, chain = ddim_sample(diffusion, s0, H, batch_size=2, goal=goal, n_steps=5, eta=0.5,
                           return_chain=True)
    assert chain.shape == (2, 5 + 1, H, C)
    assert (chain[:, :, 0, :DS] == s0).all()
    assert (chain[:, :, H - 1, 0] == 2.0).all()


def test_guidance_moves_plans_toward_higher_value():
    diffusion = make_diffusion()
    target = torch.full((H, C), 3.0, device=DEVICE)
    s0 = torch.full((DS,), 3.0, device=DEVICE)
    guide = ValueGuide(TargetValue(target), scale=1.0, n_guide_steps=1, t_stopgrad=0)
    set_seed(1)
    free = ddim_sample(diffusion, s0, H, batch_size=16, n_steps=5, eta=0.0)
    set_seed(1)
    guided = ddim_sample(diffusion, s0, H, batch_size=16, n_steps=5, eta=0.0, guide=guide)
    dist = lambda x: ((x - target) ** 2).sum(dim=(1, 2)).mean()
    assert dist(guided) < 0.5 * dist(free), (dist(guided).item(), dist(free).item())


def test_zero_scale_changes_nothing():
    diffusion = make_diffusion()
    s0 = torch.zeros(DS, device=DEVICE)
    guide = ValueGuide(LinearValue(torch.randn(H, C, device=DEVICE)), scale=0.0, n_guide_steps=1, t_stopgrad=0)
    set_seed(2)
    free = ddim_sample(diffusion, s0, H, batch_size=4, n_steps=5, eta=0.3)
    set_seed(2)
    guided = ddim_sample(diffusion, s0, H, batch_size=4, n_steps=5, eta=0.3, guide=guide)
    torch.testing.assert_close(guided, free)


def test_predict_x0_mode_and_clip():
    # Mode τ⁰ : ε̂ est reconstruit depuis τ̂⁰ ; avec clip_denoised, le plan reste dans [-1, 1].
    schedule = DiffusionSchedule(N).to(DEVICE)

    class Huge(nn.Module):
        def forward(self, x, k):
            return torch.full_like(x, 50.0)

    diffusion = make_diffusion(Huge(), schedule, predict_epsilon=False, clip_denoised=True)
    out = ddim_sample(diffusion, torch.full((DS,), 0.5, device=DEVICE), H, batch_size=3, n_steps=5, eta=0.0)
    assert torch.isfinite(out).all() and out.abs().max() <= 1.0 + 1e-5


# ---------------------------------------------------------------- Planner et config


def test_planner_with_ddim_returns_raw_action_and_uses_s_steps():
    net = Counting(tiny_unet())
    planner = Planner(make_diffusion(net), make_normalizer(), config(n_sampling_steps=4))
    action = planner.plan(np.array([3.0, 2.0], dtype=np.float32))
    assert action.shape == (DA,) and action.dtype == np.float32
    assert net.calls == 4


def test_planner_ddim_guided_and_warm_start():
    net = Counting(tiny_unet())
    value = LinearValue(torch.randn(H, C, device=DEVICE))
    planner = Planner(make_diffusion(net), make_normalizer(),
                      config(mode="warm_start", n_sampling_steps=5, warm_start_steps=2), value_model=value)
    state = np.array([3.0, 2.0], dtype=np.float32)
    planner.plan(state)
    assert net.calls == 5  # 1er appel : S pas DDIM
    assert (planner.last_values[:-1] >= planner.last_values[1:]).all()  # plans triés par J
    net.calls = 0
    planner.plan(state)
    assert net.calls == 2  # warm-start : min(S, K) pas


def test_planner_ddpm_unchanged():
    net = Counting(tiny_unet())
    planner = Planner(make_diffusion(net), make_normalizer(), config(sampler="ddpm"))
    planner.plan(np.array([3.0, 2.0], dtype=np.float32))
    assert net.calls == N  # n_sampling_steps n'agit que sur DDIM


def test_benchmark_script_runs(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("benchmark", CONFIGS.parent / "scripts" / "benchmark_planning.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out = tmp_path / "bench.csv"
    rows = script.main(["--config", str(CONFIGS / "small.yaml"), "--obs-dim", "2", "--act-dim", "1",
                        "--calls", "1", "--batch-size", "2", "--device", "cpu", "--csv", str(out)])
    assert [r["variante"] for r in rows] == list(script.VARIANTS)
    assert all(r["ms_par_appel"] > 0 for r in rows) and out.exists()


def _raw_small():
    with (CONFIGS / "small.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize("key, value", [
    ("sampler", "autre"),
    ("n_sampling_steps", 0),
    ("n_sampling_steps", N + 1),
    ("eta", -0.1),
    ("eta", 1.5),
])
def test_invalid_sampling_config_raises(key, value):
    raw = _raw_small()
    raw["planning"][key] = value
    with pytest.raises(ValueError):
        config_from_dict(raw)


@pytest.mark.parametrize("name", ["default.yaml", "small.yaml"])
def test_yaml_sampling_fields(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.planning.sampler == "ddpm"  # comportement inchangé par défaut
    assert cfg.planning.n_sampling_steps == 20 and cfg.planning.eta == 0.0
