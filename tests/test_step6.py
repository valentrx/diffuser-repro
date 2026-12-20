"""Étape 6 : processus inverse, échantillonnage et inpainting (Algorithme 1 sans guidage, §3.3).

Convention : k = i - 1 ∈ {0..N-1} ; i ∈ {1..N} est le pas de l'article.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from diffuser.data.sequence import SequenceDataset
from diffuser.diffusion.model import GaussianDiffusion
from diffuser.diffusion.schedule import DiffusionSchedule
from diffuser.models.unet import TemporalUnet
from diffuser.training.checkpoint import load_diffusion
from diffuser.training.trainer import Trainer
from diffuser.utils.config import config_from_dict, load_config
from diffuser.utils.device import DTYPE, get_device, set_seed

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DEVICE = get_device()
DS, DA, H, N = 2, 1, 16, 20
C = DS + DA


@pytest.fixture(autouse=True)
def _seed():
    set_seed(0)


def make_diffusion(net, n_steps=N, **overrides):
    kwargs = dict(
        observation_dim=DS, action_dim=DA, predict_epsilon=True, action_weight=10.0,
        goal_conditioning=False, goal_dims=None, clip_denoised=False,
        reverse_variance="beta_tilde",
    )
    kwargs.update(overrides)
    return GaussianDiffusion(net, DiffusionSchedule(n_steps), **kwargs).to(DEVICE)


def tiny_unet():
    return TemporalUnet(C, dim=16, dim_mults=(1, 2), kernel_size=5, n_groups=8)


class Oracle(nn.Module):
    """Prédicteur exact pour des données connues, élément par élément.

    - données ponctuelles (sigma = 0) : toutes les trajectoires valent `mean` ;
    - données gaussiennes N(mean, sigma²) indépendantes par élément.
    E[ε | τⁱ] = √(1-ᾱ) (τⁱ - √ᾱ μ) / (ᾱ σ² + 1 - ᾱ) ;  E[τ⁰ | τⁱ] = μ + √ᾱ σ² (τⁱ - √ᾱ μ) / (ᾱ σ² + 1 - ᾱ).
    """

    def __init__(self, schedule, mean, sigma, predict_epsilon):
        super().__init__()
        self.schedule, self.mean, self.sigma = schedule, mean, sigma
        self.predict_epsilon = predict_epsilon

    def forward(self, x, k):
        a = self.schedule.alphas_cumprod[k].reshape(-1, 1, 1)
        denom = a * self.sigma**2 + 1 - a
        residual = x - a.sqrt() * self.mean
        if self.predict_epsilon:
            return (1 - a).sqrt() * residual / denom
        return self.mean + a.sqrt() * self.sigma**2 * residual / denom


# ---------------------------------------------------------------- loi a posteriori


def test_posterior_matches_bayes():
    s = DiffusionSchedule(N)
    beta = s.betas.double().numpy()
    alpha, abar = 1 - beta, np.cumprod(1 - beta)
    abar_prev = np.concatenate([[1.0], abar[:-1]])
    # Bayes : q(τⁱ⁻¹ | τⁱ, τ⁰) ∝ q(τⁱ | τⁱ⁻¹) q(τⁱ⁻¹ | τ⁰), pour k ≥ 1 (i ≥ 2).
    precision = 1 / (1 - abar_prev[1:]) + alpha[1:] / beta[1:]
    var = 1 / precision
    c1 = var * np.sqrt(abar_prev[1:]) / (1 - abar_prev[1:])
    c2 = var * np.sqrt(alpha[1:]) / beta[1:]
    np.testing.assert_allclose(s.posterior_variance[1:].numpy(), var, rtol=1e-4)
    np.testing.assert_allclose(s.posterior_mean_coef1[1:].numpy(), c1, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(s.posterior_mean_coef2[1:].numpy(), c2, rtol=1e-4, atol=1e-7)
    # k = 0 (i = 1) : ᾱ₀ = 1, τ⁰ est connu exactement -> variance nulle, moyenne = τ̂⁰.
    assert s.alphas_cumprod_prev[0] == 1.0
    assert s.posterior_variance[0] == 0.0
    assert s.posterior_mean_coef1[0].item() == pytest.approx(1.0)
    assert s.posterior_mean_coef2[0] == 0.0


def test_predict_x0_inverts_q_sample():
    diffusion = make_diffusion(nn.Identity())
    x0 = torch.randn(N, H, C, dtype=DTYPE, device=DEVICE)
    noise = torch.randn_like(x0)
    k = torch.arange(N, device=DEVICE)
    x0_hat = diffusion.predict_x0(diffusion.schedule.q_sample(x0, k, noise), k, noise)
    torch.testing.assert_close(x0_hat[:-1], x0[:-1], atol=1e-4, rtol=0)
    # Dernier pas : 1/√ᾱ_N ≈ 400 amplifie les erreurs d'arrondi float32.
    torch.testing.assert_close(x0_hat[-1], x0[-1], atol=2e-3, rtol=0)


# ---------------------------------------------------------------- réseau parfait


@pytest.mark.parametrize("predict_epsilon", [True, False])
def test_oracle_on_point_data_returns_the_point(predict_epsilon):
    c = torch.randn(1, H, C, dtype=DTYPE, device=DEVICE)
    schedule = DiffusionSchedule(N).to(DEVICE)
    diffusion = make_diffusion(Oracle(schedule, c, 0.0, predict_epsilon), predict_epsilon=predict_epsilon)
    out = diffusion.sample(c[0, 0, :DS], horizon=H, batch_size=8)
    torch.testing.assert_close(out, c.expand(8, H, C), atol=1e-4, rtol=0)


@pytest.mark.parametrize("reverse_variance, low, high", [("beta_tilde", 0.46, 0.495), ("beta", 0.495, 0.52)])
def test_oracle_on_gaussian_data_recovers_statistics(reverse_variance, low, high):
    # N = 100 ; mesuré au plan de l'étape 6 : std ≈ 0.482 avec β̃, ≈ 0.505 avec β (données : 0.5).
    # Plages disjointes : le test échoue si l'option reverse_variance est ignorée.
    mu, sigma = 0.7, 0.5
    schedule = DiffusionSchedule(100).to(DEVICE)
    diffusion = make_diffusion(Oracle(schedule, mu, sigma, True), n_steps=100,
                               reverse_variance=reverse_variance)
    s0 = torch.full((DS,), mu, dtype=DTYPE, device=DEVICE)
    out = diffusion.sample(s0, horizon=4, batch_size=20_000)
    free = out[:, 1:]  # hors de s₀ imposé
    assert abs(free.mean().item() - mu) < 0.01
    assert low < free.std().item() < high, free.std().item()


# ---------------------------------------------------------------- inpainting et formes


def test_inpainting_holds_at_every_step():
    diffusion = make_diffusion(tiny_unet(), goal_conditioning=True, goal_dims=(0,))
    s0 = torch.tensor([0.3, -1.2], dtype=DTYPE, device=DEVICE)
    goal = torch.tensor([2.0, 5.0], dtype=DTYPE, device=DEVICE)  # seule la dim. 0 est un but
    out, chain = diffusion.sample(s0, goal=goal, horizon=H, batch_size=3, return_chain=True)
    for x in [out] + list(chain.unbind(dim=1)):
        assert (x[:, 0, :DS] == s0).all()
        assert (x[:, H - 1, 0] == goal[0]).all()
    assert not (out[:, H - 1, 1] == goal[1]).all()  # dimension hors but : libre


def test_goal_arguments_are_checked():
    with pytest.raises(ValueError):  # but demandé mais modèle sans goal_conditioning
        make_diffusion(tiny_unet()).sample(torch.zeros(DS, device=DEVICE), goal=torch.zeros(DS, device=DEVICE), horizon=H)
    with pytest.raises(ValueError):  # goal_conditioning sans but fourni
        make_diffusion(tiny_unet(), goal_conditioning=True).sample(torch.zeros(DS, device=DEVICE), horizon=H)


@pytest.mark.parametrize("horizon", [16, 32])
def test_sample_shapes_dtype_and_chain(horizon):
    diffusion = make_diffusion(tiny_unet())
    s0 = torch.zeros(3, DS, dtype=DTYPE, device=DEVICE)  # un s₀ par trajectoire
    out, chain = diffusion.sample(s0, horizon=horizon, batch_size=3, return_chain=True)
    assert out.shape == (3, horizon, C) and out.dtype == DTYPE and out.device.type == DEVICE.type
    assert chain.shape == (3, N + 1, horizon, C)
    torch.testing.assert_close(chain[:, -1], out)
    assert torch.isfinite(out).all()


def test_same_seed_same_samples():
    diffusion = make_diffusion(tiny_unet())
    s0 = torch.zeros(DS, device=DEVICE)
    set_seed(5)
    a = diffusion.sample(s0, horizon=H, batch_size=2)
    set_seed(5)
    b = diffusion.sample(s0, horizon=H, batch_size=2)
    torch.testing.assert_close(a, b)


class Huge(nn.Module):
    def forward(self, x, k):
        return torch.full_like(x, 100.0)  # τ̂⁰ énorme


def test_clip_denoised_keeps_samples_in_range():
    diffusion = make_diffusion(Huge(), predict_epsilon=False, clip_denoised=True)
    out = diffusion.sample(torch.full((DS,), 0.5, device=DEVICE), horizon=H, batch_size=4)
    assert out.abs().max() <= 1.0 + 1e-6


# ---------------------------------------------------------------- checkpoint


def sine_data(n_episodes=8, length=40):
    rng = np.random.default_rng(0)
    t = np.arange(length)
    obs, act = [], []
    for _ in range(n_episodes):
        phi = rng.uniform(0, 2 * np.pi)
        obs.append(np.stack([np.sin(0.2 * t + phi), np.cos(0.2 * t + phi)], axis=1))
        act.append(np.cos(0.2 * t + phi)[:, None])
    m = n_episodes * length
    terminals = np.zeros(m, dtype=bool)
    terminals[length - 1 :: length] = True
    return {"observations": np.concatenate(obs).astype(np.float32),
            "actions": np.concatenate(act).astype(np.float32),
            "rewards": np.zeros(m, dtype=np.float32), "terminals": terminals,
            "timeouts": np.zeros(m, dtype=bool)}


def test_load_diffusion_returns_ema_weights(tmp_path):
    cfg = load_config(CONFIGS / "small.yaml")
    cfg = dataclasses.replace(
        cfg,
        model=dataclasses.replace(cfg.model, horizon=H, dim=16, dim_mults=(1, 2)),
        training=dataclasses.replace(cfg.training, learning_rate=1e-3, ema_start_step=0,
                                     ema_update_every=1, log_every=1000),
    )
    dataset = SequenceDataset(sine_data(), H, "gaussian", False)
    trainer = Trainer(cfg, dataset, device=DEVICE, out_dir=tmp_path)
    trainer.train(3)
    path = trainer.save()

    loaded = load_diffusion(path, device=DEVICE)
    assert loaded.cfg == cfg
    assert not loaded.diffusion.training
    assert all(not p.requires_grad for p in loaded.diffusion.parameters())
    raw = dict(trainer.diffusion.named_parameters())
    for name, p in loaded.diffusion.named_parameters():
        torch.testing.assert_close(p, dict(trainer.ema.model.named_parameters())[name])
    assert any(not torch.equal(p, raw[name]) for name, p in loaded.diffusion.named_parameters())
    raw_loaded = load_diffusion(path, device=DEVICE, use_ema=False)
    for name, p in raw_loaded.diffusion.named_parameters():
        torch.testing.assert_close(p, raw[name])
    np.testing.assert_array_equal(
        loaded.normalizer.normalize(dataset_obs := sine_data()["observations"], "observations"),
        dataset.normalizer.normalize(dataset_obs, "observations"),
    )
    plans = loaded.diffusion.sample(torch.zeros(DS, device=DEVICE), horizon=H, batch_size=2)
    assert plans.shape == (2, H, C)


# ---------------------------------------------------------------- config


@pytest.mark.parametrize("name", ["default.yaml", "small.yaml"])
def test_yaml_sampling_fields(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.diffusion.clip_denoised is False
    assert cfg.diffusion.reverse_variance == "beta_tilde"


def _raw_small():
    return yaml.safe_load((CONFIGS / "small.yaml").read_text(encoding="utf-8"))


def test_clip_denoised_refused_with_gaussian_normalizer():
    raw = _raw_small()
    raw["diffusion"]["clip_denoised"] = True
    with pytest.raises(ValueError):
        config_from_dict(raw)
    raw["data"]["normalizer"] = "limits"
    assert config_from_dict(raw).diffusion.clip_denoised is True


def test_unknown_reverse_variance_raises():
    raw = _raw_small()
    raw["diffusion"]["reverse_variance"] = "learned"
    with pytest.raises(ValueError):
        config_from_dict(raw)
