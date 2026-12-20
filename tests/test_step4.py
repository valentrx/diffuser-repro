"""Étape 4 : schéma cosinus (Nichol & Dhariwal 2021) et processus direct q(τⁱ | τ⁰).

Convention : k = i - 1 ∈ {0..N-1} indexe les tableaux ; i ∈ {1..N} est le pas de l'article.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from diffuser.diffusion.schedule import DiffusionSchedule, cosine_beta_schedule
from diffuser.utils.config import load_config
from diffuser.utils.device import DTYPE, get_device, set_seed

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DEVICE = get_device()
N = 20


@pytest.fixture(autouse=True)
def _seed():
    set_seed(0)


def reference_alphas_cumprod(n, s=0.008, max_beta=0.999):
    """Référence indépendante, en float64 numpy (calcul de contrôle, pas un tenseur du modèle).

    Nichol & Dhariwal : ᾱ(i) = f(i) / f(0), f(i) = cos²((i/N + s) / (1 + s) · π/2),
    β_i = 1 - ᾱ(i) / ᾱ(i-1), plafonné à max_beta.
    """
    i = np.arange(n + 1, dtype=np.float64)
    f = np.cos((i / n + s) / (1 + s) * math.pi / 2) ** 2
    betas = np.minimum(1 - f[1:] / f[:-1], max_beta)
    return np.cumprod(1 - betas), f[1:] / f[0]


# ---------------------------------------------------------------- schéma


@pytest.mark.parametrize("n", [20, 100])
def test_betas_shape_range_and_monotonic(n):
    betas = cosine_beta_schedule(n)
    assert betas.shape == (n,) and betas.dtype == DTYPE
    assert (betas > 0).all() and (betas <= 0.999).all()
    assert (betas[1:] > betas[:-1]).all()  # le bruit ajouté croît avec i
    abar = torch.cumprod(1 - betas, dim=0)
    assert (abar > 0).all() and (abar < 1).all()
    assert (abar[1:] < abar[:-1]).all()


@pytest.mark.parametrize("n", [20, 100])
def test_matches_nichol_dhariwal_formula(n):
    abar = DiffusionSchedule(n).alphas_cumprod.numpy()
    ref_clipped, ref_formula = reference_alphas_cumprod(n)
    # Avant le dernier pas, le plafond n'agit pas : ᾱ = f(i)/f(0) exactement.
    np.testing.assert_allclose(abar[:-1], ref_formula[:-1], atol=1e-6)
    np.testing.assert_allclose(abar, ref_clipped, atol=1e-6)


def test_last_beta_is_clipped_and_last_alpha_bar_positive():
    sched = DiffusionSchedule(N)
    assert sched.betas[-1].item() == pytest.approx(0.999)
    assert sched.alphas_cumprod[-1] > 0  # sqrt(1/ᾱ_N) restera fini (étape 6)


def test_buffers_are_consistent():
    sched = DiffusionSchedule(N)
    torch.testing.assert_close(sched.alphas, 1 - sched.betas)
    torch.testing.assert_close(sched.alphas_cumprod, torch.cumprod(1 - sched.betas, dim=0))
    torch.testing.assert_close(sched.sqrt_alphas_cumprod ** 2, sched.alphas_cumprod)
    torch.testing.assert_close(sched.sqrt_one_minus_alphas_cumprod ** 2, 1 - sched.alphas_cumprod)


def test_from_config():
    cfg = load_config(CONFIGS / "small.yaml")
    sched = DiffusionSchedule.from_config(cfg.diffusion)
    assert sched.n_steps == cfg.diffusion.n_diffusion_steps == len(sched.betas)


# ---------------------------------------------------------------- q_sample


def test_index_convention_k0_is_article_step_1():
    sched = DiffusionSchedule(N).to(DEVICE)
    x0 = torch.randn(2, 8, 5, dtype=DTYPE, device=DEVICE)
    k = torch.zeros(2, dtype=torch.long, device=DEVICE)  # k = 0 <-> i = 1
    out = sched.q_sample(x0, k, noise=torch.zeros_like(x0))
    torch.testing.assert_close(out, torch.sqrt(1 - sched.betas[0]) * x0)


def test_each_batch_row_uses_its_own_step():
    sched = DiffusionSchedule(N).to(DEVICE)
    x0 = torch.randn(3, 8, 5, dtype=DTYPE, device=DEVICE)
    noise = torch.randn_like(x0)
    k = torch.tensor([0, 9, N - 1], device=DEVICE)
    out = sched.q_sample(x0, k, noise)
    assert out.shape == x0.shape and out.dtype == DTYPE and out.device == x0.device
    for b in range(3):
        a = sched.alphas_cumprod[k[b]]
        torch.testing.assert_close(out[b], a.sqrt() * x0[b] + (1 - a).sqrt() * noise[b])


def _many_copies(x0, n=20_000):
    return x0.expand(n, *x0.shape[1:]).contiguous()


@pytest.mark.parametrize("k", [0, 9, N - 1])
def test_q_sample_statistics(k):
    # τⁱ = √ᾱ τ⁰ + √(1-ᾱ) ε : moyenne √ᾱ τ⁰ et variance 1 - ᾱ (§2.2).
    sched = DiffusionSchedule(N).to(DEVICE)
    x0 = torch.randn(1, 2, 3, dtype=DTYPE, device=DEVICE)
    xs = _many_copies(x0)
    steps = torch.full((len(xs),), k, device=DEVICE)
    samples = sched.q_sample(xs, steps)  # bruit tiré à l'intérieur
    a = sched.alphas_cumprod[k]
    torch.testing.assert_close(samples.mean(0), a.sqrt() * x0[0], atol=0.03, rtol=0)
    torch.testing.assert_close(samples.var(0), (1 - a).expand(2, 3), atol=0.05, rtol=0)


def test_stepwise_chain_matches_closed_form():
    # Enchaîner q(τⁱ | τⁱ⁻¹) = N(√(1-βᵢ) τⁱ⁻¹, βᵢ I) donne la même loi que q(τⁱ | τ⁰).
    sched = DiffusionSchedule(N).to(DEVICE)
    x0 = torch.randn(1, 2, 3, dtype=DTYPE, device=DEVICE)
    x = _many_copies(x0)
    n_steps = 10  # pas i = 1..10 de l'article, soit k = 0..9
    for k in range(n_steps):
        x = sched.alphas[k].sqrt() * x + sched.betas[k].sqrt() * torch.randn_like(x)
    a = sched.alphas_cumprod[n_steps - 1]
    torch.testing.assert_close(x.mean(0), a.sqrt() * x0[0], atol=0.03, rtol=0)
    torch.testing.assert_close(x.var(0), (1 - a).expand(2, 3), atol=0.05, rtol=0)
