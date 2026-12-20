"""Étape 3 : U-Net temporel (§3.1, Annexe C.1, Figure A1)."""

from pathlib import Path

import pytest
import torch

from diffuser.models.layers import Downsample1d, ResidualTemporalBlock, Upsample1d
from diffuser.models.unet import TemporalUnet
from diffuser.utils.config import load_config
from diffuser.utils.device import DTYPE, get_device, set_seed

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DEVICE = get_device()
C = 14  # ds + da de Hopper (11 + 3)
B = 4


@pytest.fixture(autouse=True)
def _seed():
    set_seed(0)


def build(name="small.yaml"):
    cfg = load_config(CONFIGS / name)
    return TemporalUnet.from_config(cfg.model, transition_dim=C).to(DEVICE), cfg


def randn(*shape):
    return torch.randn(*shape, dtype=DTYPE, device=DEVICE)


def steps(n=B):
    return torch.randint(0, 20, (n,), device=DEVICE)  # k = i - 1 ∈ {0..N-1}


def count(model, cls):
    return sum(isinstance(m, cls) for m in model.modules())


# ---------------------------------------------------------------- formes


@pytest.mark.parametrize("name", ["default.yaml", "small.yaml"])
def test_output_shape_equals_input_shape(name):
    model, cfg = build(name)
    x = randn(B, cfg.model.horizon, C)
    out = model(x, steps())
    assert out.shape == x.shape and out.dtype == DTYPE


def test_variable_horizon():
    # §4 « Variable-length plans » : H n'est pas fixé par l'architecture.
    model, _ = build("small.yaml")  # 3 niveaux : H multiple de 2^2 = 4
    for horizon in (16, 32, 64):
        assert model(randn(2, horizon, C), steps(2)).shape == (2, horizon, C)


def test_horizon_not_divisible_raises():
    model, _ = build("small.yaml")
    with pytest.raises(ValueError):
        model(randn(2, 30, C), steps(2))


# ---------------------------------------------------------------- comportement


def test_output_depends_on_diffusion_step():
    model, cfg = build()
    x = randn(1, cfg.model.horizon, C)
    out_0 = model(x, torch.tensor([0], device=DEVICE))
    out_9 = model(x, torch.tensor([9], device=DEVICE))
    assert not torch.allclose(out_0, out_9)


def test_batch_items_are_independent():
    # GroupNorm normalise chaque exemple séparément : pas de fuite entre trajectoires.
    model, cfg = build()
    x, k = randn(B, cfg.model.horizon, C), steps()
    full = model(x, k)
    alone = model(x[:1], k[:1])
    torch.testing.assert_close(full[:1], alone, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------- structure


@pytest.mark.parametrize(
    "name, n_blocks, n_resample, channels",
    [
        # 2 blocs par niveau en descente, 2 au milieu, 2 par niveau en montée (sauf le 1er niveau).
        ("default.yaml", 16, 3, [32, 64, 128, 256]),
        ("small.yaml", 12, 2, [32, 64, 128]),
    ],
)
def test_structure(name, n_blocks, n_resample, channels):
    model, _ = build(name)
    assert count(model, ResidualTemporalBlock) == n_blocks
    assert count(model, Downsample1d) == n_resample
    assert count(model, Upsample1d) == n_resample
    # Canaux de sortie du 2e bloc de chaque niveau de descente.
    assert [level[1].blocks[1].conv.out_channels for level in model.downs] == channels


# ---------------------------------------------------------------- apprentissage


def test_all_parameters_get_gradient():
    model, cfg = build()
    out = model(randn(B, cfg.model.horizon, C), steps())
    (out * randn(*out.shape)).sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_can_overfit_small_batch():
    model, cfg = build("small.yaml")
    x, k = randn(8, cfg.model.horizon, C), steps(8)
    target = randn(8, cfg.model.horizon, C)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(200):
        loss = torch.nn.functional.mse_loss(model(x, k), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] / 10, (losses[0], losses[-1])
