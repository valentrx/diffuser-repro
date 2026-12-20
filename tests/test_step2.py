"""Étape 2 : couches du U-Net (embedding de i, Conv1dBlock, bloc résiduel, Down/Up)."""

from pathlib import Path

import pytest
import torch

from diffuser.models.layers import (
    Conv1dBlock,
    Downsample1d,
    ResidualTemporalBlock,
    SinusoidalEmbedding,
    TimestepMLP,
    Upsample1d,
)
from diffuser.utils.config import load_config
from diffuser.utils.device import DTYPE, get_device, set_seed

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DEVICE = get_device()
B, H = 4, 32


@pytest.fixture(autouse=True)
def _seed():
    set_seed(0)


def randn(*shape):
    return torch.randn(*shape, dtype=DTYPE, device=DEVICE)


# ---------------------------------------------------------------- embedding de i


def test_sinusoidal_embedding_shape_and_range():
    k = torch.tensor([0, 1, 7, 19], device=DEVICE)  # k = i - 1 ∈ {0..N-1}
    emb = SinusoidalEmbedding(32).to(DEVICE)(k)
    assert emb.shape == (4, 32) and emb.dtype == DTYPE
    assert emb.abs().max() <= 1.0 + 1e-6
    # k = 0 : sinus nuls (première moitié), cosinus à 1 (seconde moitié).
    torch.testing.assert_close(emb[0, :16], torch.zeros(16, device=DEVICE))
    torch.testing.assert_close(emb[0, 16:], torch.ones(16, device=DEVICE))
    # Deux pas de diffusion différents -> deux vecteurs différents.
    assert not torch.allclose(emb[1], emb[2])


@pytest.mark.parametrize("dim", [7, 2])
def test_sinusoidal_embedding_bad_dim_raises(dim):
    with pytest.raises(ValueError):
        SinusoidalEmbedding(dim)


def test_timestep_mlp_shape():
    mlp = TimestepMLP(32).to(DEVICE)
    out = mlp(torch.arange(B, device=DEVICE))
    assert out.shape == (B, 32) and out.dtype == DTYPE


# ---------------------------------------------------------------- Conv1dBlock


@pytest.mark.parametrize("horizon", [H, 9])  # H impair : la longueur est conservée aussi
def test_conv1d_block_shape(horizon):
    block = Conv1dBlock(14, 32, kernel_size=5, n_groups=8).to(DEVICE)
    out = block(randn(B, 14, horizon))
    assert out.shape == (B, 32, horizon) and out.dtype == DTYPE


@pytest.mark.parametrize("c_out, kernel_size", [(30, 5), (32, 4)])
def test_conv1d_block_bad_args_raise(c_out, kernel_size):
    # 30 canaux ne se répartissent pas en 8 groupes ; un noyau pair change la longueur.
    with pytest.raises(ValueError):
        Conv1dBlock(14, c_out, kernel_size=kernel_size, n_groups=8)


# ---------------------------------------------------------------- bloc résiduel


def make_block(c_in, c_out, embed_dim=32):
    return ResidualTemporalBlock(c_in, c_out, embed_dim, kernel_size=5, n_groups=8).to(DEVICE)


@pytest.mark.parametrize("c_in, c_out", [(32, 32), (14, 64)])
def test_residual_block_shape(c_in, c_out):
    block = make_block(c_in, c_out)
    out = block(randn(B, c_in, H), randn(B, 32))
    assert out.shape == (B, c_out, H) and out.dtype == DTYPE
    # Raccourci : identité si c_in = c_out, convolution 1x1 sinon (temporal.py:34-35).
    assert isinstance(block.residual, torch.nn.Identity) == (c_in == c_out)


def test_residual_block_uses_timestep():
    mlp, block = TimestepMLP(32).to(DEVICE), make_block(14, 32)
    x = randn(1, 14, H)
    out_0 = block(x, mlp(torch.tensor([0], device=DEVICE)))
    out_5 = block(x, mlp(torch.tensor([5], device=DEVICE)))
    assert not torch.allclose(out_0, out_5)


def test_residual_block_all_parameters_get_gradient():
    mlp, block = TimestepMLP(32).to(DEVICE), make_block(14, 64)
    out = block(randn(B, 14, H), mlp(torch.arange(B, device=DEVICE)))
    (out * randn(*out.shape)).sum().backward()  # poids aléatoires : évite les gradients nuls par symétrie
    for module in (mlp, block):
        for name, p in module.named_parameters():
            assert p.grad is not None, name
            assert torch.isfinite(p.grad).all(), name
            assert p.grad.abs().sum() > 0, name


# ---------------------------------------------------------------- Down / Up


def test_down_up_shapes():
    x = randn(B, 32, H)
    down, up = Downsample1d(32).to(DEVICE), Upsample1d(32).to(DEVICE)
    assert down(x).shape == (B, 32, H // 2)
    assert up(randn(B, 32, H // 2)).shape == (B, 32, H)
    assert up(down(x)).shape == x.shape


# ---------------------------------------------------------------- localité temporelle


def _input_gradient(fn, t, channels=8):
    """Gradient de la sortie au pas t (somme des canaux) par rapport à toute l'entrée."""
    x = randn(1, channels, H).requires_grad_(True)
    fn(x)[0, :, t].sum().backward()
    return x.grad[0].abs().sum(dim=0)  # (H,) : influence de chaque pas d'entrée


def test_convolutions_are_local():
    # Les deux convolutions de noyau 5 du bloc : la sortie au pas t ne voit que t-4..t+4.
    block = make_block(8, 32)
    convs = lambda x: block.blocks[1].conv(block.blocks[0].conv(x))
    t = 15
    grad = _input_gradient(convs, t)
    assert (grad[t - 4 : t + 5] > 0).all()
    assert grad[: t - 4].sum() == 0 and grad[t + 5 :].sum() == 0


def test_groupnorm_adds_global_dependency():
    # La GroupNorm normalise sur tout l'horizon : le bloc complet dépend aussi,
    # faiblement, des pas lointains (via la moyenne et la variance du groupe).
    block = make_block(8, 32)
    t = 15
    grad = _input_gradient(lambda x: block(x, randn(1, 32)), t)
    near, far = grad[t - 4 : t + 5].mean(), grad[: t - 4].mean()
    assert far > 0
    assert far < near


# ---------------------------------------------------------------- config


@pytest.mark.parametrize("name", ["default.yaml", "small.yaml"])
def test_yaml_layer_settings(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.model.kernel_size == 5
    assert cfg.model.n_groups == 8
