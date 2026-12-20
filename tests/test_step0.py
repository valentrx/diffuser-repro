"""Étape 0 : device, graine aléatoire, chargement de la configuration."""

from pathlib import Path

import pytest
import torch
import yaml

from diffuser.utils.config import load_config
from diffuser.utils.device import DTYPE, get_device, set_seed

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _write_small(tmp_path, section, key, value):
    """Copie de small.yaml dont une seule valeur est modifiée."""
    raw = yaml.safe_load((CONFIGS / "small.yaml").read_text(encoding="utf-8"))
    raw[section][key] = value
    path = tmp_path / "modifie.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_device_runs_float32():
    device = get_device()
    assert device.type in {"cuda", "mps", "cpu"}
    x = torch.ones(3, device=device)
    y = (2 * x).sum()
    assert DTYPE == torch.float32
    assert x.dtype == y.dtype == torch.float32
    assert y.item() == 6.0


def test_device_override():
    assert get_device("cpu") == torch.device("cpu")


def test_unavailable_device_raises():
    if torch.cuda.is_available():
        pytest.skip("CUDA est disponible sur cette machine")
    with pytest.raises(ValueError):
        get_device("cuda")


def test_set_seed_is_reproducible():
    set_seed(123)
    a = torch.randn(5)
    set_seed(123)
    b = torch.randn(5)
    assert torch.equal(a, b)


@pytest.mark.parametrize("name", ["default.yaml", "small.yaml"])
def test_yaml_loads_and_horizon_is_divisible(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.model.horizon % 2 ** (len(cfg.model.dim_mults) - 1) == 0


def test_small_values():
    cfg = load_config(CONFIGS / "small.yaml")
    assert cfg.model.dim == 32
    assert cfg.model.dim_mults == (1, 2, 4)
    assert cfg.model.horizon == 32
    assert cfg.diffusion.n_diffusion_steps == 20
    assert cfg.training.n_train_steps == 20_000
    assert cfg.training.batch_size == 32
    assert cfg.training.learning_rate == pytest.approx(4e-5)


@pytest.mark.parametrize(
    "section, key, value",
    [
        ("model", "horizon", 30),  # 30 n'est pas divisible par 4
        ("model", "cle_inconnue", 1),
        ("training", "learning_rate", "4e-5"),  # PyYAML lit « 4e-5 » comme du texte
        ("planning", "mode", "autre"),
    ],
)
def test_invalid_config_raises(tmp_path, section, key, value):
    with pytest.raises(ValueError):
        load_config(_write_small(tmp_path, section, key, value))
