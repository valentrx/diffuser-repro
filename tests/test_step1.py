"""Étape 1 : chargement du .npz, découpage en épisodes, fenêtres et normalisation."""

from pathlib import Path

import numpy as np
import pytest
import torch

from diffuser.data.normalization import (
    DatasetNormalizer,
    GaussianNormalizer,
    LimitsNormalizer,
)
from diffuser.data.npz import load_npz, split_episodes
from diffuser.data.sequence import SequenceDataset
from diffuser.utils.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DS, DA = 3, 2  # dimensions de l'état et de l'action des données synthétiques


def make_data(lengths, *, last_done=True, seed=0):
    """Données synthétiques au format du binôme, épisodes mis bout à bout.

    observations[t] = [numéro d'épisode, pas dans l'épisode, bruit] : on peut
    ainsi vérifier d'où vient chaque ligne d'une fenêtre. Les épisodes pairs
    finissent par `terminals`, les impairs par `timeouts`.
    """
    rng = np.random.default_rng(seed)
    obs, terminals, timeouts = [], [], []
    for ep, length in enumerate(lengths):
        for t in range(length):
            obs.append([ep, t, rng.normal()])
            is_last = t == length - 1 and (last_done or ep < len(lengths) - 1)
            terminals.append(is_last and ep % 2 == 0)
            timeouts.append(is_last and ep % 2 == 1)
    m = len(obs)
    return {
        "observations": np.array(obs, dtype=np.float32),
        "actions": rng.normal(size=(m, DA)).astype(np.float32),
        "rewards": rng.normal(size=m).astype(np.float32),
        "terminals": np.array(terminals, dtype=bool),
        "timeouts": np.array(timeouts, dtype=bool),
    }


def save(tmp_path, data, name="data.npz"):
    path = tmp_path / name
    np.savez(path, **data)
    return path


# ---------------------------------------------------------------- chargement


def test_load_valid_npz_without_goal_dims(tmp_path):
    data = load_npz(save(tmp_path, make_data([5, 3])))
    assert data["observations"].shape == (8, DS)
    assert data["observations"].dtype == np.float32
    assert data["goal_dims"] is None


def test_load_valid_npz_with_goal_dims(tmp_path):
    raw = make_data([5, 3])
    raw["goal_dims"] = np.array([0, 1])
    data = load_npz(save(tmp_path, raw))
    np.testing.assert_array_equal(data["goal_dims"], [0, 1])


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.pop("rewards"),  # clé manquante
        lambda d: d.update(actions=d["actions"].astype(np.float64)),  # float64 refusé
        lambda d: d.update(terminals=d["terminals"].astype(np.float32)),  # bool attendu
        lambda d: d.update(rewards=d["rewards"][:-1]),  # longueurs M différentes
        lambda d: d.update(observations=d["observations"][:, 0]),  # 1D au lieu de 2D
        lambda d: d.update(goal_dims=np.array([DS])),  # indice hors de l'état
    ],
)
def test_load_invalid_npz_raises(tmp_path, change):
    raw = make_data([5, 3])
    change(raw)
    with pytest.raises(ValueError):
        load_npz(save(tmp_path, raw))


# ---------------------------------------------------------------- découpage


def test_split_episodes_example():
    # Exemple du plan : terminals[4] et timeouts[7] -> A = t 0..4, B = t 5..7.
    terminals = np.zeros(8, dtype=bool)
    timeouts = np.zeros(8, dtype=bool)
    terminals[4] = True
    timeouts[7] = True
    assert split_episodes(terminals, timeouts) == [(0, 5), (5, 8)]


def test_split_episodes_keeps_trailing_segment():
    terminals = np.zeros(8, dtype=bool)
    terminals[4] = True  # t 5..7 n'a pas de fin d'épisode : gardé quand même
    assert split_episodes(terminals, np.zeros(8, dtype=bool)) == [(0, 5), (5, 8)]


# ---------------------------------------------------------------- normalisation


def test_gaussian_normalizer_moments_and_roundtrip():
    x = np.random.default_rng(1).normal(3.0, 5.0, size=(1000, 4)).astype(np.float32)
    norm = GaussianNormalizer.fit(x)
    y = norm.normalize(x)
    assert y.dtype == np.float32
    np.testing.assert_allclose(y.mean(axis=0), 0.0, atol=1e-4)
    np.testing.assert_allclose(y.std(axis=0), 1.0, atol=1e-4)
    np.testing.assert_allclose(norm.unnormalize(y), x, atol=1e-4)


def test_limits_normalizer_range_and_roundtrip():
    x = np.random.default_rng(2).uniform(-7, 4, size=(500, 3)).astype(np.float32)
    norm = LimitsNormalizer.fit(x)
    y = norm.normalize(x)
    assert y.dtype == np.float32
    np.testing.assert_allclose(y.min(axis=0), -1.0, atol=1e-6)
    np.testing.assert_allclose(y.max(axis=0), 1.0, atol=1e-6)
    np.testing.assert_allclose(norm.unnormalize(y), x, atol=1e-5)


@pytest.mark.parametrize("cls", [GaussianNormalizer, LimitsNormalizer])
def test_constant_dimension_gives_no_nan(cls):
    x = np.random.default_rng(3).normal(size=(100, 3)).astype(np.float32)
    x[:, 1] = 2.5  # dimension constante
    norm = cls.fit(x)
    y = norm.normalize(x)
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y[:, 1], 0.0, atol=1e-6)
    # Les autres dimensions ne sont pas touchées par la correction.
    # (atol : l'ordre de sommation float32 diffère selon le nombre de colonnes.)
    alone = cls.fit(x[:, [0]]).normalize(x[:, [0]])[:, 0]
    np.testing.assert_allclose(y[:, 0], alone, atol=1e-6)
    np.testing.assert_allclose(norm.unnormalize(y), x, atol=1e-5)


@pytest.mark.parametrize("kind", ["gaussian", "limits"])
def test_dataset_normalizer_state_dict_roundtrip(tmp_path, kind):
    data = make_data([6, 4])
    norm = DatasetNormalizer.fit(data["observations"], data["actions"], kind)
    path = tmp_path / "norm.pt"
    torch.save(norm.state_dict(), path)
    loaded = DatasetNormalizer.from_state_dict(torch.load(path, weights_only=False))
    for key in ("observations", "actions"):
        np.testing.assert_array_equal(
            norm.normalize(data[key], key), loaded.normalize(data[key], key)
        )


def test_unknown_normalizer_raises():
    data = make_data([4])
    with pytest.raises(ValueError):
        DatasetNormalizer.fit(data["observations"], data["actions"], "cdf")


# ---------------------------------------------------------------- fenêtres


def test_window_count_without_padding():
    ds = SequenceDataset(make_data([5, 2, 4]), horizon=3, normalizer="gaussian", use_padding=False)
    assert len(ds) == 3 + 0 + 2  # l'épisode de 2 pas est plus court que H
    assert ds.n_short_episodes == 1


def test_windows_never_cross_episodes_and_last_window_present():
    data = make_data([5, 2, 4, 7])
    ds = SequenceDataset(data, horizon=3, normalizer="gaussian", use_padding=False)
    seen = set()
    for k in range(len(ds)):
        obs = ds.normalizer.unnormalize(ds[k][:, :DS].numpy(), "observations")
        episode, steps = np.round(obs[:, 0]), np.round(obs[:, 1])
        assert (episode == episode[0]).all(), "fenêtre à cheval sur deux épisodes"
        np.testing.assert_array_equal(np.diff(steps), 1)  # pas consécutifs
        seen.add((int(episode[0]), int(steps[0])))
    # Dernière fenêtre de chaque épisode assez long : début = longueur - H.
    assert {(0, 2), (2, 1), (3, 4)} <= seen


def test_item_shape_dtype_order_and_content():
    data = make_data([6, 5])
    ds = SequenceDataset(data, horizon=4, normalizer="gaussian", use_padding=False)
    item = ds[0]
    assert isinstance(item, torch.Tensor)
    assert item.shape == (4, DS + DA)
    assert item.dtype == torch.float32
    # Ordre de l'éq. (2) : état puis action, normalisés avec des stats sur les M pas.
    expected_s = ds.normalizer.normalize(data["observations"][0:4], "observations")
    expected_a = ds.normalizer.normalize(data["actions"][0:4], "actions")
    np.testing.assert_allclose(item[:, :DS].numpy(), expected_s, atol=1e-6)
    np.testing.assert_allclose(item[:, DS:].numpy(), expected_a, atol=1e-6)
    assert ds.observation_dim == DS and ds.action_dim == DA


def test_normalizer_stats_use_all_steps():
    data = make_data([5, 2, 4])  # l'épisode court compte quand même dans les stats
    ds = SequenceDataset(data, horizon=3, normalizer="gaussian", use_padding=False)
    np.testing.assert_allclose(
        ds.normalizer.normalize(data["actions"], "actions").mean(axis=0), 0.0, atol=1e-5
    )


def test_padding_like_official_code():
    data = make_data([5, 2, 4])
    ds = SequenceDataset(data, horizon=3, normalizer="gaussian", use_padding=True)
    # Code officiel : débuts 0..L-2 dans chaque épisode (sequence.py:64-67).
    assert len(ds) == 4 + 1 + 3
    obs = ds.normalizer.unnormalize(ds[3][:, :DS].numpy(), "observations")
    np.testing.assert_allclose(obs[:2, 1], [3, 4], atol=1e-5)  # pas réels 3 et 4
    np.testing.assert_allclose(obs[2], 0.0, atol=1e-5)  # pas ajouté = état brut 0


def test_from_npz_and_config(tmp_path):
    raw = make_data([6, 5])
    raw["goal_dims"] = np.array([0, 1])
    cfg = load_config(CONFIGS / "small.yaml")
    ds = SequenceDataset.from_npz(save(tmp_path, raw), horizon=4, data_cfg=cfg.data)
    assert len(ds) == 3 + 2
    np.testing.assert_array_equal(ds.goal_dims, [0, 1])
    np.testing.assert_array_equal(ds.rewards, raw["rewards"])


@pytest.mark.parametrize("name", ["default.yaml", "small.yaml"])
def test_yaml_data_section(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.data.normalizer == "gaussian"
    assert cfg.data.use_padding is False
