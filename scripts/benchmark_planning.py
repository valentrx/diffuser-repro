"""Compare la latence de plan() entre variantes de planification (étapes 9 à 11).

Variantes : DDPM receding (Algorithme 1), DDPM warm-start (K pas, §5.4), DDIM (S pas, η),
DDIM + warm-start. Toutes utilisent le MÊME modèle : seules les sections planning / guidance
changent (comme Planner.from_checkpoints(cfg=...)).

Exemples :
    # modèles entraînés
    python scripts/benchmark_planning.py --diffusion runs/hopper/checkpoint.pt --value runs/hopper_value/checkpoint.pt
    # sans checkpoint : poids aléatoires (la latence ne dépend pas des poids), dims Hopper
    python scripts/benchmark_planning.py --config configs/small.yaml --obs-dim 11 --act-dim 3

Le score de chaque variante demande l'environnement du binôme : utiliser `make_planners()`
et boucler sur env.step (voir docs/ARCHITECTURE.md, §10.8).
"""

import argparse
import csv
import dataclasses
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from diffuser.data.normalization import DatasetNormalizer  # noqa: E402
from diffuser.diffusion.model import GaussianDiffusion  # noqa: E402
from diffuser.models.value import ValueModel  # noqa: E402
from diffuser.planning.planner import Planner  # noqa: E402
from diffuser.training.checkpoint import load_diffusion, load_value  # noqa: E402
from diffuser.utils.config import load_config  # noqa: E402
from diffuser.utils.device import get_device, set_seed  # noqa: E402

# nom -> réglages de la section planning (le reste vient de la config)
VARIANTS = {
    "ddpm receding (N pas)": dict(sampler="ddpm", mode="receding"),
    "ddpm warm K=1": dict(sampler="ddpm", mode="warm_start", warm_start_steps=1),
    "ddpm warm K=2": dict(sampler="ddpm", mode="warm_start", warm_start_steps=2),
    "ddpm warm K=5": dict(sampler="ddpm", mode="warm_start", warm_start_steps=5),
    "ddim S=10 eta=0": dict(sampler="ddim", mode="receding", n_sampling_steps=10, eta=0.0),
    "ddim S=5 eta=0": dict(sampler="ddim", mode="receding", n_sampling_steps=5, eta=0.0),
    "ddim S=2 eta=0": dict(sampler="ddim", mode="receding", n_sampling_steps=2, eta=0.0),
    "ddim S=5 eta=1": dict(sampler="ddim", mode="receding", n_sampling_steps=5, eta=1.0),
    "ddim S=5 + warm K=2": dict(sampler="ddim", mode="warm_start", n_sampling_steps=5, warm_start_steps=2),
}


def load_models(args, device):
    """(diffusion, normaliseur, J_φ ou None, config) depuis les checkpoints, ou à poids aléatoires."""
    if args.diffusion is not None:
        loaded = load_diffusion(args.diffusion, device=device)
        value = None if args.value is None else load_value(args.value, device=device).model
        return loaded.diffusion, loaded.normalizer, value, loaded.cfg
    cfg = load_config(args.config)
    diffusion = GaussianDiffusion.from_config(cfg, args.obs_dim, args.act_dim).to(device).eval().requires_grad_(False)
    value = None
    if not args.no_value:
        value = ValueModel.from_config(cfg, args.obs_dim, args.act_dim).to(device).eval().requires_grad_(False)
    rng = np.random.default_rng(0)  # statistiques arbitraires : seule la latence est mesurée
    normalizer = DatasetNormalizer.fit(rng.normal(size=(1000, args.obs_dim)).astype(np.float32),
                                       rng.normal(size=(1000, args.act_dim)).astype(np.float32), "gaussian")
    return diffusion, normalizer, value, cfg


def make_planners(diffusion, normalizer, cfg, value_model=None, batch_size=None):
    """Un Planner par variante (dict nom -> Planner), tous sur le même modèle."""
    planners = {}
    for name, overrides in VARIANTS.items():
        planning = dataclasses.replace(cfg.planning, **overrides)
        if batch_size is not None:
            planning = dataclasses.replace(planning, batch_size=batch_size)
        planners[name] = Planner(diffusion, normalizer, dataclasses.replace(cfg, planning=planning), value_model)
    return planners


def time_planner(planner, state, n_calls, device) -> float:
    """Latence moyenne (ms) de plan(), APRÈS un 1er appel (plan complet en warm-start, et chauffe)."""
    planner.reset()
    planner.plan(state)
    if device.type == "mps":
        torch.mps.synchronize()
    start = time.perf_counter()
    for _ in range(n_calls):
        planner.plan(state)
    return (time.perf_counter() - start) / n_calls * 1000


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--diffusion", default=None, help="checkpoint du modèle de diffusion")
    p.add_argument("--value", default=None, help="checkpoint de J_φ (sinon : non guidé)")
    p.add_argument("--config", default="configs/small.yaml", help="config si aucun checkpoint")
    p.add_argument("--obs-dim", type=int, default=11, help="ds si aucun checkpoint (Hopper : 11)")
    p.add_argument("--act-dim", type=int, default=3, help="da si aucun checkpoint (Hopper : 3)")
    p.add_argument("--no-value", action="store_true", help="sans checkpoint : ne pas guider")
    p.add_argument("--calls", type=int, default=30, help="appels mesurés par variante")
    p.add_argument("--batch-size", type=int, default=None, help="remplace planning.batch_size")
    p.add_argument("--device", default=None)
    p.add_argument("--csv", default=None, help="écrire les résultats dans ce fichier CSV")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    set_seed(0)
    device = get_device(args.device)
    diffusion, normalizer, value, cfg = load_models(args, device)
    state = np.zeros(diffusion.observation_dim, dtype=np.float32)
    planners = make_planners(diffusion, normalizer, cfg, value, args.batch_size)
    rows = []
    print(f"device {device} | N = {cfg.diffusion.n_diffusion_steps} | guidé : {value is not None}")
    for name, planner in planners.items():
        ms = time_planner(planner, state, args.calls, device)
        rows.append({"variante": name, "ms_par_appel": round(ms, 2)})
        print(f"{name:24s} {ms:8.2f} ms / appel")
    if args.csv is not None:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["variante", "ms_par_appel"])
            writer.writeheader()
            writer.writerows(rows)
    return rows


if __name__ == "__main__":
    main()
