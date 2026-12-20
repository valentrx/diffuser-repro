"""Entraîne le modèle de diffusion, ou le modèle de retour J_φ, sur un .npz du binôme.

Exemples :
    python scripts/train.py --config configs/small.yaml --data data/hopper.npz --out runs/hopper_small
    python scripts/train.py --config configs/small.yaml --data data/hopper.npz --out runs/hopper_value --model value

Le checkpoint est écrit dans <out>/checkpoint.pt (tous les save_every pas et à la fin).
"""

import argparse
import sys
from pathlib import Path

# Rend le paquet `diffuser` importable quand le script est lancé depuis n'importe où.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffuser.data.sequence import SequenceDataset, ValueDataset  # noqa: E402
from diffuser.training.trainer import Trainer, ValueTrainer  # noqa: E402
from diffuser.utils.config import load_config  # noqa: E402
from diffuser.utils.device import get_device, set_seed  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="fichier YAML (configs/default.yaml ou small.yaml)")
    parser.add_argument("--data", required=True, help="fichier .npz au format du binôme")
    parser.add_argument("--out", required=True, help="dossier de sortie des checkpoints")
    parser.add_argument("--model", choices=["diffusion", "value"], default="diffusion",
                        help="modèle à entraîner : diffusion (étape 5) ou J_φ (étape 7)")
    parser.add_argument("--steps", type=int, default=None,
                        help="remplace training.n_train_steps (ou value.n_train_steps)")
    parser.add_argument("--device", default=None, help="remplace run.device (cpu, mps, cuda)")
    parser.add_argument("--resume", action="store_true", help="reprendre depuis <out>/checkpoint.pt")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg.run.seed)
    device = get_device(args.device if args.device is not None else cfg.run.device)

    if args.model == "value":
        dataset = ValueDataset.from_npz(args.data, cfg.model.horizon, cfg.data, cfg.value)
        trainer_cls, default_steps = ValueTrainer, cfg.value.n_train_steps
    else:
        dataset = SequenceDataset.from_npz(args.data, cfg.model.horizon, cfg.data)
        trainer_cls, default_steps = Trainer, cfg.training.n_train_steps
    print(f"[train] {len(dataset)} fenêtres de H={cfg.model.horizon} | "
          f"ds={dataset.observation_dim} da={dataset.action_dim} | device {device}")

    trainer = trainer_cls(cfg, dataset, device=device, out_dir=args.out)
    n_params = sum(p.numel() for p in trainer.model.parameters())
    print(f"[train] {n_params / 1e6:.2f} M paramètres")
    if args.resume:
        trainer.load(Path(args.out) / "checkpoint.pt")
        print(f"[train] reprise au pas {trainer.step}")

    n_steps = args.steps if args.steps is not None else default_steps
    trainer.train(max(0, n_steps - trainer.step) if args.resume else n_steps)
    print(f"[train] terminé au pas {trainer.step} -> {Path(args.out) / 'checkpoint.pt'}")


if __name__ == "__main__":
    main()
