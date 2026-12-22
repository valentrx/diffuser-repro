"""Configuration : des dataclasses remplies depuis un fichier YAML.

Exemple :
    >>> cfg = load_config("configs/small.yaml")
    >>> cfg.model.horizon, cfg.diffusion.n_diffusion_steps
    (32, 20)

Le YAML est la seule source des valeurs : aucun champ n'a de valeur par défaut.
Une section ou une clé manquante, une clé inconnue ou une valeur du mauvais type
lèvent une ValueError dès le chargement, plutôt qu'une erreur plus tard dans
l'entraînement. Les valeurs et leur source (article ou code officiel) sont
commentées dans `configs/default.yaml`.
"""

import dataclasses
import types
import typing
from dataclasses import dataclass
from pathlib import Path

import yaml

from diffuser.data.normalization import NORMALIZERS

PLANNING_MODES = ("receding", "open_loop", "warm_start")
REVERSE_VARIANCES = ("beta_tilde", "beta")
WARM_START_SOURCES = ("all", "best")
SAMPLERS = ("ddpm", "ddim")


@dataclass(frozen=True)
class RunConfig:
    """Réglages d'exécution."""

    seed: int
    device: str | None  # None = choix automatique (cuda > mps > cpu)


@dataclass(frozen=True)
class DataConfig:
    """Préparation des données (étape 1)."""

    normalizer: str  # "gaussian" ou "limits"
    use_padding: bool  # autoriser les fenêtres qui dépassent la fin d'un épisode

    def __post_init__(self):
        if self.normalizer not in NORMALIZERS:
            raise ValueError(
                f"normalizer={self.normalizer!r} inconnu (attendu : {', '.join(NORMALIZERS)})"
            )


@dataclass(frozen=True)
class ModelConfig:
    """U-Net temporel (§3.1 et Annexe C.1, Figure A1)."""

    horizon: int  # H, nombre de colonnes de τ (éq. 2)
    dim: int  # nombre de canaux au premier niveau du U-Net
    dim_mults: tuple[int, ...]  # multiplicateurs de canaux, un par niveau
    kernel_size: int  # noyau des convolutions temporelles (impair)
    n_groups: int  # groupes de la GroupNorm

    def __post_init__(self):
        if self.kernel_size <= 0 or self.kernel_size % 2 == 0:
            raise ValueError(f"kernel_size doit être impair et > 0, reçu {self.kernel_size}")
        # Tous les canaux internes valent dim * m : il suffit que dim soit divisible.
        if self.n_groups <= 0 or self.dim % self.n_groups != 0:
            raise ValueError(f"dim={self.dim} doit être divisible par n_groups={self.n_groups}")
        if not self.dim_mults or any(m <= 0 for m in self.dim_mults):
            raise ValueError(f"dim_mults doit contenir des entiers > 0 : {self.dim_mults}")
        if self.horizon <= 0 or self.dim <= 0:
            raise ValueError("horizon et dim doivent être > 0")
        # Le U-Net divise la longueur temporelle par 2 à chaque descente,
        # soit len(dim_mults) - 1 fois : H doit être divisible par ce facteur.
        factor = 2 ** (len(self.dim_mults) - 1)
        if self.horizon % factor != 0:
            raise ValueError(
                f"horizon={self.horizon} doit être divisible par 2^(len(dim_mults)-1)={factor}"
            )


@dataclass(frozen=True)
class DiffusionConfig:
    """Processus de diffusion (§2.2 et §3.1)."""

    n_diffusion_steps: int  # N ; article i ∈ {1..N}, code 0..N-1
    predict_epsilon: bool  # True : le réseau prédit ε (§3.1) ; False : il prédit τ⁰
    action_weight: float  # poids de l'erreur sur la première action a₀ dans la perte
    goal_conditioning: bool  # imposer aussi le dernier état (but, Maze2D)
    clip_denoised: bool  # ramener τ̂⁰ dans [-1, 1] à l'échantillonnage (normaliseur limits seulement)
    reverse_variance: str  # Σⁱ du processus inverse : "beta_tilde" (β̃, code) ou "beta" (β)

    def __post_init__(self):
        if self.n_diffusion_steps <= 0:
            raise ValueError("n_diffusion_steps doit être > 0")
        if self.action_weight < 0:
            raise ValueError("action_weight doit être >= 0")
        if self.reverse_variance not in REVERSE_VARIANCES:
            raise ValueError(
                f"reverse_variance={self.reverse_variance!r} inconnu "
                f"(attendu : {', '.join(REVERSE_VARIANCES)})"
            )


@dataclass(frozen=True)
class TrainingConfig:
    """Optimisation de la perte simplifiée (§3.1) et EMA des poids."""

    learning_rate: float
    batch_size: int
    n_train_steps: int
    ema_decay: float
    ema_start_step: int  # avant ce pas, les poids EMA sont une copie des poids bruts
    ema_update_every: int  # la mise à jour EMA a lieu tous les ema_update_every pas
    log_every: int  # affichage de la perte tous les log_every pas
    save_every: int  # checkpoint tous les save_every pas

    def __post_init__(self):
        if self.learning_rate <= 0:
            raise ValueError("learning_rate doit être > 0")
        counts = (self.batch_size, self.n_train_steps, self.ema_update_every,
                  self.log_every, self.save_every)
        if min(counts) <= 0:
            raise ValueError(
                "batch_size, n_train_steps, ema_update_every, log_every et save_every doivent être > 0"
            )
        if not 0.0 < self.ema_decay < 1.0:
            raise ValueError("ema_decay doit être dans ]0, 1[")
        if self.ema_start_step < 0:
            raise ValueError("ema_start_step doit être >= 0")


@dataclass(frozen=True)
class ValueConfig:
    """Modèle de retour J_φ (§3.2 et Annexe C.3)."""

    discount: float  # γ du retour cumulé
    termination_penalty: float  # ajoutée à la dernière récompense d'un épisode terminé (chute)
    learning_rate: float
    batch_size: int
    n_train_steps: int

    def __post_init__(self):
        if not 0.0 < self.discount <= 1.0:
            raise ValueError("discount doit être dans ]0, 1]")
        if self.learning_rate <= 0 or self.batch_size <= 0 or self.n_train_steps <= 0:
            raise ValueError("learning_rate, batch_size et n_train_steps de value doivent être > 0")


@dataclass(frozen=True)
class GuidanceConfig:
    """Guidage par gradient de J (Algorithme 1, ligne 8)."""

    scale: float  # α ; on MAXIMISE J, donc + α Σ ∇J
    n_guide_steps: int  # pas de gradient par pas de débruitage
    t_stopgrad: int  # pas de guidage pour k < t_stopgrad (k = i - 1)

    def __post_init__(self):
        if self.scale < 0:
            raise ValueError("scale (α) doit être >= 0")
        if self.n_guide_steps < 1 or self.t_stopgrad < 0:
            raise ValueError("n_guide_steps doit être >= 1 et t_stopgrad >= 0")


@dataclass(frozen=True)
class PlanningConfig:
    """Mode d'exécution du Planner (Algorithme 1 et §5.4)."""

    mode: str  # "receding", "open_loop" ou "warm_start"
    batch_size: int  # nombre de plans échantillonnés par appel ; le meilleur est exécuté
    warm_start_steps: int  # K : pas de débruitage d'un plan re-bruité (mode warm_start, §5.4)
    warm_start_source: str  # "all" : les B plans précédents ; "best" : B copies du meilleur
    sampler: str  # "ddpm" (Algorithme 1) ou "ddim" (étape 11, Song et al. 2021)
    n_sampling_steps: int  # S : pas DDIM (1 ≤ S ≤ N) ; sans effet avec ddpm
    eta: float  # η ∈ [0, 1] du DDIM (0 = déterministe) ; sans effet avec ddpm

    def __post_init__(self):
        if self.sampler not in SAMPLERS:
            raise ValueError(f"sampler={self.sampler!r} inconnu (attendu : {', '.join(SAMPLERS)})")
        if self.n_sampling_steps < 1:
            raise ValueError("planning.n_sampling_steps doit être >= 1")
        if not 0.0 <= self.eta <= 1.0:
            raise ValueError("planning.eta doit être dans [0, 1]")
        if self.batch_size <= 0:
            raise ValueError("planning.batch_size doit être > 0")
        if self.mode not in PLANNING_MODES:
            raise ValueError(f"mode={self.mode!r} inconnu (attendu : {', '.join(PLANNING_MODES)})")
        if self.warm_start_steps < 1:
            raise ValueError("planning.warm_start_steps doit être >= 1")
        if self.warm_start_source not in WARM_START_SOURCES:
            raise ValueError(f"warm_start_source={self.warm_start_source!r} inconnu "
                             f"(attendu : {', '.join(WARM_START_SOURCES)})")


@dataclass(frozen=True)
class Config:
    """Configuration complète : une section du YAML par champ."""

    run: RunConfig
    data: DataConfig
    model: ModelConfig
    diffusion: DiffusionConfig
    training: TrainingConfig
    value: ValueConfig
    guidance: GuidanceConfig
    planning: PlanningConfig

    def __post_init__(self):
        # Avec le normaliseur gaussien, les données normalisées dépassent souvent ±1 :
        # ramener τ̂⁰ dans [-1, 1] serait faux (le code ne le fait qu'en Maze2D, avec limits).
        if self.diffusion.clip_denoised and self.data.normalizer != "limits":
            raise ValueError("clip_denoised: true exige normalizer: limits (données dans [-1, 1])")
        # On ne peut pas re-bruiter au-delà du niveau maximal N (k = N - 1).
        if self.planning.warm_start_steps > self.diffusion.n_diffusion_steps:
            raise ValueError("planning.warm_start_steps doit être <= diffusion.n_diffusion_steps")
        # DDIM ne visite qu'une sous-suite des N niveaux de bruit (DDIM, §4.2).
        if self.planning.n_sampling_steps > self.diffusion.n_diffusion_steps:
            raise ValueError("planning.n_sampling_steps doit être <= diffusion.n_diffusion_steps")


def _convert(where: str, value, expected):
    """Vérifie que `value` a le type `expected` et la convertit si besoin.

    Conversions autorisées : int -> float, et liste d'entiers -> tuple.
    `bool` n'est jamais accepté comme nombre (en Python, True est un int).
    """
    if typing.get_origin(expected) in (typing.Union, types.UnionType):  # ex. str | None
        if value is None:
            return None
        (inner,) = [t for t in typing.get_args(expected) if t is not type(None)]
        return _convert(where, value, inner)

    if typing.get_origin(expected) is tuple:  # tuple[int, ...]
        if isinstance(value, (list, tuple)):
            return tuple(_convert(f"{where}[{k}]", v, int) for k, v in enumerate(value))
    elif expected is float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    elif expected is int:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif isinstance(value, expected):  # bool, str
        return value

    hint = " (PyYAML lit « 4e-5 » comme du texte : écrire « 4.0e-5 »)" if isinstance(value, str) else ""
    raise ValueError(f"{where} : {value!r} n'est pas du type attendu {expected}{hint}")


def _build(cls, where: str, raw):
    """Construit la dataclass `cls` depuis le dictionnaire `raw`, clés vérifiées."""
    if not isinstance(raw, dict):
        raise ValueError(f"{where} : un dictionnaire est attendu, reçu {raw!r}")
    hints = typing.get_type_hints(cls)
    expected = {f.name for f in dataclasses.fields(cls)}
    unknown, missing = set(raw) - expected, expected - set(raw)
    if unknown:
        raise ValueError(f"{where} : clé(s) inconnue(s) {sorted(unknown)}")
    if missing:
        raise ValueError(f"{where} : clé(s) manquante(s) {sorted(missing)}")

    values = {}
    for name, value in raw.items():
        if dataclasses.is_dataclass(hints[name]):
            values[name] = _build(hints[name], f"{where}.{name}", value)
        else:
            values[name] = _convert(f"{where}.{name}", value, hints[name])
    return cls(**values)


def config_from_dict(raw: dict, name: str = "config") -> Config:
    """Construit la configuration vérifiée depuis un dictionnaire (ex. lu dans un checkpoint)."""
    return _build(Config, name, raw)


def load_config(path: str | Path) -> Config:
    """Lit un fichier YAML et renvoie la configuration vérifiée."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return config_from_dict(raw, path.name)
