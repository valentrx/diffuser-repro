# Architecture du code : réimplémentation de Diffuser

> **Pour qui ?** Pour Valentin, afin de pouvoir expliquer chaque partie à l'oral, dans le rapport et au
> poster, sans relire le code.
>
> **Références `fichier:ligne`.** Elles renvoient au code tel qu'il est au moment de la rédaction
> (étapes 0 à 11 terminées, 185 tests passent). Toute modification du code peut les décaler.
>
> **Exemple fil rouge.** Hopper, ds = 11 (état), da = 3 (action), donc C = `transition_dim` = 14 ;
> H = 32, dim = 32, dim_mults = (1, 2, 4) (`configs/small.yaml`), N = 20, batch B = 32. Les formes
> indiquées ont été **mesurées** avec un script, en lançant le vrai code (voir §16).
>
> « À VÉRIFIER » signale un point que la lecture du code ne permet pas de trancher, ou qui dépend de
> données réelles que nous n'avons pas encore.

## Sommaire

1. [Vue d'ensemble](#1-vue-densemble)
2. [Schéma global](#2-schéma-global)
3. [Arborescence commentée](#3-arborescence-commentée)
4. [Données](#4-données)
5. [Le U-Net temporel](#5-le-u-net-temporel)
6. [La diffusion](#6-la-diffusion)
7. [L'entraînement](#7-lentraînement)
8. [L'échantillonnage et l'inpainting](#8-léchantillonnage-et-linpainting)
9. [J_φ et le guidage](#9-j_φ-et-le-guidage)
10. [Le Planner](#10-le-planner)
11. [La configuration](#11-la-configuration)
12. [Tableau des écarts](#12-tableau-des-écarts)
13. [Les tests](#13-les-tests)
14. [Pièges, limites et pistes](#14-pièges-limites-et-pistes)
15. [Glossaire](#15-glossaire)
16. [Annexe : comment les chiffres ont été vérifiés](#16-annexe--comment-les-chiffres-ont-été-vérifiés)

---

## 1. Vue d'ensemble

- **L'idée de Diffuser.** Au lieu d'apprendre un modèle qui prédit l'état suivant pas à pas, puis de
  planifier avec ce modèle, Diffuser apprend à **générer d'un coup une trajectoire entière**
  (H états et H actions). Il utilise pour cela un modèle de diffusion, comme ceux qui génèrent des
  images. Ici, l'« image » est un tableau H × (ds + da).
- **Planifier = débruitage contraint.** On part d'un bruit pur et on le débruite en N étapes.
  À chaque étape :
  - on impose l'état actuel s₀ en première ligne : c'est l'**inpainting** ;
  - on pousse la trajectoire vers les fortes récompenses avec le gradient d'un prédicteur de retour
    J_φ : c'est le **guidage**.
- **Exécution.** On exécute la première action, puis on recommence au pas suivant : c'est le
  **receding horizon**.
- **Ce dépôt** réimplémente les §3.1 à 3.3 et l'Annexe C de l'article, en PyTorch pur, en float32,
  et sur MPS, CPU ou CUDA. Il contient :
  - les données ;
  - le U-Net temporel ;
  - la diffusion ;
  - l'entraînement avec EMA ;
  - l'échantillonnage avec inpainting ;
  - le modèle J_φ ;
  - le guidage ;
  - le `Planner`.
- **Partage du travail.**
  - Valentin : tout le dossier `diffuser/` et `scripts/train.py`.
  - Le binôme : les fichiers `.npz` (format figé, §4.1) et les environnements d'évaluation, à placer
    dans `envs/`. Ce dossier est vide pour l'instant : `envs/__init__.py` ne contient qu'une docstring.
  - Le contrat entre les deux : `Planner.reset()` et `Planner.plan(state, goal) -> action`, avec des
    valeurs brutes, c'est-à-dire non normalisées, en float32.
- **État actuel.**
  - Les étapes 0 à 11 sont terminées et les 185 tests passent.
  - Deux accélérations du planning ont été ajoutées **en plus** de l'Algorithme 1, pour les
    comparatifs :
    - le **warm-start** (étape 10, §10.7) réutilise le plan précédent ;
    - l'échantillonneur **DDIM** (étape 11, §10.8) fait S pas au lieu de N.
  - Le script `scripts/benchmark_planning.py` compare toutes les variantes.
  - **Aucun entraînement sur de vraies données n'a encore eu lieu.**

---

## 2. Schéma global

```mermaid
flowchart LR
    NPZ[".npz du binôme<br/>observations (M,11), actions (M,3)<br/>rewards, terminals, timeouts"]
    NPZ -->|load_npz + split_episodes| EP["Épisodes [e0, e1)"]
    EP -->|SequenceDataset| SD["fenêtres τ⁰ normalisées<br/>(32, 14)"]
    EP -->|ValueDataset| VD["(τ⁰ (32, 14), G scalaire)"]
    SD -->|Trainer.train<br/>perte ε, Adam, EMA| CK1[("runs/x/checkpoint.pt<br/>kind = diffusion")]
    VD -->|ValueTrainer.train<br/>MSE, Adam, EMA| CK2[("runs/x_value/checkpoint.pt<br/>kind = value")]
    CK1 -->|load_diffusion, poids EMA| P["Planner.from_checkpoints"]
    CK2 -->|load_value, poids EMA| P
    ENV["Environnement du binôme"] -->|"state (11,) brut"| PLAN["planner.plan(state, goal)"]
    P --> PLAN
    PLAN -->|"64 plans guidés, triés par J_φ<br/>meilleur plan, dé-normalisé"| ACT["action (3,) brute"]
    ACT --> ENV
```

Il y a deux entraînements **indépendants**. Les deux réseaux utilisent le même `.npz`, le même H et la
même normalisation, mais ne partagent aucun poids. Le `Planner` les réunit au moment de planifier.

---

## 3. Arborescence commentée

```
diffuser-repro/
├── CLAUDE.md                 règles du projet, interfaces figées, plan des étapes
├── pyproject.toml            dépendances : torch, numpy, pyyaml, pytest ; pytest cherche dans tests/
├── .gitignore                ignore refs/ (code officiel, lecture seule)
├── configs/
│   ├── default.yaml          valeurs de l'article (Annexe C) ou du code officiel, chaque valeur sourcée
│   └── small.yaml            version Mac : dim_mults (1,2,4), 20 000 pas d'entraînement
├── docs/
│   ├── diffuser_paper.pdf    l'article
│   ├── DDIM.pdf              Song et al. 2021 (étape 11)
│   └── ARCHITECTURE.md       ce document
├── diffuser/
│   ├── utils/
│   │   ├── device.py         DTYPE = float32, get_device() (cuda > mps > cpu), set_seed()
│   │   └── config.py         dataclasses figées + lecture stricte du YAML
│   ├── data/
│   │   ├── npz.py            load_npz() (contrôle du format), split_episodes()
│   │   ├── normalization.py  normaliseurs gaussian / limits, sauvegardables
│   │   └── sequence.py       window_starts(), SequenceDataset, discounted_returns(), ValueDataset
│   ├── models/
│   │   ├── layers.py         embedding de i, Conv1dBlock, ResidualTemporalBlock, Down/Upsample1d
│   │   ├── unet.py           TemporalUnet (ε_θ)
│   │   └── value.py          ValueFunction (J_φ) et ValueModel (sa perte)
│   ├── diffusion/
│   │   ├── schedule.py       schéma cosinus, constantes, q_sample (processus direct)
│   │   ├── model.py          GaussianDiffusion : perte, μ et Σ, p_sample, sample + inpainting (+ warm-start)
│   │   └── ddim.py           échantillonneur DDIM (étape 11), en plus du DDPM
│   ├── training/
│   │   ├── ema.py            moyenne glissante exponentielle des poids
│   │   ├── trainer.py        Trainer (diffusion), ValueTrainer (J_φ), sauvegarde des checkpoints
│   │   └── checkpoint.py     load_diffusion(), load_value() : rechargement avec les poids EMA
│   └── planning/
│       ├── guidance.py       ValueGuide (DDPM : μ ← μ + αΣ∇J ; DDIM : ε̂ ← ε̂ − α√(1−ᾱ)∇J), sort_plans
│       └── planner.py        Planner : reset(), plan(), modes receding / open_loop / warm_start, sampler ddpm / ddim
├── envs/__init__.py          réservé aux environnements du binôme (vide)
├── scripts/
│   ├── README.md             une ligne de description
│   ├── train.py              ligne de commande : entraîne la diffusion ou J_φ sur un .npz
│   └── benchmark_planning.py compare la latence des variantes de planning (DDPM, warm-start, DDIM)
├── tests/test_step0..11.py   185 tests pytest, un fichier par étape
└── refs/diffuser/            code officiel (jannerm/diffuser, commit 7ea4228), lecture seule, ignoré par git
```

Chaque sous-dossier de `diffuser/` a un `__init__.py` qui ne contient qu'une docstring.

---

## 4. Données

### 4.1 Le fichier `.npz` et ses contrôles

**L'idée.** Le binôme concatène toutes les transitions de tous les épisodes en un seul grand tableau
de M lignes. Par exemple, 1000 épisodes de Hopper de 1000 pas donnent M = 1 000 000.

| clé | forme | dtype | sens |
|---|---|---|---|
| `observations` | (M, 11) | float32 | état s_t |
| `actions` | (M, 3) | float32 | action a_t, jouée dans s_t |
| `rewards` | (M,) | float32 | récompense r_t |
| `terminals` | (M,) | bool | l'épisode se termine au pas t par une **chute** (état terminal) |
| `timeouts` | (M,) | bool | l'épisode est **coupé** au pas t (limite de temps) |
| `goal_dims` | (k,) | int | optionnel : dimensions de l'état qui forment le but (Maze2D) |

`load_npz` (`diffuser/data/npz.py:45-63`) vérifie :
- que les 5 clés sont présentes ;
- le nombre de dimensions et le dtype **exacts** de chaque champ (`npz.py:27-33`). Il n'y a aucune
  conversion silencieuse : un float64 est refusé ;
- que tous les champs ont la même longueur M (`npz.py:57-59`) ;
- que `goal_dims` contient des indices valides dans [0, ds) (`npz.py:36-42`).

Toute erreur lève `ValueError` dès le chargement.

### 4.2 Le découpage en épisodes

**L'idée.** Une fenêtre d'entraînement ne doit pas coller la fin d'un épisode au début du suivant :
ce serait une « téléportation » que le modèle apprendrait comme si c'était de la physique. On
commence donc par retrouver les bornes des épisodes.

**Règle** (`split_episodes`, `npz.py:66-80`). Le pas t où `terminals[t] or timeouts[t]` est le
**dernier** pas de son épisode. Les bornes sont **demi-ouvertes**, notées `[début, fin)`.

**Exemple** (docstring de `npz.py:9-10`). M = 8, `terminals[4] = True`, `timeouts[7] = True` :

```
t           0 1 2 3 4 | 5 6 7
terminals   . . . . T | . . .
timeouts    . . . . . | . . T
épisodes    [(0, 5), (5, 8)]
```

**Les derniers pas.** Si les derniers pas du fichier ne se terminent par aucun drapeau, on les garde
comme un épisode à part entière (`npz.py:74-78`). C'est un écart au code officiel, voir §12.

### 4.3 Les fenêtres de longueur H

**L'idée.** On entraîne sur des morceaux de H = 32 pas consécutifs, pris à l'intérieur d'un épisode.
On démarre une fenêtre à chaque pas possible.

`window_starts` (`diffuser/data/sequence.py:21-35`) renvoie pour chaque fenêtre le couple
`(start, fin_de_l_épisode)` :
- **sans padding** (`use_padding: false`, notre choix) : les débuts vont de e0 à e1 − H, **dernière
  fenêtre incluse** (`sequence.py:33`). Un épisode de 100 pas donne **69 fenêtres** pour H = 32
  (100 − 32 + 1, valeur mesurée). Un épisode plus court que H ne donne aucune fenêtre, et un message
  le signale (`sequence.py:57-60`) ;
- **avec padding** (comme le code officiel en locomotion) : les débuts vont de e0 à e1 − 2. La fenêtre
  peut dépasser la fin de l'épisode et elle est alors complétée par des lignes « zéro brut »
  normalisées (`sequence.py:67-71`, `sequence.py:91-93`). Un épisode de 100 pas donne 99 fenêtres
  (valeur mesurée).

La garantie qu'aucune fenêtre ne chevauche deux épisodes vient de `sequence.py:89` :
`end = min(start + horizon, episode_end)`.

### 4.4 La normalisation et la dé-normalisation

**L'idée.** Les dimensions de l'état ont des échelles très différentes : une hauteur vaut environ 1,
une vitesse angulaire environ 10. Le bruit ε de la diffusion vaut environ 1 partout. On ramène donc
chaque dimension à une échelle comparable **avant** l'entraînement, et on fait l'inverse sur
l'action **avant** de la renvoyer à l'environnement.

**Exemple** (`diffuser/data/normalization.py:8-9`). Une vitesse de moyenne 3 et d'écart-type 5 :
x = 8 devient x̃ = (8 − 3) / 5 = 1, et `unnormalize(1)` redonne 8.

Il y a deux normaliseurs, calculés **dimension par dimension** sur les M pas réels :

| nom | formule | code | usage |
|---|---|---|---|
| `gaussian` | $\tilde x = (x - \mu_d)/\sigma_d$ | `normalization.py:37-49` | locomotion (notre défaut) |
| `limits` | $\tilde x = 2\,\frac{x - \min_d}{\max_d - \min_d} - 1 \in [-1, 1]$ | `normalization.py:65-82` | Maze2D |

- **Dimension constante.**
  - En `gaussian`, on prend σ = 1 sur cette seule dimension (`normalization.py:42`).
  - En `limits`, on élargit [c, c] en [c − 1, c + 1] (`normalization.py:71-72`).
  - Dans les deux cas, cela évite une division par zéro.
- **Un normaliseur par champ.** `DatasetNormalizer` (`normalization.py:97-125`) en tient un pour
  `"observations"` et un pour `"actions"`.
- **Sauvegarde.** Ses statistiques sont enregistrées dans le checkpoint (`state_dict`,
  `normalization.py:114-116`). Le `Planner` dé-normalise ainsi avec **exactement** les statistiques
  de l'entraînement.
- **Ensemble de calcul.** Les statistiques sont calculées sur **tous** les pas, épisodes trop courts
  compris (`sequence.py:62-63`).

### 4.5 Le format d'une fenêtre

**L'idée** (éq. 2 de l'article). Une trajectoire est un tableau avec une colonne par pas de temps.
Dans le code, on la stocke avec **une ligne** par pas de temps : la ligne t vaut [s_t, a_t]
(`sequence.py:78-82`). Les colonnes 0 à 10 contiennent l'état et les colonnes 11 à 13 l'action.

$$
\tau = \begin{bmatrix} s_0 & a_0 \\ s_1 & a_1 \\ \vdots & \vdots \\ s_{H-1} & a_{H-1}\end{bmatrix}
\in \mathbb{R}^{H \times (d_s + d_a)}
$$

| objet | forme (fil rouge) |
|---|---|
| un élément `SequenceDataset[idx]` (`sequence.py:87-94`) | `(32, 14)` float32 |
| un batch du DataLoader | `(32, 32, 14)` = (B, H, C) |

Le U-Net transpose lui-même en (B, C, H) pour `Conv1d` (§5).

### 4.6 `ValueDataset` et sa cible de retour

**L'idée.** Pour entraîner J_φ, on associe à chaque fenêtre une note : le retour actualisé obtenu à
partir de son premier pas, **jusqu'à la fin de l'épisode** et donc au-delà de la fenêtre.

**Exemple** (docstring de `sequence.py:103-104`). γ = 0,5, épisode de récompenses [1, 2, 3] terminé
par une chute, pénalité −100 :
- les récompenses deviennent [1, 2, −97] ;
- G₂ = −97 ;
- G₁ = 2 + 0,5·(−97) = −46,5 ;
- G₀ = 1 + 0,5·(−46,5) = −22,25.

**Formule** (`discounted_returns`, `sequence.py:97-121`) :

$$
G_t = \sum_{j=0}^{e_1 - 1 - t} \gamma^{j}\, r_{t+j},
\qquad
r_{e_1-1} \leftarrow r_{e_1-1} + \text{pénalité} \ \text{si l'épisode finit par une chute}
$$

- **Calcul.** On procède de la fin vers le début, avec $G_t = r_t + \gamma\,G_{t+1}$
  (`sequence.py:118-120`).
- **Pénalité.** Elle s'applique seulement si `terminals[e1-1] and not timeouts[e1-1]`
  (`sequence.py:115-116`) : une chute est punie, une coupure par la limite de temps ne l'est pas.
- **Valeurs** (`configs/*.yaml`) : γ = 0,997 (Annexe C.8) et pénalité −100 (code officiel).
- **Élément du dataset.** `ValueDataset[idx]` renvoie `(τ⁰ (32, 14), G scalaire)`
  (`sequence.py:144-146`). G n'est **pas normalisé** (`sequence.py:127-128`).
- **Un batch** vaut donc `((32, 32, 14), (32,))`.

---

## 5. Le U-Net temporel

`diffuser/models/unet.py` et `diffuser/models/layers.py`. C'est le réseau ε_θ(τⁱ, i).

### 5.1 Pourquoi des convolutions 1D sur le temps

**L'idée.** Le réseau ne regarde pas toute la trajectoire d'un coup. Chaque convolution de noyau 5
mélange un pas avec ses 2 voisins de chaque côté. En empilant les couches, et en réduisant la
longueur par 2 à chaque niveau, le champ de vision s'élargit.

C'est la « compositionnalité temporelle » de l'article (Figure 2) : la cohérence locale entre pas
voisins se propage jusqu'à une cohérence globale.

Les **canaux** sont les 14 nombres [s_t, a_t]. La **longueur** est le temps H.

- **Transposition.** `forward` reçoit (B, H, C), transpose en (B, C, H) pour `nn.Conv1d`
  (`unet.py:101`), puis revient à (B, H, C) en sortie (`unet.py:120`).
- **Pas de taille d'entrée fixe.** Le réseau est entièrement convolutif : H n'est pas un argument du
  constructeur (`unet.py:13-15`). On peut donc changer H après l'entraînement (§4 de l'article),
  à condition qu'il soit divisible par 4 ici (§5.8).

### 5.2 L'embedding du pas de diffusion i

**L'idée.** Le même réseau sert à tous les niveaux de bruit. Il doit donc savoir « à quel point
l'entrée est bruitée ». On lui donne k = i − 1 sous la forme d'un vecteur de 32 nombres.

- **Sinusoïdes** (`SinusoidalEmbedding`, `layers.py:19-38`). Avec dim = 32, il y a 16 fréquences
  $f_j = \exp\!\left(-j\,\frac{\ln 10000}{15}\right)$ (`layers.py:33`). L'embedding vaut :

  $$
  e(k) = [\sin(k f_0), \dots, \sin(k f_{15}), \cos(k f_0), \dots, \cos(k f_{15})]
  $$

  Pour k = 0, cela donne 16 zéros puis 16 uns.
- **MLP partagé** (`TimestepMLP`, `layers.py:41-56`) : sinusoïdes → Linear(32→128) → Mish →
  Linear(128→32). Il est calculé **une fois** par appel (`unet.py:102`). Forme : `k (32,)` donne
  `emb (32, 32)`, valeur mesurée.
- **Projection propre à chaque bloc** (`layers.py:97`) : Mish → Linear(32 → c_out).

### 5.3 `Conv1dBlock`

`layers.py:59-79` : `Conv1d(c_in, c_out, k=5, padding=2)` → `GroupNorm(8, c_out)` → `Mish`.

- **Longueur conservée.** Avec padding = 2 et un noyau impair, la longueur ne change pas
  (`layers.py:68-69, 74`).
- **GroupNorm.** Elle normalise chaque groupe de c_out/8 canaux sur **tout** l'horizon. Elle crée
  donc une légère dépendance globale, que vérifie `tests/test_step2.py:143`. Elle reste
  indépendante d'un exemple à l'autre du batch (`tests/test_step3.py:76`).

### 5.4 Le bloc résiduel (Figure A1)

`ResidualTemporalBlock`, `layers.py:82-108` :

$$
\text{out} = \text{Conv1dBlock}_2\big(\text{Conv1dBlock}_1(x) + W\,\text{Mish}(\text{emb})\big) + \text{raccourci}(x)
$$

- **Ajout de l'embedding.** La projection, de forme (B, c_out), est étendue à (B, c_out, 1) puis
  **ajoutée à tous les pas de temps** (`layers.py:106`).
- **Raccourci.** C'est l'identité si c_in = c_out, une `Conv1d` 1×1 sinon (`layers.py:99`).
- **Position de l'ajout.** On ajoute l'embedding **après** le premier Conv1dBlock complet
  (GroupNorm et Mish compris), comme le code officiel. L'article dit « avant » (Annexe C.1) :
  c'est un `ÉCART article` (`layers.py:102-105`, §12).

### 5.5 Down, Up et connexions de saut

- **`Downsample1d`** (`layers.py:111-119`) : `Conv1d(k=3, stride=2, padding=1)`. La longueur passe
  de L à ⌈L/2⌉.
- **`Upsample1d`** (`layers.py:122-130`) : `ConvTranspose1d(k=4, stride=2, padding=1)`. La longueur
  passe de L à 2L.
- **Connexions de saut** (« skips »). Pendant la descente, on garde la sortie de chaque niveau
  **avant** le Down (`unet.py:107`). Pendant la montée, on la **concatène** sur l'axe des canaux à la
  même résolution (`unet.py:114`), ce qui double le nombre de canaux.
- **Particularité reprise du code officiel.** On ne remonte que L − 1 niveaux. Le skip du premier
  niveau, à pleine résolution, est calculé mais **jamais utilisé** (`unet.py:69-71` et `unet.py:117`).

### 5.6 Les formes niveau par niveau (fil rouge, mesurées)

Les formes sont notées (B, canaux, longueur) ; B = 32 partout.

| module | code | entrée | sortie |
|---|---|---|---|
| transposition | `unet.py:101` | (32, 32, 14) | (32, 14, 32) |
| `downs[0]` bloc 1 | `unet.py:106` | (32, 14, 32) | (32, 32, 32) |
| `downs[0]` bloc 2 → **skip₀** (inutilisé) | `unet.py:106-107` | (32, 32, 32) | (32, 32, 32) |
| `downs[0]` Down | `unet.py:108` | (32, 32, 32) | (32, 32, 16) |
| `downs[1]` blocs 1-2 → **skip₁** | | (32, 32, 16) | (32, 64, 16) |
| `downs[1]` Down | | (32, 64, 16) | (32, 64, 8) |
| `downs[2]` blocs 1-2 → **skip₂** | | (32, 64, 8) | (32, 128, 8) |
| `downs[2]` Identity (dernier niveau) | `unet.py:60` | (32, 128, 8) | (32, 128, 8) |
| `mid[0]`, `mid[1]` | `unet.py:110-111` | (32, 128, 8) | (32, 128, 8) |
| concat avec skip₂ | `unet.py:114` | (32, 128, 8) + (32, 128, 8) | (32, 256, 8) |
| `ups[0]` bloc 1, bloc 2 | `unet.py:115` | (32, 256, 8) | (32, 64, 8) |
| `ups[0]` Up | `unet.py:116` | (32, 64, 8) | (32, 64, 16) |
| concat avec skip₁ | | (32, 64, 16) + (32, 64, 16) | (32, 128, 16) |
| `ups[1]` bloc 1, bloc 2 | | (32, 128, 16) | (32, 32, 16) |
| `ups[1]` Up | | (32, 32, 16) | (32, 32, 32) |
| `final[0]` Conv1dBlock(32→32) | `unet.py:81-84` | (32, 32, 32) | (32, 32, 32) |
| `final[1]` Conv1d 1×1 (32→14) | | (32, 32, 32) | (32, 14, 32) |
| transposition | `unet.py:120` | (32, 14, 32) | **(32, 32, 14)** |

La sortie a **exactement la forme de l'entrée** : c'est ε̂, le bruit prédit pour chaque case du tableau.

En `default.yaml`, dim_mults = (1, 2, 4, 8). La descente va alors jusqu'à (256 canaux, longueur 4),
avec 3 Down et 3 Up.

### 5.7 Nombre de paramètres (mesuré)

| config | U-Net ε_θ | J_φ | blocs résiduels du U-Net |
|---|---|---|---|
| `small.yaml` | **999 374** (≈ 1,0 M) | 429 217 | 12 |
| `default.yaml` | **3 956 302** (≈ 4,0 M) | 1 678 369 | 16 |

Détail pour `small` :
- MLP du temps : 8 352 paramètres ;
- descente : 23 680 + 91 136 + 305 024 ;
- milieu : 337 664 ;
- montée : 181 248 + 46 592 ;
- couche finale : 5 678.

### 5.8 Pourquoi H doit être divisible par 2^(L−1)

**L'idée.** Chaque Down divise la longueur par 2 en arrondissant **vers le haut**, puis chaque Up la
multiplie par 2. Si H n'est pas divisible, la longueur remontée ne retombe pas sur celle du skip, et
la concaténation (`unet.py:114`) échoue.

**Exemple** avec L = 3 niveaux et H = 30 :
- la descente donne 30 → 15 → 8 ;
- la montée donne 8 → 16, mais le skip correspondant a une longueur de 15 ;
- les longueurs ne correspondent pas.

Avec H = 32 : 32 → 16 → 8 → 16 → 32, et tout correspond.

$$
H \bmod 2^{L-1} = 0, \qquad L = \texttt{len(dim\_mults)}
$$

- `small` : L = 3, donc H doit être multiple de 4.
- `default` : L = 4, donc H doit être multiple de 8.

Le contrôle est fait deux fois : à la lecture de la config (`diffuser/utils/config.py:73-79`) et à
chaque appel du réseau (`unet.py:96-99`). Les deux lèvent `ValueError`.

---

## 6. La diffusion

### 6.1 Le schéma cosinus

**L'idée.** On fixe à l'avance une suite de N = 20 « doses de bruit » β₁ … β_N. Elles commencent très
petites, pour que les premiers pas abîment peu la trajectoire, et finissent proches de 1, pour qu'au
pas N il ne reste que du bruit. Le schéma cosinus répartit ces doses régulièrement.

**Formule** (Nichol & Dhariwal ; `diffuser/diffusion/schedule.py:21-36`) :

$$
f(i) = \cos^2\!\left(\frac{i/N + s}{1+s}\cdot\frac{\pi}{2}\right),\quad
\beta_i = \min\!\left(1 - \frac{f(i)}{f(i-1)},\ 0{,}999\right),\quad
\alpha_i = 1-\beta_i,\quad
\bar\alpha_i = \prod_{j=1}^{i}\alpha_j
$$

- s = 0,008 et un plafond de 0,999.
- Le calcul est fait en float32 (`schedule.py:32-36`).
- Le plafond est utile : sans lui, β_N vaudrait 1 et $\bar\alpha_N = 0$.

**Valeurs réelles pour N = 20** (mesurées) :

| k (code) | i (article) | βᵢ | ᾱᵢ | √ᾱᵢ | √(1 − ᾱᵢ) | β̃ᵢ = Σⁱ |
|---|---|---|---|---|---|---|
| 0 | 1 | 0,0080 | 0,992 | 0,996 | 0,089 | 0 |
| 1 | 2 | 0,0201 | 0,972 | 0,986 | 0,167 | 0,0057 |
| 4 | 5 | 0,0575 | 0,847 | 0,920 | 0,391 | 0,0381 |
| 9 | 10 | 0,1359 | 0,494 | 0,703 | 0,711 | 0,1151 |
| 14 | 15 | 0,2897 | 0,144 | 0,380 | 0,925 | 0,2698 |
| 18 | 19 | 0,7485 | 0,0061 | 0,078 | 0,997 | 0,7349 |
| 19 | 20 | 0,9990 | 6·10⁻⁶ | 0,0025 | 1,000 | 0,9930 |

Toutes les constantes sont des **buffers** du module `DiffusionSchedule` (`schedule.py:57-77`). Elles
suivent donc `.to(device)` et sont enregistrées dans le checkpoint.

### 6.2 Le processus direct q(τⁱ | τ⁰) en formule fermée

**L'idée.** Pour bruiter une trajectoire au niveau i, inutile d'appliquer i fois une petite dose : il
existe un raccourci exact. On garde une fraction √ᾱᵢ du signal et on ajoute √(1 − ᾱᵢ) de bruit.

**Exemple** (table ci-dessus) : au pas i = 10, τ¹⁰ ≈ 0,70·τ⁰ + 0,71·ε. La trajectoire est à moitié
bruitée.

$$
q(\tau^i \mid \tau^0) = \mathcal N\!\big(\sqrt{\bar\alpha_i}\,\tau^0,\ (1-\bar\alpha_i)\,I\big)
\quad\Longleftrightarrow\quad
\tau^i = \sqrt{\bar\alpha_i}\,\tau^0 + \sqrt{1-\bar\alpha_i}\;\varepsilon,\ \ \varepsilon\sim\mathcal N(0,I)
$$

**Code.** `q_sample`, `schedule.py:92-105`.
- Pour mettre les coefficients à la bonne forme, `per_row` (`schedule.py:84-90`) transforme
  $\bar\alpha[k]$ de forme (B,) en (B, 1, 1). Chaque trajectoire du batch peut ainsi avoir **son
  propre** niveau de bruit.
- Formes : `x0 (32, 32, 14)`, `k (32,)`, `noise (32, 32, 14)`, et la sortie τⁱ a la forme
  `(32, 32, 14)`.

### 6.3 La perte de prédiction du bruit

**L'idée.** On prend une vraie trajectoire, on la bruite à un niveau i tiré au hasard, et on demande
au réseau de **retrouver le bruit** qu'on a ajouté. Un réseau qui sait faire cela à tous les niveaux
sait aussi débruiter.

**Formule de l'article** (§3.1) :

$$
\mathcal L(\theta) = \mathbb E_{i,\varepsilon,\tau^0}\Big[\big\|\varepsilon - \varepsilon_\theta(\tau^i, i)\big\|^2\Big],
\qquad i\sim\mathcal U\{1,\dots,N\}
$$

**Ce que fait le code** (`GaussianDiffusion.loss`, `diffuser/diffusion/model.py:104-127`) :
1. **Tirage du niveau de bruit.** k ~ U{0..N−1} (`model.py:114-116`), soit i = k + 1 ~ U{1..N}.
2. **Bruitage.** ε ~ N(0, I) (`model.py:117-118`), puis τⁱ = q_sample(τ⁰, k, ε) (`model.py:120`).
3. **s₀ remis propre.** On remet **s₀ propre** dans l'entrée (`apply_conditioning`, `model.py:121`).
   À la planification, s₀ sera toujours connu exactement : le réseau doit s'y habituer.
4. **Prédiction.** ε̂ = ε_θ(τⁱ, k) (`model.py:122`).
5. **Erreur pondérée, moyennée.** On calcule l'erreur au carré, pondérée case par case, et on prend la
   **moyenne** (`model.py:127`) :

   $$
   \mathcal L = \operatorname{moyenne}_{b,t,c}\Big( w_{t,c}\,\big(\varepsilon - \hat\varepsilon\big)^2_{b,t,c}\Big)
   $$

**Les poids w** (`loss_weights`, `model.py:83-100`), de forme (32, 14) :
- 1 partout ;
- **10 sur a₀** (`model.py:94`) : c'est l'action qui sera exécutée. Ce choix vient du code officiel,
  c'est un écart ;
- **0 sur s₀** (`model.py:99`) : ces cases sont propres dans l'entrée, donc le réseau ne peut pas y
  deviner le bruit. Valeur mesurée de la ligne 0 :
  `[0,0,0,0,0,0,0,0,0,0,0, 10,10,10]`.

**Mode τ⁰** (`predict_epsilon: false`). La cible devient τ⁰ au lieu de ε (`model.py:124`). L'Annexe
C.9 dit que ce choix change peu les performances.

### 6.4 La convention d'indices

C'est **le** piège classique, et le code le commente partout.

| | article | code |
|---|---|---|
| pas de diffusion | i ∈ {1, …, N} | k = i − 1 ∈ {0, …, N−1} |
| données propres | i = 0, τ⁰ | pas d'indice, c'est la donnée `x0` |
| bruit pur | i = N = 20 | k = 19 |
| dernier pas de débruitage | i = 1 → τ⁰ | k = 0 |
| ᾱ « précédent » de i = 1 | ᾱ₀ = 1 | `alphas_cumprod_prev[0] = 1` (`schedule.py:65`) |

- Tous les tableaux de `DiffusionSchedule` sont indexés par k : `alphas_cumprod[k]` est $\bar\alpha_{k+1}$.
- L'embedding reçoit k (`layers.py:6-8`).
- Le test `tests/test_step4.py:85` vérifie que k = 0 correspond bien à i = 1 de l'article.

### 6.5 La moyenne μ et la covariance Σⁱ du processus inverse

**L'idée.** Pour revenir de τⁱ vers τⁱ⁻¹ :
1. le réseau estime le bruit ε̂ ;
2. on en déduit une estimation de la trajectoire propre τ̂⁰ ;
3. on prend un point **entre** τ̂⁰ et τⁱ : c'est μ ;
4. on rajoute un peu de bruit d'écart-type √Σⁱ.

Au début, on fait peu confiance à τ̂⁰. À la fin, on lui fait presque entièrement confiance : au dernier
pas, c₁ = 1 et c₂ = 0 (valeurs mesurées).

**Formules** (Ho et al. 2020 ; `model.py:131-157`, constantes dans `schedule.py:63-77`) :

$$
\hat\tau^0 = \frac{1}{\sqrt{\bar\alpha_i}}\,\tau^i - \sqrt{\frac{1}{\bar\alpha_i}-1}\;\varepsilon_\theta(\tau^i, i)
\qquad(\texttt{predict\_x0},\ \texttt{model.py:131-140})
$$

$$
\mu_\theta(\tau^i) = \underbrace{\frac{\beta_i\sqrt{\bar\alpha_{i-1}}}{1-\bar\alpha_i}}_{c_1}\,\hat\tau^0
+ \underbrace{\frac{(1-\bar\alpha_{i-1})\sqrt{\alpha_i}}{1-\bar\alpha_i}}_{c_2}\,\tau^i
\qquad(\texttt{model.py:152-153})
$$

$$
\Sigma^i = \tilde\beta_i = \beta_i\,\frac{1-\bar\alpha_{i-1}}{1-\bar\alpha_i}
\quad(\texttt{reverse\_variance: beta\_tilde},\ \text{défaut})
\qquad\text{ou}\qquad \Sigma^i = \beta_i\quad(\texttt{beta})
$$

- `p_mean_variance` renvoie μ, de forme `(32, 32, 14)`, et Σⁱ, de forme `(32, 1, 1)` : un scalaire par
  trajectoire (`model.py:142-157`).
- β̃₁ = 0 : le dernier pas est **déterministe**.
- `clip_denoised` (`model.py:149-151`) ramène τ̂⁰ dans [−1, 1]. Il n'est autorisé qu'avec le
  normaliseur `limits` (`config.py:208-212`) : avec `gaussian`, des valeurs normalisées au-delà de
  ±1 sont normales.
- Choix β̃ ou β : l'article dit seulement que les Σⁱ « suivent le schéma cosinus ». β̃ est le choix du
  code officiel, c'est un écart (§12).

  Mesure faite à l'étape 6, avec un prédicteur exact et N = 20 : β̃ donne des échantillons environ
  10 à 25 % moins dispersés que les données (commentaire `configs/default.yaml:40-41`).

---

## 7. L'entraînement

`diffuser/training/trainer.py`, `diffuser/training/ema.py`, `scripts/train.py`.

### 7.1 La boucle

**L'idée.** On répète des milliers de fois les étapes suivantes :
1. prendre 32 fenêtres au hasard ;
2. calculer la perte ;
3. faire un pas de gradient ;
4. mettre à jour la copie lissée des poids.

`Trainer.train` (`trainer.py:89-112`), pour chaque pas :

```python
batch = _to_device(next(self.batches), device)   # (32, 32, 14)        trainer.py:95
loss  = self.compute_loss(batch)                 # GaussianDiffusion.loss   :96, 86-87
optimizer.zero_grad(); loss.backward(); optimizer.step()                  # :97-99
self.ema.update(self.step)                       # après le pas d'Adam        :100
# affichage tous les log_every pas (:103-105), checkpoint tous les save_every pas (:107-108)
```

- **Données sans fin.** `_cycle` (`trainer.py:26-29`) parcourt le DataLoader indéfiniment
  (`shuffle=True`, une nouvelle permutation à chaque passage, `trainer.py:67`).
- **Optimiseur.** Adam, avec lr = 4·10⁻⁵ et batch 32 (Annexe C.2 ; `trainer.py:63`, `trainer.py:82-84`).
  Il n'y a **pas** d'accumulation de gradient. Le code officiel en fait une (batch effectif 64) :
  c'est un écart (`trainer.py:61-62`).
- **J_φ.** `ValueTrainer` (`trainer.py:147-162`) hérite de toute la boucle. Seuls changent :
  - le modèle (`ValueModel`, `trainer.py:152-153`) ;
  - les réglages de l'optimiseur, qui viennent de la section `value` : lr 2·10⁻⁴, batch 32
    (`trainer.py:155-158`) ;
  - la perte, qui reçoit `(x0, target)` (`trainer.py:160-162`).

### 7.2 L'EMA : quels poids sont sauvegardés et utilisés

**L'idée.** Les poids bruts θ bougent un peu à chaque pas : ils « tremblent ». On garde à côté une
**moyenne glissante** θ_EMA, plus lisse, et c'est elle qu'on utilise pour planifier.

**Exemple** (`ema.py:6-9`), avec decay 0,995, mise à jour tous les 10 pas, et départ au pas 2000 :

| pas | effet sur θ_EMA | code |
|---|---|---|
| pas non multiple de 10 | inchangé | `ema.py:33-34` |
| pas < 2000, multiple de 10 | **copie** : θ_EMA ← θ | `ema.py:35-37` |
| pas ≥ 2000, multiple de 10 | θ_EMA ← 0,995·θ_EMA + 0,005·θ | `ema.py:38-40` (`lerp_`) |

$$
\theta_{\text{EMA}} \leftarrow \lambda\,\theta_{\text{EMA}} + (1-\lambda)\,\theta,\qquad \lambda = 0{,}995
$$

- **Buffers.** Les buffers, c'est-à-dire les constantes du schéma, sont simplement copiés
  (`ema.py:41-42`).
- **Sauvegarde.** Le checkpoint contient **les deux** jeux de poids, `"model"` (θ) et `"ema"`
  (θ_EMA) (`trainer.py:120-121`).
- **Utilisation au planning.** `load_diffusion` et `load_value` rechargent **θ_EMA par défaut**
  (`use_ema=True`, `checkpoint.py:56` et `checkpoint.py:71`). Ils passent aussi le modèle en mode
  `eval` sans gradient (`checkpoint.py:57`, `checkpoint.py:72`).

### 7.3 Le checkpoint

`Trainer.save` (`trainer.py:114-132`) écrit `<out>/checkpoint.pt`. Il est écrit tous les
`save_every` pas et à la fin. Il contient un dictionnaire :

| clé | contenu |
|---|---|
| `kind` | `"diffusion"` ou `"value"` : empêche de charger le mauvais type (`checkpoint.py:29-31`) |
| `model`, `ema` | poids bruts θ et poids EMA θ_EMA |
| `optimizer`, `step` | pour reprendre l'entraînement (`--resume`, `trainer.py:134-144`) |
| `normalizer` | statistiques de normalisation (indispensables au Planner) |
| `config` | config complète, revalidée au chargement (`checkpoint.py:32`) |
| `dims` | `observation_dim`, `action_dim`, `goal_dims` |

Le checkpoint est donc **autonome** : il suffit pour reconstruire le modèle, sans le `.npz` ni le YAML.

### 7.4 Commandes et durée

```bash
# 1. modèle de diffusion
conda run -n classic python scripts/train.py --config configs/small.yaml --data hopper.npz --out runs/hopper
# 2. modèle de retour J_φ (indépendant du 1)
conda run -n classic python scripts/train.py --config configs/small.yaml --data hopper.npz --out runs/hopper_value --model value
# options : --steps N (remplace n_train_steps), --device cpu|mps|cuda, --resume
```

`scripts/train.py:37-61` fait, dans l'ordre :
1. lire la config ;
2. fixer la graine ;
3. choisir le device ;
4. construire `SequenceDataset` ou `ValueDataset` ;
5. afficher le nombre de fenêtres et de paramètres ;
6. reprendre l'entraînement si `--resume` ;
7. entraîner.

Avec `--resume`, il fait seulement les pas restants (`train.py:59-60`).

**Durée sur le MacBook Air M5 (MPS)**, mesurée à l'étape 5 avec `small.yaml` : environ **15 ms par
pas**.

| entraînement | pas | durée estimée |
|---|---|---|
| diffusion, `small` | 20 000 | ≈ 5 min |
| diffusion, `small`, budget de l'article | 500 000 | ≈ 2 h |
| diffusion, `default` (4 M paramètres) | 500 000 | **À VÉRIFIER** (non mesuré) |
| J_φ, `small` (0,43 M paramètres) | 20 000 | **À VÉRIFIER** (non mesuré ; a priori moins que la diffusion) |

---

## 8. L'échantillonnage et l'inpainting

### 8.1 L'idée

**Générer.** On part d'un tableau (32, 14) de bruit pur et on applique 20 fois « un pas de
débruitage ». À chaque pas, on **réécrit de force** les cases connues : l'état actuel s₀ à la ligne 0,
et le but à la ligne H − 1 en Maze2D.

**Pourquoi ça marche.** C'est comme compléter une photo dont quelques pixels sont connus : le modèle
remplit le reste de façon cohérente avec ces pixels (§3.3). Le reste de la trajectoire « s'accorde »
progressivement avec s₀.

### 8.2 Où et quand les cases sont imposées

- **Masque** (`condition_mask`, `model.py:64-77`). C'est un booléen de forme (H, C).
  - Il vaut True sur `[0, :ds]`, c'est-à-dire tout s₀ : 11 cases dans le fil rouge (valeur mesurée).
  - Si `goal_conditioning` est actif, il vaut aussi True sur `[H−1, goal_dims]`.
- **Valeurs** (`_condition_values`, `model.py:171-182`). C'est un tenseur (B, H, C) qui porte s₀ et
  le but aux bonnes places.
  - Il lève `ValueError` si un but est donné à un modèle sans `goal_conditioning`, ou s'il manque
    alors qu'il est requis.
- **Remplacement** (`apply_conditioning`, `model.py:79-81`) : `torch.where(mask, values, x)`.
- **Quand.** Une fois **juste après le tirage initial** (`model.py:225-226`), puis **après chaque pas**
  de débruitage (`model.py:232`).
- **À l'entraînement.** Le même `apply_conditioning` sert aussi à l'entraînement (`model.py:121`).
  Le réseau voit donc toujours s₀ propre.

### 8.3 Le pseudo-code commenté

`GaussianDiffusion.sample` (`model.py:206-237`), avec `p_sample` (`model.py:159-169`) :

```python
# s0 : état NORMALISÉ (11,) ; B = 64 plans au planning (32 dans les exemples d'entraînement)
values = _condition_values(s0, goal, B, H)            # (B, 32, 14)          model.py:222
x = randn(B, H, C)                                    # τᴺ ~ N(0, I)         Alg. 1 l.3, model.py:195, 225
                                                      # (warm-start : x = q_sample(x_start, K-1), §10.7)
x = apply_conditioning(x, values)                     # s₀ imposé dès le départ    model.py:226
for k in [19, 18, ..., 0]:                            # i = N..1, k = i - 1  Alg. 1 l.4, model.py:229
    steps = full((B,), k)                             # même k pour tout le batch  model.py:230
    # --- p_sample ---
    eps   = ε_θ(x, steps)                             # (B, 32, 14)          model.py:148
    x0hat = √(1/ᾱ)·x − √(1/ᾱ − 1)·eps                 # predict_x0           model.py:139-140
    mean  = c1·x0hat + c2·x                           # μ, Alg. 1 l.6        model.py:152-153
    var   = β̃[k]                                      # Σⁱ, (B, 1, 1)        model.py:156-157
    if guide: mean = mean + α·var·∇J(mean, k)         # Alg. 1 l.8, §9       model.py:165-166
    x = mean + (k > 0)·√var·randn                     # pas de bruit si k=0  model.py:168-169
    # ----------------
    x = apply_conditioning(x, values)                 # τ^{i-1}_{s0} ← s, Alg. 1 l.10, model.py:232
return x                                              # τ⁰ normalisé, (B, 32, 14)
```

- **Sorties.** `sample` renvoie `(B, H, C)`. Avec `return_chain=True`, il renvoie aussi la chaîne
  complète `(B, N+1, H, C)`, de τᴺ à τ⁰. Valeurs mesurées pour B = 64 : `(64, 32, 14)` et
  `(64, 21, 32, 14)`.
- **Pas de graphe de calcul.** `sample` est décoré `@torch.no_grad()` (`model.py:206`) : aucun graphe
  n'est construit. Le guidage réactive localement le gradient (§9.3).
- **Coût.** Un échantillonnage fait **N appels au U-Net** (20 ici), sur un batch de 64 plans. En
  warm-start, il n'en fait que K (§10.7).

---

## 9. J_φ et le guidage

### 9.1 L'architecture de J_φ

**L'idée.** J_φ regarde une trajectoire, même bruitée, et donne **une note** : le retour qu'on peut
espérer en la suivant. L'article (Annexe C.3) dit : « la première moitié du U-Net, puis une couche
linéaire qui sort un scalaire ».

`ValueFunction`, `diffuser/models/value.py:19-60` :
- même MLP du temps (`value.py:31`) ;
- même descente que le U-Net : 2 blocs résiduels par niveau, puis Down sauf au dernier niveau
  (`value.py:34-44`) ;
- aplatissement, puis `Linear(128 × 8 → 1)` (`value.py:46`, `value.py:60`).

**Formes (fil rouge, mesurées)**, pour une entrée `x (32, 32, 14)` et `k (32,)` :

| étape | forme |
|---|---|
| transposition | (32, 14, 32) |
| niveau 0 (2 blocs) puis Down | (32, 32, 32) → (32, 32, 16) |
| niveau 1 (2 blocs) puis Down | (32, 64, 16) → (32, 64, 8) |
| niveau 2 (2 blocs), Identity | (32, 128, 8) |
| aplatissement | (32, 1024) |
| `Linear(1024, 1)` puis `squeeze` | (32, 1) → **(32,)** |

- **Conséquence de la couche linéaire.** Son entrée a une taille 128·8 qui dépend de H : **H est figé
  à la construction** de J_φ (`value.py:28`, `value.py:54-55`). C'est une différence avec le U-Net.
- **Contrôle au chargement.** `Planner.from_checkpoints` vérifie que J_φ et la diffusion ont le même H
  (`planner.py:82-83`).
- **Différence avec le code officiel.** Celui-ci ajoute après la descente 2 blocs, 2 Down et un MLP qui
  reçoit aussi l'embedding de k. Nous ne l'avons pas fait (`value.py:22-24`, §12).

### 9.2 La cible et la perte

**L'idée.** J_φ doit noter des trajectoires **bruitées**, car pendant le débruitage on évalue son
gradient sur des τⁱ intermédiaires. On l'entraîne donc exactement comme la diffusion : on bruite la
fenêtre au hasard, et on demande la note de la fenêtre **propre**.

`ValueModel.loss`, `value.py:81-93` :

$$
\mathcal L(\phi) = \operatorname{moyenne}_b\Big(J_\phi(\tau^i_b, i) - G_b\Big)^2,
\qquad \tau^i = \sqrt{\bar\alpha_i}\,\tau^0 + \sqrt{1-\bar\alpha_i}\,\varepsilon,\ \ i\sim\mathcal U\{1..N\}
$$

- k est tiré au hasard (`value.py:88-89`), puis τⁱ est calculé par q_sample (`value.py:90`).
- s₀ est remis propre (`value.py:92`), comme au planning.
- La perte est la MSE avec G (`value.py:93`). G est la cible de §4.6, non normalisée.

### 9.3 L'Algorithme 1, ligne par ligne, en face du code

| ligne | Algorithme 1 (article) | code |
|---|---|---|
| 1 | Require μ_θ, J, α, Σⁱ | `Planner.__init__` : diffusion, `ValueGuide(value_model, scale=α, …)` (`planner.py:41-63`) ; Σⁱ dans `DiffusionSchedule` |
| 2 | **while** not done | boucle de l'environnement du binôme, qui appelle `planner.plan(state)` à chaque pas |
| 3 | observer s ; τᴺ ~ N(0, I) | `planner.py:177` (normalisation de s) ; `model.py:225-226` (tirage + inpainting) |
| 4 | **for** i = N, …, 1 | `model.py:229` : `for k in reversed(range(N))`, k = i − 1 |
| 5-6 | μ ← μ_θ(τⁱ) | `p_mean_variance`, `model.py:142-157`, appelé dans `model.py:164` |
| 7-8 | τⁱ⁻¹ ~ N(μ + αΣ∇J(μ), Σⁱ) | `model.py:165-166` appelle `ValueGuide.guide_mean` (`guidance.py:48-54`), puis tirage `model.py:168-169` |
| 9-10 | τⁱ⁻¹_{s₀} ← s | `apply_conditioning`, `model.py:232` |
| 11 | exécuter la 1re action de τ⁰ | tri des 64 plans (`guidance.py:78-83`), meilleur plan `planner.py:192`, dé-normalisation `planner.py:195`, renvoi de l'action 0 `planner.py:106` |

**Détail de la ligne 8** (`guidance.py:41-54`) :

```python
def gradient(x, k):                             # guidance.py:41-46
    with torch.enable_grad():                   # sample() est sous no_grad
        x = x.detach().requires_grad_(True)
        (grad,) = torch.autograd.grad(J(x, k).sum(), x)   # ∇_τ J, (B, 32, 14)
    return grad

def guide_mean(mean, variance, k):              # guidance.py:48-54
    active = (k >= t_stopgrad)                  # (B, 1, 1) ; t_stopgrad = 0 => toujours actif
    for _ in range(n_guide_steps):              # 1 par défaut
        mean = mean + active * α * variance * gradient(mean, k)
    return mean.detach()
```

- **Somme de J.** Le gradient de `J(x, k).sum()` par rapport à x donne, ligne par ligne du batch, le
  gradient de **chaque** J_b, car J_b ne dépend que de x_b. Le `.sum()` sert seulement à avoir un
  scalaire à dériver.
- **Poids de J_φ intacts.** Les poids de J_φ ne reçoivent pas de gradient : ils ont été passés en
  `requires_grad_(False)` (`checkpoint.py:72`). C'est vérifié par
  `tests/test_step8.py:114` (`test_real_value_model_no_gradient_leak`).
- **Niveau de bruit.** J est évalué **avec le k courant** : J_φ a appris à noter des trajectoires à ce
  niveau de bruit (§9.2).

### 9.4 Le signe du gradient

**L'idée.** On veut des trajectoires à **fort** retour. Le gradient ∇J indique la direction dans
laquelle J augmente. On **ajoute** donc le gradient : c'est une montée de gradient.

**Exemple** (docstring de `guidance.py:6-8`). Si J_φ préfère les vitesses élevées, chaque pas de
débruitage décale un peu la vitesse planifiée vers le haut.

$$
\mu \leftarrow \mu + \alpha\,\Sigma^i\,\nabla_\tau J_\phi(\mu, i)
\qquad (\texttt{guidance.py:53},\ \text{signe } +)
$$

Ce signe vient de l'éq. (3) de l'article, $p(\tau^{i-1}\mid\tau^i,\mathcal O)\approx\mathcal N(\mu+\Sigma g,\Sigma)$
avec $g = \nabla\log p(\mathcal O\mid\tau) = \nabla J$.

Il est protégé par un test qui **échoue si on inverse le signe**
(`tests/test_step8.py:75`, `test_guidance_moves_plans_toward_higher_value`). Un contre-test,
avec le signe inversé dans une copie du code, a donné 2 tests en échec.

### 9.5 L'effet de Σⁱ sur α

**L'idée.** Le pas réel du guidage n'est pas α, mais **α × Σⁱ**, et Σⁱ change énormément au cours
du débruitage. Au début, quand la trajectoire est encore du bruit, on pousse fort. À la fin, on ne
pousse presque plus, pour ne pas abîmer une trajectoire déjà cohérente.

Valeurs réelles de Σⁱ = β̃ᵢ pour N = 20 (mesurées), et pas effectif pour α = 0,1 :

| k (code) | 19 | 18 | 14 | 9 | 4 | 1 | 0 |
|---|---|---|---|---|---|---|---|
| Σⁱ = β̃ᵢ | 0,993 | 0,735 | 0,270 | 0,115 | 0,038 | 0,0057 | **0** |
| α Σⁱ | 0,099 | 0,073 | 0,027 | 0,012 | 0,004 | 0,0006 | **0** |

- **Somme des pas.** Sur les 20 pas, $\sum_i \Sigma^i \approx 4{,}48$. Le déplacement total dû au
  guidage est donc de l'ordre de $4{,}5\,\alpha\,\|\nabla J\|$.
  - C'est une estimation de premier ordre : en réalité, le débruitage et l'inpainting modifient aussi
    la trajectoire entre deux pas.
- **Dernier pas.** Au dernier pas (k = 0), β̃₁ = 0 : **le guidage est nul**.
  - Ce n'est pas le cas dans le code officiel : il utilise `posterior_log_variance_clipped`, où la
    variance du pas 0 est remplacée par celle du pas 1
    (`refs/diffuser/diffuser/sampling/functions.py:13-22`).
  - Il ne guide de toute façon pas pour k < 2 (`t_stopgrad = 2`).
- **Échelle de α.** α = 0,1 a été réglé dans le code officiel avec **sa** formule, qui diffère de la
  nôtre. Différences :
  - le gradient est évalué en τⁱ, et non en μ ;
  - τⁱ est modifié **avant** le calcul de μ ;
  - il y a 2 pas de gradient ;
  - il n'y a pas de guidage pour k < 2.

  Voir `refs/diffuser/diffuser/sampling/functions.py:17-29` et
  `refs/diffuser/config/locomotion.py:119-122`.

  L'échelle de ∇J dépend aussi de celle de G, qui n'est pas normalisé. **Le bon α pour notre
  implémentation est À VÉRIFIER sur données réelles** (voir §14).
- **Signe de α.** α ≥ 0 est imposé par la config (`config.py:159-160`). Avec α = 0, le guidage ne
  modifie rien : les plans sont seulement **triés** par J_φ, ce que vérifie `tests/test_step8.py:89`.

### 9.6 Le tri des plans

`guided_sample` (`guidance.py:86-96`) fait trois choses :
1. il échantillonne B = 64 plans guidés ;
2. il calcule leur note **J_φ(τ⁰, k = 0)** (`values`, `guidance.py:71-75`) ;
3. il les **trie par ordre décroissant** (`sort_plans`, `guidance.py:78-83`).

Depuis l'étape 11, `sort_plans` est une fonction séparée. Le Planner l'appelle directement, après
l'échantillonnage par DDPM comme par DDIM.

Le plan 0 est celui de plus grand retour prédit. C'est le `sort_by_values` du code officiel
(`refs/diffuser/diffuser/models/diffusion.py:179`). Formes : `plans (64, 32, 14)`, `values (64,)`.

---

## 10. Le Planner

`diffuser/planning/planner.py`. C'est **l'interface figée** avec le binôme.

### 10.1 Construction

```python
from diffuser.planning.planner import Planner
planner = Planner.from_checkpoints("runs/hopper/checkpoint.pt",        # diffusion (obligatoire)
                                   "runs/hopper_value/checkpoint.pt")  # J_φ (None => pas de guidage)
```

`from_checkpoints` (`planner.py:65-85`) :
- recharge les poids **EMA** des deux modèles ;
- vérifie qu'ils ont le même H ;
- accepte un argument `cfg=` dont les sections `planning` et `guidance` **remplacent** celles du
  checkpoint (`planner.py:76-77`). On peut ainsi changer α, le mode ou le nombre de plans **sans
  réentraîner**.

### 10.2 `plan(state, goal)` : ce qui se passe à chaque appel

1. **Contrôle de l'état** (`_check_state`, `planner.py:118-124`) : conversion en float32, forme
   exactement `(11,)`, valeurs finies. Sinon, `ValueError`.
2. **Normalisation** de s avec les statistiques du checkpoint (`planner.py:177`), et du but
   éventuel (`_normalized_goal`, `planner.py:126-146`).
3. **Échantillonnage** de 64 plans par `_sample` (`planner.py:162-170`, appel `planner.py:182`).
   - L'échantillonneur est choisi par `planning.sampler` : DDPM (Algorithme 1) ou DDIM (étape 11,
     §10.8).
   - Si J_φ est présent, les plans sont guidés pendant le débruitage, puis **triés** par J_φ
     (`planner.py:183-188`).
4. **Choix du plan.** On garde le plan 0, le meilleur (`planner.py:192`). Il a la forme `(32, 14)`
   et est normalisé.
5. **Dé-normalisation** des actions : `(32, 3)` bruts (`planner.py:195`).
6. **Mémorisation** dans `last_plan` (`planner.py:199-203`).
7. **Renvoi de l'action.** On renvoie une action `(3,)` float32 brute : la ligne 0 en mode
   `receding` et `warm_start`, la ligne courante en mode `open_loop`.

En mode `warm_start`, deux choses changent :
- avant l'étape 3, le point de départ est préparé à partir des plans précédents
  (`planner.py:179-181`) ;
- après l'étape 3, les 64 plans normalisés sont gardés pour l'appel suivant (`planner.py:189-190`).

Voir §10.7.

### 10.3 Les modes

| mode | comportement | code |
|---|---|---|
| `receding` (défaut, Algorithme 1) | re-planifie **à chaque appel** et renvoie a₀ du nouveau plan | `planner.py:105-106` |
| `open_loop` | planifie une fois, puis renvoie a₀, a₁, …, a₃₁ aux appels suivants ; re-planifie quand les H actions sont épuisées ou après `reset()` | `planner.py:107-112` |
| `warm_start` (étape 10, §5.4) | comme `receding`, mais chaque appel part des plans précédents décalés et re-bruités : **K pas** au lieu de N ; plan complet au 1er appel et après `reset()` | `planner.py:113-114`, détails au §10.7 |

**Exemple open_loop.** Le 1er appel calcule un plan de 32 actions et renvoie a₀. Les appels 2 à 32
renvoient a₁ à a₃₁ **sans recalcul** : l'état passé est contrôlé mais ignoré. Le 33e appel
re-planifie. C'est vérifié par `tests/test_step9.py:122`.

### 10.4 `reset()` et `last_plan`

- **`reset()`** (`planner.py:89-95`) oublie le plan en cours. Il remet à zéro `_actions`, `_cursor`,
  `_prev_plans`, `last_plan` et `last_values`. **Il faut l'appeler au début de chaque épisode**,
  surtout en `open_loop` et en `warm_start`. Sinon, le premier plan d'un nouvel épisode partirait du
  plan de la fin de l'épisode précédent.
- **`last_plan`** est un dictionnaire de valeurs **brutes** :
  - `"observations"` : `(32, 11)` ;
  - `"actions"` : `(32, 3)` ;
  - `"value"` : J_φ du meilleur plan, ou None sans guidage.

  Il sert au débogage, aux figures du poster (tracer la trajectoire planifiée) et, en Maze2D, à
  écrire un contrôleur qui suit les **états** planifiés.
- **`last_values`** contient les 64 valeurs J_φ triées, ou None.

### 10.5 Le but (goal)

- **Cas d'usage.** Seulement si le modèle a été entraîné avec `goal_conditioning: true`, en Maze2D.
  Sinon, donner un but lève `ValueError`, et l'oublier quand il est requis lève aussi `ValueError`
  (`planner.py:128-133`).
- **Formes acceptées** (`planner.py:134-143`) : `(k,)`, les seules dimensions `goal_dims`, ou
  `(ds,)`, un état complet dont seules les dimensions `goal_dims` comptent.

### 10.6 Exemple d'utilisation pour le binôme

```python
import numpy as np
from diffuser.planning.planner import Planner

planner = Planner.from_checkpoints("runs/hopper/checkpoint.pt", "runs/hopper_value/checkpoint.pt")
for episode in range(n_episodes):
    state = env.reset()                 # environnement du binôme
    planner.reset()                     # début d'épisode
    done = False
    while not done:
        action = planner.plan(np.asarray(state, dtype=np.float32), None)  # (11,) -> (3,), bruts
        state, reward, done, info = env.step(action)
```

**Latence mesurée** (étape 9, MPS, `small.yaml`, dims Hopper, H = 32, N = 20, 64 plans, poids
aléatoires) :
- **≈ 43 ms** par appel sans guidage ;
- **≈ 83 ms** avec guidage ;
- soit environ **43 s** et **83 s** pour un épisode de 1000 pas en mode `receding`.

Les poids n'influent pas sur le temps de calcul. Le warm-start réduit fortement ces temps (§10.7).

### 10.7 Le mode `warm_start` (étape 10, §5.4 de l'article)

**L'idée.** En mode `receding`, chaque pas de l'environnement refait un plan complet. Cela coûte
N = 20 appels au U-Net en partant du bruit pur, alors que le plan du pas précédent était déjà presque
bon. Le warm-start réutilise ce plan :
1. on le **décale d'un pas**, car l'environnement a avancé d'un pas ;
2. on le **re-bruite un peu**, jusqu'au niveau K ;
3. on ne fait que les **K derniers pas** de débruitage.

Avec K = 2, un plan coûte 2 appels au lieu de 20.

L'article (Figure 7) : « Performance suffers only minimally even when using one-tenth the number of
diffusion steps, as long as plans are initialized from the previous timestep's plan. »

**Exemple, avec H = 4 pour simplifier.** Au pas t de l'environnement, le plan exécuté est
[ŝ₀, ŝ₁, ŝ₂, ŝ₃], et l'on joue a₀. Au pas t + 1 :

| étape | contenu des 4 lignes (états) |
|---|---|
| plan précédent | ŝ₀, ŝ₁, ŝ₂, ŝ₃ |
| décalage d'un pas (`planner.py:156`) | ŝ₁, ŝ₂, ŝ₃, **ŝ₃** (dernière ligne dupliquée) |
| re-bruitage au niveau K (`model.py:203-204`) | √ᾱ_K × (ligne) + √(1 − ᾱ_K) × ε |
| inpainting (`model.py:226`) | **s observé**, …, …, … |
| K pas de débruitage, k = K−1, …, 0 (`model.py:229-232`) | nouveau plan |

Le décalage remet chaque ligne « en face » du bon pas de temps. Sans lui, le plan prendrait un pas
de retard à chaque appel.

**Formule.** On applique le processus direct (§6.2) au plan décalé $\tilde\tau^0_{\text{préc}}$,
puis le processus inverse habituel, sur K pas seulement :

$$
\tau^{K} = \sqrt{\bar\alpha_K}\,\tilde\tau^{0}_{\text{préc}} + \sqrt{1-\bar\alpha_K}\;\varepsilon
\qquad\longrightarrow\qquad
\tau^{K-1}, \dots, \tau^{0}\ \text{(Algorithme 1, lignes 4 à 10, pour } i = K, \dots, 1)
$$

Avec K = 2 et N = 20 :
- $\bar\alpha_2 = 0{,}972$, soit $\tau^2 \approx 0{,}986\,\tilde\tau^0 + 0{,}167\,\varepsilon$ ;
- le plan précédent est donc à peine perturbé.

Pour un K plus grand, le plan est davantage « oublié » : à K = N, on retrouve presque le départ du
bruit pur, puisque $\sqrt{\bar\alpha_{20}} = 0{,}0025$.

**Dans le code.**
- **`GaussianDiffusion.sample(..., x_start=None, start_step=None)`** (`model.py:206-237`).
  - Sans `x_start`, le comportement est **identique** à l'étape 6 : le test
    `tests/test_step10.py:112` le compare à une boucle écrite à la main.
  - Avec `x_start` (plans normalisés, de forme (B, H, C)) et `start_step = K` : `_initial_plans`
    (`model.py:184-204`) re-bruite avec `q_sample(x_start, k = K − 1)`, puis la boucle ne parcourt
    que k = K−1, …, 0 (`model.py:229`).
  - Indices : le pas K de l'article correspond à k = K − 1 dans le code.
  - Inpainting et guidage sont **inchangés**, car ils sont appliqués dans la même boucle.
  - Contrôles : K doit être dans [1, N], `x_start` est obligatoire avec `start_step` et inversement,
    et la forme de `x_start` doit être (B, H, C). Sinon, `ValueError` (`model.py:191-202`).
- **`guided_sample`** transmet `x_start` et `start_step` (`guidance.py:86-96`).
- **`Planner`.**
  - `_prev_plans` garde les B plans **normalisés** du dernier appel (`planner.py:189-190`). Ils sont
    triés par J_φ s'il y a un guidage.
  - `_warm_start_plans` les décale (`planner.py:148-160`).
  - `_make_plan` ne fait un warm-start que s'il existe des plans précédents (`planner.py:179-181`).
    Au 1er appel et après `reset()`, il fait un plan complet de N pas.

**Les deux réglages** (section `planning`, modifiables sans réentraîner via `from_checkpoints(cfg=...)`) :

| clé | valeur | rôle |
|---|---|---|
| `warm_start_steps` | 2 | K ∈ [1, N] ; 2 = « un dixième » de N = 20 (Figure 7) |
| `warm_start_source` | `all` | `all` : départ = les 64 plans précédents décalés ; `best` : 64 copies du meilleur plan décalé |

**Pourquoi `all` par défaut.**
- Avec K = 2, le re-bruitage est faible : 64 copies d'un même plan donneraient 64 plans presque
  identiques. Le tri par J_φ ne servirait alors plus à rien.
- Garder les 64 plans précédents conserve leur **diversité**.
- L'article dit « the previous timestep's plan », au singulier, sans trancher : `best` reste
  disponible pour la comparaison.

**Latence mesurée** (MPS, `small.yaml`, dims Hopper, H = 32, N = 20, 64 plans, poids aléatoires ;
moyenne sur 30 appels après le 1er) :

| | `receding` (N = 20) | warm K = 1 | warm K = 2 (défaut) | warm K = 5 |
|---|---|---|---|---|
| sans guidage | 43,0 ms | 3,1 ms | **5,1 ms** | 11,5 ms |
| avec guidage | 83,0 ms | 6,2 ms | **10,3 ms** | 22,4 ms |

Le coût est à peu près **proportionnel à K**. Avec K = 2 et le guidage, un épisode de 1000 pas passe
d'environ 83 s à environ **10 s**. Le 1er appel de chaque épisode coûte toujours N pas.

**Ce qui reste à mesurer.** L'effet du warm-start sur le **score** n'est pas mesuré : il faut un
modèle entraîné et l'environnement du binôme → **À VÉRIFIER**. Un K trop petit pourrait :
- trop « figer » le plan, qui ne corrigerait plus ses erreurs ;
- réduire la diversité des 64 plans.

C'est le compromis qualité/temps de la Figure 7, à reproduire en faisant varier K.

### 10.8 L'échantillonneur DDIM (étape 11), en plus du DDPM

`diffuser/diffusion/ddim.py`. Source : Song, Meng & Ermon, *Denoising Diffusion Implicit Models*, ICLR
2021 (`docs/DDIM.pdf`). Le DDPM reste l'échantillonneur par défaut (`sampler: ddpm`). DDIM est une
**option** qui permet de comparer les deux sur le même modèle entraîné.

**L'idée.** Le DDPM fait obligatoirement les N = 20 pas de débruitage. DDIM utilise **le même réseau
ε_θ, sans réentraînement**, mais ne visite qu'une **sous-suite de S niveaux de bruit**, par exemple
k = 19, 14, 10, 5, 0 pour S = 5. À chaque pas :
1. le réseau estime le bruit ε̂, et on en déduit la trajectoire propre τ̂⁰ ;
2. on « re-bruite » directement τ̂⁰ au niveau **suivant de la liste**, sans passer par les niveaux
   intermédiaires.

Avec S = 5, un plan coûte 5 appels au réseau au lieu de 20.

Le réglage η dose le hasard :
- **η = 0 :** aucun bruit ajouté. Le plan est une fonction **déterministe** du bruit initial ;
- **η = 1 :** autant de bruit que le DDPM.

**Notation, piège n° 1.** Dans l'article DDIM, « α_t » désigne **notre ᾱ** (`alphas_cumprod`) : voir
leur Annexe C, « we have used the notation αt to represent the variable ᾱt in Ho et al. ». Dans tout ce
qui suit, on écrit ᾱ.

**Formules** (DDIM, éq. 12 et 16). On note k_c le niveau courant et k_p le suivant de la liste, avec
$\bar\alpha = 1$ après le dernier pas (DDIM : « we define α0 := 1 ») :

$$
\hat\tau^0 = \frac{\tau^{k_c} - \sqrt{1-\bar\alpha_c}\;\hat\varepsilon}{\sqrt{\bar\alpha_c}},
\qquad
\sigma = \eta\,\sqrt{\frac{1-\bar\alpha_p}{1-\bar\alpha_c}}\,\sqrt{1-\frac{\bar\alpha_c}{\bar\alpha_p}}
$$

$$
\tau^{k_p} = \underbrace{\sqrt{\bar\alpha_p}\;\hat\tau^0}_{\text{« predicted } x_0\text{ »}}
+ \underbrace{\sqrt{1-\bar\alpha_p-\sigma^2}\;\hat\varepsilon}_{\text{« direction pointing to } x_t\text{ »}}
+ \sigma z,\qquad z\sim\mathcal N(0, I)
$$

**Lien avec notre DDPM.** Avec η = 1 et S = N, on a σ² = β̃ et la moyenne vaut exactement
μ = c₁τ̂⁰ + c₂τⁱ (§6.5). Le DDPM est donc un **cas particulier** de DDIM. Le test
`tests/test_step11.py:136` vérifie cette égalité à 10⁻⁴ près.

**Le code.**

| fonction | rôle | code |
|---|---|---|
| `ddim_timesteps(start_k, S)` | sous-suite décroissante de start_k à 0, toujours incluse ; `(19, 5)` donne `[19, 14, 10, 5, 0]` | `ddim.py:25-37` |
| `_alpha_bar(k)` | ᾱ[k] de forme (B, 1, 1), qui vaut 1 pour k = −1 | `ddim.py:40-44` |
| `ddim_mean_std` | un pas : ε̂ (ou ε̂ reconstruit en mode τ⁰), guidage, τ̂⁰, clip, σ, moyenne | `ddim.py:47-67` |
| `ddim_sample` | la boucle : départ (bruit pur ou warm-start), S pas, inpainting après chaque pas | `ddim.py:70-108` |

Détails de `ddim_sample` :
- **Départ.** Le point de départ est préparé par `_initial_plans` (`ddim.py:90`), qui est **partagé
  avec le DDPM**. En warm-start, DDIM fait donc min(S, K) pas parmi les K niveaux (`ddim.py:94`).
- **Inpainting.** s₀ (et le but) sont réimposés après chaque pas (`ddim.py:102`), exactement comme
  pour le DDPM.
- **Pas de hasard à η = 0.** Avec η = 0, aucun bruit n'est tiré (`ddim.py:101`). Le test
  `tests/test_step11.py:221` le vérifie en remplaçant `randn_like` par des valeurs absurdes : le
  résultat ne change pas.
- **Mode τ⁰.** En mode `predict_epsilon: false`, ε̂ est déduit de τ̂⁰ (`ddim.py:55-56`).
- **`clip_denoised`.** Avec cette option, ε̂ est recalculé à partir de τ̂⁰ une fois coupé
  (`ddim.py:61-64`). Le pas reste alors identique à celui du DDPM pour η = 1.

**Le guidage par le bruit.** Avec η = 0, σ vaut 0. La forme μ + αΣⁱ∇J de l'Algorithme 1 **ne guiderait
donc plus rien**. On applique plutôt le guidage au bruit prédit, comme Dhariwal & Nichol (2021, §4.2) :

$$
\hat\varepsilon \leftarrow \hat\varepsilon - \alpha\,\sqrt{1-\bar\alpha_c}\;\nabla_\tau J_\phi(\tau^{k_c}, k_c)
$$

- **Signe.** On **retire** du bruit dans la direction de ∇J. Comme $\hat\tau^0 = (\tau - \sqrt{1-\bar\alpha}\,\hat\varepsilon)/\sqrt{\bar\alpha}$,
  cela **augmente** τ̂⁰ dans la direction de ∇J : on maximise bien J. Le test
  `tests/test_step11.py:243` le vérifie, et un contre-test avec le signe inversé fait échouer
  2 tests.
- **Code.** `ValueGuide.guide_epsilon` (`guidance.py:56-69`) réutilise `gradient()`. Il respecte
  `t_stopgrad` et fait **un seul** pas de gradient : `n_guide_steps` ne s'applique qu'au DDPM.
- **Écart.** Ce guidage n'est ni dans l'article de Diffuser ni dans celui de DDIM. Son gradient est
  évalué en τ, et non en μ. Il est marqué `# ÉCART article` (`guidance.py:64`).

**Piège n° 2 : α n'a pas la même échelle qu'en DDPM.** On calcule de combien la trajectoire bouge,
pour un gradient ∇J donné, à chaque pas :
- en DDPM, le déplacement vaut $\alpha\,\Sigma^i\,\nabla J$ ;
- en DDIM, il vaut $\alpha\big(\sqrt{\bar\alpha_p}\,\tfrac{1-\bar\alpha_c}{\sqrt{\bar\alpha_c}} - \sqrt{1-\bar\alpha_p}\sqrt{1-\bar\alpha_c}\big)\nabla J$
  (pour η = 0).

Valeurs calculées pour N = 20 :

| | 1er pas (k = 19) | pas suivants | somme sur tous les pas |
|---|---|---|---|
| DDPM (coefficient Σⁱ) | 0,99 | de 0,73 à 0 | **4,5** |
| DDIM S = 20 | **30,6** | de 1,0 à 0,008 | 33,8 |
| DDIM S = 5 | **153,4** | 0,75 ; 0,45 ; 0,20 ; 0,008 | 154,8 |

D'où vient cette amplification ? Au bruit pur, $\sqrt{\bar\alpha_{19}} \approx 0{,}0025$. Le guidage
appliqué à ε̂ est alors divisé par ce nombre minuscule quand on calcule τ̂⁰. Avec le **même α = 0,1**,
le DDIM guidé pousse donc **30 à 150 fois plus fort** au premier pas que le DDPM.

**À VÉRIFIER sur données réelles.** Il faudra sans doute un α beaucoup plus petit en DDIM, par exemple
0,001, ou ne pas guider le premier pas. Ce second réglage n'existe pas encore : il demanderait une
modification du code.

**Biais de dispersion avec peu de pas.** Le test `tests/test_step11.py:207` le chiffre **exactement**.
Il utilise un prédicteur parfait et des données N(0,7 ; 0,5²) :
- avec un tel prédicteur, chaque pas DDIM est une fonction affine de τ ;
- la moyenne et la variance de la sortie se calculent donc **exactement** (fonction
  `theoretical_mean_std` du test) ;
- la mesure doit coller à ce calcul à 0,005 près.

| écart-type des plans (données : 0,50) | S = 100 | S = 10 |
|---|---|---|
| DDIM η = 0 | 0,492 | **0,425** |
| DDIM η = 0,5 | — | 0,417 |
| DDIM η = 1 | 0,482 (= DDPM β̃, étape 6) | 0,381 |

Avec peu de pas, DDIM produit des plans **moins dispersés** que les données. Pour le planning, ce
n'est pas forcément un mal : les plans sont plus « moyens ». Mais les 64 plans sont moins variés, et le
tri par J_φ a moins de choix. C'est à mesurer.

**Configuration** (section `planning`, modifiable sans réentraîner via `from_checkpoints(cfg=...)`) :

| clé | défaut | rôle |
|---|---|---|
| `sampler` | `ddpm` | `ddpm` (Algorithme 1) ou `ddim` |
| `n_sampling_steps` | 20 | S ∈ [1, N] ; sans effet avec `ddpm` |
| `eta` | 0.0 | η ∈ [0, 1] ; sans effet avec `ddpm` |

On limite η à [0, 1] : au-delà, la racine $\sqrt{1-\bar\alpha_p-\sigma^2}$ peut devenir imaginaire.
L'article DDIM n'utilise d'ailleurs que η ≤ 1.

L'échantillonneur et le mode sont **indépendants**. DDIM fonctionne en `receding`, en `open_loop` et
en `warm_start`. Dans le `Planner`, `_sample` (`planner.py:162-170`) choisit l'échantillonneur, puis
`sort_plans` trie les plans dans les deux cas.

**Comparatif de latence** (`scripts/benchmark_planning.py`). Mesuré sur MPS avec `small.yaml`, dims
Hopper, H = 32, N = 20, 64 plans et des poids aléatoires. Chaque valeur est la moyenne de 30 appels
après le premier.

| variante | appels réseau par plan | avec guidage | sans guidage |
|---|---|---|---|
| DDPM receding (référence, Algorithme 1) | 20 | 83,1 ms | 43,1 ms |
| DDPM warm-start K = 1 | 1 | 6,3 ms | 4,3 ms |
| DDPM warm-start K = 2 | 2 | 10,3 ms | 5,3 ms |
| DDPM warm-start K = 5 | 5 | 22,5 ms | 11,5 ms |
| DDIM S = 10, η = 0 | 10 | 42,8 ms | 22,1 ms |
| DDIM S = 5, η = 0 | 5 | 22,5 ms | 11,5 ms |
| DDIM S = 2, η = 0 | 2 | 10,3 ms | 5,2 ms |
| DDIM S = 5, η = 1 | 5 | 22,5 ms | 11,6 ms |
| DDIM S = 5 + warm-start K = 2 | 2 | 10,4 ms | 5,2 ms |

Ce qu'on retient : **le temps ne dépend que du nombre d'appels au réseau**. À nombre de pas égal,
DDIM et warm-start coûtent la même chose. La comparaison intéressante porte donc sur le **score à
budget égal**, par exemple DDPM warm K = 2 contre DDIM S = 2, ou contre DDIM S = 5 + warm K = 2.
C'est le comparatif à faire avec l'environnement du binôme → **À VÉRIFIER**.

**Pour le binôme.** Le script crée les planners avec `make_planners(diffusion, normalizer, cfg,
value_model)` (`scripts/benchmark_planning.py:68`), un par variante de `VARIANTS`
(`scripts/benchmark_planning.py:38`). Pour comparer les **scores**, il suffit de boucler sur ces
planners avec l'environnement :

```python
import sys; sys.path.insert(0, "scripts")
from benchmark_planning import make_planners
from diffuser.training.checkpoint import load_diffusion, load_value

loaded = load_diffusion("runs/hopper/checkpoint.pt")
value = load_value("runs/hopper_value/checkpoint.pt").model
for name, planner in make_planners(loaded.diffusion, loaded.normalizer, loaded.cfg, value).items():
    score = run_episodes(env, planner)   # boucle du binôme : reset(), puis plan() / env.step()
    print(name, score)
```

```bash
# latence seule (poids aléatoires, dims Hopper), ou avec les vrais checkpoints :
conda run -n classic python scripts/benchmark_planning.py --obs-dim 11 --act-dim 3 --csv bench.csv
conda run -n classic python scripts/benchmark_planning.py --diffusion runs/hopper/checkpoint.pt --value runs/hopper_value/checkpoint.pt
```

---

## 11. La configuration

`diffuser/utils/config.py`, `configs/default.yaml`, `configs/small.yaml`.

**Lecture stricte.**
- Chaque section du YAML devient une dataclass **figée**, sans valeur par défaut. Une clé manquante,
  une clé inconnue ou un mauvais type lèvent `ValueError` dès le chargement (`config.py:249-267`).
- Un `bool` n'est jamais accepté comme nombre (`config.py:236-241`).
- **Piège PyYAML :** `4e-5` est lu comme du texte. Il faut écrire `4.0e-5`, et le message d'erreur le
  rappelle (`config.py:245`).

**Légende de la colonne « temps ».** ↑ veut dire « plus grand = plus lent » ; « — » veut dire sans
effet notable.

| section.clé | default | small | rôle | source | temps |
|---|---|---|---|---|---|
| `run.seed` | 0 | 0 | graine (Python, NumPy, torch) | choix projet (code : None) | — |
| `run.device` | null | null | null = auto cuda > mps > cpu | choix projet | énorme (CPU ≫ MPS) |
| `data.normalizer` | gaussian | gaussian | normalisation par dimension | code (`config/locomotion.py:37`) | — |
| `data.use_padding` | false | false | fenêtres qui dépassent la fin d'épisode | choix projet (code : True) | — |
| `model.horizon` | 32 | 32 | H, longueur des plans | Annexe C.4 | ↑ linéaire (U-Net) |
| `model.dim` | 32 | 32 | canaux du 1er niveau | code (`temporal.py:56`) | ↑ ≈ quadratique en paramètres |
| `model.dim_mults` | [1,2,4,8] | [1,2,4] | multiplicateurs par niveau | code / **choix Mac** | 4 niveaux ≈ 4× plus de paramètres |
| `model.kernel_size` | 5 | 5 | noyau des convolutions | code (`temporal.py:20`) | ↑ |
| `model.n_groups` | 8 | 8 | groupes de GroupNorm | code (`helpers.py:51`) | — |
| `diffusion.n_diffusion_steps` | 20 | 20 | N | Annexe C.6 | ↑ **linéaire au planning** (N appels du U-Net) |
| `diffusion.predict_epsilon` | true | true | cible ε (true) ou τ⁰ (false) | §3.1 (code : false) | — |
| `diffusion.action_weight` | 10.0 | 10.0 | poids de a₀ dans la perte | code (`locomotion.py:27`) | — |
| `diffusion.goal_conditioning` | false | false | imposer aussi le but à H−1 | code, branche maze2d | — |
| `diffusion.clip_denoised` | false | false | τ̂⁰ ∈ [−1, 1] (exige limits) | code (`locomotion.py:39`) | — |
| `diffusion.reverse_variance` | beta_tilde | beta_tilde | Σⁱ = β̃ ou β | code (`diffusion.py:77-83`) | — |
| `training.learning_rate` | 4.0e-5 | 4.0e-5 | lr d'Adam (diffusion) | Annexe C.2 (code : 2e-4) | — |
| `training.batch_size` | 32 | 32 | taille de batch | Annexe C.2 | ↑ par pas |
| `training.n_train_steps` | 500000 | 20000 | nombre de pas | Annexe C.2 / **choix Mac** | ↑ linéaire |
| `training.ema_decay` | 0.995 | 0.995 | λ de l'EMA | code (`locomotion.py:55`) | — |
| `training.ema_start_step` | 2000 | 2000 | avant : simple copie | code (`training.py:45`) | — |
| `training.ema_update_every` | 10 | 10 | fréquence de l'EMA | code (`training.py:46`) | — |
| `training.log_every` | 100 | 100 | affichage de la perte | code (`training.py:47`) | — |
| `training.save_every` | 20000 | 5000 | fréquence des checkpoints | code / **choix Mac** | faible |
| `value.discount` | 0.997 | 0.997 | γ du retour | Annexe C.8 | — |
| `value.termination_penalty` | -100.0 | -100.0 | pénalité de chute | code (`locomotion.py:76`) | — |
| `value.learning_rate` | 2.0e-4 | 2.0e-4 | lr d'Adam pour J_φ | code (`locomotion.py:96`) | — |
| `value.batch_size` | 32 | 32 | batch pour J_φ | code (`locomotion.py:95`) | ↑ par pas |
| `value.n_train_steps` | 200000 | 20000 | pas pour J_φ | code (`locomotion.py:94`) / **choix Mac** | ↑ linéaire |
| `guidance.scale` | 0.1 | 0.1 | α | Annexe C.7 (0,0001 pour hopper-medium-expert) | — |
| `guidance.n_guide_steps` | 1 | 1 | pas de gradient par pas de débruitage | Algorithme 1 (code : 2) | ↑ **linéaire au planning** (un appel à J_φ et un backward par pas) |
| `guidance.t_stopgrad` | 0 | 0 | pas de guidage pour k < t_stopgrad | Algorithme 1 (code : 2) | légèrement ↓ si > 0 |
| `planning.mode` | receding | receding | receding / open_loop / warm_start | Algorithme 1 | open_loop : un plan pour 32 actions, environ 32× moins cher |
| `planning.batch_size` | 64 | 64 | nombre de plans par appel | code (`locomotion.py:113`) | ↑ quasi linéaire |
| `planning.warm_start_steps` | 2 | 2 | K, pas de débruitage en warm-start (1 ≤ K ≤ N) | §5.4, Figure 7 (« one-tenth ») | ↑ **linéaire** : K = 2 donne environ 8× moins que N = 20 |
| `planning.warm_start_source` | all | all | départ : les 64 plans précédents (`all`) ou 64 copies du meilleur (`best`) | choix projet (ÉCART article) | — |
| `planning.sampler` | ddpm | ddpm | `ddpm` (Algorithme 1) ou `ddim` (étape 11) | Algorithme 1 / DDIM (Song et al. 2021) | ddim : S appels au lieu de N |
| `planning.n_sampling_steps` | 20 | 20 | S, nombre de pas DDIM (1 ≤ S ≤ N) ; sans effet avec ddpm | DDIM §4.2 | ↑ **linéaire** |
| `planning.eta` | 0.0 | 0.0 | η ∈ [0, 1] du DDIM (0 = déterministe) ; sans effet avec ddpm | DDIM éq. (16) | — |

**Contrôles croisés.**
- H doit être divisible par 2^(L−1) (`config.py:73-79`).
- `clip_denoised` exige `normalizer: limits` (`config.py:208-212`).
- `dim` doit être divisible par `n_groups`, et le noyau doit être impair (`config.py:64-68`).

---

## 12. Tableau des écarts

### 12.1 Tous les `# ÉCART` du code Python

Ils ont été obtenus avec `grep -rn "ÉCART" diffuser scripts`.
- **« article/code »** : un choix pris dans le code officiel parce que l'article ne dit rien, ou un
  choix qui s'en écarte.
- **« article »** : un écart à ce que dit explicitement l'article.

| # | fichier:ligne | ce que dit l'article | ce qu'on fait | pourquoi |
|---|---|---|---|---|
| 1 | `diffuser/data/npz.py:74` | rien | on garde les derniers pas sans drapeau de fin comme un épisode | ce sont des pas réels et contigus ; le code officiel les jette (`d4rl.py:92-100`) |
| 2 | `diffuser/data/normalization.py:40` | rien sur la normalisation | σ = 1 sur une dimension constante | le code officiel diviserait par 0 |
| 3 | `diffuser/data/normalization.py:68` | rien | élargissement [c−1, c+1] sur la seule dimension constante | le code officiel élargit **toutes** les dimensions dès qu'une est constante |
| 4 | `diffuser/data/sequence.py:25` | rien | la dernière fenêtre réelle de chaque épisode est incluse | le code officiel s'arrête une fenêtre trop tôt (`range(max_start)`) |
| 5 | `diffuser/data/sequence.py:67` | rien | une ligne de padding vaut l'état et l'action **bruts** 0, normalisés | comme les zéros du buffer officiel (utilisé seulement si `use_padding`) |
| 6 | `diffuser/data/sequence.py:106` | « cumulative rewards » (§3.2) | retour actualisé jusqu'à la fin de l'épisode, au-delà de la fenêtre | comme le code (`sequence.py:138-146` officiel) |
| 7 | `diffuser/data/sequence.py:109` | rien | pénalité −100 sur la dernière récompense en cas de chute (pas de timeout) | code officiel (`buffer.py:78-80`, `locomotion.py:76`) |
| 8 | `diffuser/models/layers.py:26` | rien sur l'embedding de i | sinusoïdes, fréquences log(10000)/(dim/2 − 1) | code (`helpers.py:16-28`) |
| 9 | `diffuser/models/layers.py:47` | une couche linéaire par bloc | MLP partagé Linear-Mish-Linear, puis Mish-Linear par bloc | code (`temporal.py:67-71`) |
| 10 | `diffuser/models/layers.py:72` | « group norm », sans valeurs | noyau 5, 8 groupes | code (`temporal.py:20`, `helpers.py:51`) |
| 11 | `diffuser/models/layers.py:102` | **ÉCART article** : embedding ajouté **avant** GroupNorm + Mish | ajouté **après** le 1er Conv1dBlock complet | comme le code (`temporal.py:44`) ; avant la GroupNorm, sa part moyenne par groupe serait effacée |
| 12 | `diffuser/models/unet.py:35` | « 6 repeated residual blocks » | 2 blocs par niveau : 12 (`small`) ou 16 (`default`) | structure du code |
| 13 | `diffuser/models/unet.py:69` | rien | montée sur L − 1 niveaux ; le skip pleine résolution est inutilisé | reproduit tel quel depuis le code |
| 14 | `diffuser/models/unet.py:80` | rien | couche finale Conv1dBlock + Conv1d 1×1 | code (`temporal.py:110-113`) |
| 15 | `diffuser/models/unet.py:92` | rien | `forward(x, k)` sans argument `cond` | `cond` est inutilisé dans le code ; contraintes par inpainting |
| 16 | `diffuser/models/value.py:22` | « first half of the U-Net + final linear layer » | **on suit l'article** : descente + `Linear` | le code ajoute 2 blocs, 2 Down et un MLP avec l'embedding de k (`temporal.py:189-207`) |
| 17 | `diffuser/diffusion/model.py:92` | perte non pondérée | poids 10 sur a₀ | code (`diffusion.py:118-119`) |
| 18 | `diffuser/diffusion/model.py:95` | rien | cases imposées propres dans l'entrée **et** poids 0 dans la perte | le code les recopie en sortie, ce qui n'a de sens qu'en mode τ⁰ |
| 19 | `diffuser/diffusion/model.py:154` | Σⁱ « suit le schéma cosinus » | Σⁱ = β̃ᵢ (option `beta` disponible) | code (`diffusion.py:77-83`) |
| 20 | `diffuser/training/trainer.py:61` | Adam, batch 32 | pas d'accumulation de gradient (**on suit l'article**) | le code accumule 2 batches (batch effectif 64) |
| 21 | `diffuser/training/trainer.py:156` | rien sur l'entraînement de J_φ | lr 2e-4, batch 32, 200k pas | code (`locomotion.py:94-96`) |
| 22 | `diffuser/training/ema.py:3` | pas d'EMA | EMA 0,995, tous les 10 pas, dès le pas 2000 | code (`training.py:17-33`, `89-96`) |
| 23 | `diffuser/planning/guidance.py:20` | Algorithme 1 : gradient **en μ**, ajouté à μ | **on suit l'article** ; options `n_guide_steps` et `t_stopgrad` du code | le code évalue le gradient en τⁱ et modifie τⁱ avant μ, avec 2 pas et t_stopgrad 2 |
| 24 | `diffuser/planning/planner.py:196` | exécuter la 1re action | on renvoie les **actions** du plan ; `last_plan` expose les états | en Maze2D, le code suit les **états** avec un contrôleur propre à l'environnement |
| 25 | `diffuser/planning/planner.py:154` | **ÉCART article** (étape 10) : « reuse previously generated plans », sans autre détail | on décale les plans d'un pas (la dernière ligne est dupliquée) avant de les re-bruiter | sans décalage, chaque ligne du plan serait en retard d'un pas ; le code officiel n'a pas de warm-start |
| 26 | `diffuser/diffusion/ddim.py:29` | **ÉCART article** (étape 11) : DDIM n'est ni dans l'article ni dans le code officiel ; sélection « linéaire » τᵢ = ⌊c·i⌋ (DDIM, Annexe D.2) | sous-suite = arrondi d'un linspace de N−1 à 0 | garantit de partir du bruit pur (k = N−1) et de finir à k = 0 |
| 27 | `diffuser/planning/guidance.py:64` | **ÉCART article** (étape 11) : l'Algorithme 1 guide μ (μ + αΣ∇J) | DDIM : ε̂ ← ε̂ − α√(1−ᾱ)∇J(τ), gradient en τ (Dhariwal & Nichol 2021, §4.2) ; un seul pas de gradient | avec η = 0, Σ = 0 et le guidage de l'Algorithme 1 serait nul ; α n'a pas la même échelle (§10.8) |

### 12.2 Les `ÉCART` des YAML

Ils documentent les **valeurs** correspondantes : `configs/default.yaml` lignes 11, 13, 20, 23, 29, 32,
39, 48, 57, 67, 78, 82 ; `configs/small.yaml` lignes 22, 23, 26, 40, 54. La ligne 82 (`sampler: ddpm`)
rappelle que DDIM est un ajout du projet, et que le DDPM reste le défaut. Les trois qui ne doublent pas un
écart du tableau 12.1 :
- **`warm_start_source: all`** (`default.yaml:78-80`, étape 10). L'article dit « the previous
  timestep's plan » sans préciser lequel des 64 plans. On part des 64 plans précédents pour garder leur
  diversité (§10.7).
- **`predict_epsilon: true`** (`default.yaml:29-31`). L'article prédit ε, le code officiel prédit τ⁰.
  On suit l'article, et l'Annexe C.9 dit que cela change peu.
- **`use_padding: false`** (`default.yaml:13-16`). Le code officiel complète les fenêtres par des
  zéros. On ne garde que des fenêtres réelles.

Les autres valeurs tirées du code sont `dim`, `dim_mults`, `normalizer`, l'EMA et la pénalité.

### 12.3 Autres différences avec le code officiel, non marquées `# ÉCART`

Ce ne sont pas des écarts à l'article, mais il vaut mieux les connaître pour l'oral :
- **lr = 4·10⁻⁵ et 500 000 pas** : on suit l'article. Le code officiel utilise 2·10⁻⁴ et
  1 000 000 pas (`default.yaml:45-47`).
- **Perte moyennée** au lieu d'être sommée : cela ne change qu'un facteur H·C (`model.py:125-126`).
- **Schéma de bruit calculé en float32** : le code officiel passe par float64, l'écart est inférieur à
  10⁻⁶ (`schedule.py:32`).
- **Guidage au dernier pas.** Notre guidage est nul au dernier pas, puisque β̃₁ = 0. Le code officiel
  utilise une variance « clippée » non nulle, mais ne guide pas pour k < 2 (§9.5).
- **Pas de clip au dé-normaliseur `limits`** (`normalization.py:79-80`).

---

## 13. Les tests

185 tests, lancés avec `conda run -n classic python -m pytest`. Ils tournent sur le device
automatique, donc MPS sur le Mac. Ils n'utilisent que des **données synthétiques**.

### `tests/test_step0.py` : device, graine, config (11 tests)

- **Device et float32.**
  - `test_device_runs_float32` (l.24) : un calcul float32 marche sur le device choisi.
  - `test_device_override` (l.34) et `test_unavailable_device_raises` (l.38) : on ne bascule jamais
    en silence sur un autre device.
- **Reproductibilité.** `test_set_seed_is_reproducible` (l.45).
- **Config.**
  - `test_yaml_loads_and_horizon_is_divisible` (l.54) : les deux YAML se chargent et respectent la
    règle de H.
  - `test_small_values` (l.59).
  - `test_invalid_config_raises` (l.79) : une clé inconnue ou manquante, un mauvais type ou un H non
    divisible sont refusés.
- **Pourquoi c'est important.** Une faute de frappe dans un YAML doit casser **tout de suite**, et non
  après 2 h d'entraînement.

### `tests/test_step1.py` : données (25 tests)

- **Format du `.npz`.**
  - Chargement valide, avec ou sans `goal_dims` (l.56, l.63).
  - Refus d'un fichier invalide : clé manquante, float64, longueurs différentes, etc.
    (`test_load_invalid_npz_raises`, l.81).
- **Épisodes.**
  - `test_split_episodes_example` (l.91) : l'exemple de §4.2.
  - `test_split_episodes_keeps_trailing_segment` (l.100) : l'écart n° 1.
- **Normaliseurs.**
  - Moments et aller-retour exacts (l.109, l.119).
  - Pas de NaN sur une dimension constante (l.130).
  - Sauvegarde puis rechargement (l.145).
  - Normaliseur inconnu refusé (l.157).
- **Fenêtres.**
  - Bon nombre de fenêtres (l.166).
  - `test_windows_never_cross_episodes_and_last_window_present` (l.172) : **le piège « fenêtre à
    cheval sur deux épisodes »**.
  - Forme, dtype, ordre [s, a] et contenu (l.186).
  - Statistiques calculées sur tous les pas (l.201).
  - Padding comme le code officiel (l.209).
  - `from_npz` (l.219).
  - Section `data` des YAML (l.230).

### `tests/test_step2.py` : couches (17 tests)

- **Embedding.** Forme et bornes [−1, 1] de l'embedding (l.36), refus d'une dimension impaire ou trop
  petite (l.49), forme du MLP (l.54).
- **Conv1dBlock.** La longueur est conservée, même pour H impair (l.64). Les arguments invalides sont
  refusés (l.71).
- **Bloc résiduel.**
  - Formes (l.85).
  - `test_residual_block_uses_timestep` (l.93) : la sortie **change** avec k. Sinon, le réseau
    ignorerait le niveau de bruit.
  - Tous les paramètres reçoivent un gradient (l.101).
- **Down et Up.** Formes : 32 → 16 → 32 (l.115).
- **Localité.**
  - `test_convolutions_are_local` (l.133) : avec deux convolutions de noyau 5, la sortie au pas t ne
    voit que t−4..t+4.
  - `test_groupnorm_adds_global_dependency` (l.143) : la GroupNorm ajoute une faible dépendance
    globale.
  - Ces deux tests montrent ce que « champ réceptif local » veut vraiment dire.
- **Config.** Valeurs des YAML (l.158).

### `tests/test_step3.py` : U-Net (10 tests)

- **Formes et horizon.**
  - Sortie de même forme que l'entrée, pour les deux YAML (l.45).
  - `test_variable_horizon` (l.52) : un autre H, multiple de 4, fonctionne.
  - `test_horizon_not_divisible_raises` (l.59).
- **Comportement.**
  - La sortie dépend de k (l.68).
  - Les éléments du batch sont indépendants (l.76).
- **Structure.** `test_structure` (l.96) : 16 et 12 blocs, 3 et 2 Down/Up, et les canaux
  [32, 64, 128, 256] et [32, 64, 128].
- **Apprentissage.**
  - Tous les paramètres reçoivent un gradient (l.108) : aucun module mort, à part le skip inutilisé,
    qui ne porte pas de paramètres.
  - `test_can_overfit_small_batch` (l.118) : le réseau sait apprendre par cœur 8 exemples. La perte
    est divisée par plus de 10 en 200 pas.

### `tests/test_step4.py` : schéma cosinus et q (13 tests)

- **Schéma.**
  - β de forme (N,), en float32, croissant, dans [0, 0,999] (l.43).
  - Égalité avec la formule de Nichol et Dhariwal pour N = 20 et N = 100 (l.54).
  - Dernier β plafonné et ᾱ_N > 0 (l.62).
  - Buffers cohérents entre eux (l.68).
  - `from_config` (l.76).
- **Indices.**
  - `test_index_convention_k0_is_article_step_1` (l.85) : **le piège des indices**.
  - Chaque trajectoire utilise son propre k (l.93).
- **Processus direct.**
  - Moyenne et variance empiriques de q_sample (l.110).
  - `test_stepwise_chain_matches_closed_form` (l.122) : enchaîner les petits bruits donne la même loi
    que la formule fermée.

### `tests/test_step5.py` : perte, EMA, entraînement (13 tests)

- **Perte.**
  - Poids : 10 sur a₀, 0 sur s₀ (l.87), et seule la dimension du but est à 0 en `goal_conditioning`
    (l.95).
  - Valeur exacte de la perte avec un réseau nul, en mode ε et en mode τ⁰ (l.103).
  - Le réseau reçoit s₀ (et le but) **propres** (l.114).
  - Les k tirés couvrent bien {0..N−1} (l.126).
- **EMA.** `test_ema_schedule_and_formula` (l.138) : copie, puis lerp, aux bons pas.
- **Entraînement.**
  - La perte baisse sur des sinusoïdes (l.163).
  - Même graine, mêmes pertes, **sur CPU** (l.171).
  - Le checkpoint se sauvegarde et se recharge à l'identique (l.180).
  - Le script `train.py` écrit un checkpoint (l.206).
  - Champs des YAML (l.221).

### `tests/test_step6.py` : échantillonnage et inpainting (17 tests)

- **Formules.**
  - `test_posterior_matches_bayes` (l.74) : c₁, c₂ et β̃ comparés à un calcul de Bayes en float64,
    dans le test seulement.
  - `predict_x0` inverse q_sample (l.94).
- **Oracles.** Ces tests utilisent un **prédicteur exact** à la place d'un réseau entraîné.
  - `test_oracle_on_point_data_returns_the_point` (l.109) : si toutes les données valent la même
    trajectoire, l'échantillonnage la retrouve.
  - `test_oracle_on_gaussian_data_recovers_statistics` (l.118) : avec des données N(0,7 ; 0,5²) et
    N = 100, l'écart-type obtenu est dans (0,46 ; 0,495) avec β̃ et dans (0,495 ; 0,52) avec β.
    Les plages sont disjointes : le test **échoue si l'option est ignorée**, ce qu'a confirmé un
    contre-test.
  - Ces tests valident l'échantillonneur **indépendamment** de la qualité d'un réseau.
- **Inpainting et but.**
  - `test_inpainting_holds_at_every_step` (l.135) : s₀ et le but sont exacts à **chaque** pas de la
    chaîne.
  - Arguments du but contrôlés (l.146).
- **Sorties.**
  - Formes, dtype et chaîne (B, N+1, H, C) (l.154).
  - Reproductibilité (l.164).
  - `clip_denoised` (l.179).
- **Chargement.** `test_load_diffusion_returns_ema_weights` (l.205) : **le piège EMA**.
- **Config.**
  - Champs des YAML (l.241).
  - `clip_denoised` refusé avec gaussian (l.251).
  - Variance inconnue refusée (l.260).

### `tests/test_step7.py` : J_φ (11 tests)

- **Retours.**
  - `test_discounted_returns_by_hand` (l.56) : retours calculés à la main, avec pénalité après une
    chute et sans pénalité après un timeout.
  - Les derniers pas ouverts ne sont pas pénalisés (l.68).
- **Dataset.** Éléments du `ValueDataset` (l.75).
- **Réseau.**
  - Forme (B,) et structure (l.95).
  - H figé (l.106).
  - Dépendance à k, et gradient par rapport à l'entrée (l.111) : le guidage en a besoin.
- **Perte.** `test_value_loss_uses_noisy_input_with_clean_s0` (l.132).
- **Entraînement.** La perte baisse (l.171), checkpoint et script `--model value` (l.179), champs des
  YAML (l.205).

### `tests/test_step8.py` : guidage (7 tests)

- **Formule.** `test_guide_mean_formula_and_stopgrad` (l.60) vérifie exactement μ + αΣw avec un J
  linéaire, ainsi que `n_guide_steps` et `t_stopgrad`.
- **Signe.** `test_guidance_moves_plans_toward_higher_value` (l.75) : avec J = −‖τ − cible‖², les
  plans guidés sont au moins **2× plus proches** de la cible. C'est **le piège du signe** : le
  contre-test avec le signe inversé échoue.
- **Tri.**
  - Avec α = 0, les plans sont seulement réordonnés (l.89).
  - Les plans sont triés par ordre décroissant et s₀ est préservé (l.102).
- **Gradients.** Pas de fuite de gradient vers les poids (l.114).
- **Config.** Champs des YAML (l.126).

### `tests/test_step9.py` : Planner (13 tests)

Ces tests utilisent un **oracle** dont le plan est connu à l'avance (`PointOracle`, l.53).

- **Interface.** `test_receding_returns_unnormalized_first_action` (l.92) : l'action renvoyée est
  **brute**, de forme (da,), en float32, et égale à la vraie a₀ à 10⁻³ près. C'est **le piège de la
  dé-normalisation**.
- **Modes.**
  - `receding` : un échantillonnage par appel (l.114).
  - `open_loop` : un plan pour H actions, puis re-planification, et nouveau plan après `reset()`
    (l.122).
  - `warm_start` renvoie une action (l.136). Jusqu'à l'étape 9, ce test vérifiait que le mode levait
    `NotImplementedError` ; il a été remplacé à l'étape 10.
- **Contrôle des entrées.**
  - État de mauvaise forme ou contenant un NaN refusé (l.144).
  - But imposé à H − 1, sous les formes (k,) et (ds,) (l.159).
  - Erreurs sur le but (l.166).
- **Guidage.** Avec J_φ, le plan exécuté est le premier du tri (l.190).
- **Bout en bout.** `test_from_checkpoints_end_to_end` (l.218) : on entraîne quelques pas les deux
  modèles, on les sauvegarde, on les recharge et on planifie.
- **Config.** Champs des YAML (l.240).

### `tests/test_step10.py` : warm-start (18 tests)

Ces tests comptent les appels au réseau grâce à une enveloppe `Counting` (l.35).

- **Échantillonnage.**
  - `test_sample_with_start_does_only_k_steps` (l.98) : N appels depuis le bruit pur, **K appels**
    depuis `x_start`, avec s₀ toujours imposé. C'est tout le gain du warm-start.
  - `test_sample_without_start_is_unchanged` (l.112) : sans `x_start`, `sample()` donne exactement la
    même chose qu'une boucle de l'étape 6 écrite à la main. C'est la non-régression.
  - `test_warm_start_from_wrong_plan_recovers_oracle_point` (l.129) : avec un prédicteur exact, on
    retrouve la bonne trajectoire même en partant d'un mauvais plan. Le warm-start ne « bloque » pas
    le débruitage.
  - `test_sample_start_arguments_are_checked` (l.146) : refus de K hors de [1, N], de `x_start` sans
    K et inversement, et d'un mauvais batch.
- **Planner.**
  - `test_planner_full_plan_then_warm_then_full_after_reset` (l.158) : N pas au 1er appel, K pas
    ensuite, et de nouveau N après `reset()`.
  - `test_start_is_previous_plans_shifted_by_one_step` (l.185), pour `all` et `best` : le point de
    départ est bien l'ancien plan **décalé d'un pas**. C'est le piège du décalage, et un contre-test
    sans décalage fait échouer 2 tests.
  - `test_planner_warm_start_with_oracle_returns_unnormalized_action` (l.199) : au 2e appel, l'action
    brute est exacte.
  - `test_receding_mode_keeps_no_previous_plan` (l.211) : les autres modes ne sont pas affectés.
- **Config.**
  - Refus de K = 0, de K > N et d'une source inconnue (l.232).
  - Champs des YAML (l.240).

### `tests/test_step11.py` : DDIM (30 tests)

Ces tests réutilisent l'enveloppe `Counting` (l.43) et des oracles exacts.

- **Sous-suite de pas.**
  - `test_timesteps_example_and_bounds` (l.120) : `[19, 14, 10, 5, 0]` pour S = 5, tous les pas
    pour S = N, et `[1, 0]` en warm-start avec K = 2.
  - `test_timesteps_invalid` (l.128) : refus de S < 1, de S > N, et de S > K.
- **Formules.**
  - `test_eta1_all_steps_equals_ddpm_mean_and_variance` (l.136) : avec η = 1 et S = N, on retrouve
    **exactement** μ et β̃ du DDPM. C'est le garde-fou de toutes les formules, et un contre-test avec
    η ignoré le fait échouer.
  - `test_guide_epsilon_formula_and_stopgrad` (l.148) : ε̂ − α√(1−ᾱ)w avec J linéaire, et
    `t_stopgrad` respecté.
- **Échantillonnage.**
  - `test_network_called_once_per_step` (l.165) : S appels au réseau, et min(S, K) en warm-start.
  - `test_oracle_on_point_data_returns_the_point` (l.178), pour η = 0 et η = 1.
  - `test_oracle_on_gaussian_data_matches_exact_statistics` (l.207) : 5 combinaisons de (η, S).
    Moyenne et écart-type sont comparés au **calcul exact** (§10.8).
    - Ce test a d'abord été écrit avec des bornes estimées à la main, qui se sont révélées fausses
      pour S = 10 : on a mesuré 0,425 alors que j'attendais 0,47 à 0,53.
    - Le calcul exact donne 0,4247, et la mesure 0,4249. Ce n'était donc pas un bug, mais le biais
      réel de DDIM avec peu de pas.
    - Les bornes ont été remplacées par ce calcul.
  - `test_eta0_uses_no_noise_after_the_start` (l.221) : avec η = 0, DDIM est bien déterministe.
  - `test_inpainting_holds_at_every_step` (l.232) : s₀ et le but sont exacts à chaque pas de la
    chaîne.
- **Guidage.**
  - `test_guidance_moves_plans_toward_higher_value` (l.243) : **le piège du signe**. Un contre-test
    avec le signe inversé fait échouer 2 tests.
  - `test_zero_scale_changes_nothing` (l.256) : avec α = 0, le guidage ne change rien.
- **Mode τ⁰.** `test_predict_x0_mode_and_clip` (l.267) : mode τ⁰ et `clip_denoised`.
- **Planner.**
  - Action brute, avec S appels au réseau (l.283).
  - DDIM guidé, avec des plans triés, et DDIM + warm-start avec min(S, K) appels (l.291).
  - `sampler: ddpm` toujours en N pas (l.305) : c'est la non-régression.
- **Script.** `test_benchmark_script_runs` (l.312) : le script de comparatif tourne et écrit son CSV.
- **Config.** Refus d'un sampler inconnu, de S hors de [1, N] et de η hors de [0, 1] (l.336), et
  champs des YAML (l.344).

---

## 14. Pièges, limites et pistes

### 14.1 Ce qui est protégé

| piège (CLAUDE.md) | protection dans le code | test |
|---|---|---|
| indices i ∈ 1..N contre k ∈ 0..N−1 | commentaires partout, `alphas_cumprod_prev[0] = 1` | `test_step4.py:85` |
| signe du guidage + α Σ ∇J | `guidance.py:53` (DDPM), `guidance.py:68` (DDIM) | `test_step8.py:75`, `test_step11.py:243` + contre-tests |
| normaliser, puis dé-normaliser l'action | `planner.py:177`, `planner.py:195` | `test_step9.py:92` |
| fenêtre à cheval sur deux épisodes | `sequence.py:89` | `test_step1.py:172` |
| H divisible par 2^(L−1) | `config.py:73-79`, `unet.py:96-99` | `test_step0.py:79`, `test_step3.py:59` |
| planifier avec les poids EMA | `checkpoint.py:56`, `checkpoint.py:71` | `test_step6.py:205` |
| float32 partout | `device.py:19-20`, `load_npz` refuse float64 | `test_step1.py:81` |

### 14.2 Ce qui n'est **pas** validé

- **Aucun entraînement sur de vraies données.** Tout est testé sur des données synthétiques :
  sinusoïdes, gaussiennes, oracles. On ne sait pas encore si le modèle **apprend bien Hopper**, ni
  quel score il obtient. → **À VÉRIFIER**, c'est la priorité.
- **Dimensions de Hopper.** Les valeurs ds = 11 et da = 3 du fil rouge sont celles de Hopper dans
  D4RL. Elles dépendent du `.npz` réellement fourni par le binôme → **À VÉRIFIER** à la réception.
- **Réglage de α.** α = 0,1 vient d'une formule de guidage différente (§9.5) → **À VÉRIFIER**.
- **Cible de J_φ.**
  - L'échelle de G n'est pas normalisée. Pour Hopper, avec γ = 0,997, G peut atteindre plusieurs
    centaines : c'est une estimation, qui dépend des récompenses du `.npz`.
  - Avec lr = 2·10⁻⁴, la MSE commence donc très haut. La convergence est **À VÉRIFIER**.
  - L'ordre de grandeur de ∇J, et donc l'effet de α, en dépend aussi.
- **Simplicité de J_φ.** Notre J_φ est plus simple que celui du code (écart n° 16). Il n'a pas été
  comparé en pratique.
- **Configuration `default`.** La durée de `default.yaml` sur le Mac n'a pas été mesurée.
- **Reproductibilité.** Elle n'est testée que sur CPU (`test_step5.py:171`). Sur MPS, deux exécutions
  peuvent différer légèrement.
- **Warm-start.**
  - Son effet sur le score n'est pas mesuré (§10.7) → **À VÉRIFIER**, en faisant varier K et
    `warm_start_source`.
  - Seule la latence est connue : environ 10 ms par appel avec K = 2 et le guidage, contre 83 ms en
    `receding`.
- **DDIM.**
  - Son effet sur le score n'est pas mesuré → **À VÉRIFIER**, avec `scripts/benchmark_planning.py`
    et l'environnement du binôme.
  - **α du DDIM guidé.** Avec le même α, le guidage pousse 30 à 150 fois plus fort au premier pas
    qu'en DDPM (§10.8). Il faudra sans doute un α beaucoup plus petit, ou ne pas guider le premier pas
    (option à ajouter) → **À VÉRIFIER**.
  - **Diversité.** Avec peu de pas, les plans DDIM sont moins dispersés, par exemple 0,425 au lieu de
    0,5 sur l'oracle avec S = 10. L'effet sur la diversité des 64 plans et sur le tri par J_φ est à
    mesurer.
  - **Formule de guidage.** Elle vient de Dhariwal & Nichol 2021. Cet article n'est pas dans `docs/`,
    et je n'ai pas pu revérifier la formule dans le texte → **À VÉRIFIER** si on veut la citer
    précisément.
- **Reprise d'entraînement.** `--resume` recharge les poids, l'EMA, l'optimiseur et le pas
  (`trainer.py:134-144`), mais **pas** l'état des générateurs aléatoires ni la position dans le
  DataLoader. La reprise n'est donc pas identique à un entraînement sans interruption. C'est sans
  conséquence pour la qualité.

### 14.3 Ce qui n'est pas fait

- **Contrôleur Maze2D.** Le code officiel suit les **états** planifiés avec un contrôleur propre à
  l'environnement. Nous renvoyons les actions, et `last_plan["observations"]` permet au binôme
  d'écrire ce contrôleur si besoin.
- **Environnements et évaluation** : c'est la partie du binôme.

### 14.4 Pistes si ça ne marche pas

Elles sont rangées par ordre de facilité.

1. **Vérifier la diffusion seule, sans guidage.**
   - Lancer `Planner.from_checkpoints(diffusion_path)` sans J_φ.
   - Vérifier que les plans ressemblent à des trajectoires des données : tracer
     `last_plan["observations"]` et le comparer à des fenêtres du dataset.
   - Si les plans sont du bruit, le problème vient de l'entraînement de la diffusion, pas du guidage.
2. **Courbe de perte.** Elle devrait baisser nettement dans les premiers milliers de pas. Si la perte
   stagne, essayer :
   - lr = 2·10⁻⁴ (valeur du code officiel) ;
   - plus de pas ;
   - `default.yaml`.
3. **Régler α sans réentraîner**, via `from_checkpoints(..., cfg=...)` :
   - essayer 0, 0,001, 0,01, 0,1 et 1 ;
   - α = 0 donne la référence « diffusion + tri par J_φ » ;
   - un α trop grand donne des trajectoires irréalistes.
4. **Reprendre le guidage du code officiel** si notre version guide mal : `n_guide_steps: 2` et
   `t_stopgrad: 2` sont déjà des options. Le gradient en τⁱ plutôt qu'en μ demanderait en revanche un
   changement de code.
5. **Vérifier J_φ seul.**
   - Corrélation entre J_φ(τ⁰, 0) et le vrai G sur des fenêtres tenues à l'écart.
   - Si la corrélation est mauvaise, essayer l'architecture du code (mid blocks + MLP) ou normaliser G.
6. **Normalisation.** `limits` à la place de `gaussian`, surtout pour Maze2D, avec `clip_denoised`.
7. **N et H.**
   - N = 20 avec β̃ produit des plans un peu moins dispersés que les données (§6.5) ;
     `reverse_variance: beta` est une option.
   - Un H plus court accélère, mais l'Annexe C.5 dit qu'il faut alors baisser α.
8. **Poids des actions.** Si les actions planifiées sont incohérentes, vérifier l'effet de
   `action_weight`.

---

## 15. Glossaire

| terme | définition |
|---|---|
| **Trajectoire τ** | tableau (H, ds + da) d'états et d'actions consécutifs ; ligne t = [s_t, a_t] (éq. 2) |
| **Horizon H** | nombre de pas de temps d'un plan (32 en locomotion) ; ce n'est **pas** la durée de l'épisode |
| **Transition dim C** | ds + da = 14 pour Hopper : le nombre de « canaux » du U-Net |
| **Pas de diffusion i** (article) / **k** (code) | niveau de bruit, i ∈ {1..N}, k = i − 1 ; i = N veut dire bruit pur |
| **N** | nombre de pas de diffusion (20) : le nombre d'appels au U-Net pour générer **un** batch de plans |
| **Pas d'entraînement** | une mise à jour d'Adam sur un batch de 32 fenêtres (20 000 dans `small`) ; sans rapport avec i |
| **Pas de l'environnement** | un appel à `planner.plan` puis à `env.step` ; un épisode Hopper en compte jusqu'à 1000 |
| **Processus direct q** | ajout progressif de bruit gaussien : τ⁰ → τᴺ |
| **Processus inverse p_θ** | débruitage appris : τᴺ → τ⁰, gaussien de moyenne μ et de covariance Σⁱ |
| **ε_θ** | le U-Net, qui prédit le bruit contenu dans τⁱ |
| **ᾱᵢ** | fraction de variance du signal qui reste au pas i : ᾱ ≈ 1 au début, ≈ 0 à la fin |
| **Σⁱ, β̃ᵢ** | variance du pas inverse i ; β̃₁ = 0, donc le dernier pas est déterministe |
| **Schéma cosinus** | choix des βᵢ (Nichol et Dhariwal 2021) |
| **Inpainting** | imposer certaines cases du tableau (s₀, le but) à chaque pas de débruitage ; le modèle complète le reste |
| **J_φ** | réseau qui prédit le retour actualisé d'une trajectoire, même bruitée |
| **Retour G_t** | somme actualisée des récompenses de t jusqu'à la fin de l'épisode (γ = 0,997) |
| **Guidage** | décaler la moyenne μ de α Σⁱ ∇J à chaque pas, pour favoriser les trajectoires à fort retour |
| **α (scale)** | intensité du guidage ; le pas réel vaut α Σⁱ |
| **EMA** | moyenne glissante exponentielle des poids, plus stable ; c'est elle qu'on utilise pour planifier |
| **Checkpoint** | fichier `checkpoint.pt` : poids θ et θ_EMA, optimiseur, normaliseur, config |
| **Normalisation** | mise à l'échelle par dimension avant l'entraînement ; la dé-normalisation est l'inverse, appliquée à l'action renvoyée |
| **Receding horizon** | re-planifier à chaque pas et n'exécuter que la 1re action du plan |
| **Open loop** | exécuter les H actions d'un plan sans re-planifier |
| **Warm start** | réutiliser les plans précédents, décalés d'un pas et re-bruités au niveau K, comme point de départ : K pas de débruitage au lieu de N (§5.4 ; §10.7) |
| **DDPM** | échantillonneur de l'Algorithme 1 : N pas de débruitage, chacun aléatoire (Ho et al. 2020) |
| **DDIM** | échantillonneur qui ne visite que S niveaux de bruit parmi N, avec le même réseau ; déterministe si η = 0 (Song et al. 2021 ; §10.8) |
| **η (eta)** | dose de hasard du DDIM : 0 = déterministe, 1 = autant de bruit que le DDPM |
| **Skip connection** | sortie d'un niveau de la descente, concaténée au niveau de même résolution dans la montée |
| **GroupNorm** | normalisation par groupes de canaux, calculée exemple par exemple (indépendante du batch) |
| **Mish** | activation x · tanh(softplus(x)) |
| **MPS** | backend GPU de PyTorch sur Mac (Apple Silicon) ; float32 seulement |

---

## 16. Annexe : comment les chiffres ont été vérifiés

- **Formes et paramètres.** Les formes des §5.6, §8.3 et §9.1, ainsi que les nombres de paramètres
  du §5.7, ont été obtenus en lançant le **vrai code** avec des hooks `register_forward_hook` sur
  chaque module. Le script est
  `/private/tmp/claude-501/s/420734047642/scratchpad/shapes.py`, dans un dossier temporaire hors du
  dépôt.
- **Constantes du schéma.** Les valeurs du §6.1 et du §9.5 viennent de `DiffusionSchedule(20)`.
- **Nombre de fenêtres.** Les comptes du §4.3 (69 et 99) viennent de `window_starts`.
- **Durées.** Les durées du §7.4 (15 ms par pas) et les latences du §10.6 (43 ms et 83 ms) ont été
  mesurées pendant les étapes 5 et 9 sur le MacBook Air (MPS).
- **Article.** L'Algorithme 1 et l'Annexe C ont été relus dans `docs/diffuser_paper.pdf`.
