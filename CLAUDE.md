# Projet : réimplémentation de Diffuser (Janner et al., ICML 2022)

## Contexte
Projet noté de deep learning (CentraleSupélec), en binôme.
Je (Valentin) réimplémente le modèle et le planificateur (sections 3.1–3.3 + Annexe C de l'article).
Mon binôme fournit les jeux de données (.npz) et les environnements d'évaluation.
L'article est dans `docs/diffuser_paper.pdf`.

## Règles de travail (obligatoires)
1. UNE brique à la fois. Ne jamais commencer l'étape suivante sans mon accord explicite.
2. Avant d'écrire du code : expliquer l'idée simplement (exemple concret), puis proposer le plan
   de la brique et les tests. Attendre mon accord.
3. Écrire d'abord les tests (pytest), puis le code, puis lancer `pytest` et montrer la sortie.
4. Code écrit pour être compris par un étudiant : petites fonctions, docstrings, et commentaires qui
   renvoient à l'article (ex. `# Algorithme 1, ligne 8`, `# éq. (3)`, `# Annexe C.3`).
5. Tout écart à l'article est marqué `# ÉCART article: ...` avec la raison.
   Tout choix pris dans le code officiel et absent de l'article est marqué `# ÉCART article/code: ...`.
6. Si une information manque (version, détail non précisé par l'article), DEMANDER ou proposer une
   vérification. Ne jamais deviner en silence.
7. Pas de nouvelle dépendance sans mon accord. Autorisées : torch, numpy, pyyaml, pytest.
   INTERDIT : d4rl, mujoco, mujoco-py, gym/gymnasium (sauf accord).

## Référence
`refs/diffuser/` = code officiel (jannerm/diffuser, licence MIT), en LECTURE SEULE.
Commit de référence : `7ea422860cc0106e5ca5949d980f04b799d5462c` (branche `main`).
- Ne jamais l'importer, ni installer ses dépendances, ni copier de gros blocs.
- S'en servir pour lire les choix non précisés par l'article (fichiers utiles :
  `diffuser/models/temporal.py`, `diffuser/models/helpers.py`, `diffuser/models/diffusion.py`,
  `diffuser/sampling/`, `config/locomotion.py` ; branche `maze2d` pour l'inpainting du but).
- Citer le fichier et la ligne quand on s'en inspire.

## Contraintes matérielles
- MacBook Air M5, 16 Go de RAM : backend MPS. Le code doit aussi tourner sur CPU et CUDA.
- float32 partout (MPS ne supporte pas float64). Jamais `torch.float64` ni `np.float64` dans les tenseurs.
- Si une opération n'existe pas sur MPS : le signaler, et documenter `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- Taille du modèle, horizon H, nombre de pas de diffusion N et nombre de pas d'entraînement : tous
  configurables (`configs/default.yaml` = valeurs de l'article, `configs/small.yaml` = version Mac).

## Pièges à surveiller
- Indices de diffusion : article i ∈ {1..N}, code 0..N-1. Toujours commenter la convention.
- Signe du guidage : on MAXIMISE J, donc + α Σ ∇J.
- Normaliser les données à l'entraînement, dé-normaliser l'action avant de la renvoyer.
- Une fenêtre d'entraînement ne doit jamais chevaucher deux épisodes (terminals / timeouts).
- H doit être divisible par 2^(len(dim_mults)-1).
- EMA : évaluer et planifier avec les poids EMA, pas avec les poids bruts.

## Interfaces avec le binôme (figées)
- Données : .npz avec `observations (M,ds) float32`, `actions (M,da) float32`, `rewards (M,) float32`,
  `terminals (M,) bool`, `timeouts (M,) bool`, optionnel `goal_dims (k,) int`.
  Fin d'épisode à t si terminals[t] or timeouts[t].
- Planificateur : `Planner.reset()` et `Planner.plan(state: np.ndarray, goal: np.ndarray | None) -> np.ndarray`
  (entrées et sortie NON normalisées, float32 ; mode receding / open_loop / warm_start choisi dans la config).

## Plan (cocher au fur et à mesure)
- [x] 0 Squelette, device, config
- [x] 1 Données + normalisation
- [x] 2 Couches (embedding de i, Conv1dBlock, bloc résiduel, Down/Up)
- [x] 3 U-Net temporel
- [x] 4 Schéma cosinus + processus direct
- [x] 5 Perte + entraînement + EMA
- [x] 6 Échantillonnage + inpainting
- [x] 7 Modèle de retour J_φ
- [x] 8 Guidage (Algorithme 1)
- [x] 9 Planner horizon glissant
- [x] 10 Warm-start (option)
- [x] 11 Échantillonneur DDIM (en plus du DDPM, pour comparatifs)