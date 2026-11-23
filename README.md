# Segmentation automatique des polypes colorectaux (coloscopie)

Projet de Vision par ordinateur avancée (3ᵉ année ingénieur). Entrée : une image RGB de coloscopie.
Sortie : un masque binaire (1 = polype), une superposition masque + contour et la surface du polype en %.

> **Outil de recherche, pas un dispositif médical.**

## Résultats (tous issus de `results/metrics.csv`)

Kvasir-SEG, jeu de test (100 images, graine 42, seuil 0,5, prédictions remises à la taille d'origine) :

| Exp. | Modèle | Perte | Aug. | Dice | IoU | Précision | Rappel | Temps/image* |
|---|---|---|---|---|---|---|---|---|
| E1 | U-Net ResNet34 | BCE+Dice | non | 0,839 ± 0,216 | 0,766 | 0,894 | 0,853 | 12,6 ms |
| E2 | U-Net ResNet34 | BCE+Dice | oui | **0,885 ± 0,171** | **0,823** | 0,916 | 0,902 | 13,8 ms |
| E3 | U-Net ResNet34 | BCE | oui | 0,867 ± 0,182 | 0,800 | 0,890 | 0,903 | 13,8 ms |
| E4 | SegFormer B0 | BCE+Dice | oui | 0,884 ± 0,158 | 0,818 | 0,910 | 0,889 | 11,8 ms |
| E5 | E2 + TTA | — | — | 0,890 ± 0,171 | 0,831 | 0,917 | 0,909 | 45,5 ms |

\* RTX 3050 Ti Laptop (4 Go), sans le chargement de l'image. ± = écart-type entre images.

Objectifs : Dice ≥ 0,85 et IoU ≥ 0,75 → **atteints** (E2 : 0,885 / 0,823).

**Généralisation sans réentraînement sur CVC-ClinicDB (612 images)** : E2 Dice 0,844 / IoU 0,770 ; E4 Dice 0,837 / IoU 0,758.
La perte de ~0,04 de Dice par rapport à Kvasir-SEG montre un décalage de domaine modéré.

Constats honnêtes :
- Les augmentations apportent le gain le plus net (E1 → E2 : +0,046 de Dice).
- BCE+Dice est meilleure que BCE seule (+0,018), avec un rappel équivalent.
- U-Net et SegFormer sont statistiquement équivalents sur 100 images (erreur standard ≈ 0,017), SegFormer étant plus léger.
- Le TTA (+0,005) et la suppression des petites composantes n'apportent pas de gain fiable : la validation ne les confirme pas (`results/metrics.csv`, lignes `*_val_probe`).
- Dice sur les petits polypes (< 5 % de l'image, n = 23) : 0,876 (E2) contre 0,887 pour les grands.
- Comparaison avec la littérature (PraNet, etc.) : les protocoles (découpage, taille d'entrée) diffèrent, elle n'est donc pas directe.

Figures : `results/figures/` (courbes, comparaison, meilleurs/pires cas, cartes d'erreurs, Dice selon la taille). Schéma d'architecture : `docs/architecture_schema.png` ; dimensions mesurées des tenseurs : `docs/architecture.md`.

**Vérification CPU** : sur CPU, l'évaluation de E2 donne exactement les mêmes scores qu'avec le GPU (validation : Dice 0,9220), à ~127 ms/image au lieu de ~14 ms (`results/metrics.csv`, lignes `*_cpu_*` ; voir `docs/DIFFICULTES.md` D6). Le projet n'a pas été testé sous Linux (code écrit avec `pathlib` et sans chemin en dur).

## Installation (Windows / Linux)

```bash
python -m venv .venv && .venv\Scripts\activate         # Linux : source .venv/bin/activate
# GPU NVIDIA (CUDA 12.4) :
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# ou CPU : pip install torch torchvision
pip install -r requirements.txt
python scripts/check_env.py
```
Versions exactes utilisées : `requirements-lock.txt` (torch 2.6.0+cu124, segmentation-models-pytorch 0.6.0, albumentations 2.0.8, Python 3.12.10).

## Données

- **Kvasir-SEG** (1000 images + masques) : https://datasets.simula.no/kvasir-seg/ — usage recherche/enseignement. Jha et al., MMM 2020.
- **CVC-ClinicDB** (612 images, test externe uniquement) : miroir https://huggingface.co/datasets/berkaytrhn/cvc-clinicdb. Bernal et al., 2015.

```bash
python scripts/download_data.py        # Kvasir-SEG -> data/raw/
# CVC-ClinicDB : python -c "from huggingface_hub import snapshot_download as s; s('berkaytrhn/cvc-clinicdb', repo_type='dataset', local_dir='data/raw/CVC-ClinicDB', allow_patterns=['*.png'])"
python -m scripts.make_splits          # data/splits/*.csv (800/100/100, graine 42)
```

## Commandes

```bash
python -m src.train --config configs/e2_unet_aug.yaml
python -m src.evaluate --config configs/e2_unet_aug.yaml --split test      # ou val, cvc ; --tta ; --min-area N
python -m scripts.make_figures
python -m scripts.inspect_masks                                           # valeurs des masques bruts
python -m scripts.print_shapes && python -m scripts.make_schema            # architecture
python -m app.app                                                          # démo Gradio
python -m scripts.frames_to_video && python -m scripts.predict_video       # vidéo
```
Les poids (`checkpoints/`) ne sont pas dans le dépôt ; chaque dossier contient `meta.json` (modèle et taille d'entraînement, relue à l'inférence).

**Notebooks** (`notebooks/01_exploration.ipynb`, `02_results_analysis.ipynb`) : lancer Jupyter depuis le `.venv` activé. Pour les exécuter en ligne de commande : `python -m nbconvert --to notebook --execute --inplace notebooks/01_exploration.ipynb` (et non `python -m jupyter nbconvert`, qui appelle le Python système — voir D5).

## Reproductibilité
Graine 42, découpages commités (`data/splits/`), une config YAML par expérience (`configs/`), versions figées. Les journaux d'entraînement sont dans `results/logs/`. L'AMP est utilisé sur GPU : les résultats peuvent varier légèrement d'un matériel à l'autre.

## Structure
`configs/ data/{raw,splits}/ src/ scripts/ app/ notebooks/ checkpoints/ results/{logs,figures}/ docs/{architecture.md,architecture_schema.png,DIFFICULTES.md,captures/}` — voir `docs/architecture.md` (dimensions des tenseurs) et `docs/DIFFICULTES.md`.

## Références
U-Net (Ronneberger et al., 2015) · ResNet (He et al., 2016) · SegFormer (Xie et al., 2021) · Kvasir-SEG (Jha et al., 2020) · CVC-ClinicDB (Bernal et al., 2015) · PraNet (Fan et al., 2020) · segmentation_models_pytorch · Albumentations.

## Licence
Code sous licence MIT. Les jeux de données ont leurs propres licences (voir ci-dessus).
