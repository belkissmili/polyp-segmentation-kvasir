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
- Comparaison avec la littérature : voir le tableau ci-dessous. Les protocoles diffèrent, elle n'est donc qu'indicative.

### Comparaison avec la littérature (Kvasir-SEG, jeu de test)

| Méthode | Dice | IoU | Taille d'entrée | Protocole de découpage |
|---|---|---|---|---|
| ResUNet (Jha et al., MMM 2020) ¹ | 0,7878 | 0,7778 | 320×320 | Kvasir-SEG seul, 80 / 10 / 10 % |
| U-Net (Ronneberger et al., 2015), rapporté par PraNet ² | 0,818 | 0,746 | non précisée | Kvasir + CVC-ClinicDB, 80 / 10 / 10 % |
| U-Net++ (Zhou et al., 2019), rapporté par PraNet ² | 0,821 | 0,743 | non précisée | Kvasir + CVC-ClinicDB, 80 / 10 / 10 % |
| PraNet (Fan et al., MICCAI 2020) ² | 0,898 | 0,840 | 352×352 | Kvasir + CVC-ClinicDB, 80 / 10 / 10 % |
| **Notre E2** (U-Net ResNet34 + aug.) | **0,885** | **0,823** | 352×352 | Kvasir-SEG seul, 800 / 100 / 100, graine 42 |
| **Notre E4** (SegFormer B0 + aug.) | 0,884 | 0,818 | 352×352 | Kvasir-SEG seul, 800 / 100 / 100, graine 42 |

¹ Jha et al., *Kvasir-SEG: A Segmented Polyp Dataset*, MMM 2020, Tableau 1, ligne « Test » : Dice 0,787763, IoU moyen 0,777771 (arXiv 1911.07069).
² Fan et al., *PraNet: Parallel Reverse Attention Network for Polyp Segmentation*, MICCAI 2020, Tableau 1, colonne Kvasir : mean Dice / mean IoU (arXiv 2006.11392). Valeurs relues dans l'article original ; elles sont identiques à celles du tableau reproduit sur [PMC9867760](https://pmc.ncbi.nlm.nih.gov/articles/PMC9867760/table/Tab2), page que je n'ai pas pu ouvrir (contrôle anti-robot).

**Pourquoi la comparaison n'est qu'indicative** :
- Les découpages ne sont pas les mêmes : chaque article tire au hasard ses 10 % de test (graine non publiée) ; nous avons nos propres 100 images, tirées avec la graine 42.
- Avec seulement ~100 images de test, l'erreur standard sur le Dice est d'environ 0,017 (écart-type par image ≈ 0,17 ; `results/metrics.csv`) : des écarts de quelques millièmes ne sont pas significatifs.
- D'après l'article de PraNet, les images de Kvasir et de CVC-ClinicDB y sont découpées ensemble en 80 / 10 / 10 %. Notre entraînement n'utilise que Kvasir-SEG et nos tailles d'entrée, augmentations et pertes diffèrent.
- Nous calculons le Dice et l'IoU image par image, à la taille d'origine, puis nous en faisons la moyenne ; le détail de calcul des autres articles n'est pas toujours précisé.

**Ce que nous ne comparons pas** : notre évaluation sur CVC-ClinicDB (E6, ci-dessus) est un **test externe** (aucune image de CVC-ClinicDB à l'entraînement). Dans le protocole de PraNet, ce jeu entre dans le découpage d'entraînement/test ; leurs scores sur ClinicDB ne sont donc pas comparables aux nôtres, et nous ne les reproduisons pas.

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
- **CVC-ClinicDB** (612 images, test externe uniquement) : miroir https://huggingface.co/datasets/berkaytrhn/cvc-clinicdb. Bernal et al., 2015. Licence : non vérifiée par nous, à consulter sur la page du jeu de données avant toute réutilisation.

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
Les poids (`checkpoints/`) ne sont pas dans le dépôt : pour lancer la démo ou l'évaluation, entraînez d'abord les modèles (`src.train` sur E2 et E4 : environ 36 min et 27 min sur une RTX 3050 Ti, d'après `results/logs/`). La publication des poids sur Hugging Face n'est pas faite pour l'instant. Chaque dossier de checkpoint contient chaque dossier contient `meta.json` (modèle et taille d'entraînement, relue à l'inférence).

**Notebooks** (`notebooks/01_exploration.ipynb`, `02_results_analysis.ipynb`) : lancer Jupyter depuis le `.venv` activé. Pour les exécuter en ligne de commande : `python -m nbconvert --to notebook --execute --inplace notebooks/01_exploration.ipynb` (et non `python -m jupyter nbconvert`, qui appelle le Python système — voir D5).

## Reproductibilité
Graine 42, découpages commités (`data/splits/`), une config YAML par expérience (`configs/`), versions figées. Les journaux d'entraînement sont dans `results/logs/`. L'AMP est utilisé sur GPU : les résultats peuvent varier légèrement d'un matériel à l'autre.

## Structure
`configs/ data/{raw,splits}/ src/ scripts/ app/ notebooks/ checkpoints/ results/{logs,figures}/ docs/{architecture.md,architecture_schema.png,DIFFICULTES.md,captures/}` — voir `docs/architecture.md` (dimensions des tenseurs) et `docs/DIFFICULTES.md`.

## Références
U-Net (Ronneberger et al., 2015) · ResNet (He et al., 2016) · SegFormer (Xie et al., 2021) · Kvasir-SEG (Jha et al., 2020) · CVC-ClinicDB (Bernal et al., 2015) · PraNet (Fan et al., 2020) · segmentation_models_pytorch · Albumentations.

Articles consultés pour la comparaison (valeurs relues dans les PDF originaux) :
- Jha et al., *Kvasir-SEG: A Segmented Polyp Dataset*, MMM 2020 — https://arxiv.org/abs/1911.07069
- Fan et al., *PraNet: Parallel Reverse Attention Network for Polyp Segmentation*, MICCAI 2020 — https://arxiv.org/abs/2006.11392
- Zhou et al., *UNet++: A Nested U-Net Architecture for Medical Image Segmentation*, IEEE TMI, 2019 (cité via PraNet).

## Licence
Code sous licence MIT. Les jeux de données ont leurs propres licences (voir ci-dessus).
