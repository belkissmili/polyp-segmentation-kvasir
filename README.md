# Repérer les polypes colorectaux sur des images de coloscopie

Un polype est une petite excroissance de la paroi du côlon. La plupart sont bénins, mais certains évoluent en cancer, d'où l'intérêt de les repérer tôt. Dans ce projet de Vision par ordinateur avancée (3ᵉ année d'ingénieur), j'ai appris à un réseau de neurones à **dessiner le contour d'un polype** sur une image de coloscopie.

- **Entrée** : une image RGB de coloscopie.
- **Sortie** : un masque binaire (1 = polype), une superposition masque + contour, et la surface du polype en % de l'image.

J'ai mis face à face deux familles de modèles : un **U-Net avec encodeur ResNet34** (réseau convolutif, la référence classique) et un **SegFormer MiT-B0** (Transformer, plus récent et plus léger), pour voir lequel s'en sort le mieux, et surtout **pourquoi**.

> **C'est un outil de recherche et d'enseignement, pas un dispositif médical.** Il ne doit jamais servir à poser un diagnostic.

## Version

- **Version : v1.0** (tag git).
- **Commit de référence du code et des résultats : `ec354c2f07a629c4fc96c54b8fc65cf697bb8993`** (`ec354c2`). Tous les chiffres de ce document viennent des fichiers de `results/` à ce commit. Le tag `v1.0` est posé sur le commit suivant, qui ne change que ce README (un commit ne peut pas contenir son propre hash).
- Pour retrouver exactement cette version : `git clone https://github.com/belkissmili/polyp-segmentation-kvasir.git` puis `git checkout v1.0`.
- Poids des modèles E2 et E4 : disponibles dans la [release v1.0](https://github.com/belkissmili/polyp-segmentation-kvasir/releases/tag/v1.0) (voir « Les poids » plus bas).

## Ce que j'ai trouvé

J'ai testé six expériences (E1 à E6). Toutes les évaluations sont faites sur les **100 images de test de Kvasir-SEG** (graine 42, seuil 0,5), avec des prédictions remises à la taille d'origine de l'image, sauf E6 qui utilise un autre jeu de données. Le **Dice** et l'**IoU** mesurent le recouvrement entre le masque prédit et celui du médecin : 1 = identiques, 0 = rien en commun.

| Exp. | Modèle | Perte | Augmentations | Dice | IoU | Précision | Rappel | Temps/image* |
|---|---|---|---|---|---|---|---|---|
| E1 | U-Net ResNet34 | BCE+Dice | non | 0,839 ± 0,216 | 0,766 | 0,894 | 0,853 | 12,6 ms |
| E2 | U-Net ResNet34 | BCE+Dice | oui | **0,885 ± 0,171** | **0,823** | 0,916 | 0,902 | 13,8 ms |
| E3 | U-Net ResNet34 | BCE seule | oui | 0,867 ± 0,182 | 0,800 | 0,890 | 0,903 | 13,8 ms |
| E4 | SegFormer B0 | BCE+Dice | oui | 0,884 ± 0,158 | 0,818 | 0,910 | 0,889 | 11,8 ms |
| E5 | E2 + TTA | — | — | 0,890 ± 0,171 | 0,831 | 0,917 | 0,909 | 45,5 ms |

\* Mesuré sur une RTX 3050 Ti Laptop (4 Go), sans le chargement de l'image. Le ± est l'écart-type entre les images.

**Objectifs** : Dice ≥ 0,85 et IoU ≥ 0,75. Ils sont **atteints** (E2 : 0,885 / 0,823).

**E6, test externe** : j'ai aussi essayé les modèles, sans réentraînement, sur **CVC-ClinicDB** (612 images d'une autre source). E2 obtient un Dice de 0,844 (IoU 0,770), E4 un Dice de 0,837 (IoU 0,758). On perd environ 0,04 de Dice par rapport à Kvasir-SEG : le modèle généralise plutôt bien, avec un décalage de domaine modéré.

![Comparaison des expériences](results/figures/comparaison_modeles.png)

### Ce que j'en retiens, sans enjoliver

- **Les augmentations de données font le plus gros effet** (E1 → E2 : +0,046 de Dice). Avec seulement 800 images d'entraînement, montrer des versions retournées, tournées ou éclaircies des mêmes images aide beaucoup.
- **BCE+Dice vaut mieux que BCE seule** (+0,018). Le Dice pousse le modèle à bien couvrir le polype entier, et pas seulement à classer les pixels un par un.
- **U-Net et SegFormer font jeu égal** sur 100 images (l'erreur standard est d'environ 0,017, donc 0,001 d'écart ne veut rien dire). L'avantage de SegFormer est ailleurs : il est plus léger.
- **Le TTA et la suppression des petites taches n'apportent pas de gain fiable.** Le TTA (prédire sur l'image et ses versions retournées, puis moyenner) donne +0,005 sur le test, mais la validation ne le confirme pas (`results/metrics.csv`, lignes `*_val_probe`). Il coûte aussi 3 à 4 fois plus de temps.
- **Les petits polypes (< 5 % de l'image, n = 23)** ne sont pas plus mal segmentés qu'on ne le craignait : Dice de 0,876 (E2) contre 0,887 pour les grands.

Les autres figures (courbes d'apprentissage, meilleurs et pires cas, cartes d'erreurs, Dice selon la taille) sont dans `results/figures/`. Le schéma d'architecture est `docs/architecture_schema.png` et les dimensions mesurées des tenseurs sont dans `docs/architecture.md`.

### Et par rapport à la littérature ?

| Méthode | Dice | IoU | Taille d'entrée | Protocole de découpage |
|---|---|---|---|---|
| ResUNet (Jha et al., MMM 2020) ¹ | 0,7878 | 0,7778 | 320×320 | Kvasir-SEG seul, 80 / 10 / 10 % |
| U-Net (Ronneberger et al., 2015), rapporté par PraNet ² | 0,818 | 0,746 | non précisée | Kvasir + CVC-ClinicDB, 80 / 10 / 10 % |
| U-Net++ (Zhou et al., 2019), rapporté par PraNet ² | 0,821 | 0,743 | non précisée | Kvasir + CVC-ClinicDB, 80 / 10 / 10 % |
| PraNet (Fan et al., MICCAI 2020) ² | 0,898 | 0,840 | 352×352 | Kvasir + CVC-ClinicDB, 80 / 10 / 10 % |
| **Mon E2** (U-Net ResNet34 + aug.) | **0,885** | **0,823** | 352×352 | Kvasir-SEG seul, 800 / 100 / 100, graine 42 |
| **Mon E4** (SegFormer B0 + aug.) | 0,884 | 0,818 | 352×352 | Kvasir-SEG seul, 800 / 100 / 100, graine 42 |

¹ Jha et al., *Kvasir-SEG: A Segmented Polyp Dataset*, MMM 2020, Tableau 1, ligne « Test » : Dice 0,787763, IoU moyen 0,777771 (arXiv 1911.07069).
² Fan et al., *PraNet: Parallel Reverse Attention Network for Polyp Segmentation*, MICCAI 2020, Tableau 1, colonne Kvasir : mean Dice / mean IoU (arXiv 2006.11392). Valeurs relues dans l'article original ; elles sont identiques à celles du tableau reproduit sur [PMC9867760](https://pmc.ncbi.nlm.nih.gov/articles/PMC9867760/table/Tab2), page que je n'ai pas pu ouvrir (contrôle anti-robot).

**Il faut lire ce tableau avec prudence**, il n'est qu'indicatif :
- Les découpages ne sont pas les mêmes. Chaque article tire au hasard ses 10 % de test (graine non publiée) ; j'ai mes propres 100 images, tirées avec la graine 42.
- Avec ~100 images de test, l'erreur standard sur le Dice est d'environ 0,017 : des écarts de quelques millièmes ne sont pas significatifs.
- D'après l'article de PraNet, les images de Kvasir et de CVC-ClinicDB y sont découpées ensemble. Je n'entraîne que sur Kvasir-SEG, et mes tailles d'entrée, augmentations et pertes sont différentes.
- Je calcule le Dice et l'IoU image par image, à la taille d'origine, puis je fais la moyenne. Les autres articles ne précisent pas toujours leur calcul.

**Ce que je ne compare pas** : mon E6 sur CVC-ClinicDB est un test **externe** (aucune de ses images n'a servi à l'entraînement). Dans le protocole de PraNet, ce jeu entre dans l'entraînement et le test ; leurs scores sur ClinicDB ne sont donc pas comparables aux miens, et je ne les reproduis pas.

**Vérification sur CPU** : l'évaluation de E2 sur CPU donne exactement les mêmes scores qu'avec le GPU (validation : Dice 0,9220), à ~127 ms par image au lieu de ~14 ms (`results/metrics.csv`, lignes `*_cpu_*`, et `docs/DIFFICULTES.md` D6). Je n'ai **pas testé sous Linux** : le code utilise `pathlib` et aucun chemin en dur, mais ce n'est pas vérifié.

## La démo en vidéo

L'application Gradio permet de déposer une image de coloscopie, de choisir le modèle (U-Net ou SegFormer), puis de voir le contour du polype, le masque et la surface détectée. Si vous ne pouvez pas la lancer, [`results/demo_gradio.mp4`](results/demo_gradio.mp4) (environ 25 secondes) montre trois essais à la suite : U-Net, SegFormer, puis U-Net avec TTA. La vidéo est un peu saccadée, car elle est faite de captures d'écran assemblées. Deux autres vidéos montrent la prédiction sur une séquence de CVC-ClinicDB : `results/cvc_input.mp4` (l'entrée) et `results/cvc_prediction.mp4` (la sortie).

## Installation (testé sous Windows avec GPU ; CPU possible)

```bash
python -m venv .venv && .venv\Scripts\activate         # Linux : source .venv/bin/activate
# GPU NVIDIA (CUDA 12.4) :
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# ou CPU : pip install torch torchvision
pip install -r requirements.txt
python scripts/check_env.py
```

Les versions exactes que j'ai utilisées sont dans `requirements-lock.txt` (torch 2.6.0+cu124, segmentation-models-pytorch 0.6.0, albumentations 2.0.8, Python 3.12.10).

## Les données

Je ne redistribue **aucune image** : il faut les télécharger vous-même depuis leur source. Elles ne sont pas dans ce dépôt.

- **Kvasir-SEG** (1000 images + masques) : https://datasets.simula.no/kvasir-seg/ — usage recherche et enseignement. Jha et al., MMM 2020.
- **CVC-ClinicDB** (612 images, utilisé uniquement en test externe) : miroir https://huggingface.co/datasets/berkaytrhn/cvc-clinicdb. Bernal et al., 2015. Licence : la page du miroir indique « cvc-clinicdb-research-use » (« Released for research use »), une licence non standard sans texte joint. D'après les conditions du CVC (Barcelone) relevées par une recherche web, l'usage serait limité à la recherche et à l'enseignement, sans usage commercial, avec citation de Bernal et al. (2015). Je n'ai pas pu lire la page officielle ni l'accord du CVC (accès refusé), donc je ne peux pas le garantir : vérifiez avant toute réutilisation.

```bash
python scripts/download_data.py        # Kvasir-SEG -> data/raw/
# CVC-ClinicDB :
python -c "from huggingface_hub import snapshot_download as s; s('berkaytrhn/cvc-clinicdb', repo_type='dataset', local_dir='data/raw/CVC-ClinicDB', allow_patterns=['*.png'])"
python -m scripts.make_splits          # data/splits/*.csv (800 / 100 / 100, graine 42)
```

## Lancer le projet

```bash
python -m src.train --config configs/e2_unet_aug.yaml
python -m src.evaluate --config configs/e2_unet_aug.yaml --split test      # ou val, cvc ; options --tta, --min-area N
python -m scripts.make_figures
python -m scripts.inspect_masks                                           # valeurs des masques bruts
python -m scripts.print_shapes && python -m scripts.make_schema            # architecture
python -m app.app                                                          # démo Gradio
python -m scripts.frames_to_video && python -m scripts.predict_video       # vidéo
```

### Les poids des modèles

Les poids ne sont pas dans le dépôt, mais vous pouvez les télécharger depuis la [release v1.0](https://github.com/belkissmili/polyp-segmentation-kvasir/releases/tag/v1.0) sans rien réentraîner :

```bash
mkdir -p checkpoints/e2_unet_aug checkpoints/e4_segformer_aug
gh release download v1.0 --repo belkissmili/polyp-segmentation-kvasir --dir checkpoints
# puis, dans checkpoints/ : e2_best.pth -> e2_unet_aug/best.pth, e2_meta.json -> e2_unet_aug/meta.json,
#                          e4_best.pth -> e4_segformer_aug/best.pth, e4_meta.json -> e4_segformer_aug/meta.json
```

Sans `gh`, téléchargez simplement les quatre fichiers depuis la page de la release et placez-les à la main comme indiqué. Chaque `meta.json` donne le modèle et la taille d'entraînement (352 px), relus à l'inférence.

**Ces poids sont fournis uniquement pour la recherche et l'enseignement**, conformément aux conditions d'utilisation de Kvasir-SEG sur lequel ils ont été entraînés. Citation du jeu de données : Jha D., Smedsrud P.H., Riegler M.A., Halvorsen P., de Lange T., Johansen D., Johansen H.D., *Kvasir-SEG: A Segmented Polyp Dataset*, MMM 2020, https://datasets.simula.no/kvasir-seg/.

Si vous préférez réentraîner : `src.train` sur E2 et E4 prend environ 36 min et 27 min sur une RTX 3050 Ti, d'après `results/logs/`.

**Notebooks** (`notebooks/01_exploration.ipynb`, `02_results_analysis.ipynb`) : lancez Jupyter depuis le `.venv` activé. En ligne de commande : `python -m nbconvert --to notebook --execute --inplace notebooks/01_exploration.ipynb`. Évitez `python -m jupyter nbconvert`, qui appelle le Python du système (voir D5 dans `docs/DIFFICULTES.md`).

## Reproduire mes résultats

Graine 42, découpages commités (`data/splits/`), une config YAML par expérience (`configs/`), versions figées (`requirements-lock.txt`). Les journaux d'entraînement sont dans `results/logs/`. Sur GPU j'utilise la précision mixte (AMP) : vous pouvez donc obtenir des chiffres très légèrement différents d'un matériel à l'autre.

## Organisation du dépôt

`configs/` (une config par expérience) · `data/{raw,splits}/` (les images ne sont pas versionnées) · `src/` (modèles, perte, métriques, entraînement) · `scripts/` · `app/` (démo Gradio) · `notebooks/` · `checkpoints/` (non versionné) · `results/{logs,figures}/` · `docs/{architecture.md, architecture_schema.png, DIFFICULTES.md, captures/}`.

Le fichier **`docs/DIFFICULTES.md`** raconte honnêtement les problèmes que j'ai rencontrés (erreur SSL au téléchargement, mémoire saturée, taille d'image différente entre GPU et CPU, masques JPEG avec des valeurs parasites...) et comment je les ai réglés.

## Références

U-Net (Ronneberger et al., 2015) · ResNet (He et al., 2016) · SegFormer (Xie et al., 2021) · Kvasir-SEG (Jha et al., 2020) · CVC-ClinicDB (Bernal et al., 2015) · PraNet (Fan et al., 2020) · segmentation_models_pytorch · Albumentations.

Articles consultés pour la comparaison (valeurs relues dans les PDF originaux) :
- Jha et al., *Kvasir-SEG: A Segmented Polyp Dataset*, MMM 2020 — https://arxiv.org/abs/1911.07069
- Fan et al., *PraNet: Parallel Reverse Attention Network for Polyp Segmentation*, MICCAI 2020 — https://arxiv.org/abs/2006.11392
- Zhou et al., *UNet++: A Nested U-Net Architecture for Medical Image Segmentation*, IEEE TMI, 2019 (cité via PraNet).

## Auteurs

Projet réalisé par **Belkiss MILI** (compte GitHub : `belkissmili`), dans le cadre du cours de Vision par ordinateur avancée, 3ᵉ année d'ingénieur.

## Licence

Code sous licence MIT. Les jeux de données gardent leurs propres licences (voir plus haut).
