# Journal des difficultés rencontrées

## D1 — Échec SSL au téléchargement de Kvasir-SEG
**1. Problème** : `scripts/download_data.py` ne peut pas télécharger le dataset.

**2. Message observé** (Python 3.12.10, Windows) :
```
Echec (<urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1010)>)
```

**3. Causes possibles** : (a) le magasin de certificats de Python ne contient pas l'autorité du serveur Simula ; (b) chaîne de certificats incomplète côté serveur ; (c) proxy/antivirus qui intercepte le HTTPS.

**4. Solutions envisagées** : désactiver la vérification SSL (rejeté : peu sûr) ; télécharger avec `curl` (utilise le magasin Windows) ; téléchargement manuel.

**5. Résultat** : **Solution retenue** : repli automatique sur `curl` dans `download_data.py` (la vérification SSL reste active). Après correction : `E:\polyp-seg\data
aw\Kvasir-SEG: 1000 images, 1000 masques`, archive de 46 227 172 octets. Problème résolu.

**Capture** : `docs/captures/D1_ssl_erreur.txt`. *Note* : le 23/11/2026 l'erreur ne se reproduit plus (le téléchargement `urllib` réussit) ; la cause n'est pas vérifiée. Le texte « avant » provient de la sortie observée pendant la session.

## D2 — Saturation de la mémoire RAM pendant l'entraînement de E4
**1. Problème** : pendant l'entraînement de E4 (SegFormer, `num_workers=4`), le système est tombé en pénurie de mémoire.

**2. Comportement observé** (notification de l'outil, entre les époques 32 et 37 de E4) :
```
Background command "Wait for E4 completion" was stopped because the system is running low on memory
```
`tasklist` montrait un processus Python à ~1,8 Go et quatre workers DataLoader à ~0,6 Go chacun (Windows crée chaque worker par `spawn`, qui recharge torch). Le processus d'entraînement, lui, a survécu (époque 37, arrêt anticipé, Dice val 0,9118).

**3. Causes possibles** : 4 workers × ~0,6 Go + processus principal + autres applications ouvertes sur un PC de 24 Go ; `persistent_workers=True` qui garde les workers en vie.

**4. Solutions envisagées** : fermer des applications ; réduire `num_workers` ; réduire la taille de batch (rejeté : GPU non en cause). **Retenu** : `num_workers: 2` dans `configs/e3_unet_bce.yaml`, et une seule tâche lourde à la fois.

**5. Résultat** : E3 a tourné sans alerte mémoire (24,5 min, 51 s pour la 1re époque contre 57 s pour E1). **Capture** : `docs/captures/D2_e4_log_et_memoire.txt`. Limite : E1, E2 et E4 ont été entraînés avec 4 workers, E3 avec 2, ce qui n'influence pas les résultats (même graine, mêmes données) mais peut modifier l'ordre aléatoire des augmentations.

## D3 — Sorties inattendues dans `scripts/print_shapes.py`
**1. Problème** : le tableau des dimensions contenait une ligne en double, et SegFormer affichait un étage à 0 canal.

**2. Comportement observé** :
```
| sortie encodeur (derniere carte, goulot) | (512, 11, 11) |
| sortie encodeur (derniere carte, goulot) | (512, 11, 11) |
...
| encodeur etage 1 | (0, 176, 176) |      <- segformer_b0
```

**3. Causes** : (a) le hook sur `model.encoder` se déclenchait deux fois (appel direct de l'encodeur pour lister les étages, puis passage complet du modèle) ; (b) l'encodeur MiT de `segmentation-models-pytorch` renvoie un tenseur factice vide pour l'étage de résolution 1/2, qui n'existe pas dans un transformer hiérarchique.

**4. Solution** : `lines.clear()` après l'appel direct pour ne garder que le passage complet. L'étage à 0 canal est un comportement normal de la bibliothèque, il est conservé dans le tableau et expliqué ici.
*Écart de procédure* : la ligne en double a été corrigée avant d'être consignée ici (ce journal a été rédigé après coup à partir de la sortie observée).

**5. Résultat** : `docs/architecture.md` ne contient plus de doublon ; goulot U-Net 512×11×11 à 352 px, décodeur SegFormer 256×88×88. **Capture** (avant reproduit / après) : `docs/captures/D3_print_shapes.txt`.

## Observations (non des erreurs)
- Le Dice de validation (0,920) est supérieur au Dice de test (0,885) pour E2. Avec 100 images par ensemble et un écart-type par image de 0,17, l'erreur standard de la moyenne est d'environ 0,017 : l'écart est cohérent avec la variance d'échantillonnage, pas avec une fuite de données.
- PyTorch 2.6.0+cu124 est la dernière version disponible sur l'index cu124 ; elle diffère de la 2.15 indiquée dans le cahier des charges.

## D4 — Deux erreurs d'édition de `scripts/print_shapes.py` (23/11/2026)
**1. Problème** : en ajoutant le support de plusieurs tailles d'entrée (256 et 352 px), j'ai cassé le script deux fois de suite.

**2. Messages observés** :
```
NameError: name 'SIZE' is not defined        (print_shapes.py, ligne 33, dans main)
SyntaxError: unterminated string literal (detected at line 32)
```

**3. Causes** : (a) un remplacement de texte appliqué à moitié : la signature de `trace` avait changé (`SIZE` devenu paramètre) mais pas le corps de `main` ; (b) ma réparation par script a mal échappé les `
`, ce qui a coupé une chaîne en deux lignes.

**4. Solutions** : abandon des remplacements partiels ; réécriture complète et propre du fichier.

**5. Résultat** : `python -m scripts.print_shapes` s'exécute ; `docs/architecture.md` contient 4 sections (U-Net et SegFormer, à 352 et 256 px). Les dimensions du U-Net à 256 px (3×256×256 → 64×128×128 → 64×64×64 → 128×32×32 → 256×16×16 → 512×8×8 → décodeur 256×16×16 → 128×32×32 → 64×64×64 → 32×128×128 → 16×256×256 → 1×256×256) **confirment exactement** celles du cahier des charges. Ces erreurs ont été consignées après la correction. **Capture** : `docs/captures/D4_print_shapes_erreurs_edition.txt`.

## Notes sur les données
Valeurs uniques des masques bruts (`python -m scripts.inspect_masks` → `results/mask_values.txt`) : Kvasir-SEG (masques JPEG) a 19 valeurs distinctes, et les 1000 masques contiennent des valeurs intermédiaires (0 < v < 255), en moyenne 0,77 % des pixels. CVC-ClinicDB (PNG) a 114 valeurs distinctes et 138 masques sur 612 contiennent des valeurs intermédiaires (0,14 % des pixels). Le seuil à 127 est donc nécessaire pour obtenir des masques binaires {0,1}.

## D5 — Notebooks exécutés avec le mauvais Python (23/11/2026)
**1. Problème** : l'exécution de `notebooks/01_exploration.ipynb` échoue alors que les scripts fonctionnent.

**2. Messages observés** :
```
ModuleNotFoundError: No module named 'cv2'
jupyter_client.kernelspec.NoSuchKernel: No such kernel named polyp-seg
File "C:\Users\ASUS\AppData\Local\Programs\Python\Python312\Lib\site-packages\jupyter_client\manager.py" ...
```

**3. Causes** : `.venv\Scripts\python.exe -m jupyter nbconvert` ne lance pas le code du `.venv` : `python -m jupyter` redirige vers l'exécutable `jupyter-nbconvert` trouvé dans le `PATH`, c'est-à-dire celui du Python système, qui n'a pas OpenCV et ne voit pas le noyau enregistré dans le `.venv`.

**4. Solutions envisagées** : installer OpenCV dans le Python système (rejeté : pollue l'environnement et casse la reproductibilité) ; enregistrer un noyau global (rejeté : modifie la configuration utilisateur). **Retenu** : noyau installé dans le `.venv` (`ipykernel install --prefix .venv --name polyp-seg`) et appel direct `.venv\Scripts\python.exe -m nbconvert --execute --ExecutePreprocessor.kernel_name=polyp-seg`.

**5. Résultat** : les deux notebooks s'exécutent sans erreur (0 cellule en erreur, 6 et 14 sorties enregistrées). Dans le README : lancer Jupyter depuis le `.venv` activé. **Capture** : `docs/captures/D5_notebooks_mauvais_python.txt`.

## D6 — Taille d'entrée incohérente entre entraînement (GPU) et inférence (CPU) (23/11/2026)
**1. Problème** : en testant le projet sans GPU, l'évaluation donne des résultats nettement plus faibles.

**2. Comportement observé** (`CUDA_VISIBLE_DEVICES=-1`, E2, validation, 100 images) :
```
load_config -> cuda: False | device: cpu | img_size: 256 | batch: 4 | amp: False | workers: 2
E2 validation, GPU (352 px)                : Dice 0,9220 | IoU 0,8682
E2 validation, CPU (256 px, avant correctif): Dice 0,8911 | IoU 0,8297   (ligne e2_unet_aug_cpu_avant_correctif de metrics.csv)
```

**3. Causes** : `load_config()` choisit la taille d'image d'après le matériel actuel (profil CPU = 256 px). Or les poids ont été entraînés à 352 px (profil GPU). `evaluate`, `predict_video` et l'application relisent cette taille au lieu de celle utilisée à l'entraînement.

**4. Solutions envisagées** : forcer `img_size: 352` dans chaque YAML (rejeté : casse le profil CPU pour l'entraînement) ; **retenu** : `src/train.py` enregistre `checkpoints/<exp>/meta.json` (modèle + taille d'entraînement), et l'inférence (`load_config(..., inference=True)`) relit cette taille. Les 4 checkpoints existants reçoivent leur `meta.json` (352 px, profil GPU utilisé pour E1 à E4).

**5. Résultat** (mesuré, `results/metrics.csv`, E2, validation, CPU) :
```
avant correctif : Dice 0,8911 | IoU 0,8297   (256 px)
apres correctif : Dice 0,9220 | IoU 0,8682   (352 px lu dans meta.json) = identique au GPU
```
Temps d'inférence CPU : ~127 ms/image (contre ~14 ms sur GPU). Le problème est résolu pour l'évaluation, la vidéo et la démo. **Capture** : `docs/captures/D6_taille_entree_cpu.txt`.

*Incident de manipulation (23/11/2026)* : en dédoublonnant `results/metrics.csv` sur (`experiment`, `split`), j'ai supprimé par erreur 4 lignes légitimes (les variantes TTA/min-area de la validation partagent le même nom `e2_unet_aug_val_probe`). Fichier restauré depuis `git show HEAD:results/metrics.csv` puis complété avec les 2 lignes CPU : 14 + 2 = 16 lignes, aucune valeur modifiée.

## D7 — Masques JPEG non binaires (valeurs parasites)
**1. Problème** : les masques de vérité terrain de Kvasir-SEG ne sont pas binaires, alors que la perte, le Dice et l'IoU supposent des masques {0,1}.

**2. Comportement observé** (`python -m scripts.inspect_masks` → `results/mask_values.txt`, copie dans `docs/captures/D7_masques_valeurs.txt`) :
```
Kvasir-SEG (JPEG)    : 19 valeurs distinctes (0 à 255) ; 1000 masques sur 1000 contiennent des valeurs
                       intermediaires (0<v<255), 0,767 % des pixels en moyenne
CVC-ClinicDB (PNG)   : 114 valeurs distinctes ; 138 masques sur 612 contiennent des valeurs intermediaires
```

**3. Causes possibles** : la compression JPEG avec perte (blocs 8×8) crée des valeurs de transition autour du contour du polype ; pour CVC-ClinicDB (PNG, sans perte), la cause n'est pas vérifiée (hypothèse : redimensionnement ou anti-crénelage lors de la création des masques).

**4. Solutions envisagées** : (a) considérer tout pixel non nul comme polype (rejeté : épaissit systématiquement le contour) ; (b) seuil à 127 (retenu, `src/dataset.py::read_mask`, conforme au cahier des charges) ; (c) convertir les masques en PNG propres (rejeté : modifierait les données d'origine). L'interpolation du masque lors du redimensionnement est « plus proche voisin », pour ne pas recréer de valeurs intermédiaires.

**5. Résultat (avant / après seuil, mesuré)** :
```
Kvasir-SEG   : surface moyenne 15,782 % (pixel > 0)   ->  15,391 % (pixel > 127) ; valeurs uniques apres seuil : [0, 1]
CVC-ClinicDB : surface moyenne  9,300 % (pixel > 0)   ->   9,166 % (pixel > 127) ; valeurs uniques apres seuil : [0, 1]
```
Sans seuil, la surface des polypes serait surestimée de +0,39 point de % (Kvasir) et les masques ne seraient pas binaires. `scripts/check_augment.py` vérifie en plus que les masques augmentés ne contiennent que {0, 1}.
*Remarque* : ce comportement était anticipé par le cahier des charges (seuil à 127) ; il a été vérifié et quantifié ici plutôt que découvert à la suite d'un plantage.
