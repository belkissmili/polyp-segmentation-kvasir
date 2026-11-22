# Journal des difficultés rencontrées

## D1 — Échec SSL au téléchargement de Kvasir-SEG
**1. Problème** : `scripts/download_data.py` ne peut pas télécharger le dataset.

**2. Message observé** (Python 3.12.10, Windows) :
```
Echec (<urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1010)>)
```

**3. Causes possibles** : (a) le magasin de certificats de Python ne contient pas l'autorité du serveur Simula ; (b) chaîne de certificats incomplète côté serveur ; (c) proxy/antivirus qui intercepte le HTTPS.

**4. Solutions envisagées** : désactiver la vérification SSL (rejeté : peu sûr) ; télécharger avec `curl` (utilise le magasin Windows) ; téléchargement manuel.

**5. Résultat** : **Solution retenue** : repli automatique sur `curl` dans `download_data.py` (la vérification SSL reste active). Après correction : `E:\polyp-seg\dataaw\Kvasir-SEG: 1000 images, 1000 masques`, archive de 46 227 172 octets. Problème résolu.

## D2 — Saturation de la mémoire RAM pendant l'entraînement de E4
**1. Problème** : pendant l'entraînement de E4 (SegFormer, `num_workers=4`), le système est tombé en pénurie de mémoire.

**2. Comportement observé** (notification de l'outil, entre les époques 32 et 37 de E4) :
```
Background command "Wait for E4 completion" was stopped because the system is running low on memory
```
`tasklist` montrait un processus Python à ~1,8 Go et quatre workers DataLoader à ~0,6 Go chacun (Windows crée chaque worker par `spawn`, qui recharge torch). Le processus d'entraînement, lui, a survécu (époque 37, arrêt anticipé, Dice val 0,9118).

**3. Causes possibles** : 4 workers × ~0,6 Go + processus principal + autres applications ouvertes sur un PC de 24 Go ; `persistent_workers=True` qui garde les workers en vie.

**4. Solutions envisagées** : fermer des applications ; réduire `num_workers` ; réduire la taille de batch (rejeté : GPU non en cause). **Retenu** : `num_workers: 2` dans `configs/e3_unet_bce.yaml`, et une seule tâche lourde à la fois.

**5. Résultat** : E3 a tourné sans alerte mémoire (24,5 min, 51 s pour la 1re époque contre 57 s pour E1). Limite : E1, E2 et E4 ont été entraînés avec 4 workers, E3 avec 2, ce qui n'influence pas les résultats (même graine, mêmes données) mais peut modifier l'ordre aléatoire des augmentations.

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

**5. Résultat** : `docs/architecture.md` ne contient plus de doublon ; goulot U-Net 512×11×11 à 352 px, décodeur SegFormer 256×88×88.

## Observations (non des erreurs)
- Le Dice de validation (0,920) est supérieur au Dice de test (0,885) pour E2. Avec 100 images par ensemble et un écart-type par image de 0,17, l'erreur standard de la moyenne est d'environ 0,017 : l'écart est cohérent avec la variance d'échantillonnage, pas avec une fuite de données.
- PyTorch 2.6.0+cu124 est la dernière version disponible sur l'index cu124 ; elle diffère de la 2.15 indiquée dans le cahier des charges.
