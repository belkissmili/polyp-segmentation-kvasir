# Architecture : dimensions reelles des tenseurs (sans batch)

**Resolution reellement utilisee pour l'entrainement et l'evaluation de tous les modeles (E1 a E6) : 352 x 352 (profil GPU).** Les sections 1 et 2 ci-dessous sont donc la reference.

Les sections 3 et 4 (256 x 256, profil CPU) ne servent qu'a confirmer les dimensions attendues par le cahier des charges ; aucun modele presente n'a ete entraine a cette taille.

Mesure par hooks, entree RGB normalisee ImageNet.

Perte : `L = 0,5 * BCEWithLogits + 0,5 * DiceLoss(binary)`.

Schema (dimensions a 352 px) : `architecture_schema.png`.


## 1. U-Net ResNet34 - 352x352 (RESOLUTION D'ENTRAINEMENT)

| etape | forme (C,H,W) |
|---|---|
| entree | (3, 352, 352) |
| encodeur etage 0 | (3, 352, 352) |
| encodeur etage 1 | (64, 176, 176) |
| encodeur etage 2 | (64, 88, 88) |
| encodeur etage 3 | (128, 44, 44) |
| encodeur etage 4 | (256, 22, 22) |
| encodeur etage 5 | (512, 11, 11) |
| sortie encodeur (derniere carte, goulot) | (512, 11, 11) |
| decodeur bloc 0 | (256, 22, 22) |
| decodeur bloc 1 | (128, 44, 44) |
| decodeur bloc 2 | (64, 88, 88) |
| decodeur bloc 3 | (32, 176, 176) |
| decodeur bloc 4 | (16, 352, 352) |
| sortie decodeur | (16, 352, 352) |
| sortie finale (logits) | (1, 352, 352) |

Parametres : 24.44 M

## 2. SegFormer MiT-B0 - 352x352 (RESOLUTION D'ENTRAINEMENT)

| etape | forme (C,H,W) |
|---|---|
| entree | (3, 352, 352) |
| encodeur etage 0 | (3, 352, 352) |
| encodeur etage 1 | (0, 176, 176) |
| encodeur etage 2 | (32, 88, 88) |
| encodeur etage 3 | (64, 44, 44) |
| encodeur etage 4 | (160, 22, 22) |
| encodeur etage 5 | (256, 11, 11) |
| sortie encodeur (derniere carte, goulot) | (256, 11, 11) |
| sortie decodeur | (256, 88, 88) |
| sortie finale (logits) | (1, 352, 352) |

Parametres : 3.71 M

## 3. U-Net ResNet34 - 256x256 (reference cahier des charges / profil CPU)

| etape | forme (C,H,W) |
|---|---|
| entree | (3, 256, 256) |
| encodeur etage 0 | (3, 256, 256) |
| encodeur etage 1 | (64, 128, 128) |
| encodeur etage 2 | (64, 64, 64) |
| encodeur etage 3 | (128, 32, 32) |
| encodeur etage 4 | (256, 16, 16) |
| encodeur etage 5 | (512, 8, 8) |
| sortie encodeur (derniere carte, goulot) | (512, 8, 8) |
| decodeur bloc 0 | (256, 16, 16) |
| decodeur bloc 1 | (128, 32, 32) |
| decodeur bloc 2 | (64, 64, 64) |
| decodeur bloc 3 | (32, 128, 128) |
| decodeur bloc 4 | (16, 256, 256) |
| sortie decodeur | (16, 256, 256) |
| sortie finale (logits) | (1, 256, 256) |

Parametres : 24.44 M

## 4. SegFormer MiT-B0 - 256x256 (profil CPU)

| etape | forme (C,H,W) |
|---|---|
| entree | (3, 256, 256) |
| encodeur etage 0 | (3, 256, 256) |
| encodeur etage 1 | (0, 128, 128) |
| encodeur etage 2 | (32, 64, 64) |
| encodeur etage 3 | (64, 32, 32) |
| encodeur etage 4 | (160, 16, 16) |
| encodeur etage 5 | (256, 8, 8) |
| sortie encodeur (derniere carte, goulot) | (256, 8, 8) |
| sortie decodeur | (256, 64, 64) |
| sortie finale (logits) | (1, 256, 256) |

Parametres : 3.71 M