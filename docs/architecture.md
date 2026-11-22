# Architecture : dimensions reelles des tenseurs (sans batch)

Mesure par hooks avec une entree 3x352x352.

Perte : `L = 0,5 * BCEWithLogits + 0,5 * DiceLoss(binary)`.


## unet_resnet34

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
| sortie decodeur | (16, 352, 352) |
| sortie finale (logits) | (1, 352, 352) |

Parametres : 24.44 M

## segformer_b0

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