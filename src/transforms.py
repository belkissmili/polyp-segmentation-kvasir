"""Augmentations (Albumentations 2.x) et normalisation ImageNet."""
import albumentations as A
from albumentations.pytorch import ToTensorV2

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def get_train_transform(size: int, augment: bool = True) -> A.Compose:
    """Redimensionne, augmente (si demande) puis normalise. Les masques suivent l'image."""
    ops = [A.Resize(size, size, interpolation=1, mask_interpolation=0)]  # bilineaire / plus proche voisin
    if augment:
        ops += [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-15, 15), p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=15, val_shift_limit=10, p=0.3),
            A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=5)], p=0.2),
        ]
    ops += [A.Normalize(mean=MEAN, std=STD), ToTensorV2()]
    return A.Compose(ops)


def get_eval_transform(size: int) -> A.Compose:
    """Validation / test : redimensionnement + normalisation seulement."""
    return get_train_transform(size, augment=False)
