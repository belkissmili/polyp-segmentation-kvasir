"""Construction des modeles de segmentation (smp). Sortie = logits [B,1,H,W]."""
import segmentation_models_pytorch as smp


def build_model(name: str, pretrained: bool = True):
    """name : 'unet_resnet34' ou 'segformer_b0'."""
    weights = "imagenet" if pretrained else None
    if name == "unet_resnet34":
        return smp.Unet(encoder_name="resnet34", encoder_weights=weights, in_channels=3, classes=1)
    if name == "segformer_b0":
        return smp.Segformer(encoder_name="mit_b0", encoder_weights=weights, in_channels=3, classes=1)
    raise ValueError(f"modele inconnu : {name}")
