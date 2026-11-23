"""Affiche (hooks) les dimensions reelles des tenseurs des deux modeles -> docs/architecture.md."""
import torch

from src.models import build_model
from src.utils import ROOT


def trace(name: str, size: int) -> list[str]:
    """Retourne les lignes du tableau des formes (C,H,W) pour une entree size x size."""
    model = build_model(name, pretrained=False).eval()
    lines, hooks = [], []

    def make(label):
        def hook(_m, _i, out):
            o = out[-1] if isinstance(out, (list, tuple)) else out
            lines.append(f"| {label} | {tuple(o.shape[1:])} |")
        return hook

    hooks.append(model.encoder.register_forward_hook(make("sortie encodeur (derniere carte, goulot)")))
    hooks.append(model.decoder.register_forward_hook(make("sortie decodeur")))
    hooks.append(model.segmentation_head.register_forward_hook(make("sortie finale (logits)")))
    blocks = getattr(model.decoder, "blocks", [])  # etages du decodeur U-Net
    for i, b in enumerate(blocks):
        hooks.append(b.register_forward_hook(make(f"decodeur bloc {i}")))
    with torch.no_grad():
        feats = model.encoder(torch.zeros(1, 3, size, size))  # cartes de chaque etage
        lines.clear()  # on ne garde que les lignes du passage complet ci-dessous
        model(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    enc = [f"| encodeur etage {i} | {tuple(f.shape[1:])} |" for i, f in enumerate(feats)]
    return [f"| entree | (3, {size}, {size}) |"] + enc + lines


def main():
    md = ["# Architecture : dimensions reelles des tenseurs (sans batch)\n",
          "**Resolution reellement utilisee pour l'entrainement et l'evaluation de tous les modeles "
          "(E1 a E6) : 352 x 352 (profil GPU).** Les sections 1 et 2 ci-dessous sont donc la reference.\n",
          "Les sections 3 et 4 (256 x 256, profil CPU) ne servent qu'a confirmer les dimensions attendues par le "
          "cahier des charges ; aucun modele presente n'a ete entraine a cette taille.\n",
          "Mesure par hooks, entree RGB normalisee ImageNet.\n",
          "Perte : `L = 0,5 * BCEWithLogits + 0,5 * DiceLoss(binary)`.\n",
          "Schema (dimensions a 352 px) : `architecture_schema.png`.\n"]
    plan = [(352, "unet_resnet34", "1. U-Net ResNet34 - 352x352 (RESOLUTION D'ENTRAINEMENT)"),
            (352, "segformer_b0", "2. SegFormer MiT-B0 - 352x352 (RESOLUTION D'ENTRAINEMENT)"),
            (256, "unet_resnet34", "3. U-Net ResNet34 - 256x256 (reference cahier des charges / profil CPU)"),
            (256, "segformer_b0", "4. SegFormer MiT-B0 - 256x256 (profil CPU)")]
    for size, name, title in plan:
        rows = trace(name, size)
        md += [f"\n## {title}\n", "| etape | forme (C,H,W) |", "|---|---|"] + rows
        n = sum(p.numel() for p in build_model(name, pretrained=False).parameters())
        md.append(f"\nParametres : {n / 1e6:.2f} M")
        print(name, size, "\n" + "\n".join(rows))
    (ROOT / "docs" / "architecture.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
