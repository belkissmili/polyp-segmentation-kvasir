"""Affiche (hooks) les dimensions reelles des tenseurs des deux modeles -> docs/architecture.md."""
import torch

from src.models import build_model
from src.utils import ROOT

SIZE = 352


def trace(name: str) -> list[str]:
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
    # Cartes intermediaires de l'encodeur
    with torch.no_grad():
        feats = model.encoder(torch.zeros(1, 3, SIZE, SIZE))
        lines.clear()  # on ne garde que les lignes du passage complet ci-dessous
        model(torch.zeros(1, 3, SIZE, SIZE))
    for h in hooks:
        h.remove()
    enc = [f"| encodeur etage {i} | {tuple(f.shape[1:])} |" for i, f in enumerate(feats)]
    return [f"| entree | (3, {SIZE}, {SIZE}) |"] + enc + lines


def main():
    md = ["# Architecture : dimensions reelles des tenseurs (sans batch)\n",
          f"Mesure par hooks avec une entree 3x{SIZE}x{SIZE}.\n",
          "Perte : `L = 0,5 * BCEWithLogits + 0,5 * DiceLoss(binary)`.\n"]
    for name in ("unet_resnet34", "segformer_b0"):
        rows = trace(name)
        md += [f"\n## {name}\n", "| etape | forme (C,H,W) |", "|---|---|"] + rows
        n = sum(p.numel() for p in build_model(name, pretrained=False).parameters())
        md.append(f"\nParametres : {n / 1e6:.2f} M")
        print(name, "\n" + "\n".join(rows))
    (ROOT / "docs" / "architecture.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
