"""Affiche les valeurs uniques des masques BRUTS (avant seuil) et enregistre results/mask_values.txt."""
from collections import Counter

import cv2
import numpy as np

from src.dataset import cvc_pairs, kvasir_pairs
from src.utils import ROOT


def inspect(name, pairs):
    """Retourne les lignes de rapport pour un jeu de donnees."""
    values, shapes, frac_between = Counter(), Counter(), []
    for _, mp in pairs:
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        u, c = np.unique(m, return_counts=True)
        values.update(u.tolist()); shapes[m.shape] += 1
        frac_between.append(100 * c[(u > 0) & (u < 255)].sum() / m.size)
    return [f"## {name} ({len(pairs)} masques)",
            f"valeurs distinctes sur l'ensemble : {len(values)} (min {min(values)}, max {max(values)})",
            f"masques contenant des valeurs intermediaires (0<v<255) : {sum(v > 0 for v in frac_between)}",
            f"part moyenne de pixels intermediaires par masque : {np.mean(frac_between):.3f} %",
            f"nb de formes differentes : {len(shapes)}",
            f"pixels > 127 (polype apres seuil) en moyenne : voir results/kvasir_stats.json (surface %)", ""]


def main():
    lines = inspect("Kvasir-SEG (JPEG)", kvasir_pairs()) + inspect("CVC-ClinicDB (PNG)", cvc_pairs())
    lines.append("Conclusion : le seuil a 127 (src/dataset.py::read_mask) binarise ces valeurs en {0,1}.")
    (ROOT / "results" / "mask_values.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
