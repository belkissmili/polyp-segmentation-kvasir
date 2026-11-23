"""Affiche les valeurs uniques des masques BRUTS (avant seuil) et enregistre results/mask_values.txt."""
from collections import Counter

import cv2
import numpy as np

from src.dataset import cvc_pairs, kvasir_pairs
from src.utils import ROOT


def inspect(name, pairs):
    """Retourne les lignes de rapport pour un jeu de donnees."""
    values, shapes, frac_between, area_any, area_thr, unique_after = Counter(), Counter(), [], [], [], set()
    for _, mp in pairs:
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        u, c = np.unique(m, return_counts=True)
        values.update(u.tolist()); shapes[m.shape] += 1
        frac_between.append(100 * c[(u > 0) & (u < 255)].sum() / m.size)
        area_any.append(100 * (m > 0).mean())    # naif : tout pixel non nul = polype
        binary = (m > 127).astype(np.uint8)      # methode retenue (src/dataset.py::read_mask)
        area_thr.append(100 * binary.mean())
        unique_after.update(np.unique(binary).tolist())
    return [f"## {name} ({len(pairs)} masques)",
            f"valeurs distinctes sur l'ensemble : {len(values)} (min {min(values)}, max {max(values)})",
            f"masques contenant des valeurs intermediaires (0<v<255) : {sum(v > 0 for v in frac_between)}",
            f"part moyenne de pixels intermediaires par masque : {np.mean(frac_between):.3f} %",
            f"nb de formes differentes : {len(shapes)}",
            f"AVANT seuil (pixel > 0 = polype)  : surface moyenne {np.mean(area_any):.3f} % de l'image",
            f"APRES seuil (pixel > 127 = polype): surface moyenne {np.mean(area_thr):.3f} % de l'image",
            f"exces de surface sans seuil : +{np.mean(area_any) - np.mean(area_thr):.3f} point(s) de % en moyenne",
            f"valeurs uniques apres seuil : {sorted(unique_after)}", ""]


def main():
    lines = inspect("Kvasir-SEG (JPEG)", kvasir_pairs()) + inspect("CVC-ClinicDB (PNG)", cvc_pairs())
    lines.append("Conclusion : le seuil a 127 (src/dataset.py::read_mask) binarise ces valeurs en {0,1}.")
    (ROOT / "results" / "mask_values.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
