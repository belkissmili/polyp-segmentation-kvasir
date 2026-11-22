"""Cree une video a partir d'images CVC-ClinicDB consecutives (les frames sont numerotees dans l'ordre)."""
import argparse

import cv2

from src.dataset import cvc_pairs
from src.utils import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--fps", type=int, default=10); ap.add_argument("--out", default=str(ROOT / "results" / "cvc_input.mp4"))
    a = ap.parse_args()
    frames = [p for p, _ in cvc_pairs()][a.start:a.start + a.n]
    h, w = cv2.imread(str(frames[0])).shape[:2]
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
    for f in frames:
        vw.write(cv2.imread(str(f)))
    vw.release(); print(f"{len(frames)} images -> {a.out}")


if __name__ == "__main__":
    main()
