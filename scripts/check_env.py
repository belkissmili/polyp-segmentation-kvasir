"""Enregistre les versions et le device dans results/env.txt."""
import os
import platform
import subprocess
from importlib import metadata
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
PKGS = ["torch", "torchvision", "segmentation-models-pytorch", "albumentations",
        "opencv-python", "numpy", "pandas", "gradio", "timm", "huggingface-hub"]


def main():
    lines = [f"OS: {platform.platform()}", f"Python: {platform.python_version()}",
             f"CPU cores: {os.cpu_count()}",
             f"CUDA disponible: {torch.cuda.is_available()}"]
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        lines += [f"GPU: {p.name}", f"VRAM: {p.total_memory / 1024**3:.1f} Go",
                  f"CUDA (torch): {torch.version.cuda}"]
    for pkg in PKGS:
        try:
            lines.append(f"{pkg}: {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{pkg}: NON INSTALLE")
    out = ROOT / "results" / "env.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
