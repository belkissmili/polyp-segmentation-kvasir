"""Fonctions utilitaires : graines, chemins, profils matériels, configuration."""
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
KVASIR_DIR = ROOT / "data" / "raw" / "Kvasir-SEG"
CVC_DIR = ROOT / "data" / "raw" / "CVC-ClinicDB" / "CVC-ClinicDB"
SPLITS_DIR = ROOT / "data" / "splits"

# Profils choisis automatiquement selon le materiel (cf. cahier des charges)
PROFILES = {
    "gpu": dict(img_size=352, batch_size=8, epochs=50, amp=True, num_workers=4, patience=10),
    "cpu": dict(img_size=256, batch_size=4, epochs=30, amp=False, num_workers=2, patience=8),
}


def seed_everything(seed: int = 42) -> None:
    """Fixe toutes les graines pour la reproductibilite."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config(path) -> dict:
    """Charge un YAML de config et complete avec le profil gpu/cpu detecte."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    profile = dict(PROFILES["gpu" if torch.cuda.is_available() else "cpu"])
    profile.update({k: v for k, v in cfg.items() if v is not None})
    profile["device"] = str(get_device())
    return profile
