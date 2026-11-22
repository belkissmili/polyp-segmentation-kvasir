"""Telecharge Kvasir-SEG vers data/raw/kvasir-seg/ et verifie 1000 paires image/masque."""
import subprocess
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"
RAW = ROOT / "data" / "raw"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    zpath = RAW / "kvasir-seg.zip"
    if not zpath.exists():
        print("Telechargement de", URL)
        try:
            urllib.request.urlretrieve(URL, zpath)
        except Exception as e:  # noqa: BLE001
            # Secours : curl utilise le magasin de certificats du systeme (cf. D1)
            print("urllib a echoue, essai avec curl :", e)
            subprocess.run(["curl", "-sS", "-L", "-o", str(zpath), URL], check=False)
        if not zpath.exists() or zpath.stat().st_size < 1_000_000:
            raise SystemExit("Echec. Telechargez manuellement kvasir-seg.zip "
                             f"depuis https://datasets.simula.no/kvasir-seg/ et placez-le dans {RAW}")
    if not (RAW / "kvasir-seg").exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(RAW)
    base = next(RAW.glob("**/images")).parent
    imgs = sorted((base / "images").glob("*.jpg"))
    masks = sorted((base / "masks").glob("*.jpg"))
    assert [p.name for p in imgs] == [p.name for p in masks], "images/masques non appaires"
    print(f"{base}: {len(imgs)} images, {len(masks)} masques")
    assert len(imgs) == 1000, "attendu 1000 paires"


if __name__ == "__main__":
    main()
