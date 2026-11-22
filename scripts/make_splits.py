"""Cree les decoupages 800/100/100 (Kvasir, graine 42) et la liste complete CVC-ClinicDB."""
import numpy as np
import pandas as pd

from src.dataset import cvc_pairs, kvasir_pairs
from src.utils import SPLITS_DIR


def main(seed: int = 42):
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    names = np.array([p.name for p, _ in kvasir_pairs()])
    idx = np.random.RandomState(seed).permutation(len(names))
    parts = {"train": idx[:800], "val": idx[800:900], "test": idx[900:]}
    for k, v in parts.items():
        pd.DataFrame({"name": names[v]}).to_csv(SPLITS_DIR / f"kvasir_{k}.csv", index=False)
        print(f"kvasir_{k}: {len(v)}")
    pd.DataFrame({"name": [p.name for p, _ in cvc_pairs()]}).to_csv(SPLITS_DIR / "cvc_test.csv", index=False)
    print("cvc_test:", len(cvc_pairs()))
    assert not set(names[parts["train"]]) & set(names[parts["test"]])


if __name__ == "__main__":
    main()
