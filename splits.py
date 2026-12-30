"""Recover the exact paper partitions from the published entity assignments."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATASETS = ("davis", "kiba")
PROTOCOLS = ("cold_drug6", "cold_protein6", "scaffold6", "umap6")


def folds(dataset, protocol, data=None):
    """Read the published registry or recover missing roles from frozen groups."""
    root = ROOT / "data" / dataset
    target = (data or ROOT / "data") / "splits" / dataset / protocol
    target.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(root / "pairs.csv", float_precision="round_trip")
    groups = np.asarray(json.loads((root / "groups.json").read_text())[protocol])
    entity = "protein_idx" if protocol == "cold_protein6" else "drug_idx"
    if set(groups) != set(range(6)) or set(pairs[entity]) != set(range(len(groups))):
        raise ValueError(f"Invalid assignment for {dataset}/{protocol}")
    group = groups[pairs[entity].to_numpy()]
    if not np.array_equal(pairs.pair_id, np.arange(len(pairs))):
        raise ValueError("Unexpected pair index")
    restored = 0
    for fold in range(6):
        test = group == fold
        valid = group == (fold + 1) % 6
        parts = []
        for role, mask in zip(("train", "valid", "test"), (~(test | valid), valid, test)):
            path = target / f"fold{fold}_{role}.csv"
            if not path.exists():
                tmp = path.with_suffix(".tmp")
                pairs.loc[mask, ["pair_id"]].to_csv(tmp, index=False)
                tmp.replace(path)
                restored += 1
            ids = pd.read_csv(path, usecols=["pair_id"], dtype=str).pair_id.to_numpy(dtype=np.int64)
            if not np.array_equal(ids, np.flatnonzero(mask)):
                raise ValueError(f"Unexpected partition or order: {path}. Restore the paper registry.")
            parts.append(pairs.iloc[ids].reset_index(drop=True))
        yield tuple(parts)
    print(dataset, protocol, "split files restored:", restored, "reused:", 18-restored, flush=True)


if __name__ == "__main__":
    for dataset in DATASETS:
        for protocol in PROTOCOLS:
            list(folds(dataset, protocol))
