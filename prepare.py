"""Prepare or reuse the frozen partitions and seven MANTA similarity views."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

from splits import ROOT, DATASETS, PROTOCOLS, folds
from similarity import cosine_01, rbf_similarity, standardize_train_entities, smith_waterman, tanimoto


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def inputs(dataset, rebuilt=False):
    with np.load(ROOT / "data" / dataset / "features.npz") as archive:
        f = dict(archive)
    if rebuilt:
        with np.load(ROOT / "rebuilt" / (dataset + ".npz")) as new:
            for key in ("gin", "esm"):
                f[key] = new[key]
    return f


def prepare(dataset, protocols, features, data, limit=6):
    source = ROOT / "data" / dataset
    root = data / "matrices" / dataset
    drug_count, protein_count = len(features["gin"]), len(features["esm"])
    created = 0
    reused = 0

    def matrix(path, size, identity, build):
        nonlocal created, reused
        if path.exists():
            with np.load(path, allow_pickle=False) as old:
                a = old["values"]
                if old["source"].item() != identity or old["sha256"].item() != digest(a):
                    raise ValueError(f"Incompatible matrix: {path}. Restore the matching release.")
            reused += 1
        else:
            print("Computing", path, flush=True)
            a = build()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, values=a, source=identity, sha256=digest(a))
            tmp.replace(path)
            created += 1
        if a.dtype != np.float32 or a.shape != (size, size) or not np.isfinite(a).all():
            raise ValueError(f"Bad matrix: {path}")
        return a

    partitions = {s: list(folds(dataset, s, data)) for s in protocols}
    drugs = pd.read_csv(source / "drugs.csv").sort_values("drug_idx").smiles.tolist()
    seq = pd.read_csv(source / "proteins.csv").sort_values("protein_idx").sequence.tolist()
    static = {}
    for key in ("morgan", "scaffold"):
        identity = key + "-r2-2048-" + hashlib.sha256("\n".join(drugs).encode()).hexdigest()
        static[key] = matrix(root / (key+".npz"), drug_count, identity,
                             lambda: tanimoto(drugs, key == "scaffold"))
    sw = data / "matrices" / f"{dataset}_protein_similarity_sw_m2.0_mm-1.0_g-1.0.npy"
    if not sw.exists():
        print("Computing normalized Smith-Waterman", dataset, flush=True)
        tmp = sw.with_suffix(".tmp.npy")
        np.save(tmp, smith_waterman(seq))
        tmp.replace(sw)
        created += 1
    else:
        reused += 1
    static["sw"] = np.load(sw)
    expected = {"davis": "146968f7c016b9477fdae85a40e9afb0792292d9d08f40a4c4d9373960dbecb0",
                "kiba": "b2470df73851238620b973a07f54fd0cfdbbd0f6b81593d519a7da91ec88c711"}
    if static["sw"].shape != (protein_count, protein_count) or digest(static["sw"]) != expected[dataset]:
        raise ValueError(f"Unexpected SW scores: {sw}")
    esm = features["esm"]
    static["esm2"] = matrix(root / ("esm2-"+digest(esm)+".npz"), protein_count,
                            digest(esm), lambda: cosine_01(esm))
    for protocol, parts in partitions.items():
        for i, (train, _, _) in enumerate(parts[:limit]):
            folder = root / protocol / f"fold{i}"
            for name, key, column in (("rdkit2d", "rdkit", "drug_idx"),
                                      ("physchem", "physchem", "protein_idx"),
                                      ("struct_contact", "structure", "protein_idx")):
                ids = np.unique(train[column].to_numpy(dtype=np.int64))
                x = features[key]
                identity = f"v1-{name}-{digest(ids)}-{digest(x)}"

                def build():
                    z = standardize_train_entities(x, ids, structure=key == "structure")[0]
                    return rbf_similarity(z, 1.0 / z.shape[1]) if key == "rdkit" else cosine_01(z)

                matrix(folder / (name+".npz"), len(x), identity, build)
    print(dataset, "matrices computed:", created, "reused:", reused, flush=True)
    return partitions, static


def load_views(data, dataset, protocol, fold, static):
    views = dict(static)
    folder = data / "matrices" / dataset / protocol / f"fold{fold}"
    for key in ("rdkit2d", "physchem", "struct_contact"):
        with np.load(folder / (key+".npz")) as f:
            views[key] = f["values"]
    return views


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, nargs="+", default=DATASETS)
    parser.add_argument("--split", choices=PROTOCOLS, nargs="+", default=PROTOCOLS)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="Cache root containing splits/ and matrices/")
    parser.add_argument("--rebuilt", action="store_true")
    args = parser.parse_args()
    for ds in args.dataset:
        prepare(ds, args.split, inputs(ds, args.rebuilt), args.data)
