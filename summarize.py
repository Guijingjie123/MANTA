"""Aggregate held-out metrics with equal fold and protocol weights."""
import argparse
from itertools import product
import pandas as pd
from splits import ROOT, DATASETS, PROTOCOLS


def aggregate(frame):
    metrics = ["mse", "ci"]
    keys = ["model", "dataset", "split", "seed"]
    seeds = frame.groupby(keys)[metrics].mean().reset_index()
    overall = seeds.groupby(["model", "dataset", "seed"])[metrics].mean().reset_index()
    overall["split"] = "Overall OOD"
    combined = pd.concat([seeds, overall], ignore_index=True)
    return combined.groupby(keys[:-1])[metrics].agg(["mean", "std"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="Use archived paper metrics")
    parser.add_argument("--rebuilt", action="store_true", help="Use rebuilt/results")
    args = parser.parse_args()
    reference = pd.read_csv(ROOT / "reference.csv")
    output = (ROOT / "rebuilt" if args.rebuilt else ROOT) / "results"
    if args.reference:
        frame = reference
    else:
        tables = []
        for model, dataset, split, seed in product(reference.model.unique(), DATASETS, PROTOCOLS, (42, 123, 2026)):
            path = output / model / dataset / split / str(seed) / "fold_metrics.csv"
            tables.append(pd.read_csv(path).assign(model=model, dataset=dataset, split=split, seed=seed))
        frame = pd.concat(tables, ignore_index=True)
    index = ["model", "dataset", "split", "seed", "fold"]
    if (len(frame) != 720 or frame.duplicated(index).any() or
            not frame.set_index(index).index.sort_values().equals(reference.set_index(index).index.sort_values())):
        raise ValueError("Expected the 720 distinct paper folds")
    output.mkdir(parents=True, exist_ok=True)
    table = aggregate(frame)
    table.to_csv(output / ("reference_summary.csv" if args.reference else "summary.csv"))
    print(table.to_string())
    if not args.reference:
        delta = table - aggregate(reference)
        delta.to_csv(output / "difference_from_reference.csv")
        print("Largest absolute differences by metric and statistic:")
        print(delta.abs().max())
