"""MANTA and the four ablations in Fig. 4."""
import argparse
import json
import os
import random
from types import SimpleNamespace as Settings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from evidence import ReliabilityAwareMVTokenBuilder
from model import RABaseOnly, ReliabilityAwareMultiViewTokenDTA
from pathlib import Path
from prepare import prepare, load_views, inputs as read_inputs
from splits import ROOT, DATASETS, PROTOCOLS

MODELS = ("MANTA", "Embedding-only", "No-affinity-values", "No-mask", "Mean-only")
SEEDS = (42, 123, 2026)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def initialize(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def make_model(name):
    args = dict(drug_dim=300, protein_dim=320, dropout=0.1, use_batchnorm=True, activation="relu")
    if name == "Embedding-only":
        return RABaseOnly(**args)
    return ReliabilityAwareMultiViewTokenDTA(
        **args, token_dim=12, num_views=7, reliability_dim=46,
        token_hidden_dim=32, token_output_dim=32, gamma=0.01, gamma_learnable=False,
        residual_clip_value=1.0, residual_clip_mode="tanh", no_gate=False,
        hard_zero_support_mask=name != "No-mask", zero_support_stat_index=11,
        quality_zmask_enabled=False, quality_gate_mode="soft", quality_zmask_mean=[],
        quality_zmask_std=[], quality_zmask_min_threshold=0.0,
        quality_zmask_single_support_penalty=True, quality_zmask_single_support_penalty_value=0.5,
        quality_zmask_eps=1e-6)


def evidence(dataset, parts, features):
    drugs = {k: features[k] for k in ("morgan", "scaffold", "rdkit2d")}
    targets = {k: features[k] for k in ("sw", "esm2", "physchem", "struct_contact")}
    k = 20 if dataset == "davis" else 50
    cfg = Settings(experiment_name="MANTA", ra_fold_local_preprocessing={"enabled": True},
                   evidence_graph=Settings(topk=Settings(drug=k, protein=k),
                                           row_normalize=True, leave_one_edge_out_train=True),
                   reliability=Settings(enabled=True))
    proteins = pd.read_csv(ROOT / "data" / dataset / "proteins.csv")
    return ReliabilityAwareMVTokenBuilder(cfg).build_fold_features(
        *parts, drugs, targets, proteins, len(features["gin"]), len(proteins),
        features["qc"], features["qc_names"].tolist())


def inputs(frame, role, features, bundle, name, mean, std):
    values = [features["gin"][frame.drug_idx], features["esm"][frame.protein_idx]]
    if bundle is not None:
        tokens = getattr(bundle, role + "_tokens")
        context = getattr(bundle, role + "_reliability")
        if name == "Mean-only":
            tokens[:, :, 1:11] = 0
            context[:] = 0
        elif name == "No-affinity-values":
            tokens[:, :, :6] = 0
            tokens[:, :, 10] = 0
            context[:, 14:19] = 0
        values.extend([tokens, context])
    values.append((frame.affinity.to_numpy("f") - mean) / std)
    return TensorDataset(*(torch.as_tensor(x, dtype=torch.float32) for x in values))


def epoch_loss(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, count = 0., 0
    mse = torch.nn.functional.mse_loss
    with torch.set_grad_enabled(training):
        for batch in loader:
            *args, y = [v.to(DEVICE) for v in batch]
            if training:
                optimizer.zero_grad(set_to_none=True)
                if len(args) == 4:
                    tokens = args[2]
                    probs = tokens.new_tensor([0.1] * 6 + [0.2]).view(1, 7, 1)
                    args[2] = tokens * (torch.rand((len(y), 7, 1), device=DEVICE) >= probs)
            loss = mse(model(*args), y)
            if training:
                if len(args) == 4:
                    out = model.last_output()
                    loss = (loss + 0.3 * mse(out["base_pred"], y)
                            + 1e-3 * out["alpha"].square().mean()
                            + 1e-4 * out["scaled_delta"].square().mean())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
            total += loss.item() * len(y)
            count += len(y)
    return total / count


def concordance(y, pred):
    # Count strictly ordered labels, giving tied predictions half credit.
    from scipy.stats import kendalltau
    def comparable(a):
        counts = np.unique(a, return_counts=True)[1].astype(float)
        return (len(a)**2 - counts @ counts) / 2
    pairs, ranked = comparable(y), comparable(pred)
    if not pairs:
        return 0.
    if not ranked:
        return 0.5
    return (1 + kendalltau(y, pred).statistic * np.sqrt(ranked / pairs)) / 2


@torch.no_grad()
def predict(model, loader, mean, std, bundle):
    model.eval()
    chunks = []
    for batch in loader:
        pred = model(*(x.to(DEVICE) for x in batch[:-1]))
        values = {"y_pred": pred.cpu().numpy() * std + mean}
        if bundle is not None:
            details = model.last_output()
            values["y_base"] = details["base_pred"].cpu().numpy() * std + mean
            for i, view in enumerate(bundle.view_names):
                values["contribution_" + view] = details["view_contribution"][:, i].cpu().numpy() * std
                values["alpha_" + view] = details["alpha"][:, i].cpu().numpy()
        chunks.append(pd.DataFrame(values))
    return pd.concat(chunks, ignore_index=True)


def fit(dataset, parts, features, name, seed, fold, epochs, folder):
    bundle = None if name == "Embedding-only" else evidence(dataset, parts, features)
    labels = parts[0].affinity.to_numpy("f")
    mean, std = float(labels.mean()), float(labels.std())
    if std < 1e-8:
        std = 1.
    sets = [inputs(frame, role, features, bundle, name, mean, std)
            for frame, role in zip(parts, ("train", "valid", "test"))]
    train = DataLoader(sets[0], batch_size=512, shuffle=True, drop_last=len(sets[0]) % 512 == 1,
                       generator=torch.Generator().manual_seed(seed + fold))
    train_eval, valid, test = [DataLoader(s, batch_size=512) for s in sets]
    model = make_model(name).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=8)
    best, best_epoch = float("inf"), 0
    for epoch in range(1, epochs + 1):
        epoch_loss(model, train, optimizer)
        score = epoch_loss(model, valid)
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation loss")
        scheduler.step(score)
        if score < best - 1e-12:
            best, best_epoch = score, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0:
            print(f"fold={fold} epoch={epoch} valid_mse_scaled={score:.6f}", flush=True)
        if epoch - best_epoch >= 30:
            break
    model.load_state_dict(state)
    # Keep the three evaluation passes in their original order for the next fold's RNG.
    for loader in (train_eval, valid, test):
        frame = predict(model, loader, mean, std, bundle)
    if bundle is not None:
        # The original diagnostics created a fourth iterator. DataLoader draws
        # a CPU seed even with shuffle=False. Preserve that draw across folds.
        iter(test)
    frame[["pair_id", "drug_idx", "protein_idx"]] = parts[2][["pair_id", "drug_idx", "protein_idx"]]
    frame["y_true"] = parts[2].affinity.to_numpy("f")
    if bundle is not None:
        for i, view in enumerate(bundle.view_names):
            frame["support_" + view] = bundle.test_tokens_raw[:, i, 6]
    y, pred = frame.y_true.to_numpy(float), frame.y_pred.to_numpy(float)
    metrics = dict(fold=fold, best_epoch=best_epoch, stopped_epoch=epoch,
                   mse=float(np.mean((y-pred)**2)), ci=float(concordance(y, pred)))
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / "test_predictions.csv.gz", index=False)
    torch.save(dict(model=state, mean=mean, std=std), folder / "best.pt")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics, flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--dataset", choices=DATASETS, nargs="+", default=DATASETS)
    parser.add_argument("--split", choices=PROTOCOLS, nargs="+", default=PROTOCOLS)
    parser.add_argument("--seed", choices=SEEDS, type=int, nargs="+", default=SEEDS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="Cache root containing splits/ and matrices/")
    parser.add_argument("--rebuilt", action="store_true", help="Use embeddings from extract_embeddings.py")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    base = ROOT / "rebuilt" if args.rebuilt else ROOT
    output = base / ("smoke" if args.smoke else "results")
    for dataset in args.dataset:
        features = read_inputs(dataset, args.rebuilt)
        partitions, static = prepare(dataset, args.split, features, args.data, 1 if args.smoke else 6)
        for protocol in args.split:
            for seed in args.seed:
                for name in args.model:
                    directory = output / name / dataset / protocol / str(seed)
                    print(DEVICE, directory, flush=True)
                    summary = directory / "fold_metrics.csv"
                    if summary.exists():
                        continue
                    initialize(seed)
                    rows = []
                    for i, parts in enumerate(partitions[protocol]):
                        views = load_views(args.data, dataset, protocol, i, static)
                        rows.append(fit(dataset, parts, {**features, **views}, name, seed, i,
                                        1 if args.smoke else 120, directory / f"fold{i}"))
                        if args.smoke:
                            break
                    temp = directory / "fold_metrics.tmp"
                    pd.DataFrame(rows).to_csv(temp, index=False)
                    temp.replace(summary)


if __name__ == "__main__":
    main()
