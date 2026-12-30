"""Offline extraction of the two frozen encoders used by MANTA."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "pretrained_models"


def graphs(dataset):
    # SNAP pretrain-gnns, chem/loader.py, mol_to_graph_data_obj_simple
    from rdkit import Chem
    bonds = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE,
             Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
    dirs = [Chem.BondDir.NONE, Chem.BondDir.ENDUPRIGHT, Chem.BondDir.ENDDOWNRIGHT]
    tags = [Chem.ChiralType.CHI_UNSPECIFIED, Chem.ChiralType.CHI_TETRAHEDRAL_CW,
            Chem.ChiralType.CHI_TETRAHEDRAL_CCW]
    drugs = pd.read_csv(ROOT / "data" / dataset / "drugs.csv").sort_values("drug_idx")
    for start in range(0, len(drugs), 128):
        atoms, edges, counts = [], [], []
        for smiles in drugs.smiles.iloc[start:start+128]:
            mol = Chem.MolFromSmiles(smiles)
            if not mol or not mol.GetNumAtoms():
                raise ValueError(smiles)
            offset = len(atoms)
            counts.append(mol.GetNumAtoms())
            atoms.extend((a.GetAtomicNum()-1, tags.index(a.GetChiralTag())) for a in mol.GetAtoms())
            for b in mol.GetBonds():
                i, j = offset+b.GetBeginAtomIdx(), offset+b.GetEndAtomIdx()
                t, r = bonds.index(b.GetBondType()), dirs.index(b.GetBondDir())
                edges.extend([(i, j, t, r), (j, i, t, r)])
        edges.extend((i, i, 4, 0) for i in range(len(atoms)))
        yield torch.tensor(atoms).T, torch.tensor(edges).T, counts


@torch.inference_mode()
def gin(batches, path):
    # Evaluation-only equivalent of chem/model.py using native PyTorch aggregation.
    s = torch.load(path, map_location="cpu", weights_only=True)
    rows = []
    for (atom, tag), (src, dst, bond, direction), counts in batches:
        x = s["x_embedding1.weight"][atom] + s["x_embedding2.weight"][tag]
        for layer in range(5):
            g, b = f"gnns.{layer}.", f"batch_norms.{layer}."
            edge = s[g+"edge_embedding1.weight"][bond] + s[g+"edge_embedding2.weight"][direction]
            h = torch.zeros_like(x).index_add_(0, dst, x[src]+edge)
            h = F.relu(F.linear(h, s[g+"mlp.0.weight"], s[g+"mlp.0.bias"]))
            h = F.linear(h, s[g+"mlp.2.weight"], s[g+"mlp.2.bias"])
            x = F.batch_norm(h, s[b+"running_mean"], s[b+"running_var"], s[b+"weight"], s[b+"bias"])
            if layer < 4:
                x = F.relu(x)
        rows.extend(v.mean(0) for v in x.split(counts))
    return torch.stack(rows).numpy()


@torch.inference_mode()
def esm(dataset):
    from transformers import AutoTokenizer, AutoModel
    path = MODELS / "esm2_t6_8M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True, add_pooling_layer=False).eval()
    proteins = pd.read_csv(ROOT / "data" / dataset / "proteins.csv").sort_values("protein_idx")
    sequences = proteins.sequence.str.strip().str.upper().tolist()
    size = 8 if dataset == "davis" else 4
    rows = []
    for i in range(0, len(sequences), size):
        batch = tokenizer(sequences[i:i+size], padding=True, truncation=True,
                          max_length=1024, return_tensors="pt")
        hidden = model(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1).float()
        rows.append((hidden * mask).sum(1) / mask.sum(1))
    return torch.cat(rows).numpy()


def compare(x, y):
    if x.shape != y.shape or not np.isfinite(x).all():
        raise ValueError("Invalid embedding shape or nonfinite values")
    delta = x.astype(np.float64) - y
    return float(np.abs(delta).max()), float(np.sqrt(np.mean(delta**2)))


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint = MODELS / "pretrain-gnns/chem/model_gin/supervised.pth"
    output = ROOT / "rebuilt"
    output.mkdir(exist_ok=True)
    for dataset in ("davis", "kiba"):
        dest = output / (dataset + ".npz")
        rebuilt = {"gin": gin(graphs(dataset), checkpoint), "esm": esm(dataset)}
        with np.load(ROOT / "data" / dataset / "features.npz") as original:
            for key, value in rebuilt.items():
                maximum, rmse = compare(value, original[key])
                print(f"{dataset} {key} {value.shape} max_abs={maximum:.6g} rmse={rmse:.6g}", flush=True)
                if not maximum <= 1e-4:
                    raise ValueError(f"{dataset} {key} exceeds 1e-4 absolute tolerance. Check encoder versions.")
        if dest.exists():
            with np.load(dest) as old:
                if any(not np.array_equal(old[k], v) for k, v in rebuilt.items()):
                    raise FileExistsError("Use a fresh copy to avoid mixing different rebuilt inputs and results.")
        else:
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **rebuilt)
            tmp.replace(dest)
