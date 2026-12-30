import numpy as np


def smith_waterman(sequences):
    """Same linear-gap recurrence as src/graph/similarity.py, compiled for CPU."""
    from numba import njit, prange

    @njit(parallel=True)
    def scores(seq, lengths):
        n = len(lengths)
        result = np.eye(n, dtype=np.float32)
        for i in prange(n):
            for j in range(i+1, n):
                row = np.zeros(lengths[j]+1, dtype=np.int32)
                best = 0
                for a in range(lengths[i]):
                    diagonal = left = 0
                    for b in range(lengths[j]):
                        above = row[b+1]
                        match = 2 if seq[i, a] == seq[j, b] else -1
                        left = max(0, diagonal+match, above-1, left-1)
                        row[b+1] = left
                        diagonal = above
                        best = max(best, left)
                # Self-alignment scores are exactly twice the sequence lengths.
                value = best / np.sqrt(4.0 * lengths[i] * lengths[j])
                result[i, j] = result[j, i] = value
        return result

    lengths = np.array([len(s) for s in sequences])
    buf = np.zeros((len(lengths), max(lengths)), dtype=np.uint8)
    for i, s in enumerate(sequences):
        buf[i, :len(s)] = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
    return scores(buf, lengths)


def tanimoto(smiles, scaffold=False):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = []
    for string in smiles:
        mol = Chem.MolFromSmiles(string)
        if scaffold:
            core = MurckoScaffold.GetScaffoldForMol(mol)
            if core is not None and core.GetNumAtoms():
                mol = core
        fps.append(generator.GetFingerprint(mol))
    return np.array([DataStructs.BulkTanimotoSimilarity(fp, fps) for fp in fps], dtype=np.float32)

def standardize_train_entities(features, train_indices, *, structure=False):
    """Fit on unique train entities; transform all rows without refitting."""
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Static descriptors must be a finite 2D matrix.")
    ids = np.unique(np.asarray(train_indices, dtype=np.int64))
    if not ids.size or ids.min() < 0 or ids.max() >= len(x):
        raise ValueError("Missing or invalid training entity indices.")
    if structure:
        # Preserve the historical structure standardizer's dtype/constant rule.
        mean = x[ids].mean(axis=0, dtype=np.float64).astype(np.float32)
        std = x[ids].std(axis=0, dtype=np.float64).astype(np.float32)
        std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
        z = (x - mean) / std
    else:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(x[ids])
        mean, std = scaler.mean_, scaler.scale_
        z = scaler.transform(x).astype(np.float32)
    return z.astype(np.float32), mean, std


def cosine_01(features):
    """Row L2 only; clipping is fixed, never population min/max scaling."""
    x = np.asarray(features, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    x = np.divide(x, norm, out=np.zeros_like(x), where=norm > 1e-8)
    return np.clip((x @ x.T + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)


def rbf_similarity(features, gamma):
    x = np.asarray(features, dtype=np.float32)
    squared = np.sum(x * x, axis=1, keepdims=True)
    distance = np.maximum(squared + squared.T - 2.0 * (x @ x.T), 0.0)
    return np.exp(-float(gamma) * distance).astype(np.float32)
