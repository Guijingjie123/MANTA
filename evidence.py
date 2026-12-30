from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from logging import getLogger as get_logger


RA_VIEW_NAMES = [
    "DDT_morgan",
    "DDT_rdkit2d",
    "DDT_scaffold",
    "DTT_sw",
    "DTT_esm2",
    "DTT_physchem",
    "DTT_struct_contact",
]

RA_TOKEN_STAT_NAMES = [
    "weighted_mean",
    "weighted_max",
    "weighted_std",
    "top1_value",
    "top3_mean",
    "top5_mean",
    "support_count",
    "support_ratio",
    "max_similarity",
    "mean_similarity",
    "label_variance",
    "zero_support_flag",
]

RA_RAW_DIAGNOSTIC_EXPERIMENTS = {"MANTA"}

@dataclass
class RAMVTokenBundle:
    train_tokens: np.ndarray
    valid_tokens: np.ndarray
    test_tokens: Optional[np.ndarray]
    train_reliability: np.ndarray
    valid_reliability: np.ndarray
    test_reliability: Optional[np.ndarray]
    view_names: list[str]
    stat_names: list[str]
    reliability_names: list[str]
    summary: dict[str, float] = field(default_factory=dict)
    test_tokens_raw: Optional[np.ndarray] = None
    test_reliability_raw: Optional[np.ndarray] = None
    test_pair_ids: Optional[np.ndarray] = None


class ReliabilityAwareMVTokenBuilder:
    """
    Build fold-local DDT/DTT evidence tokens and reliability features.

    Only `train_pairs` are inserted into the affinity support graph. Valid/test
    pairs are checked against the observed mask and then transformed from the
    train graph. Train tokens optionally remove their own direct D-T edge.
    """

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.logger = get_logger("kg_dta.ra_mv_tokens")

    def build_fold_features(
        self,
        train_pairs: pd.DataFrame,
        valid_pairs: pd.DataFrame,
        test_pairs: Optional[pd.DataFrame],
        drug_similarity_views: dict[str, np.ndarray],
        protein_similarity_views: dict[str, np.ndarray],
        proteins: pd.DataFrame,
        num_drugs: int,
        num_proteins: int,
        structure_quality_features: Optional[np.ndarray] = None,
        structure_quality_names: Optional[list[str]] = None,
    ) -> RAMVTokenBundle:
        affinity, observed = _build_train_affinity(train_pairs, num_drugs, num_proteins)
        _assert_not_observed(valid_pairs, observed, "valid")
        if test_pairs is not None:
            _assert_not_observed(test_pairs, observed, "test")

        drug_topk = int(getattr(self.cfg.evidence_graph.topk, "drug", 20))
        protein_topk = int(getattr(self.cfg.evidence_graph.topk, "protein", 20))
        strict = bool(getattr(self.cfg, "ra_fold_local_preprocessing", {}).get("enabled", False))
        train_drugs = np.unique(train_pairs.drug_idx.to_numpy(dtype=np.int64)) if strict else None
        train_proteins = np.unique(train_pairs.protein_idx.to_numpy(dtype=np.int64)) if strict else None
        drug_view_keys = ("morgan", "rdkit2d", "scaffold")
        drug_views = {
            name: _prepare_similarity(drug_similarity_views[name], drug_topk, bool(self.cfg.evidence_graph.row_normalize), train_drugs)
            for name in drug_view_keys
            if name in drug_similarity_views
        }
        protein_views = {
            name: _prepare_similarity(protein_similarity_views[name], protein_topk, bool(self.cfg.evidence_graph.row_normalize), train_proteins)
            for name in ("sw", "esm2", "physchem", "struct_contact")
            if name in protein_similarity_views
        }

        missing = [
            view for view in ("morgan", "rdkit2d", "scaffold") if view not in drug_views
        ] + [
            view for view in ("sw", "esm2", "physchem", "struct_contact") if view not in protein_views
        ]
        if missing:
            self.logger.warning("RA-MV missing views skipped: %s", missing)

        view_names: list[str] = []
        train_columns = []
        valid_columns = []
        test_columns = []
        leave_one_out = bool(getattr(self.cfg.evidence_graph, "leave_one_edge_out_train", True))

        for view_name, sim in drug_views.items():
            view_names.append(f"DDT_{view_name}")
            train_columns.append(_build_ddt_tokens(train_pairs, affinity, observed, sim, leave_one_out))
            valid_columns.append(_build_ddt_tokens(valid_pairs, affinity, observed, sim, False))
            if test_pairs is not None:
                test_columns.append(_build_ddt_tokens(test_pairs, affinity, observed, sim, False))

        for view_name, sim in protein_views.items():
            view_names.append(f"DTT_{view_name}")
            train_columns.append(_build_dtt_tokens(train_pairs, affinity, observed, sim, leave_one_out))
            valid_columns.append(_build_dtt_tokens(valid_pairs, affinity, observed, sim, False))
            if test_pairs is not None:
                test_columns.append(_build_dtt_tokens(test_pairs, affinity, observed, sim, False))

        if not train_columns:
            raise ValueError("RA-MV token builder did not build any view tokens.")

        train_tokens_raw = np.stack(train_columns, axis=1).astype(np.float32)
        valid_tokens_raw = np.stack(valid_columns, axis=1).astype(np.float32)
        test_tokens_raw = None if test_pairs is None else np.stack(test_columns, axis=1).astype(np.float32)

        use_reliability_context = bool(getattr(self.cfg.reliability, "enabled", True))
        if use_reliability_context:
            train_rel_raw, rel_names = _build_reliability(
                train_pairs, affinity, observed, train_tokens_raw, view_names, drug_views, protein_views, proteins,
                structure_quality_features, structure_quality_names,
            )
            valid_rel_raw, _ = _build_reliability(
                valid_pairs, affinity, observed, valid_tokens_raw, view_names, drug_views, protein_views, proteins,
                structure_quality_features, structure_quality_names,
            )
            test_rel_raw = None
            if test_pairs is not None and test_tokens_raw is not None:
                test_rel_raw, _ = _build_reliability(
                    test_pairs, affinity, observed, test_tokens_raw, view_names, drug_views, protein_views, proteins,
                    structure_quality_features, structure_quality_names,
                )
        else:
            rel_names = []
            train_rel_raw = np.zeros((len(train_pairs), 0), dtype=np.float32)
            valid_rel_raw = np.zeros((len(valid_pairs), 0), dtype=np.float32)
            test_rel_raw = None if test_pairs is None else np.zeros((len(test_pairs), 0), dtype=np.float32)

        train_tokens, valid_tokens, test_tokens = _scale_train_only_3d(
            train_tokens_raw, valid_tokens_raw, test_tokens_raw
        )
        zero_idx = RA_TOKEN_STAT_NAMES.index("zero_support_flag")
        train_tokens[:, :, zero_idx] = train_tokens_raw[:, :, zero_idx]
        valid_tokens[:, :, zero_idx] = valid_tokens_raw[:, :, zero_idx]
        if test_tokens is not None and test_tokens_raw is not None:
            test_tokens[:, :, zero_idx] = test_tokens_raw[:, :, zero_idx]
        if use_reliability_context:
            train_rel, valid_rel, test_rel = _scale_train_only_2d(train_rel_raw, valid_rel_raw, test_rel_raw)
        else:
            train_rel, valid_rel, test_rel = train_rel_raw, valid_rel_raw, test_rel_raw
        summary = _summarize_tokens(
            test_tokens_raw if test_tokens_raw is not None else valid_tokens_raw,
            view_names,
            proteins=proteins,
            structure_quality_features=structure_quality_features,
            structure_quality_names=structure_quality_names,
        )
        summary["path_token_dim"] = float(train_tokens.shape[2])
        summary["reliability_feature_dim"] = float(train_rel.shape[1])
        summary["leave_one_edge_out_train"] = float(leave_one_out)

        self.logger.info(
            "RA-MV tokens: train=%s valid=%s test=%s reliability=%s views=%s stats=%s scaler=train_only loo_train=%s",
            train_tokens.shape,
            valid_tokens.shape,
            None if test_tokens is None else test_tokens.shape,
            train_rel.shape,
            view_names,
            RA_TOKEN_STAT_NAMES,
            leave_one_out,
        )
        return RAMVTokenBundle(
            train_tokens=train_tokens,
            valid_tokens=valid_tokens,
            test_tokens=test_tokens,
            train_reliability=train_rel,
            valid_reliability=valid_rel,
            test_reliability=test_rel,
            view_names=view_names,
            stat_names=list(RA_TOKEN_STAT_NAMES),
            reliability_names=rel_names,
            summary=summary,
            test_tokens_raw=test_tokens_raw if getattr(self.cfg, "experiment_name", "") in RA_RAW_DIAGNOSTIC_EXPERIMENTS else None,
            test_reliability_raw=test_rel_raw if getattr(self.cfg, "experiment_name", "") in RA_RAW_DIAGNOSTIC_EXPERIMENTS else None,
            test_pair_ids=test_pairs["pair_id"].to_numpy(copy=True) if test_pairs is not None and getattr(self.cfg, "experiment_name", "") in RA_RAW_DIAGNOSTIC_EXPERIMENTS else None,
        )


def _build_train_affinity(train_pairs: pd.DataFrame, num_drugs: int, num_proteins: int) -> tuple[np.ndarray, np.ndarray]:
    affinity = np.zeros((num_drugs, num_proteins), dtype=np.float32)
    observed = np.zeros((num_drugs, num_proteins), dtype=bool)
    d = train_pairs["drug_idx"].to_numpy(dtype=np.int64)
    t = train_pairs["protein_idx"].to_numpy(dtype=np.int64)
    y = train_pairs["affinity"].to_numpy(dtype=np.float32)
    affinity[d, t] = y
    observed[d, t] = True
    return affinity, observed


def _assert_not_observed(pairs: pd.DataFrame, observed: np.ndarray, split_name: str) -> None:
    d = pairs["drug_idx"].to_numpy(dtype=np.int64)
    t = pairs["protein_idx"].to_numpy(dtype=np.int64)
    count = int(np.count_nonzero(observed[d, t]))
    if count:
        raise ValueError(f"RA-MV train affinity graph contains {count} {split_name} pairs.")


def _prepare_similarity(matrix: np.ndarray, topk: int, row_normalize: bool, candidate_indices=None) -> np.ndarray:
    output = np.nan_to_num(matrix.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(output, 0.0)
    if candidate_indices is not None:
        candidates = np.unique(np.asarray(candidate_indices, dtype=np.int64))
        if not candidates.size or candidates.min() < 0 or candidates.max() >= output.shape[1]:
            raise ValueError("Invalid train-only similarity candidates.")
        # Restrict the candidate array itself, including tie-breaking, so adding
        # or altering another held-out entity cannot change top-k selections.
        values = output[:, candidates].copy()
        if int(topk) > 0 and int(topk) < len(candidates):
            indices = np.argsort(-values, axis=1, kind="stable")[:, :int(topk)]
            keep = np.zeros_like(values, dtype=bool)
            np.put_along_axis(keep, indices, True, axis=1)
            values = np.where(keep, values, 0.0)
        if row_normalize:
            sums = values.sum(axis=1, keepdims=True)
            values = np.divide(values, sums, out=np.zeros_like(values), where=sums > 1e-8)
        output.fill(0.0)
        output[:, candidates] = values
        return output
    if int(topk) > 0 and int(topk) < output.shape[1]:
        indices = np.argpartition(output, output.shape[1] - int(topk), axis=1)[:, output.shape[1] - int(topk):]
        keep = np.zeros_like(output, dtype=bool)
        np.put_along_axis(keep, indices, True, axis=1)
        output = np.where(keep, output, 0.0)
    if row_normalize:
        row_sum = output.sum(axis=1, keepdims=True)
        output = np.divide(output, row_sum, out=np.zeros_like(output), where=row_sum > 1e-8)
    return output.astype(np.float32)


def _build_ddt_tokens(
    pairs: pd.DataFrame,
    affinity: np.ndarray,
    observed: np.ndarray,
    drug_sim: np.ndarray,
    leave_one_out: bool,
) -> np.ndarray:
    tokens = np.zeros((pairs.shape[0], len(RA_TOKEN_STAT_NAMES)), dtype=np.float32)
    for row_idx, (drug_idx, protein_idx) in enumerate(
        zip(pairs["drug_idx"].to_numpy(np.int64), pairs["protein_idx"].to_numpy(np.int64))
    ):
        support = observed[:, protein_idx].copy()
        if leave_one_out:
            support[drug_idx] = False
        sims = drug_sim[drug_idx].astype(np.float32, copy=True)
        mask = support & (sims > 0.0)
        tokens[row_idx] = _token_stats(affinity[:, protein_idx], sims, mask, topk=max(int(np.count_nonzero(sims > 0.0)), 1))
    return tokens


def _build_dtt_tokens(
    pairs: pd.DataFrame,
    affinity: np.ndarray,
    observed: np.ndarray,
    protein_sim: np.ndarray,
    leave_one_out: bool,
) -> np.ndarray:
    tokens = np.zeros((pairs.shape[0], len(RA_TOKEN_STAT_NAMES)), dtype=np.float32)
    for row_idx, (drug_idx, protein_idx) in enumerate(
        zip(pairs["drug_idx"].to_numpy(np.int64), pairs["protein_idx"].to_numpy(np.int64))
    ):
        support = observed[drug_idx].copy()
        if leave_one_out:
            support[protein_idx] = False
        sims = protein_sim[protein_idx].astype(np.float32, copy=True)
        mask = support & (sims > 0.0)
        tokens[row_idx] = _token_stats(affinity[drug_idx], sims, mask, topk=max(int(np.count_nonzero(sims > 0.0)), 1))
    return tokens


def _token_stats(values: np.ndarray, sims: np.ndarray, mask: np.ndarray, topk: int) -> np.ndarray:
    if not np.any(mask):
        out = np.zeros(len(RA_TOKEN_STAT_NAMES), dtype=np.float32)
        out[-1] = 1.0
        return out
    v = values[mask].astype(np.float32)
    s = sims[mask].astype(np.float32)
    weight_sum = float(s.sum())
    if weight_sum <= 1e-8:
        out = np.zeros(len(RA_TOKEN_STAT_NAMES), dtype=np.float32)
        out[-1] = 1.0
        return out
    weighted_mean = float(np.sum(v * s) / weight_sum)
    order = np.argsort(-s)
    sorted_v = v[order]
    sorted_s = s[order]
    return np.asarray(
        [
            weighted_mean,
            float(np.max(v)),
            float(np.sqrt(np.sum(s * (v - weighted_mean) ** 2) / weight_sum)),
            float(sorted_v[0]),
            float(sorted_v[: min(3, sorted_v.size)].mean()),
            float(sorted_v[: min(5, sorted_v.size)].mean()),
            float(mask.sum()),
            float(mask.sum()) / max(float(topk), 1.0),
            float(sorted_s[0]),
            float(s.mean()),
            float(v.var(ddof=0)),
            0.0,
        ],
        dtype=np.float32,
    )


def _build_reliability(
    pairs: pd.DataFrame,
    affinity: np.ndarray,
    observed: np.ndarray,
    tokens: np.ndarray,
    view_names: list[str],
    drug_views: dict[str, np.ndarray],
    protein_views: dict[str, np.ndarray],
    proteins: pd.DataFrame,
    structure_quality_features: Optional[np.ndarray],
    structure_quality_names: Optional[list[str]],
) -> tuple[np.ndarray, list[str]]:
    rows = pairs.shape[0]
    names: list[str] = []
    cols: list[np.ndarray] = []

    drug_counts = observed.sum(axis=1).astype(np.float32)
    protein_counts = observed.sum(axis=0).astype(np.float32)
    d = pairs["drug_idx"].to_numpy(dtype=np.int64)
    t = pairs["protein_idx"].to_numpy(dtype=np.int64)

    def add(name: str, values: np.ndarray) -> None:
        names.append(name)
        cols.append(np.asarray(values, dtype=np.float32).reshape(rows))

    add("drug_train_pair_count", drug_counts[d])
    add("drug_has_train_support", (drug_counts[d] > 0).astype(np.float32))
    add("protein_train_pair_count", protein_counts[t])
    add("protein_has_train_support", (protein_counts[t] > 0).astype(np.float32))

    for key in ("morgan", "rdkit2d"):
        sim = drug_views.get(key)
        if sim is None:
            add(f"drug_max_train_{key}_sim", np.zeros(rows, dtype=np.float32))
            add(f"drug_top5_train_{key}_sim_mean", np.zeros(rows, dtype=np.float32))
            continue
        max_vals, top5_vals = _nearest_entity_to_train(d, np.flatnonzero(drug_counts > 0), sim)
        add(f"drug_max_train_{key}_sim", max_vals)
        add(f"drug_top5_train_{key}_sim_mean", top5_vals)

    for key in ("esm2", "sw", "struct_contact"):
        sim = protein_views.get(key)
        if sim is None:
            add(f"protein_max_train_{key}_sim", np.zeros(rows, dtype=np.float32))
            add(f"protein_top5_train_{key}_sim_mean", np.zeros(rows, dtype=np.float32))
            continue
        max_vals, top5_vals = _nearest_entity_to_train(t, np.flatnonzero(protein_counts > 0), sim)
        add(f"protein_max_train_{key}_sim", max_vals)
        add(f"protein_top5_train_{key}_sim_mean", top5_vals)

    support_idx = RA_TOKEN_STAT_NAMES.index("support_count")
    zero_idx = RA_TOKEN_STAT_NAMES.index("zero_support_flag")
    weighted_idx = RA_TOKEN_STAT_NAMES.index("weighted_mean")
    view_evidence = tokens[:, :, weighted_idx]
    add("view_evidence_mean", view_evidence.mean(axis=1))
    add("view_evidence_std", view_evidence.std(axis=1))
    add("view_evidence_range", view_evidence.max(axis=1) - view_evidence.min(axis=1))
    add("view_evidence_min", view_evidence.min(axis=1))
    add("view_evidence_max", view_evidence.max(axis=1))
    add("num_available_views", (tokens[:, :, support_idx] > 0.0).sum(axis=1).astype(np.float32))
    add("num_zero_support_views", tokens[:, :, zero_idx].sum(axis=1).astype(np.float32))
    for idx, view_name in enumerate(view_names):
        add(f"{view_name}_support_count", tokens[:, idx, support_idx])
        add(f"{view_name}_zero_support", tokens[:, idx, zero_idx])

    qc_values, qc_names = _protein_qc_features(proteins, structure_quality_features, structure_quality_names)
    for idx, name in enumerate(qc_names):
        add(name, qc_values[t, idx])

    return np.stack(cols, axis=1).astype(np.float32), names


def _nearest_entity_to_train(query_indices: np.ndarray, train_entity_indices: np.ndarray, sim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if train_entity_indices.size == 0:
        z = np.zeros(query_indices.shape[0], dtype=np.float32)
        return z, z
    max_vals = np.zeros(query_indices.shape[0], dtype=np.float32)
    top5_vals = np.zeros(query_indices.shape[0], dtype=np.float32)
    for row_idx, entity_idx in enumerate(query_indices):
        values = sim[int(entity_idx), train_entity_indices].astype(np.float32)
        values = values[values > 0.0]
        if values.size:
            sorted_values = np.sort(values)
            max_vals[row_idx] = float(sorted_values[-1])
            top5_vals[row_idx] = float(sorted_values[-min(5, values.size):].mean())
    return max_vals, top5_vals


def _protein_qc_features(
    proteins: pd.DataFrame,
    structure_quality_features: Optional[np.ndarray] = None,
    structure_quality_names: Optional[list[str]] = None,
) -> tuple[np.ndarray, list[str]]:
    n = proteins.shape[0]
    names = [
        "has_structure",
        "source_AFDB",
        "source_ESMFold",
        "source_ColabFold",
        "source_missing",
        "mean_plddt",
        "coverage",
        "valid_residue_ratio",
        "contact_density",
        "num_contact_edges",
        "num_valid_residues",
    ]
    values = np.zeros((n, len(names)), dtype=np.float32)
    if structure_quality_features is not None and structure_quality_names is not None:
        q = np.nan_to_num(structure_quality_features.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        q_names = {str(name).lower(): idx for idx, name in enumerate(structure_quality_names)}
        mapping = {
            "has_structure": "has_structure",
            "source_AFDB": "source_afdb",
            "source_ESMFold": "source_esmfold",
            "source_ColabFold": "source_colabfold",
            "source_missing": "source_missing",
            "mean_plddt": "mean_plddt",
            "coverage": "sequence_coverage",
            "valid_residue_ratio": "valid_residue_ratio",
            "contact_density": "contact_density",
            "num_contact_edges": "num_contact_edges_log",
            "num_valid_residues": "num_residues_log",
        }
        for out_idx, out_name in enumerate(names):
            q_idx = q_names.get(mapping[out_name].lower())
            if q_idx is not None and q.shape[0] == n:
                values[:, out_idx] = q[:, q_idx]
        return values, names
    if "protein_idx" in proteins.columns:
        order = proteins.sort_values("protein_idx").index.to_numpy()
    else:
        order = np.arange(n)
    frame = proteins.loc[order].reset_index(drop=True)
    source_col = None
    for candidate in ("structure_source", "source", "selected_structure_source"):
        if candidate in frame.columns:
            source_col = candidate
            break
    if source_col is not None:
        source = frame[source_col].astype(str).str.lower()
        values[:, 1] = source.str.contains("afdb|alphafold", regex=True).to_numpy(dtype=np.float32)
        values[:, 2] = source.str.contains("esmfold", regex=False).to_numpy(dtype=np.float32)
        values[:, 3] = source.str.contains("colabfold", regex=False).to_numpy(dtype=np.float32)
    for out_idx, candidates in {
        5: ("mean_plddt", "mean_plddt_norm"),
        6: ("coverage", "residue_coverage"),
        7: ("valid_residue_ratio", "structure_available"),
        8: ("contact_density",),
        9: ("num_contact_edges",),
        10: ("num_valid_residues",),
    }.items():
        for col in candidates:
            if col in frame.columns:
                values[:, out_idx] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                break
    values[:, 0] = ((values[:, 1] + values[:, 2] + values[:, 3] + values[:, 5] + values[:, 6]) > 0).astype(np.float32)
    values[:, 4] = 1.0 - values[:, 0]
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0), names


def _scale_train_only_3d(
    train: np.ndarray,
    valid: np.ndarray,
    test: Optional[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    mean = train.mean(axis=(0, 1), keepdims=True, dtype=np.float64).astype(np.float32)
    std = train.std(axis=(0, 1), keepdims=True, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-8, 1.0, std)
    return (
        ((train - mean) / std).astype(np.float32),
        ((valid - mean) / std).astype(np.float32),
        None if test is None else ((test - mean) / std).astype(np.float32),
    )


def _scale_train_only_2d(
    train: np.ndarray,
    valid: np.ndarray,
    test: Optional[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    mean = train.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    std = train.std(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-8, 1.0, std)
    return (
        ((train - mean) / std).astype(np.float32),
        ((valid - mean) / std).astype(np.float32),
        None if test is None else ((test - mean) / std).astype(np.float32),
    )


def _summarize_tokens(
    tokens: np.ndarray,
    view_names: list[str],
    proteins: pd.DataFrame,
    structure_quality_features: Optional[np.ndarray] = None,
    structure_quality_names: Optional[list[str]] = None,
) -> dict[str, float]:
    support_idx = RA_TOKEN_STAT_NAMES.index("support_count")
    zero_idx = RA_TOKEN_STAT_NAMES.index("zero_support_flag")
    out: dict[str, float] = {}
    for idx, name in enumerate(view_names):
        out[f"support_{name}_mean"] = float(tokens[:, idx, support_idx].mean())
        out[f"zero_support_ratio_{name}"] = float(tokens[:, idx, zero_idx].mean())
    qc, names = _protein_qc_features(proteins, structure_quality_features, structure_quality_names)
    name_to_idx = {name: idx for idx, name in enumerate(names)}
    has_structure = qc[:, name_to_idx["has_structure"]]
    out["structure_enabled"] = 1.0
    out["structure_coverage"] = float(has_structure.mean()) if has_structure.size else 0.0
    out["mean_plddt"] = float(qc[:, name_to_idx["mean_plddt"]].mean()) if qc.size else 0.0
    out["mean_coverage"] = float(qc[:, name_to_idx["coverage"]].mean()) if qc.size else 0.0
    out["num_struct_missing"] = float((qc[:, name_to_idx["source_missing"]] > 0.5).sum()) if qc.size else 0.0
    return out
