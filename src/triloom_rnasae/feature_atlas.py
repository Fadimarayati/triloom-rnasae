"""Automated Monosemantic Biological Feature Atlas & HuggingFace Parquet Exporter."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from datasets import Dataset

from .biophysics_labels import CONCEPT_NAMES


def _binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = labels > 0.5
    n_pos = int(pos.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    sum_pos = float(ranks[pos].sum())
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@dataclass(frozen=True)
class FeatureRecord:
    latent_id: int
    dominant_concept: str
    top_pearson_r: float
    second_concept: str
    second_pearson_r: float
    monosemanticity_margin: float
    auroc: float
    activation_freq: float
    mean_active_val: float
    max_activation: float
    category: str  # "biophysical_structure", "translation_motif", "composition_shortcut", "polysemantic"
    top_motifs: List[str]


def build_feature_atlas(
    latent_matrix: np.ndarray,
    concept_matrix: np.ndarray,
    token_contexts: Sequence[str],
    min_freq: float = 0.002,
) -> Tuple[List[FeatureRecord], Dict[str, object]]:
    """Correlate every SAE latent against all 8 biophysical & shortcut ground-truth concepts."""
    n_tokens, d_sae = latent_matrix.shape
    n_concepts = concept_matrix.shape[1]

    # Standardize concept columns once for fast vectorized Pearson r
    c_mean = concept_matrix.mean(axis=0, keepdims=True)
    c_centered = concept_matrix - c_mean
    c_std = np.sqrt((c_centered ** 2).mean(axis=0, keepdims=True)).clip(min=1e-8)
    c_norm = c_centered / c_std

    records: List[FeatureRecord] = []
    dead_count = 0

    for j in range(d_sae):
        z = latent_matrix[:, j]
        active = z > 0.0
        freq = float(active.mean())
        if freq < min_freq:
            dead_count += 1
            continue

        z_centered = z - z.mean()
        z_std = float(np.sqrt((z_centered ** 2).mean()))
        if z_std < 1e-8:
            dead_count += 1
            continue

        corrs = (z_centered[:, None] * c_norm).mean(axis=0) / z_std  # (n_concepts,)
        order = np.argsort(corrs)[::-1]
        best_idx = int(order[0])
        second_idx = int(order[1])
        best_r = float(corrs[best_idx])
        second_r = float(corrs[second_idx])
        margin = best_r - second_r
        best_concept = CONCEPT_NAMES[best_idx]
        auroc = _binary_auroc(z, concept_matrix[:, best_idx])

        # Classify feature family for downstream causal steering hooks
        if best_r < 0.18:
            category = "polysemantic"
        elif best_concept in ("paired_stem_base", "unpaired_loop_base"):
            category = "biophysical_structure"
        elif best_concept in ("uaug_start_motif", "stop_codon_motif", "purine_kozak_tract"):
            category = "translation_motif"
        else:
            category = "composition_shortcut"

        # Top-3 max-activating 9-nt sequence contexts
        top_tok_idx = np.argsort(z)[::-1][:12]
        motifs: List[str] = []
        for tid in top_tok_idx:
            ctx = token_contexts[int(tid)]
            if ctx not in motifs:
                motifs.append(ctx)
            if len(motifs) == 3:
                break

        records.append(
            FeatureRecord(
                latent_id=j,
                dominant_concept=best_concept,
                top_pearson_r=round(best_r, 4),
                second_concept=CONCEPT_NAMES[second_idx],
                second_pearson_r=round(second_r, 4),
                monosemanticity_margin=round(margin, 4),
                auroc=round(auroc, 4),
                activation_freq=round(freq, 4),
                mean_active_val=round(float(z[active].mean()), 4),
                max_activation=round(float(z.max()), 4),
                category=category,
                top_motifs=motifs,
            )
        )

    records.sort(key=lambda r: r.top_pearson_r, reverse=True)

    by_category: Dict[str, int] = {}
    by_concept: Dict[str, int] = {}
    for rec in records:
        by_category[rec.category] = by_category.get(rec.category, 0) + 1
        if rec.top_pearson_r >= 0.25:
            by_concept[rec.dominant_concept] = by_concept.get(rec.dominant_concept, 0) + 1

    summary = {
        "d_sae": d_sae,
        "active_features": len(records),
        "dead_features": dead_count,
        "dead_fraction": round(dead_count / max(d_sae, 1), 4),
        "high_purity_features_r_ge_0_30": sum(1 for r in records if r.top_pearson_r >= 0.30),
        "by_category": by_category,
        "by_dominant_concept_r_ge_0_25": by_concept,
    }
    return records, summary


def export_feature_atlas_parquet(
    feature_records: Sequence[FeatureRecord],
    pareto_rows: Sequence[Dict[str, object]],
    steering_rows: Sequence[Dict[str, object]],
    out_dir: str | Path,
) -> Dict[str, str]:
    """Export multi-config Parquet dataset (features, sparsity_pareto, causal_steering) + Dataset Card."""
    out = Path(out_dir)
    for sub in ("feature_atlas", "sparsity_pareto", "causal_steering"):
        (out / "data" / sub).mkdir(parents=True, exist_ok=True)

    configs = {
        "feature_atlas": [asdict(r) for r in feature_records],
        "sparsity_pareto": list(pareto_rows),
        "causal_steering": list(steering_rows),
    }

    checksums: Dict[str, str] = {}
    for name, rows in configs.items():
        pq = out / "data" / name / "test-00000-of-00001.parquet"
        Dataset.from_list(rows).to_parquet(str(pq))
        checksums[f"{name}/{pq.name}"] = hashlib.sha256(pq.read_bytes()).hexdigest()

    (out / "dataset_manifest.json").write_text(json.dumps({"sha256": checksums}, indent=2) + "\n", encoding="utf-8")
    return checksums
