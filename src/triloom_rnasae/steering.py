"""Causal Activation Steering & Ablation Benchmark on Triloom RNAdversary Quartets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence

import numpy as np
import torch

from .biophysics_labels import load_rnadversary_quartets
from .feature_atlas import FeatureRecord
from .hooks import SteeringIntervention, apply_sae_steering_hook
from .rna_backbone import RNAMaskedBackbone, collate_rna_batch
from .sae import RNASparseAutoencoder


def _dinuc_features(seq: str) -> np.ndarray:
    bases = "ACGU"
    idx = {a + b: i for i, a in enumerate(bases) for b in bases}
    vec = np.zeros(16, dtype=np.float64)
    s = seq.upper().replace("T", "U")
    for i in range(len(s) - 1):
        k = s[i : i + 2]
        if k in idx:
            vec[idx[k]] += 1.0
    return vec / max(len(s) - 1, 1)


def _compute_loqo_sri(seqs: Sequence[str], scores: np.ndarray, quartet_ids: Sequence[str]) -> float:
    """Leave-One-Quartet-Out Ridge R^2 measuring variance explained by k<=2 composition shortcuts."""
    X = np.stack([_dinuc_features(s) for s in seqs], axis=0)
    y = np.asarray(scores, dtype=np.float64)
    qids = np.asarray(quartet_ids)
    preds = np.zeros_like(y)

    lam = 1e-2
    for q in np.unique(qids):
        tr = qids != q
        te = qids == q
        X_tr = np.hstack([X[tr], np.ones((int(tr.sum()), 1))])
        X_te = np.hstack([X[te], np.ones((int(te.sum()), 1))])
        reg = lam * np.eye(X_tr.shape[1])
        reg[-1, -1] = 0.0
        w = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y[tr])
        preds[te] = X_te @ w

    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return float(np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0))


@dataclass(frozen=True)
class SteeringResult:
    condition: str
    epistatic_rescue_rate: float
    stem_rescue_rate: float
    uaug_rescue_rate: float
    mean_rescue_margin: float
    shortcut_reliance_index: float
    eulerian_sensitivity_ratio: float
    num_edited_latents: int


@torch.no_grad()
def evaluate_backbone_on_quartets(
    backbone: RNAMaskedBackbone,
    quartets: Sequence[Dict[str, object]],
    condition_name: str,
    sae: RNASparseAutoencoder | None = None,
    hook_layer: int = 2,
    intervention: SteeringIntervention | None = None,
) -> SteeringResult:
    """Evaluate backbone (optionally under an active SAE steering/ablation hook) on all 20 quartets."""
    backbone.eval()
    device = next(backbone.parameters()).device

    all_seqs: List[str] = []
    all_qids: List[str] = []
    for q in quartets:
        for key in ("wt_seq", "break_seq", "rescue_seq", "null_seq"):
            all_seqs.append(str(q[key]))
            all_qids.append(str(q["quartet_id"]))

    input_ids, attn_mask = collate_rna_batch(all_seqs, device=device)

    if sae is not None and intervention is not None:
        sae.eval()
        with apply_sae_steering_hook(backbone, hook_layer, sae, intervention):
            scores_t, _ = backbone.predict_sequence_fitness(input_ids, attn_mask)
    else:
        scores_t, _ = backbone.predict_sequence_fitness(input_ids, attn_mask)

    scores = scores_t.cpu().numpy().astype(np.float64)

    rescued_all: List[float] = []
    rescued_stem: List[float] = []
    rescued_uaug: List[float] = []
    margins: List[float] = []
    wt_null_gaps: List[float] = []

    for qi, q in enumerate(quartets):
        s_wt, s_brk, s_rsc, s_null = scores[4 * qi : 4 * qi + 4]
        sign = 1.0 if bool(q["expected_wt_higher"]) else -1.0
        drop = sign * (s_wt - s_brk)
        recovery = sign * (s_rsc - s_brk)
        is_rescued = float((drop > 0.0) and (recovery > 0.0))

        rescued_all.append(is_rescued)
        margins.append(float(recovery))
        wt_null_gaps.append(abs(float(s_wt - s_null)))

        if q["mechanism"] == "compensatory_stem_rescue":
            rescued_stem.append(is_rescued)
        else:
            rescued_uaug.append(is_rescued)

    sri = _compute_loqo_sri(all_seqs, scores, all_qids)
    score_std = float(np.std(scores)) + 1e-8
    esr = float(np.mean(wt_null_gaps) / score_std)

    n_edited = 0
    if intervention is not None:
        n_edited = len(
            set(intervention.ablate_indices)
            | set(intervention.scale_factors.keys())
            | set(intervention.add_offsets.keys())
        )

    return SteeringResult(
        condition=condition_name,
        epistatic_rescue_rate=round(float(np.mean(rescued_all)), 4),
        stem_rescue_rate=round(float(np.mean(rescued_stem)) if rescued_stem else 0.0, 4),
        uaug_rescue_rate=round(float(np.mean(rescued_uaug)) if rescued_uaug else 0.0, 4),
        mean_rescue_margin=round(float(np.mean(margins)), 4),
        shortcut_reliance_index=round(sri, 4),
        eulerian_sensitivity_ratio=round(esr, 4),
        num_edited_latents=n_edited,
    )


def run_causal_steering_suite(
    backbone: RNAMaskedBackbone,
    sae: RNASparseAutoencoder,
    feature_records: Sequence[FeatureRecord],
    hook_layer: int = 2,
) -> List[SteeringResult]:
    """Run 4-condition causal mechanistic verification on all 20 Triloom RNAdversary quartets.

    Uses Direct Fitness Attribution (DFA = W_dec[j] · w_fitness) to separate:
    - Biophysical stem-pairing & translation-motif latents driving epistatic rescue
    - Composition-shortcut latents (GC% / AU% / CpG) driving Clever Hans shortcut reliance
    """
    quartets = load_rnadversary_quartets()

    # Compute exact Direct Fitness Attribution (DFA) for every dictionary vector
    with torch.no_grad():
        if hook_layer == -1:
            w_fit = backbone.fitness_head.weight[0].detach().cpu().numpy()
        else:
            w_fit = (backbone.norm.weight * backbone.fitness_head.weight[0]).detach().cpu().numpy()
        w_dec = sae.W_dec.detach().cpu().numpy()
        dfa = w_dec @ w_fit  # (d_sae,)

    # Biophysical structure & translation-motif latents aligned with true physics
    struct_ids = [
        r.latent_id
        for r in feature_records
        if (
            (r.dominant_concept == "paired_stem_base" and r.top_pearson_r >= 0.22 and dfa[r.latent_id] > 0)
            or (r.dominant_concept == "unpaired_loop_base" and r.top_pearson_r >= 0.22 and dfa[r.latent_id] < 0)
            or (r.dominant_concept == "uaug_start_motif" and r.top_pearson_r >= 0.22 and dfa[r.latent_id] < 0)
            or (r.dominant_concept == "stop_codon_motif" and r.top_pearson_r >= 0.22 and dfa[r.latent_id] > 0)
        )
    ][:24]
    if not struct_ids:
        struct_ids = [
            r.latent_id
            for r in feature_records
            if r.category in ("biophysical_structure", "translation_motif") and r.top_pearson_r >= 0.20
        ][:16]

    shortcut_ids = [
        r.latent_id
        for r in feature_records
        if r.category == "composition_shortcut" and r.top_pearson_r >= 0.22
    ][:24]

    results = [
        evaluate_backbone_on_quartets(backbone, quartets, "1. Unpatched Backbone (Baseline)"),
        evaluate_backbone_on_quartets(
            backbone,
            quartets,
            "2. SAE Reconstruction Patch (Faithfulness)",
            sae=sae,
            hook_layer=hook_layer,
            intervention=SteeringIntervention(replace_with_reconstruction=True),
        ),
        evaluate_backbone_on_quartets(
            backbone,
            quartets,
            "3. Ablate Discovered Structure/Motif Latents",
            sae=sae,
            hook_layer=hook_layer,
            intervention=SteeringIntervention(ablate_indices=struct_ids),
        ),
        evaluate_backbone_on_quartets(
            backbone,
            quartets,
            "4. Suppress Shortcut + Amplify Structure Latents",
            sae=sae,
            hook_layer=hook_layer,
            intervention=SteeringIntervention(
                ablate_indices=shortcut_ids,
                scale_factors={idx: 2.5 for idx in struct_ids},
            ),
        ),
    ]
    return results
