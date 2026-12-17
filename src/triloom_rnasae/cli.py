"""Command-line interface (`rnasae`) for SAE training, Feature Atlas discovery & causal steering."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict

from .biophysics_labels import generate_structured_rna_corpus, load_rnadversary_quartets
from .feature_atlas import build_feature_atlas, export_feature_atlas_parquet
from .plotting import render_rnasae_diagnostics_svg
from .steering import run_causal_steering_suite
from .trainer import harvest_hook_activations, run_sparsity_pareto_sweep, train_rna_backbone


def run_full_rnasae_pipeline(
    out_dir: str | Path = "benchmarks",
    checkpoint_dir: str | Path = "checkpoints",
    num_corpus_seqs: int = 240,
    backbone_epochs: int = 28,
    sae_epochs: int = 26,
    d_sae: int = 384,
    seed: int = 2026,
) -> Dict[str, object]:
    """Run full backbone training -> hook harvesting -> TopK/JumpReLU SAE -> Feature Atlas -> Steering."""
    out = Path(out_dir)
    ckpt = Path(checkpoint_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(parents=True, exist_ok=True)

    # 1. Generate benign structured RNA corpus & train HuggingFace RNA Transformer backbone
    corpus = generate_structured_rna_corpus(num_sequences=num_corpus_seqs, seed=seed)
    backbone, bb_hist = train_rna_backbone(corpus, hidden_size=96, num_layers=3, epochs=backbone_epochs, seed=seed)

    # Include the 80 RNAdversary quartet sequences in hook harvesting so latent correlations cover eval domain
    quartets = load_rnadversary_quartets()
    quartet_seqs = [str(q[k]) for q in quartets for k in ("wt_seq", "break_seq", "rescue_seq", "null_seq")]
    harvest_seqs = corpus + quartet_seqs

    # 2. Harvest final post-RMSNorm residual-stream activations via PyTorch forward hooks
    hook_layer = -1
    harvested = harvest_hook_activations(backbone, harvest_seqs, layer_idx=hook_layer)

    # 3. Sweep TopK (k=4, 8, 12, 24) + JumpReLU SAEs on harvested activations
    pareto_pts, primary_sae, sae_hist = run_sparsity_pareto_sweep(
        harvested.activations,
        d_in=backbone.config.hidden_size,
        d_sae=d_sae,
        hook_layer=hook_layer,
        topk_values=(4, 8, 12, 24),
        epochs=sae_epochs,
        seed=seed,
    )

    # 4. Automated Monosemantic Biological Feature Atlas discovery
    primary_sae.eval()
    import torch
    with torch.no_grad():
        latents, _ = primary_sae.encode(harvested.activations)
    latent_np = latents.cpu().numpy()
    features, atlas_summary = build_feature_atlas(
        latent_np, harvested.concept_labels, harvested.token_contexts
    )

    # 5. Causal Activation Steering & Ablation on all 20 Triloom RNAdversary quartets
    steering_results = run_causal_steering_suite(backbone, primary_sae, features, hook_layer=hook_layer)

    # 6. Save HuggingFace safetensors checkpoints (TopK SAE + RNA Backbone)
    sae_dir = ckpt / "sae_topk_safetensors"
    bb_dir = ckpt / "rna_backbone_safetensors"
    primary_sae.save_pretrained(str(sae_dir), safe_serialization=True)
    backbone.save_pretrained(str(bb_dir), safe_serialization=True)

    # 7. Export Feature Atlas + Pareto Sweep + Steering Results as Parquet HF Dataset
    pareto_dicts = [asdict(p) for p in pareto_pts]
    steering_dicts = [asdict(s) for s in steering_results]
    parquet_sha = export_feature_atlas_parquet(features, pareto_dicts, steering_dicts, out / "hf_feature_atlas")

    # 8. Render two-panel SVG diagnostics
    svg_path = render_rnasae_diagnostics_svg(
        pareto_points=pareto_pts,
        steering_results=steering_results,
        atlas_summary=atlas_summary,
        out_path=out / "rnasae_diagnostics.svg",
    )

    report = {
        "backbone_config": backbone.config.to_dict(),
        "sae_config": primary_sae.config.to_dict(),
        "harvested_tokens": int(harvested.activations.shape[0]),
        "backbone_final_metrics": bb_hist[-1],
        "sae_final_metrics": sae_hist[-1],
        "sparsity_pareto": pareto_dicts,
        "feature_atlas_summary": atlas_summary,
        "top_20_monosemantic_features": [asdict(f) for f in features[:20]],
        "causal_steering": steering_dicts,
        "parquet_sha256": parquet_sha,
        "svg_figure": str(svg_path),
    }

    (out / "rnasae_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Markdown summary table
    md = [
        "# Triloom RNASAE — Sparsity Pareto & Causal Steering Report",
        "",
        "## 1. SAE Sparsity–Reconstruction Pareto Frontier (`d_in=96 -> d_sae=384`)",
        "",
        "| Architecture | Target k | Mean L0 | Explained Variance (R²) | MSE Loss | Active Latents | Dead Fraction |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for p in pareto_pts:
        tk = str(p.target_k) if p.target_k > 0 else "adaptive"
        md.append(
            f"| **{p.architecture}** | {tk} | {p.mean_l0:.2f} | {p.fve_r2:.4f} | "
            f"{p.mse_loss:.5f} | {p.active_latents}/{p.d_sae} | {p.dead_fraction:.1%} |"
        )

    md += [
        "",
        "## 2. Causal Activation Steering on 20 Triloom RNAdversary Quartets",
        "",
        "| Intervention Condition | Epistatic Rescue | Stem Rescue | uAUG Rescue | Rescue Margin | Shortcut Reliance (SRI ↓) | Eulerian Sensitivity (ESR ↑) | Edited Latents |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in steering_results:
        md.append(
            f"| **{s.condition}** | {s.epistatic_rescue_rate:.1%} | {s.stem_rescue_rate:.1%} | "
            f"{s.uaug_rescue_rate:.1%} | {s.mean_rescue_margin:+.3f} | "
            f"{s.shortcut_reliance_index:.3f} | {s.eulerian_sensitivity_ratio:.3f} | {s.num_edited_latents} |"
        )

    (out / "latest_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rnasae",
        description="Triloom RNASAE: Mechanistic Interpretability & Causal Steering for RNA Transformers.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="Train backbone + TopK/JumpReLU SAEs, build Feature Atlas & run causal steering")
    run.add_argument("--out-dir", default="benchmarks")
    run.add_argument("--checkpoint-dir", default="checkpoints")
    run.add_argument("--corpus-size", type=int, default=240)
    run.add_argument("--backbone-epochs", type=int, default=28)
    run.add_argument("--sae-epochs", type=int, default=26)
    run.add_argument("--d-sae", type=int, default=384)
    run.add_argument("--seed", type=int, default=2026)

    args = parser.parse_args()
    if args.cmd == "run":
        rep = run_full_rnasae_pipeline(
            out_dir=args.out_dir,
            checkpoint_dir=args.checkpoint_dir,
            num_corpus_seqs=args.corpus_size,
            backbone_epochs=args.backbone_epochs,
            sae_epochs=args.sae_epochs,
            d_sae=args.d_sae,
            seed=args.seed,
        )
        print(json.dumps(rep["feature_atlas_summary"], indent=2))
        print(f"Report saved -> {Path(args.out_dir) / 'rnasae_report.json'}")


if __name__ == "__main__":
    main()
