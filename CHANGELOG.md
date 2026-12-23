# Changelog

All notable changes to **Triloom RNASAE** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.1] - 2026-12-22

### Added
- Added academic `CITATION.cff`, semantic `CHANGELOG.md`, and top-level CI, MIT, Python 3.10+, and Hugging Face Hub README badges linking live published artifacts:
  - **Model (`safetensors` TopK SAE):** [`fadimarayati/triloom-rnasae-topk`](https://huggingface.co/fadimarayati/triloom-rnasae-topk)
  - **Parquet Feature Atlas Dataset:** [`fadimarayati/triloom-rnasae-feature-atlas`](https://huggingface.co/datasets/fadimarayati/triloom-rnasae-feature-atlas)
  - **Interactive Explorer Space:** [`fadimarayati/triloom-rnasae-explorer`](https://huggingface.co/spaces/fadimarayati/triloom-rnasae-explorer)
- Expanded `resolve_transformer_layer` in `hooks.py` to resolve `multimolecule` Hugging Face RNA foundation model encoder hierarchies (`rnafm`, `rinalmo`, `utrlm`, `ernierna`, `splicebert`) out of the box, with unit tests covering external backbone resolution and steering intervention modes (`scale_factors`, `add_offsets`, `replace_with_reconstruction`).

## [0.2.0] - 2026-12-16

### Added
- Custom `AutoConfig` / `AutoModel` TopK (+ AuxK dead-latent revival) and JumpReLU (+ rectangular-kernel STE) Sparse Autoencoders (`sae.py`) with Bricken et al. unit-norm decoder constraints and orthogonal radial gradient projection.
- Custom bidirectional RoPE + SwiGLU RNA transformer (`rna_backbone.py`) and PyTorch forward-hook activation harvester & error-preserving causal patching engine (`hooks.py`).
- Automated 8-concept biophysical Feature Atlas & multi-config Hugging Face Parquet exporter (`feature_atlas.py`, `biophysics_labels.py`).
- Direct Fitness Attribution (DFA) and 4-condition causal activation steering evaluation suite across all 20 `Triloom RNAdversary` biological counterfactual quartets (`steering.py`), two-panel SVG Pareto & steering diagnostics (`plotting.py`), and GitHub Actions CI.
