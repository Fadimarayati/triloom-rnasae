# Triloom RNASAE

[![CI](https://github.com/Fadimarayati/triloom-rnasae/actions/workflows/ci.yml/badge.svg)](https://github.com/Fadimarayati/triloom-rnasae/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![HF Model](https://img.shields.io/badge/🤗%20Model-triloom--rnasae--topk-yellow.svg)](https://huggingface.co/fadimarayati/triloom-rnasae-topk)
[![HF Dataset](https://img.shields.io/badge/🤗%20Dataset-triloom--rnasae--feature--atlas-orange.svg)](https://huggingface.co/datasets/fadimarayati/triloom-rnasae-feature-atlas)
[![HF Space](https://img.shields.io/badge/🤗%20Space-triloom--rnasae--explorer-blueviolet.svg)](https://huggingface.co/spaces/fadimarayati/triloom-rnasae-explorer)

**Mechanistic Interpretability, TopK & JumpReLU Sparse Autoencoders (SAEs), Automated Biological Feature Atlases, and Causal Activation Steering for HuggingFace RNA Transformers**

*Developed by [Triloom Bio LLC](https://github.com/Fadimarayati)* · **Hugging Face:** [Model (`safetensors`)](https://huggingface.co/fadimarayati/triloom-rnasae-topk) · [Feature Atlas Dataset](https://huggingface.co/datasets/fadimarayati/triloom-rnasae-feature-atlas) · [Interactive Space](https://huggingface.co/spaces/fadimarayati/triloom-rnasae-explorer)

![Triloom RNASAE Pareto Frontier & Causal Steering](benchmarks/rnasae_diagnostics.svg)

---

## Why Mechanistic Interpretability Matters for RNA Foundation Models

RNA transformers routinely mix **genuine biophysical circuits** (Watson–Crick stem pairing, compensatory base-pair epistasis, 5' UTR `uAUG`/stop reading-frame scanning) with **low-order composition shortcuts** ($k \le 2$ GC% and dinucleotide stacking heuristics) inside the same polysemantic residual-stream neurons.

**Triloom RNASAE** (`rnasae`) brings frontier **Sparse Autoencoder (SAE) mechanistic interpretability** directly to HuggingFace RNA models and evaluates causal interventions live on the 20 biological counterfactual quartets from **[Triloom RNAdversary](https://github.com/Fadimarayati/triloom-rnadversary)** ([HF Dataset](https://huggingface.co/datasets/fadimarayati/triloom-rnadversary-quartets)):

* **HuggingFace-Native TopK & JumpReLU SAEs (`sae.py`):** Custom `PreTrainedModel` (`AutoModel`-registered, `safetensors`-serialized) implementing **TopK + AuxK dead-latent revival** (Gao et al., 2024), **JumpReLU with rectangular-kernel STE** (Rajamanoharan et al., 2024), and **Bricken et al. unit-norm decoder + orthogonal radial gradient projection**.
* **PyTorch Forward-Hook Activation Harvesting & Error-Preserving Causal Patching (`hooks.py`):** Works on both the built-in RoPE + SwiGLU RNA transformer (`rna_backbone.py`) and external HuggingFace RNA foundation models (`RNA-FM`, `RiNALMo`, `ERNIE-RNA`) via `register_forward_hook`.
* **Automated Monosemantic Feature Atlas (`feature_atlas.py`):** Correlates every active dictionary feature against 8 ground-truth biophysical & shortcut concepts (McCaskill stem pairing, loop accessibility, GC/AU tracts, `uAUG`, stop codons, Kozak purines, CpG steps), extracts max-activating 9-nt RNA motifs, and exports a multi-config **HuggingFace Parquet Dataset**.
* **Direct Fitness Attribution (DFA) & Causal Steering (`steering.py`):** Proves both **causal necessity** (ablating discovered structural latents collapses epistatic rescue) and **causal steerability** (suppressing composition-shortcut latents while amplifying structural latents flips the rescue margin positive and boosts stem rescue).

---

## Live Executed Benchmarks

### 1. SAE Sparsity–Reconstruction Pareto Frontier (`d_in = 96 -> d_sae = 384`, 4x Overcomplete)

| Architecture | Target $k$ | Mean $L_0$ | Explained Variance ($R^2$) | MSE Loss | Active Latents | Dead Fraction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TopK** | 4 | 4.00 | 0.9587 | 0.02507 | 109 / 384 | 71.6% |
| **TopK** | 8 | 8.00 | 0.9856 | 0.00877 | 194 / 384 | 49.5% |
| **TopK** *(Primary)* | **12** | **12.00** | **0.9930** | **0.00426** | **261 / 384** | **32.0%** |
| **TopK** | 24 | 24.00 | 0.9983 | 0.00105 | 354 / 384 | 7.8% |
| **JumpReLU** *(STE)* | adaptive | **7.77** | **0.9857** | 0.00869 | 86 / 384 | 77.6% |

*(JumpReLU matches TopK `k=8`'s $R^2 = 0.9857$ at strictly lower active $L_0 = 7.77$, reproducing the expected adaptive-threshold Pareto trade-off.)*

### 2. Causal Activation Steering on All 20 `Triloom RNAdversary` Quartets (80 Sequences)

| Intervention Condition | Epistatic Rescue | Stem Rescue ($d=2$) | `uAUG` Rescue | Rescue Margin | Shortcut Reliance (`SRI` ↓) | Eulerian Sensitivity (`ESR` ↑) | Edited Latents |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Unpatched Backbone (Baseline)** | 55.0% | 60.0% | 40.0% | −0.003 | 0.800 | 0.365 | 0 |
| **2. SAE Reconstruction Patch (Faithfulness)** | **55.0%** | **60.0%** | **40.0%** | **−0.003** | **0.800** | **0.363** | 0 |
| **3. Ablate Discovered Structure Latents** | **40.0% (−15.0 pp)** | **46.7% (−13.3 pp)** | 20.0% | **−0.024** | 0.792 | **0.320** | **2** |
| **4. Suppress Shortcut + Amplify Structure** | 55.0% | **66.7% (+6.7 pp)** | 20.0% | **+0.027** | **0.795** | **0.373** | 10 |

* **Faithful Sparse Bottleneck:** Replacing the post-RMSNorm residual stream with the `k=12` SAE reconstruction reproduces baseline Epistatic Rescue (`55.0%`), Rescue Margin (`−0.003`), and `SRI` (`0.800`) almost identically.
* **Causal Necessity:** Zeroing out just **2** discovered structural latents drops Epistatic Rescue by **−15.0 percentage points** (`55.0% -> 40.0%`) and drops `ESR` (`0.365 -> 0.320`).
* **Causal Steerability:** Suppressing discovered composition-shortcut latents while amplifying structural latents pushes Stem Rescue from **`60.0% -> 66.7%`**, flips the mean counterfactual Rescue Margin from **`−0.003` to `+0.027`**, and increases Eulerian Sensitivity (`0.365 -> 0.373`).

---

## Installation & Quickstart

```bash
pip install -e ".[dev]"
pytest -v

# Run full backbone + TopK/JumpReLU Pareto sweep + Feature Atlas + 20-quartet causal steering
rnasae run --out-dir benchmarks --checkpoint-dir checkpoints --corpus-size 360 --backbone-epochs 36 --sae-epochs 32
```

### Loading Published `safetensors` SAE & Feature Atlas From Hugging Face Hub

```python
from datasets import load_dataset
from triloom_rnasae import RNASparseAutoencoder, SteeringIntervention, apply_sae_steering_hook

sae = RNASparseAutoencoder.from_pretrained("fadimarayati/triloom-rnasae-topk")
atlas = load_dataset("fadimarayati/triloom-rnasae-feature-atlas", "feature_atlas", split="test")
print(atlas[0])
```

---

## Repository Structure

```text
src/triloom_rnasae/
  rna_backbone.py            AutoModel-registered bidirectional RoPE + SwiGLU RNA transformer
  sae.py                     AutoModel-registered TopK (+AuxK) & JumpReLU (+STE) SAEs
  hooks.py                   PyTorch forward-hook activation extractor & error-preserving patcher
  biophysics_labels.py       McCaskill pairing & 8-concept annotator + bundled RNAdversary quartets
  trainer.py                 Multi-task backbone trainer, hook harvester & L0-R^2 Pareto sweep
  feature_atlas.py           Automated monosemantic feature discovery & Parquet dataset exporter
  steering.py                Direct Fitness Attribution (DFA) & 4-condition causal steering suite
  plotting.py                Two-panel SVG Pareto frontier & causal steering diagnostics
  cli.py                     `rnasae` CLI
docs/methodology.md          Mathematical derivations (TopK AuxK, JumpReLU STE, DFA, patching)
benchmarks/                  Executed JSON report, Markdown tables, Parquet Feature Atlas & SVG
tests/test_rnasae.py         AutoModel/safetensors, unit-norm/grad-proj, STE, hooks & steering tests
```

## Citation

If you use **Triloom RNASAE** or its Hugging Face checkpoints and Feature Atlas in your research, please cite via [`CITATION.cff`](CITATION.cff):

```bibtex
@software{marayati2026triloom_rnasae,
  author  = {Marayati, Bahjat Fadi},
  title   = {Triloom RNASAE: Mechanistic Interpretability, TopK & JumpReLU Sparse Autoencoders, and Causal Activation Steering for HuggingFace RNA Transformers},
  year    = {2026},
  version = {0.2.1},
  url     = {https://github.com/Fadimarayati/triloom-rnasae}
}
```

## License

MIT License — Copyright (c) 2026 Triloom Bio LLC / Bahjat Fadi Marayati, Ph.D.
