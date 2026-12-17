# Triloom RNASAE — Sparsity Pareto & Causal Steering Report

## 1. SAE Sparsity–Reconstruction Pareto Frontier (`d_in=96 -> d_sae=384`)

| Architecture | Target k | Mean L0 | Explained Variance (R²) | MSE Loss | Active Latents | Dead Fraction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TopK** | 4 | 4.00 | 0.9587 | 0.02507 | 109/384 | 71.6% |
| **TopK** | 8 | 8.00 | 0.9856 | 0.00877 | 194/384 | 49.5% |
| **TopK** | 12 | 12.00 | 0.9930 | 0.00426 | 261/384 | 32.0% |
| **TopK** | 24 | 24.00 | 0.9983 | 0.00105 | 354/384 | 7.8% |
| **JumpReLU** | adaptive | 7.77 | 0.9857 | 0.00869 | 86/384 | 77.6% |

## 2. Causal Activation Steering on 20 Triloom RNAdversary Quartets

| Intervention Condition | Epistatic Rescue | Stem Rescue | uAUG Rescue | Rescue Margin | Shortcut Reliance (SRI ↓) | Eulerian Sensitivity (ESR ↑) | Edited Latents |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Unpatched Backbone (Baseline)** | 55.0% | 60.0% | 40.0% | -0.003 | 0.800 | 0.365 | 0 |
| **2. SAE Reconstruction Patch (Faithfulness)** | 55.0% | 60.0% | 40.0% | -0.003 | 0.800 | 0.363 | 0 |
| **3. Ablate Discovered Structure/Motif Latents** | 40.0% | 46.7% | 20.0% | -0.024 | 0.792 | 0.320 | 2 |
| **4. Suppress Shortcut + Amplify Structure Latents** | 55.0% | 66.7% | 20.0% | +0.027 | 0.795 | 0.373 | 10 |
