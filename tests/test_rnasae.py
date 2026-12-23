"""Verification test suite for Triloom RNASAE (TopK/JumpReLU SAEs, hooks, steering & HF safetensors)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModel

from triloom_rnasae import (
    __version__,
    RNABackboneConfig,
    RNAMaskedBackbone,
    RNASAEConfig,
    RNASparseAutoencoder,
    SteeringIntervention,
    apply_sae_steering_hook,
    build_feature_atlas,
    collate_rna_batch,
    export_feature_atlas_parquet,
    generate_structured_rna_corpus,
    harvest_hook_activations,
    load_rnadversary_quartets,
    resolve_transformer_layer,
    run_causal_steering_suite,
    train_rna_backbone,
    train_sae,
)


def test_hf_automodel_and_safetensors_roundtrip_backbone_and_sae(tmp_path: Path) -> None:
    torch.manual_seed(11)
    bb = RNAMaskedBackbone(RNABackboneConfig(hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4)).eval()
    sae = RNASparseAutoencoder(RNASAEConfig(d_in=48, d_sae=192, architecture="topk", k=8)).eval()

    bb_dir = tmp_path / "bb"
    sae_dir = tmp_path / "sae"
    bb.save_pretrained(str(bb_dir), safe_serialization=True)
    sae.save_pretrained(str(sae_dir), safe_serialization=True)

    assert (bb_dir / "model.safetensors").exists()
    assert (sae_dir / "model.safetensors").exists()

    bb2 = AutoModel.from_pretrained(str(bb_dir)).eval()
    sae2 = AutoModel.from_pretrained(str(sae_dir)).eval()
    assert AutoConfig.from_pretrained(str(sae_dir)).model_type == "triloom_rnasae"

    ids, mask = collate_rna_batch(["GGGCUCGCUUCCAGUGUGAAGCGGAAC"])
    with torch.no_grad():
        h1 = bb(ids, mask).last_hidden_state
        h2 = bb2(ids, mask).last_hidden_state
        assert torch.max(torch.abs(h1 - h2)).item() < 1e-6

        o1 = sae(h1).x_hat
        o2 = sae2(h1).x_hat
        assert torch.max(torch.abs(o1 - o2)).item() < 1e-6


def test_topk_geometry_unit_norm_and_orthogonal_grad_projection() -> None:
    torch.manual_seed(3)
    sae = RNASparseAutoencoder(RNASAEConfig(d_in=32, d_sae=128, architecture="topk", k=6))
    x = torch.randn(64, 32)
    out = sae(x, update_activity=True)

    # Exact TopK sparsity bound: every token has <= k active latents
    l0_per_tok = (out.latents > 0).sum(dim=-1)
    assert int(l0_per_tok.max().item()) <= 6

    # Unit-norm dictionary rows
    row_norms = sae.W_dec.norm(dim=-1)
    assert torch.max(torch.abs(row_norms - 1.0)).item() < 1e-5

    # Orthogonal radial gradient projection (Bricken et al., 2023)
    out.loss.backward()
    sae.project_decoder_gradients_()
    radial_dot = (sae.W_dec.grad * sae.W_dec).sum(dim=-1)
    assert torch.max(torch.abs(radial_dot)).item() < 1e-5


def test_jumprelu_ste_threshold_gradient_flow() -> None:
    torch.manual_seed(5)
    sae = RNASparseAutoencoder(
        RNASAEConfig(d_in=32, d_sae=96, architecture="jumprelu", jumprelu_init_threshold=0.05, jumprelu_bandwidth=0.25)
    )
    x = torch.randn(128, 32)
    out = sae(x)
    out.loss.backward()
    assert sae.log_threshold.grad is not None
    assert float(sae.log_threshold.grad.abs().sum().item()) > 0.0


def test_error_preserving_steering_hook_identity_and_causal_effect() -> None:
    torch.manual_seed(9)
    bb = RNAMaskedBackbone(RNABackboneConfig(hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4)).eval()
    sae = RNASparseAutoencoder(RNASAEConfig(d_in=48, d_sae=128, architecture="topk", k=8, hook_layer=1)).eval()
    ids, mask = collate_rna_batch(["GUUCUCGCUUCCAGUGUGAAGCGGAAC", "GGGAUAUAAUCCCGGGAAAUUUCCCGGG"])

    with torch.no_grad():
        base_fit, _ = bb.predict_sequence_fitness(ids, mask)
        # Empty error-preserving intervention must match unpatched backbone to machine precision
        with apply_sae_steering_hook(bb, 1, sae, SteeringIntervention()):
            noop_fit, _ = bb.predict_sequence_fitness(ids, mask)
        assert torch.max(torch.abs(base_fit - noop_fit)).item() < 1e-5

        # Scaling all latents must produce a measurable causal shift in output fitness
        with apply_sae_steering_hook(bb, 1, sae, SteeringIntervention(ablate_indices=list(range(128)))):
            abl_fit, _ = bb.predict_sequence_fitness(ids, mask)
        assert torch.max(torch.abs(base_fit - abl_fit)).item() > 1e-4


def test_end_to_end_harvest_train_atlas_parquet_and_steering(tmp_path: Path) -> None:
    seqs = generate_structured_rna_corpus(num_sequences=24, seed=7)
    bb, hist = train_rna_backbone(seqs, hidden_size=48, num_layers=2, epochs=4, batch_size=12, seed=7)
    assert len(hist) == 4

    harvested = harvest_hook_activations(bb, seqs, layer_idx=1)
    assert harvested.activations.shape[1] == 48
    assert harvested.concept_labels.shape == (harvested.activations.shape[0], 8)

    sae, sae_hist = train_sae(
        harvested.activations,
        RNASAEConfig(d_in=48, d_sae=128, architecture="topk", k=8, hook_layer=1),
        epochs=6,
        seed=7,
    )
    assert sae_hist[-1]["fve_r2"] > sae_hist[0]["fve_r2"]

    with torch.no_grad():
        latents, _ = sae.encode(harvested.activations)
    feats, summary = build_feature_atlas(latents.numpy(), harvested.concept_labels, harvested.token_contexts)
    assert summary["active_features"] > 0

    steering = run_causal_steering_suite(bb, sae, feats, hook_layer=1)
    assert len(steering) == 4
    assert len(load_rnadversary_quartets()) == 20

    checksums = export_feature_atlas_parquet(feats, [{"k": 8, "fve": 0.9}], [{"cond": "base"}], tmp_path / "atlas")
    assert "feature_atlas/test-00000-of-00001.parquet" in checksums
    reloaded = load_dataset("parquet", data_files={"test": str(tmp_path / "atlas/data/feature_atlas/test-00000-of-00001.parquet")})
    assert len(reloaded["test"]) == len(feats)


def test_external_rna_fm_layer_resolution_and_steering_modes() -> None:
    class _DummyBlock(torch.nn.Module):
        pass

    class _DummyEncoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = torch.nn.ModuleList([_DummyBlock(), _DummyBlock()])

    class _DummyRNAFM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rnafm = torch.nn.Module()
            self.rnafm.encoder = _DummyEncoder()

    class _DummyRiNALMo(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rinalmo = torch.nn.Module()
            self.rinalmo.transformer = torch.nn.Module()
            self.rinalmo.transformer.blocks = torch.nn.ModuleList([_DummyBlock(), _DummyBlock()])

    rnafm = _DummyRNAFM()
    rinalmo = _DummyRiNALMo()
    assert resolve_transformer_layer(rnafm, 1) is rnafm.rnafm.encoder.layer[1]
    assert resolve_transformer_layer(rinalmo, 0) is rinalmo.rinalmo.transformer.blocks[0]

    torch.manual_seed(17)
    bb = RNAMaskedBackbone(RNABackboneConfig(hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4)).eval()
    sae = RNASparseAutoencoder(RNASAEConfig(d_in=48, d_sae=128, architecture="topk", k=8, hook_layer=1)).eval()
    ids, mask = collate_rna_batch(["GGGCUCGCUUCCAGUGUGAAGCGGAAC"])

    with torch.no_grad():
        base_fit, _ = bb.predict_sequence_fitness(ids, mask)
        with apply_sae_steering_hook(
            bb,
            1,
            sae,
            SteeringIntervention(scale_factors={0: 2.0}, add_offsets={1: 0.5}, replace_with_reconstruction=True),
        ):
            steered_fit, _ = bb.predict_sequence_fitness(ids, mask)
        assert torch.isfinite(steered_fit).all()
        assert torch.max(torch.abs(base_fit - steered_fit)).item() > 1e-4

    assert __version__ == "0.2.1"
