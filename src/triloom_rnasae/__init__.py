"""Triloom RNASAE: Mechanistic Interpretability & Causal Activation Steering for RNA LMs."""

from .biophysics_labels import (
    CONCEPT_NAMES,
    annotate_rna_concepts,
    compute_pairing_profile,
    generate_structured_rna_corpus,
    load_rnadversary_quartets,
)
from .feature_atlas import FeatureRecord, build_feature_atlas, export_feature_atlas_parquet
from .hooks import (
    SteeringIntervention,
    apply_sae_steering_hook,
    capture_layer_activations,
    resolve_transformer_layer,
)
from .rna_backbone import (
    RNABackboneConfig,
    RNAMaskedBackbone,
    collate_rna_batch,
    encode_rna,
)
from .sae import RNASAEConfig, RNASparseAutoencoder, SAEForwardOutput
from .steering import SteeringResult, evaluate_backbone_on_quartets, run_causal_steering_suite
from .trainer import (
    HarvestedActivations,
    ParetoPoint,
    harvest_hook_activations,
    run_sparsity_pareto_sweep,
    train_rna_backbone,
    train_sae,
)

__version__ = "0.2.0"

__all__ = [
    "CONCEPT_NAMES",
    "FeatureRecord",
    "HarvestedActivations",
    "ParetoPoint",
    "RNABackboneConfig",
    "RNAMaskedBackbone",
    "RNASAEConfig",
    "RNASparseAutoencoder",
    "SAEForwardOutput",
    "SteeringIntervention",
    "SteeringResult",
    "annotate_rna_concepts",
    "apply_sae_steering_hook",
    "build_feature_atlas",
    "capture_layer_activations",
    "collate_rna_batch",
    "compute_pairing_profile",
    "encode_rna",
    "evaluate_backbone_on_quartets",
    "export_feature_atlas_parquet",
    "generate_structured_rna_corpus",
    "harvest_hook_activations",
    "load_rnadversary_quartets",
    "resolve_transformer_layer",
    "run_causal_steering_suite",
    "run_sparsity_pareto_sweep",
    "train_rna_backbone",
    "train_sae",
]
