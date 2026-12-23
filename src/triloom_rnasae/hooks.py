"""PyTorch Forward-Hook Activation Extractor & Residual-Preserving SAE Steering Engine.

Works identically on ``RNAMaskedBackbone`` and external HuggingFace RNA Foundation Models
(``multimolecule/rnafm``, ``multimolecule/rinalmo``, ``ERNIE-RNA``) via standard PyTorch
``register_forward_hook`` on transformer encoder layers.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence

import torch
import torch.nn as nn

from .sae import RNASparseAutoencoder


def resolve_transformer_layer(model: nn.Module, layer_idx: int) -> nn.Module:
    """Locate a transformer block or final residual-stream LayerNorm (``layer_idx == -1``)."""
    if layer_idx == -1:
        for attr in ("norm", "ln_f", "final_layer_norm"):
            if hasattr(model, attr):
                return getattr(model, attr)
    candidates = [
        ("layers",),
        ("encoder", "layer"),
        ("encoder", "layers"),
        ("rnafm", "encoder", "layer"),
        ("rinalmo", "encoder", "layer"),
        ("rinalmo", "transformer", "blocks"),
        ("utrlm", "encoder", "layer"),
        ("ernierna", "encoder", "layer"),
        ("splicebert", "encoder", "layer"),
        ("esm", "encoder", "layer"),
        ("roberta", "encoder", "layer"),
        ("bert", "encoder", "layer"),
        ("model", "layers"),
    ]
    for path in candidates:
        obj = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, (nn.ModuleList, list, tuple)):
            return obj[layer_idx]
    raise AttributeError(f"Could not resolve transformer layer {layer_idx} on {type(model).__name__}")


@dataclass
class SteeringIntervention:
    """Surgical SAE latent intervention applied inside a transformer residual stream.

    Uses **error-preserving SAE patching**:
        ``h_out = h_orig + (decode(z_steered) - decode(z_orig))``
    so when no latents are modified, ``h_out == h_orig`` identically, isolating the
    pure causal effect of ablating or amplifying specific monosemantic features.
    """

    ablate_indices: Sequence[int] = field(default_factory=tuple)
    scale_factors: Dict[int, float] = field(default_factory=dict)
    add_offsets: Dict[int, float] = field(default_factory=dict)
    replace_with_reconstruction: bool = False


@contextmanager
def capture_layer_activations(
    model: nn.Module,
    layer_idx: int,
) -> Iterator[List[torch.Tensor]]:
    """Context manager recording detached residual-stream tensors ``(B, T, D)`` from ``layer_idx``."""
    target = resolve_transformer_layer(model, layer_idx)
    captured: List[torch.Tensor] = []

    def _hook(_module: nn.Module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden.detach())
        return output

    handle = target.register_forward_hook(_hook)
    try:
        yield captured
    finally:
        handle.remove()


@contextmanager
def apply_sae_steering_hook(
    model: nn.Module,
    layer_idx: int,
    sae: RNASparseAutoencoder,
    intervention: SteeringIntervention,
) -> Iterator[None]:
    """Attach a forward hook that encodes ``h``, steers SAE latents, and patches ``h`` causally."""
    target = resolve_transformer_layer(model, layer_idx)

    def _steer_hook(_module: nn.Module, _inputs, output):
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output

        orig_dtype = hidden.dtype
        h_f32 = hidden.float()
        latents, _ = sae.encode(h_f32)
        recon_orig = sae.decode(latents)

        z_mod = latents.clone()
        if intervention.ablate_indices:
            z_mod[..., list(intervention.ablate_indices)] = 0.0
        for idx, factor in intervention.scale_factors.items():
            z_mod[..., int(idx)] = z_mod[..., int(idx)] * float(factor)
        for idx, offset in intervention.add_offsets.items():
            z_mod[..., int(idx)] = (z_mod[..., int(idx)] + float(offset)).clamp(min=0.0)

        recon_mod = sae.decode(z_mod)
        if intervention.replace_with_reconstruction:
            patched = recon_mod
        else:
            # Error-preserving causal patch: isolates strictly the edited feature directions
            patched = h_f32 + (recon_mod - recon_orig)

        patched = patched.to(orig_dtype)
        if is_tuple:
            return (patched, *output[1:])
        return patched

    handle = target.register_forward_hook(_steer_hook)
    try:
        yield
    finally:
        handle.remove()
