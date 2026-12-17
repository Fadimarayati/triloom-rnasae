"""HuggingFace-Native TopK & JumpReLU Sparse Autoencoders (SAEs) for RNA Transformers.

Implements:
- **TopK SAE** (Gao et al., 2024): exact k-sparse activations with pre-encoder bias
  centering, unit-norm dictionary projection, and AuxK dead-latent revival loss.
- **JumpReLU SAE** (Rajamanoharan et al., 2024): learnable per-latent thresholds with
  Straight-Through Estimator (STE) Heaviside gating and L0 sparsity penalty.
- Full ``PreTrainedModel`` + ``safetensors`` serialization for HuggingFace Hub publishing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel


class _JumpReLUFunction(torch.autograd.Function):
    """JumpReLU nonlinearity with smooth bandwidth STE gradient w.r.t. log-threshold."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, threshold: torch.Tensor, bandwidth: float):
        ctx.save_for_backward(x, threshold)
        ctx.bandwidth = bandwidth
        return x * (x > threshold).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, threshold = ctx.saved_tensors
        bw = ctx.bandwidth
        mask = (x > threshold).to(x.dtype)
        grad_x = grad_output * mask
        # Rectangular kernel STE around the jump discontinuity
        in_band = ((x - threshold).abs() < (bw * 0.5)).to(x.dtype)
        grad_thresh = -(threshold / bw) * in_band * grad_output
        return grad_x, grad_thresh.sum(dim=0), None


class _StepL0Function(torch.autograd.Function):
    """Differentiable L0 count proxy using rectangular-kernel STE."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, threshold: torch.Tensor, bandwidth: float):
        ctx.save_for_backward(x, threshold)
        ctx.bandwidth = bandwidth
        return (x > threshold).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, threshold = ctx.saved_tensors
        bw = ctx.bandwidth
        in_band = ((x - threshold).abs() < (bw * 0.5)).to(x.dtype)
        grad_x = (1.0 / bw) * in_band * grad_output
        grad_thresh = -(1.0 / bw) * in_band * grad_output
        return grad_x, grad_thresh.sum(dim=0), None


class RNASAEConfig(PretrainedConfig):
    """HuggingFace PretrainedConfig for TopK and JumpReLU Sparse Autoencoders."""

    model_type = "triloom_rnasae"

    def __init__(
        self,
        d_in: int = 96,
        d_sae: int = 384,
        architecture: str = "topk",
        k: int = 12,
        auxk: int = 24,
        auxk_coef: float = 1.0 / 32.0,
        jumprelu_init_threshold: float = 0.08,
        jumprelu_bandwidth: float = 0.05,
        l0_coef: float = 1e-3,
        hook_layer: int = 2,
        backbone_model_id: str = "fadimarayati/triloom-rnasae-topk",
        **kwargs,
    ) -> None:
        if architecture not in ("topk", "jumprelu"):
            raise ValueError(f"Unsupported SAE architecture '{architecture}'; choose 'topk' or 'jumprelu'")
        self.d_in = int(d_in)
        self.d_sae = int(d_sae)
        self.architecture = str(architecture)
        self.k = int(k)
        self.auxk = int(auxk)
        self.auxk_coef = float(auxk_coef)
        self.jumprelu_init_threshold = float(jumprelu_init_threshold)
        self.jumprelu_bandwidth = float(jumprelu_bandwidth)
        self.l0_coef = float(l0_coef)
        self.hook_layer = int(hook_layer)
        self.backbone_model_id = str(backbone_model_id)
        super().__init__(**kwargs)


@dataclass
class SAEForwardOutput:
    x_hat: torch.Tensor
    latents: torch.Tensor
    pre_acts: torch.Tensor
    loss: torch.Tensor
    mse_loss: torch.Tensor
    aux_loss: torch.Tensor
    l0: torch.Tensor
    fve: torch.Tensor  # Fraction of Variance Explained (R^2)


class RNASparseAutoencoder(PreTrainedModel):
    """TopK / JumpReLU Sparse Autoencoder with exact unit-norm decoder geometry."""

    config_class = RNASAEConfig

    def __init__(self, config: RNASAEConfig) -> None:
        super().__init__(config)
        self.b_dec = nn.Parameter(torch.zeros(config.d_in))
        self.W_enc = nn.Parameter(torch.empty(config.d_in, config.d_sae))
        self.b_enc = nn.Parameter(torch.zeros(config.d_sae))
        self.W_dec = nn.Parameter(torch.empty(config.d_sae, config.d_in))

        init_log_th = torch.full((config.d_sae,), math.log(config.jumprelu_init_threshold))
        self.log_threshold = nn.Parameter(init_log_th, requires_grad=(config.architecture == "jumprelu"))

        # Track per-latent steps since last firing for AuxK dead-latent revival
        self.register_buffer("steps_since_active", torch.zeros(config.d_sae, dtype=torch.long))
        self.post_init()
        if self.W_dec.device.type != "meta":
            self.reset_sae_parameters()

    def _init_weights(self, module: nn.Module) -> None:
        return None

    def reset_sae_parameters(self) -> None:
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.W_dec.T, a=5.0 ** 0.5)
            self.normalize_decoder_()
            # Tie initial encoder to transpose of unit-norm decoder (Anthropic / OpenAI best practice)
            self.W_enc.copy_(self.W_dec.T)
            self.b_enc.zero_()
            self.b_dec.zero_()

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        """Project every dictionary vector (row of ``W_dec``) onto the unit L2 sphere."""
        norms = self.W_dec.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        self.W_dec.div_(norms)

    @torch.no_grad()
    def project_decoder_gradients_(self) -> None:
        """Remove radial gradient component parallel to unit-norm decoder rows (Bricken et al., 2023)."""
        if self.W_dec.grad is None:
            return
        parallel = (self.W_dec.grad * self.W_dec).sum(dim=-1, keepdim=True)
        self.W_dec.grad.sub_(parallel * self.W_dec)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(sparse_latents [..., d_sae], pre_acts [..., d_sae])``."""
        x_cent = x - self.b_dec
        pre_acts = x_cent @ self.W_enc + self.b_enc

        if self.config.architecture == "topk":
            k = min(self.config.k, self.config.d_sae)
            top_vals, top_idx = torch.topk(F.relu(pre_acts), k=k, dim=-1)
            latents = torch.zeros_like(pre_acts)
            latents.scatter_(-1, top_idx, top_vals)
        else:
            threshold = self.log_threshold.exp()
            latents = _JumpReLUFunction.apply(F.relu(pre_acts), threshold, self.config.jumprelu_bandwidth)
        return latents, pre_acts

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return latents @ self.W_dec + self.b_dec

    def forward(
        self,
        x: torch.Tensor,
        dead_threshold_steps: int = 12,
        update_activity: bool = False,
    ) -> SAEForwardOutput:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.config.d_in)

        latents, pre_acts = self.encode(x_flat)
        x_hat = self.decode(latents)

        residual = x_flat - x_hat
        mse_loss = residual.pow(2).mean()

        # Fraction of Variance Explained (R^2)
        total_var = (x_flat - x_flat.mean(dim=0, keepdim=True)).pow(2).mean().clamp(min=1e-8)
        fve = (1.0 - mse_loss / total_var).detach()
        l0 = (latents > 0).float().sum(dim=-1).mean()

        if update_activity and self.training:
            with torch.no_grad():
                fired = (latents > 0).any(dim=0)
                self.steps_since_active = torch.where(
                    fired,
                    torch.zeros_like(self.steps_since_active),
                    self.steps_since_active + 1,
                )

        # Auxiliary sparsity / dead-latent revival loss
        if self.config.architecture == "topk":
            dead_mask = self.steps_since_active >= dead_threshold_steps
            if int(dead_mask.sum().item()) > 0 and self.config.auxk_coef > 0.0:
                dead_pre = F.relu(pre_acts) * dead_mask.to(pre_acts.dtype)
                k_aux = min(self.config.auxk, int(dead_mask.sum().item()))
                aux_vals, aux_idx = torch.topk(dead_pre, k=k_aux, dim=-1)
                aux_latents = torch.zeros_like(dead_pre)
                aux_latents.scatter_(-1, aux_idx, aux_vals)
                aux_recon = aux_latents @ self.W_dec
                aux_loss = (residual.detach() - aux_recon).pow(2).mean()
            else:
                aux_loss = torch.zeros((), device=x.device, dtype=x.dtype)
            total_loss = mse_loss + self.config.auxk_coef * aux_loss
        else:
            threshold = self.log_threshold.exp()
            l0_ste = _StepL0Function.apply(F.relu(pre_acts), threshold, self.config.jumprelu_bandwidth).sum(dim=-1).mean()
            aux_loss = l0_ste
            total_loss = mse_loss + self.config.l0_coef * l0_ste

        return SAEForwardOutput(
            x_hat=x_hat.reshape(orig_shape),
            latents=latents.reshape(*orig_shape[:-1], self.config.d_sae),
            pre_acts=pre_acts.reshape(*orig_shape[:-1], self.config.d_sae),
            loss=total_loss,
            mse_loss=mse_loss,
            aux_loss=aux_loss,
            l0=l0.detach(),
            fve=fve,
        )


AutoConfig.register("triloom_rnasae", RNASAEConfig)
RNASAEConfig.register_for_auto_class("AutoConfig")
AutoModel.register(RNASAEConfig, RNASparseAutoencoder)
RNASparseAutoencoder.register_for_auto_class("AutoModel")
