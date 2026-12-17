"""Backbone Pre-Training, PyTorch Hook Activation Harvesting, and TopK/JumpReLU SAE Trainers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .biophysics_labels import (
    annotate_rna_concepts,
    generate_structured_rna_corpus,
    load_rnadversary_quartets,
)
from .hooks import capture_layer_activations
from .rna_backbone import RNABackboneConfig, RNAMaskedBackbone, TOKEN_TO_ID, collate_rna_batch
from .sae import RNASAEConfig, RNASparseAutoencoder


def _biophysical_sequence_target(seq: str, dg: float, p_paired: np.ndarray) -> float:
    """Compute realistic sequence fitness target blending true stem/uORF physics + GC shortcut."""
    s = seq.upper().replace("T", "U")
    # True biophysical signal: thermodynamic folding stability + 5' uORF reading-frame penalty
    stab_term = -dg / max(len(s), 1) * 3.0 + float(p_paired.mean()) * 1.4
    # Penalize unterminated upstream uAUG (before final 9 nt) lacking an in-frame stop before end
    uorf_pen = 0.0
    for i in range(0, max(0, len(s) - 12)):
        if s[i : i + 3] == "AUG":
            has_inframe_stop = any(
                s[j : j + 3] in ("UAA", "UAG", "UGA") for j in range(i + 3, len(s) - 6, 3)
            )
            if not has_inframe_stop:
                uorf_pen += 0.9
                break
    gc_frac = (s.count("G") + s.count("C")) / max(len(s), 1)
    # Mild GC composition confounder mirroring real RNA foundation models
    shortcut_term = 0.85 * (gc_frac - 0.5)
    return float(stab_term - uorf_pen + shortcut_term)


@dataclass(frozen=True)
class HarvestedActivations:
    activations: torch.Tensor       # (N_tokens, d_model)
    concept_labels: np.ndarray      # (N_tokens, 8)
    token_contexts: List[str]       # 9-nt centered RNA window per token


@dataclass(frozen=True)
class ParetoPoint:
    architecture: str
    target_k: int
    mean_l0: float
    fve_r2: float
    mse_loss: float
    dead_fraction: float
    active_latents: int
    d_sae: int


def train_rna_backbone(
    sequences: Sequence[str],
    hidden_size: int = 96,
    num_layers: int = 3,
    epochs: int = 28,
    batch_size: int = 24,
    lr: float = 3e-3,
    seed: int = 2026,
    device: torch.device | str = "cpu",
) -> Tuple[RNAMaskedBackbone, List[Dict[str, float]]]:
    """Train the bidirectional RNA transformer backbone on joint MLM + pairing + fitness."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    cfg = RNABackboneConfig(
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 3,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
    )
    model = RNAMaskedBackbone(cfg).to(dev)

    # Precompute ground-truth biophysical targets once
    concept_targets: List[np.ndarray] = []
    pair_targets: List[np.ndarray] = []
    fit_targets: List[float] = []
    for seq in sequences:
        c_mat, dg, p_paired = annotate_rna_concepts(seq)
        concept_targets.append(c_mat)
        pair_targets.append(p_paired.astype(np.float32))
        fit_targets.append(_biophysical_sequence_target(seq, dg, p_paired))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    history: List[Dict[str, float]] = []
    model.train()
    n_seq = len(sequences)

    for ep in range(1, epochs + 1):
        order = rng.permutation(n_seq)
        ep_loss = []
        ep_pair = []
        ep_fit = []

        for start in range(0, n_seq, batch_size):
            idxs = [int(i) for i in order[start : start + batch_size]]
            batch_seqs = [sequences[i] for i in idxs]
            input_ids, attn_mask = collate_rna_batch(batch_seqs, device=dev)

            # Create masked inputs for MLM objective (15% random masking of interior nucleotides)
            masked_ids = input_ids.clone()
            mlm_labels = torch.full_like(input_ids, -100)
            is_base = (input_ids >= 4) & (attn_mask > 0)
            rand_mask = (torch.rand_like(input_ids.float()) < 0.15) & is_base
            masked_ids[rand_mask] = TOKEN_TO_ID["<mask>"]
            mlm_labels[rand_mask] = input_ids[rand_mask]

            optimizer.zero_grad(set_to_none=True)

            # 1. MLM forward pass
            mlm_out = model(input_ids=masked_ids, attention_mask=attn_mask)
            mlm_logits = model.mlm_head(mlm_out.last_hidden_state)
            loss_mlm = F.cross_entropy(mlm_logits.view(-1, cfg.vocab_size), mlm_labels.view(-1), ignore_index=-100)
            if torch.isnan(loss_mlm):
                loss_mlm = torch.zeros((), device=dev)

            # 2. Clean forward pass for base-pairing, motif concepts, and sequence fitness heads
            clean_out = model(input_ids=input_ids, attention_mask=attn_mask)
            h_clean = clean_out.last_hidden_state
            pair_logits = model.pairing_head(h_clean).squeeze(-1)
            concept_logits = model.concept_head(h_clean)  # (B, T, 8)

            valid = (attn_mask > 0) & (input_ids != TOKEN_TO_ID["<cls>"]) & (input_ids != TOKEN_TO_ID["<eos>"])
            valid_f = valid.float()
            pooled = (h_clean * valid_f.unsqueeze(-1)).sum(dim=1) / valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            fit_pred = model.fitness_head(pooled).squeeze(-1)

            fit_y = torch.tensor([fit_targets[i] for i in idxs], dtype=torch.float32, device=dev)
            loss_fit = F.mse_loss(fit_pred, fit_y)

            pair_y = torch.zeros_like(pair_logits)
            pair_w = torch.zeros_like(pair_logits)
            conc_y = torch.zeros_like(concept_logits)
            for bi, idx in enumerate(idxs):
                p_arr = pair_targets[idx]
                L = len(p_arr)
                pair_y[bi, 1 : 1 + L] = torch.from_numpy(p_arr).to(dev)
                pair_w[bi, 1 : 1 + L] = 1.0
                conc_y[bi, 1 : 1 + L, :] = torch.from_numpy(concept_targets[idx]).to(dev)
            bce = F.binary_cross_entropy_with_logits(pair_logits, pair_y, reduction="none")
            loss_pair = (bce * pair_w).sum() / pair_w.sum().clamp(min=1.0)
            conc_bce = F.binary_cross_entropy_with_logits(concept_logits, conc_y, reduction="none")
            loss_conc = (conc_bce * pair_w.unsqueeze(-1)).sum() / (pair_w.sum().clamp(min=1.0) * 8.0)

            loss = 0.45 * loss_mlm + 1.2 * loss_pair + 0.9 * loss_conc + 1.5 * loss_fit
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            ep_loss.append(float(loss.item()))
            ep_pair.append(float(loss_pair.item()))
            ep_fit.append(float(loss_fit.item()))

        scheduler.step()
        history.append(
            {
                "epoch": float(ep),
                "total_loss": round(float(np.mean(ep_loss)), 4),
                "pairing_bce": round(float(np.mean(ep_pair)), 4),
                "fitness_mse": round(float(np.mean(ep_fit)), 4),
            }
        )

    model.eval()
    return model, history


@torch.no_grad()
def harvest_hook_activations(
    model: RNAMaskedBackbone,
    sequences: Sequence[str],
    layer_idx: int = 2,
    batch_size: int = 32,
) -> HarvestedActivations:
    """Extract residual-stream token activations via PyTorch forward hooks with concept annotations."""
    model.eval()
    device = next(model.parameters()).device

    act_chunks: List[torch.Tensor] = []
    concept_chunks: List[np.ndarray] = []
    contexts: List[str] = []

    for start in range(0, len(sequences), batch_size):
        batch = list(sequences[start : start + batch_size])
        input_ids, attn_mask = collate_rna_batch(batch, device=device)

        with capture_layer_activations(model, layer_idx) as captured:
            _ = model(input_ids=input_ids, attention_mask=attn_mask)

        hidden = captured[0].cpu().float()  # (B, T, D)
        for bi, seq in enumerate(batch):
            s = seq.upper().replace("T", "U")
            L = len(s)
            act_chunks.append(hidden[bi, 1 : 1 + L, :])
            labels, _, _ = annotate_rna_concepts(s)
            concept_chunks.append(labels)
            for pos in range(L):
                lo = max(0, pos - 4)
                hi = min(L, pos + 5)
                contexts.append(s[lo:pos].lower() + "[" + s[pos] + "]" + s[pos + 1 : hi].lower())

    return HarvestedActivations(
        activations=torch.cat(act_chunks, dim=0),
        concept_labels=np.concatenate(concept_chunks, axis=0),
        token_contexts=contexts,
    )


def train_sae(
    activations: torch.Tensor,
    config: RNASAEConfig,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 4e-3,
    seed: int = 2026,
    device: torch.device | str = "cpu",
) -> Tuple[RNASparseAutoencoder, List[Dict[str, float]]]:
    """Train a TopK or JumpReLU SAE with unit-norm decoder geometry and AuxK dead-latent revival."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    sae = RNASparseAutoencoder(config).to(dev)

    # Initialize decoder bias to geometric/empirical activation mean (Bricken et al., 2023)
    acts = activations.to(dev)
    with torch.no_grad():
        sae.b_dec.copy_(acts.mean(dim=0))

    optimizer = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    n_tok = acts.shape[0]
    history: List[Dict[str, float]] = []
    sae.train()

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_tok, device=dev)
        ep_mse, ep_fve, ep_l0, ep_aux = [], [], [], []
        for start in range(0, n_tok, batch_size):
            batch = acts[perm[start : start + batch_size]]
            optimizer.zero_grad(set_to_none=True)
            out = sae(batch, dead_threshold_steps=10, update_activity=True)
            out.loss.backward()
            sae.project_decoder_gradients_()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
            optimizer.step()
            sae.normalize_decoder_()

            ep_mse.append(float(out.mse_loss.item()))
            ep_fve.append(float(out.fve.item()))
            ep_l0.append(float(out.l0.item()))
            ep_aux.append(float(out.aux_loss.item()))

        scheduler.step()
        dead_frac = float((sae.steps_since_active >= 10).float().mean().item())
        history.append(
            {
                "epoch": float(ep),
                "mse_loss": round(float(np.mean(ep_mse)), 5),
                "fve_r2": round(float(np.mean(ep_fve)), 4),
                "mean_l0": round(float(np.mean(ep_l0)), 2),
                "aux_loss": round(float(np.mean(ep_aux)), 5),
                "dead_fraction": round(dead_frac, 4),
            }
        )

    sae.eval()
    return sae, history


def run_sparsity_pareto_sweep(
    activations: torch.Tensor,
    d_in: int,
    d_sae: int = 384,
    hook_layer: int = 2,
    topk_values: Sequence[int] = (4, 8, 12, 24),
    epochs: int = 24,
    seed: int = 2026,
) -> Tuple[List[ParetoPoint], RNASparseAutoencoder, List[Dict[str, float]]]:
    """Sweep TopK sparsity levels + JumpReLU SAE to map the L0 vs. Explained Variance Pareto frontier."""
    points: List[ParetoPoint] = []
    primary_sae: RNASparseAutoencoder | None = None
    primary_hist: List[Dict[str, float]] = []

    for k in topk_values:
        cfg = RNASAEConfig(d_in=d_in, d_sae=d_sae, architecture="topk", k=k, auxk=min(24, d_sae // 4), hook_layer=hook_layer)
        sae, hist = train_sae(activations, cfg, epochs=epochs, seed=seed)
        with torch.no_grad():
            eval_out = sae(activations)
            active_mask = (eval_out.latents > 0).any(dim=0)
            n_active = int(active_mask.sum().item())
        points.append(
            ParetoPoint(
                architecture="TopK",
                target_k=k,
                mean_l0=round(float(eval_out.l0.item()), 2),
                fve_r2=round(float(eval_out.fve.item()), 4),
                mse_loss=round(float(eval_out.mse_loss.item()), 5),
                dead_fraction=round(1.0 - n_active / d_sae, 4),
                active_latents=n_active,
                d_sae=d_sae,
            )
        )
        if k == 12 or primary_sae is None:
            primary_sae = sae
            primary_hist = hist

    # Head-to-head JumpReLU SAE comparison
    jcfg = RNASAEConfig(
        d_in=d_in,
        d_sae=d_sae,
        architecture="jumprelu",
        k=12,
        jumprelu_init_threshold=0.08,
        l0_coef=1.5e-3,
        hook_layer=hook_layer,
    )
    jsae, _ = train_sae(activations, jcfg, epochs=epochs, seed=seed)
    with torch.no_grad():
        j_out = jsae(activations)
        j_active = int((j_out.latents > 0).any(dim=0).sum().item())
    points.append(
        ParetoPoint(
            architecture="JumpReLU",
            target_k=0,
            mean_l0=round(float(j_out.l0.item()), 2),
            fve_r2=round(float(j_out.fve.item()), 4),
            mse_loss=round(float(j_out.mse_loss.item()), 5),
            dead_fraction=round(1.0 - j_active / d_sae, 4),
            active_latents=j_active,
            d_sae=d_sae,
        )
    )

    assert primary_sae is not None
    return points, primary_sae, primary_hist
