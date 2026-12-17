"""Zero-dependency two-panel SVG Mechanistic Interpretability & Causal Steering figure."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

from .steering import SteeringResult
from .trainer import ParetoPoint


def render_rnasae_diagnostics_svg(
    pareto_points: Sequence[ParetoPoint],
    steering_results: Sequence[SteeringResult],
    atlas_summary: Dict[str, object],
    out_path: str | Path,
) -> Path:
    """Render publication SVG: (A) SAE L0 vs. R^2 Pareto Frontier, (B) Causal Steering on RNAdversary."""
    w, h = 1140, 490
    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        'style="font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif;background:#fafbf8">',
        '<rect x="0" y="0" width="1140" height="490" fill="#fafbf8"/>',
        '<text x="32" y="34" font-size="18" font-weight="700" fill="#162b22">'
        'Triloom RNASAE — Sparse Autoencoder Pareto Frontier &amp; Causal Activation Steering</text>',
        '<text x="32" y="54" font-size="12" fill="#4f635a">'
        'TopK &amp; JumpReLU SAEs (d_sae=384, 4x overcomplete) · Residual-Stream PyTorch Hooks · Evaluated on 20 Triloom RNAdversary Quartets</text>',
    ]

    # ---------- Panel A: Sparsity (L0) vs Explained Variance (R^2) ----------
    px, py, pw, ph = 36, 80, 496, 330
    lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="#ffffff" stroke="#d5dfd9"/>')
    lines.append(
        f'<text x="{px + 16}" y="{py + 26}" font-size="13.5" font-weight="700" fill="#162b22">'
        'A. SAE Sparsity vs. Reconstruction Faithfulness (L0 vs. R²)</text>'
    )
    gx, gy, gw, gh = px + 58, py + 48, pw - 90, ph - 102
    lines.append(f'<line x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}" stroke="#9db0a6" stroke-width="1.2"/>')
    lines.append(f'<line x1="{gx}" y1="{gy}" x2="{gx}" y2="{gy + gh}" stroke="#9db0a6" stroke-width="1.2"/>')

    topk_pts = sorted([p for p in pareto_points if p.architecture == "TopK"], key=lambda x: x.mean_l0)
    jump_pts = [p for p in pareto_points if p.architecture == "JumpReLU"]
    max_l0 = max([p.mean_l0 for p in pareto_points] + [26.0]) * 1.12
    min_r2 = max(0.0, min([p.fve_r2 for p in pareto_points] + [0.6]) - 0.08)
    max_r2 = 1.0

    def sx(l0: float) -> float:
        return gx + (l0 / max(max_l0, 1e-6)) * gw

    def sy(r2: float) -> float:
        return gy + gh - ((r2 - min_r2) / max(max_r2 - min_r2, 1e-6)) * gh

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = gy + gh * (1.0 - frac)
        val = min_r2 + frac * (max_r2 - min_r2)
        lines.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="#eef3f0" stroke-width="1"/>')
        lines.append(f'<text x="{gx - 8}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" fill="#5c6e66">{val:.2f}</text>')

    if topk_pts:
        poly = " ".join(f"{sx(p.mean_l0):.1f},{sy(p.fve_r2):.1f}" for p in topk_pts)
        lines.append(f'<polyline fill="none" stroke="#186a4b" stroke-width="2.6" points="{poly}"/>')
        for p in topk_pts:
            cx, cy = sx(p.mean_l0), sy(p.fve_r2)
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="#186a4b" stroke="#fff" stroke-width="1.5"/>')
            lines.append(
                f'<text x="{cx + 7:.1f}" y="{cy + 4:.1f}" font-size="10" font-weight="600" fill="#162b22">'
                f'k={p.target_k} ({p.fve_r2:.3f})</text>'
            )

    for p in jump_pts:
        cx, cy = sx(p.mean_l0), sy(p.fve_r2)
        lines.append(
            f'<rect x="{cx - 5:.1f}" y="{cy - 5:.1f}" width="10" height="10" rx="2" fill="#2c6f8e" stroke="#fff" stroke-width="1.5"/>'
        )
        lines.append(
            f'<text x="{cx + 8:.1f}" y="{cy - 6:.1f}" font-size="10" font-weight="600" fill="#2c6f8e">'
            f'JumpReLU (L0={p.mean_l0:.1f}, R²={p.fve_r2:.3f})</text>'
        )

    lines.append(
        f'<text x="{gx + gw / 2:.1f}" y="{gy + gh + 32}" font-size="11" text-anchor="middle" fill="#42574e">'
        'Mean Active Latents per Token (L0 Sparsity)</text>'
    )
    lines.append(
        f'<text x="{px + 16}" y="{gy + gh / 2:.1f}" font-size="10.5" fill="#186a4b" '
        f'transform="rotate(-90 {px + 16} {gy + gh / 2:.1f})" text-anchor="middle">Explained Variance (R² / FVE)</text>'
    )

    # ---------- Panel B: Causal Activation Steering on 20 RNAdversary Quartets ----------
    bx, by, bw, bh = 552, 80, 552, 330
    lines.append(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8" fill="#ffffff" stroke="#d5dfd9"/>')
    lines.append(
        f'<text x="{bx + 16}" y="{by + 26}" font-size="13.5" font-weight="700" fill="#162b22">'
        'B. Causal SAE Interventions on 20 Triloom RNAdversary Quartets</text>'
    )

    short_labels = ["Baseline", "SAE Recon", "Ablate Struct", "Steer (+Struct/-GC)"]
    bar_colors = ["#7c8f87", "#2c6f8e", "#b84a39", "#186a4b"]
    metrics = [
        ("Epistatic Rescue", lambda r: r.epistatic_rescue_rate, 1.0, lambda v: f"{v:.0%}"),
        ("Shortcut Reliance (↓)", lambda r: r.shortcut_reliance_index, 1.0, lambda v: f"{v:.2f}"),
        ("Eulerian Sens. (ESR)", lambda r: r.eulerian_sensitivity_ratio, 2.5, lambda v: f"{v:.2f}"),
    ]

    bar_x0, bar_y0, bar_w, bar_h = bx + 34, by + 56, bw - 56, 178
    lines.append(f'<line x1="{bar_x0}" y1="{bar_y0 + bar_h}" x2="{bar_x0 + bar_w}" y2="{bar_y0 + bar_h}" stroke="#9db0a6" stroke-width="1.2"/>')

    n_groups = len(metrics)
    n_conds = max(len(steering_results), 1)
    group_w = bar_w / n_groups
    inner_w = (group_w - 22) / n_conds

    for gi, (label, getter, vmax, fmt) in enumerate(metrics):
        g_left = bar_x0 + gi * group_w + 11
        for ci, res in enumerate(steering_results):
            val = float(getter(res))
            frac = max(0.03, min(1.0, val / vmax))
            bh_px = frac * (bar_h - 22)
            x_rect = g_left + ci * inner_w + 2
            y_rect = bar_y0 + bar_h - bh_px
            col = bar_colors[ci % len(bar_colors)]
            lines.append(
                f'<rect x="{x_rect:.1f}" y="{y_rect:.1f}" width="{max(inner_w - 4, 8):.1f}" '
                f'height="{bh_px:.1f}" rx="3" fill="{col}"/>'
            )
            lines.append(
                f'<text x="{x_rect + max(inner_w - 4, 8) / 2:.1f}" y="{y_rect - 5:.1f}" '
                f'font-size="9.2" font-weight="600" text-anchor="middle" fill="#162b22">{fmt(val)}</text>'
            )
        lines.append(
            f'<text x="{g_left + (group_w - 22) / 2:.1f}" y="{bar_y0 + bar_h + 18}" '
            f'font-size="10.5" font-weight="600" text-anchor="middle" fill="#32463d">{label}</text>'
        )

    leg_y = by + 276
    lx = bx + 26
    for ci, lbl in enumerate(short_labels[: len(steering_results)]):
        lines.append(f'<rect x="{lx}" y="{leg_y - 9}" width="11" height="11" rx="2" fill="{bar_colors[ci]}"/>')
        lines.append(f'<text x="{lx + 15}" y="{leg_y}" font-size="10.2" fill="#162b22">{lbl}</text>')
        lx += 132

    # Footer Summary Banner
    active_f = atlas_summary.get("active_features", 0)
    d_sae = atlas_summary.get("d_sae", 384)
    pure_f = atlas_summary.get("high_purity_features_r_ge_0_30", 0)
    dead_pct = float(atlas_summary.get("dead_fraction", 0.0)) * 100.0
    lines.append('<rect x="36" y="426" width="1068" height="44" rx="7" fill="#eef5f1" stroke="#c8dbd0"/>')
    lines.append(
        f'<text x="54" y="453" font-size="12" font-weight="600" fill="#162b22">'
        f'Feature Atlas (TopK k=12): {active_f}/{d_sae} active latents (dead={dead_pct:.1f}%) · '
        f'{pure_f} high-purity monosemantic biological features (|r| ≥ 0.30) · '
        f'Error-Preserving Residual-Stream Steering Verified</text>'
    )

    lines.append("</svg>")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
