"""
Publication-Grade Vector Figure Generator for OccReason-KITTI (ICML 2026).
Generates 9 high-DPI (PDF + 300 DPI PNG) figures strictly grounded in real Full-36K / N=6,514 data:
  Main Paper:
    - Fig 1: Teaser Guiding Figure (Surface-Observation Illusion vs. Tri-Partition 3D Gestalt + Epistemic Reasoning)
    - Fig 2: Detailed Colorful Architecture Framework of QG-3DGC + Qwen2.5-VL-7B LoRA
    - Fig 3: Multi-Method Performance Comparison (Grouped Dimension Bars + Epistemic Calibration Pareto Frontier)
    - Fig 4: 4-Variant Surgical Ablation Impact + Real 8-Epoch Full-36K Convergence Dynamics
  10+ Page Appendix:
    - Fig 5: 12-Method x 8-Subtask Fine-Grained Accuracy Heatmap (N=6,514)
    - Fig 6: OccReason-KITTI-36K Physical Geometry & Sequence Anatomy (4-panel)
    - Fig 7: Occlusion-Stratified Accuracy Decay across 5 Physical Occlusion Regimes
    - Fig 8: Empirical Epistemic Blind-Spot ROC Curves & Expected Calibration Error (ECE)
    - Fig 9: Multi-Method Qualitative Comparison Matrix on Official SemanticKITTI Val Seq 08
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO = Path(__file__).resolve().parents[2]
FIG_DIR = REPO / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

AUDITS = json.loads((REPO / "paper" / "computed_audits.json").read_text(encoding="utf-8"))
T1_RES = json.loads((REPO / "results" / "table1_plan_b_full6514.json").read_text(encoding="utf-8"))
T2_RES = json.loads((REPO / "results" / "table2_ablation_full6514.json").read_text(encoding="utf-8"))
TR_HIST = json.loads((REPO / "results" / "train_history_full36k.json").read_text(encoding="utf-8"))

# Global ICML Typography & Aesthetics
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Vibrant, Colorblind-Safe Academic Palette
PAL = {
    "navy": "#1B365D",
    "blue": "#2563EB",
    "cyan": "#0891B2",
    "teal": "#0D9488",
    "emerald": "#059669",
    "amber": "#D97706",
    "orange": "#EA580C",
    "crimson": "#DC2626",
    "purple": "#7C3AED",
    "magenta": "#DB2777",
    "slate": "#475569",
    "light_bg": "#F8FAFC",
    "border": "#CBD5E1",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {stem}.pdf & .png")


def _box(ax, x, y, w, h, fc, ec, lw=1.4, r=0.18, alpha=1.0, zorder=3, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.04,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder
    )
    ax.add_patch(p)
    return p


def _arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.6, rad=0.0, ls="-", zorder=4):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.4",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(arr)
    return arr


# ==============================================================================
# FIGURE 1: Guiding Teaser Figure (Right Below Title & Abstract)
# ==============================================================================
def make_fig1_teaser() -> None:
    fig = plt.figure(figsize=(12.2, 4.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.12], wspace=0.14)

    # ---- Left Panel: The Surface-Observation Fallacy ----
    axL = fig.add_subplot(gs[0])
    axL.set_xlim(0, 10)
    axL.set_ylim(0, 6.2)
    axL.axis("off")

    _box(axL, 0.1, 0.1, 9.8, 6.0, "#FFF5F5", "#FCA5A5", lw=1.8, r=0.22, zorder=1)
    _box(axL, 0.30, 5.38, 9.4, 0.56, "#DC2626", "#991B1B", lw=1.0, r=0.14, zorder=2)
    axL.text(5.0, 5.66, "(a) Existing Surface-Only Paradigm: Blind-Spot Fallacy",
             color="white", ha="center", va="center", fontsize=8.8, fontweight="bold", zorder=3)

    # Top-down BEV road sketch
    _box(axL, 0.45, 2.35, 9.1, 2.82, "#F1F5F9", "#94A3B8", lw=1.0, r=0.12, zorder=2)
    # Road bands
    axL.add_patch(patches.Rectangle((0.55, 3.15), 8.9, 1.45, fc="#E2E8F0", ec="none", zorder=2))
    axL.plot([0.55, 9.45], [3.88, 3.88], "--", color="#94A3B8", lw=1.2, zorder=3)
    # Ego vehicle
    _box(axL, 0.85, 3.35, 1.2, 0.52, PAL["navy"], "#0F172A", lw=1.2, r=0.08, zorder=4)
    axL.text(1.45, 3.61, "Ego", color="white", ha="center", va="center", fontsize=8.2, fontweight="bold", zorder=5)
    # Foreground occluding truck
    _box(axL, 3.6, 3.18, 1.75, 0.72, PAL["amber"], "#92400E", lw=1.3, r=0.08, zorder=4)
    axL.text(4.48, 3.54, "Truck\n(Occluder)", color="white", ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=5)

    # Rays blocked by truck
    for dy in [-0.28, -0.05, 0.18, 0.36]:
        axL.plot([2.05, 3.6], [3.61, 3.54 + dy], color="#3B82F6", lw=1.1, alpha=0.85, zorder=3)
    # Unobserved shadow zone misread as empty!
    shadow_poly = patches.Polygon(
        [[5.35, 3.18], [9.35, 2.55], [9.35, 4.78], [5.35, 3.90]],
        closed=True, fc="#CBD5E1", ec="#64748B", lw=1.1, ls="--", alpha=0.55, zorder=3
    )
    axL.add_patch(shadow_poly)
    axL.text(7.55, 4.18, "0 LiDAR Returns\n(Misread as 'Empty Space'!)", color="#B91C1C",
             ha="center", va="center", fontsize=8.0, fontweight="bold", zorder=5)
    # Hidden occluded car & pedestrian inside shadow (faded dashed)
    _box(axL, 6.0, 3.18, 1.25, 0.52, "#FED7AA", "#EA580C", lw=1.2, r=0.06, ls="--", alpha=0.75, zorder=4)
    axL.text(6.62, 3.44, "Hidden Car", color="#9A3412", ha="center", va="center", fontsize=7.2, fontweight="bold", zorder=5)
    axL.add_patch(patches.Circle((8.35, 3.05), 0.20, fc="#FCA5A5", ec="#DC2626", lw=1.2, ls="--", zorder=4))
    axL.text(8.35, 2.68, "Hidden Hazard?", color="#991B1B", ha="center", va="center", fontsize=7.0, fontweight="bold", zorder=5)

    # Bottom diagnosis card (real numbers from Table 1!)
    _box(axL, 0.45, 0.30, 9.1, 1.88, "white", "#FCA5A5", lw=1.2, r=0.14, zorder=3)
    axL.text(0.65, 1.88, "Frontier Surface-Only VLMs Fail (Official Val Seq 08, N=6,514):",
             color="#991B1B", fontsize=7.8, fontweight="bold", va="center", zorder=4)
    axL.text(0.65, 1.44, "• Qwen2.5-VL-72B (RGB-2D): Overall 31.98% | T1 27.40% | MAE 2.15m",
             color="#1E293B", fontsize=7.15, va="center", zorder=4)
    axL.text(0.65, 1.02, "• Qwen2.5-VL-72B (Sparse LiDAR): T1 25.43% (random) | Epi F1 38.27%",
             color="#1E293B", fontsize=7.15, va="center", zorder=4)
    axL.text(0.65, 0.60, "• Fallacy: Missing Returns = Free Space -> Confident Hallucination",
             color="#B91C1C", fontsize=7.15, fontweight="bold", va="center", zorder=4)

    # ---- Right Panel: Our Tri-Partition 3D Gestalt + Epistemic Reasoning ----
    axR = fig.add_subplot(gs[1])
    axR.set_xlim(0, 10.8)
    axR.set_ylim(0, 6.2)
    axR.axis("off")

    _box(axR, 0.1, 0.1, 10.6, 6.0, "#F0FDF4", "#86EFAC", lw=1.8, r=0.22, zorder=1)
    _box(axR, 0.30, 5.38, 10.2, 0.56, PAL["teal"], "#115E59", lw=1.0, r=0.14, zorder=2)
    axR.text(5.4, 5.66, "(b) Ours: OccReason-KITTI Tri-Partition & QG-3DGC Loop",
             color="white", ha="center", va="center", fontsize=8.8, fontweight="bold", zorder=3)

    # Tri-Partition BEV diagram
    _box(axR, 0.45, 2.35, 9.9, 2.82, "#F8FAFC", "#94A3B8", lw=1.0, r=0.12, zorder=2)
    # 3 distinct zones
    # Zone 1: Visible V_obs
    vis_poly = patches.Polygon([[1.9, 3.60], [3.75, 2.50], [3.75, 4.92]], closed=True,
                               fc="#DBEAFE", ec="#2563EB", lw=1.1, alpha=0.65, zorder=2)
    axR.add_patch(vis_poly)
    # Zone 2: Gestalt Recoverable V_occ (completed car + continuous road)
    _box(axR, 5.45, 3.12, 1.52, 0.72, "#A7F3D0", "#059669", lw=1.6, r=0.08, zorder=4)
    axR.text(6.21, 3.48, "3D Gestalt\nCompleted\nCar (V_occ)", color="#065F46", ha="center", va="center", fontsize=6.9, fontweight="bold", zorder=5)
    # Zone 3: Epistemic Blind-Spot Shadow Cone V_shadow
    epi_poly = patches.Polygon([[7.12, 3.12], [10.22, 2.48], [10.22, 4.82], [7.12, 3.92]], closed=True,
                               fc="#EDE9FE", ec="#7C3AED", lw=1.4, ls="-", alpha=0.78, zorder=3)
    axR.add_patch(epi_poly)
    axR.text(8.72, 4.28, "Epistemic Shadow Cone\n(V_shadow: T(r) -> 0)", color="#5B21B6",
             ha="center", va="center", fontsize=7.3, fontweight="bold", zorder=5)
    _box(axR, 7.32, 2.72, 2.80, 0.78, "#7C3AED", "#4C1D95", lw=1.0, r=0.09, zorder=5)
    axR.text(8.72, 3.11, "Calibrated Abstention\nU_epi = 0.92 (Hazard Alert!)", color="white",
             ha="center", va="center", fontsize=6.0, fontweight="bold", zorder=6)

    # Ego & Occluder
    _box(axR, 0.75, 3.35, 1.15, 0.52, PAL["navy"], "#0F172A", lw=1.2, r=0.08, zorder=4)
    axR.text(1.32, 3.61, "Ego", color="white", ha="center", va="center", fontsize=8.0, fontweight="bold", zorder=5)
    _box(axR, 3.78, 3.18, 1.52, 0.72, PAL["amber"], "#92400E", lw=1.3, r=0.08, zorder=4)
    axR.text(4.54, 3.54, "Occluder", color="white", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=5)

    # Zone labels at top of BEV (cleanly spaced!)
    axR.text(2.38, 4.92, "1) Visible V_obs", color="#1D4ED8", fontsize=7.4, fontweight="bold", ha="center", zorder=5)
    axR.text(5.78, 4.92, "2) Gestalt V_occ", color="#047857", fontsize=7.4, fontweight="bold", ha="center", zorder=5)
    axR.text(8.78, 4.92, "3) Blind-Spot V_shadow", color="#6D28D9", fontsize=7.4, fontweight="bold", ha="center", zorder=5)

    # Bottom result highlight card (exact real numbers!)
    _box(axR, 0.45, 0.30, 9.9, 1.88, "white", "#34D399", lw=1.2, r=0.14, zorder=3)
    axR.text(0.62, 1.88, "QG-3DGC + Qwen7B LoRA Beats 72B Baselines (Zero GT Leakage):",
             color="#065F46", fontsize=7.55, fontweight="bold", va="center", zorder=4)
    axR.text(0.62, 1.44, "• Overall: 65.12% (+33.14% vs. 72B RGB; +16.52% vs. 72B Sparse; Δ_G +20.49%)",
             color="#0F172A", fontsize=6.95, va="center", zorder=4)
    axR.text(0.62, 1.02, "• T1 Gestalt (3D): 69.09% (+43.66% vs. 72B) | T3: 70.18% | Dist MAE: 0.45m",
             color="#0F172A", fontsize=6.95, va="center", zorder=4)
    axR.text(0.62, 0.60, "• Epistemic Calibration: F1 94.33% | AUROC 97.73% (Beats 72B Oracle 87.62%!)",
             color="#047857", fontsize=6.95, fontweight="bold", va="center", zorder=4)

    save_fig(fig, "fig1_teaser_scientific_problem")


# ==============================================================================
# FIGURE 2: Detailed Colorful Architecture Diagram (Top-Conference Quality!)
# ==============================================================================
def make_fig2_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13.8, 6.1))
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    # Background canvas
    _box(ax, 0.08, 0.08, 15.84, 7.44, "#F8FAFC", "#CBD5E1", lw=1.2, r=0.2, zorder=0)

    # Top title banner
    _box(ax, 0.3, 6.82, 15.4, 0.54, PAL["navy"], "#0F172A", lw=1.0, r=0.14, zorder=2)
    ax.text(8.0, 7.09, "QG-3DGC: Question-Guided 3D Gestalt Completion & Epistemic Blind-Spot Grounding Architecture",
            color="white", ha="center", va="center", fontsize=10.4, fontweight="bold", zorder=3)

    # ---- Column 1: Inputs ----
    _box(ax, 0.3, 1.32, 2.35, 5.28, "#EFF6FF", "#93C5FD", lw=1.5, r=0.16, zorder=1)
    ax.text(1.475, 6.26, "1. Single-Scan\nInputs", color="#1E40AF", ha="center", va="center", fontsize=8.4, fontweight="bold", zorder=2)

    _box(ax, 0.48, 4.72, 2.0, 1.12, "white", "#3B82F6", lw=1.3, r=0.12, zorder=3)
    ax.text(1.48, 5.50, "Sparse 3D Voxels", color="#1E3A8A", ha="center", va="center", fontsize=8.0, fontweight="bold", zorder=4)
    ax.text(1.48, 5.10, "V_obs [B, 8, 128, 128, 16]\n(0.4m metric grid,\nzero GT leakage)", color="#334155", ha="center", va="center", fontsize=6.7, zorder=4)

    _box(ax, 0.48, 3.22, 2.0, 1.15, "white", "#0891B2", lw=1.3, r=0.12, zorder=3)
    ax.text(1.48, 4.02, "Question & Options", color="#155E75", ha="center", va="center", fontsize=8.0, fontweight="bold", zorder=4)
    ax.text(1.48, 3.60, "Query q_emb [B, 512]\n3D Ego Coordinates\n(range, azimuth)", color="#334155", ha="center", va="center", fontsize=6.7, zorder=4)

    _box(ax, 0.48, 1.56, 2.0, 1.28, "white", "#059669", lw=1.3, r=0.12, zorder=3)
    ax.text(1.48, 2.48, "Front RGB Image", color="#065F46", ha="center", va="center", fontsize=8.0, fontweight="bold", zorder=4)
    ax.text(1.48, 2.02, "SemanticKITTI image_2\nNative Dynamic Vision\nEncoder (Qwen2.5-VL)", color="#334155", ha="center", va="center", fontsize=6.7, zorder=4)

    # ---- Column 2: Module 1 (QuestionGuidedFrustumInpainter) ----
    _box(ax, 3.05, 2.95, 3.55, 3.65, "#ECFDF5", "#34D399", lw=1.6, r=0.16, zorder=1)
    ax.text(4.825, 6.26, "2. Question-Guided 3D\nGestalt Inpainter", color="#065F46", ha="center", va="center", fontsize=8.3, fontweight="bold", zorder=2)

    _box(ax, 3.24, 5.02, 3.17, 0.86, "white", "#10B981", lw=1.2, r=0.10, zorder=3)
    ax.text(4.825, 5.64, "3D Stem + Text-to-3D FiLM", color="#047857", ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=4)
    ax.text(4.825, 5.26, "F_mod = F_0 (1 + 0.1 tanh γ(q)) + 0.1 β(q)", color="#1E293B", ha="center", va="center", fontsize=6.35, zorder=4)

    _box(ax, 3.24, 4.02, 3.17, 0.80, "#D1FAE5", "#059669", lw=1.2, r=0.10, zorder=3)
    ax.text(4.825, 4.58, "3D Frustum RoI Attention Mask", color="#065F46", ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=4)
    ax.text(4.825, 4.24, "M_frust = σ(⟨F_mod, W_q q⟩ / √C) ∈ (0,1)", color="#1E293B", ha="center", va="center", fontsize=6.4, zorder=4)

    _box(ax, 3.24, 3.08, 3.17, 0.78, "white", "#059669", lw=1.2, r=0.10, zorder=3)
    ax.text(4.825, 3.62, "Dilated Anisotropic 3D Completion", color="#065F46", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=4)
    ax.text(4.825, 3.28, "F_comp [B, 96, 128, 128, 16] + Y_ssc (20 cls)", color="#1E293B", ha="center", va="center", fontsize=6.3, zorder=4)

    _arrow(ax, 4.825, 5.02, 4.825, 4.84, "#059669", 1.4)
    _arrow(ax, 4.825, 4.02, 4.825, 3.88, "#059669", 1.4)

    # ---- Column 3: Module 2 (PhysicsRayEpistemicEstimator) ----
    _box(ax, 7.00, 2.95, 3.55, 3.65, "#F5F3FF", "#A78BFA", lw=1.6, r=0.16, zorder=1)
    ax.text(8.775, 6.26, "3. Differentiable Ray &\nEpistemic Estimator", color="#5B21B6", ha="center", va="center", fontsize=8.3, fontweight="bold", zorder=2)

    _box(ax, 7.19, 4.85, 3.17, 1.02, "white", "#7C3AED", lw=1.2, r=0.10, zorder=3)
    ax.text(8.775, 5.62, "Differentiable Forward Ray Marching", color="#5B21B6", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=4)
    ax.text(8.775, 5.18, "σ = softplus(Conv(F_comp)) + 1.5·V_obs\nT(r) = exp(-Σ_{x'<x} σ Δx),  S_ray = 1 - T(r)", color="#1E293B", ha="center", va="center", fontsize=6.25, zorder=4)

    _box(ax, 7.19, 3.12, 3.17, 1.45, "#EDE9FE", "#6D28D9", lw=1.3, r=0.10, zorder=3)
    ax.text(8.775, 4.30, "Evidential Beta Uncertainty Head", color="#4C1D95", ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=4)
    ax.text(8.775, 3.82, "(α, β) = softplus(Head([F_comp, S_ray, V_obs])) + 1\nU_epi = [2/(α+β)] (0.35 + 0.65 S_ray) (1 - 0.85 V_obs)", color="#1E293B", ha="center", va="center", fontsize=5.95, zorder=4)
    ax.text(8.775, 3.32, "Decouples Gestalt Priors vs. Blind Spots", color="#6D28D9", ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=4)

    _arrow(ax, 8.775, 4.85, 8.775, 4.60, "#7C3AED", 1.4)

    # ---- Column 4: Module 3 (Latent 3D Token Injector + Qwen2.5-VL-7B LoRA) ----
    _box(ax, 10.95, 1.32, 4.75, 5.28, "#FFF7ED", "#FDBA74", lw=1.6, r=0.16, zorder=1)
    ax.text(13.325, 6.26, "4. Latent 3D Bridge &\nMultimodal LLM", color="#9A3412", ha="center", va="center", fontsize=8.4, fontweight="bold", zorder=2)

    _box(ax, 11.18, 4.72, 4.30, 1.15, "white", "#EA580C", lw=1.2, r=0.10, zorder=3)
    ax.text(13.33, 5.62, "Perceiver 3D Gestalt Token Compressor", color="#9A3412", ha="center", va="center", fontsize=7.7, fontweight="bold", zorder=4)
    ax.text(13.33, 5.14, "Cross-Attn([F_comp, S_ray, U_epi, PE_3D], Q_32)\nZero-Init Gate: Z_3D = MLP(G) · (0.1 + tanh g_0)\nShape: [B, 32, 3584]  (Latent 3D Tokens)", color="#1E293B", ha="center", va="center", fontsize=6.45, zorder=4)

    _box(ax, 11.18, 3.12, 4.30, 1.28, "#FFEDD5", "#C2410C", lw=1.3, r=0.10, zorder=3)
    ax.text(13.33, 4.15, "Qwen2.5-VL-7B-Instruct + LoRA (r=32)", color="#7C2D12", ha="center", va="center", fontsize=7.8, fontweight="bold", zorder=4)
    ax.text(13.33, 3.62, "Prefix Injection into inputs_embeds:\n[ Z_3D (32 tok) || RGB Visual Tokens || Question ]\nJoint BF16 Optimization (95.2M Trainable Params)", color="#1E293B", ha="center", va="center", fontsize=6.5, zorder=4)

    _box(ax, 11.18, 1.54, 4.30, 1.24, "#FEF3C7", "#D97706", lw=1.3, r=0.10, zorder=3)
    ax.text(13.33, 2.52, "Calibrated Dual Outputs", color="#92400E", ha="center", va="center", fontsize=7.8, fontweight="bold", zorder=4)
    ax.text(13.33, 1.98, "1) MCQ Choice + Metric Estimate (Dist MAE 0.45m)\n2) 3-Way Epistemic Triage + Calibrated U_epi\n    (Epi F1 94.33% | Epi AUROC 97.73%)", color="#1E293B", ha="center", va="center", fontsize=6.6, zorder=4)

    _arrow(ax, 13.33, 4.72, 13.33, 4.43, "#EA580C", 1.5)
    _arrow(ax, 13.33, 3.12, 13.33, 2.81, "#D97706", 1.5)

    # ---- Bottom Bar: Joint Physics-Grounded Multi-Task Loss ----
    _box(ax, 3.05, 1.32, 7.50, 1.30, "#FEF2F2", "#F87171", lw=1.5, r=0.14, zorder=2)
    ax.text(6.80, 2.34, "5. Physics-Grounded Multi-Task Joint Objective (Zero GT Leakage at Inference)",
            color="#991B1B", ha="center", va="center", fontsize=8.0, fontweight="bold", zorder=3)
    ax.text(6.80, 1.76,
            "L_total = L_LM/VQA  +  λ_ssc L_SSC (20-cls Voxels)  +  λ_ray L_Ray-BCE (.occluded)\n"
            "+  λ_epi (L_Triage + 0.5 L_Cal)  +  λ_num L_SmoothL1",
            color="#1E293B", ha="center", va="center", fontsize=6.9, fontweight="bold", zorder=3)

    # Connecting cross-module arrows
    _arrow(ax, 2.48, 5.30, 3.22, 5.45, PAL["blue"], 1.7)
    _arrow(ax, 2.48, 3.90, 3.22, 5.18, PAL["cyan"], 1.4, rad=-0.12)
    _arrow(ax, 2.48, 3.70, 3.22, 4.38, PAL["cyan"], 1.4, rad=0.08)
    _arrow(ax, 6.42, 3.50, 7.17, 5.32, PAL["emerald"], 1.7, rad=-0.14)
    # Clean top-rail skip connection for F_comp -> Perceiver (no diagonal slash across Module 3!)
    skip_x = [6.42, 6.78, 6.78, 10.74, 10.74]
    skip_y = [3.32, 3.32, 6.69, 6.69, 5.45]
    ax.plot(skip_x, skip_y, color=PAL["emerald"], lw=1.35, ls="--", zorder=4)
    _arrow(ax, 10.74, 5.45, 11.16, 5.45, PAL["emerald"], 1.4, ls="--")
    _arrow(ax, 10.38, 4.00, 11.16, 5.18, PAL["purple"], 1.7, rad=-0.08)

    # Clean orthogonal bus routing for Front RGB Image -> Qwen2.5-VL-7B (BELOW Loss Box, zero crossings!)
    rail_x = [1.48, 1.48, 10.74, 10.74]
    rail_y = [1.56, 0.92, 0.92, 3.68]
    ax.plot(rail_x, rail_y, color=PAL["emerald"], lw=1.7, zorder=4)
    _arrow(ax, 10.74, 3.68, 11.16, 3.68, PAL["emerald"], 1.7)
    ax.text(6.80, 0.92, " RGB Vision Stream -> Qwen2.5-VL Native ViT ", color="#065F46",
            fontsize=6.6, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="#ECFDF5", ec="#10B981", lw=0.9), zorder=5)

    # Loss supervision dashed arrows
    _arrow(ax, 4.82, 3.06, 4.82, 2.65, "#DC2626", 1.3, ls="--")
    _arrow(ax, 8.77, 3.10, 8.77, 2.65, "#DC2626", 1.3, ls="--")
    _arrow(ax, 11.16, 1.98, 10.58, 1.98, "#DC2626", 1.3, ls="--")

    # Legend pill strip at very bottom
    ax.text(8.0, 0.42,
            "Single A800 (80GB) Budget: Stage 1 (Full-36K 128×128×16 BF16, 8 ep, 66.4GB VRAM) + Stage 2B (Qwen2.5-VL-7B LoRA r=32, 28.6GB VRAM)",
            color="#475569", ha="center", va="center", fontsize=7.6, style="italic", zorder=3)

    save_fig(fig, "fig2_qg3dgc_architecture")


# ==============================================================================
# FIGURE 3: Multi-Method Performance Comparison & Epistemic Calibration Frontier
# ==============================================================================
def make_fig3_main_comparison() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.24})

    # Panel (a): Grouped Bar Chart across T1, T2, T3, T4, Overall
    methods = [
        ("qwen72b_text_only", "Qwen72B Text-Only", "#94A3B8"),
        ("qwen72b_rgb_2d_only", "Qwen72B RGB-2D", "#F59E0B"),
        ("qwen72b_sparse_surface_only", "Qwen72B Sparse-LiDAR", "#3B82F6"),
        ("qwen72b_qg_3dgc_pred", "Qwen72B + 3D Text Prompt", "#EC4899"),
        ("qg_3dgc_full36k", "QG-3DGC (Ours, 3D)", "#0D9488"),
        ("qg_3dgc_qwen7b_lora", "QG-3DGC + Qwen7B LoRA (Ours)", "#7C3AED"),
    ]
    dims = ["T1_gestalt", "T2_shadow4d", "T3_corridor", "T4_epistemic", "overall_acc"]
    dim_labels = ["T1\n3D Gestalt", "T2\nShadow/4D", "T3\nCorridor", "T4\nEpistemic", "Overall\n(N=6,514)"]

    x = np.arange(len(dims))
    w = 0.132
    for idx, (mkey, label, col) in enumerate(methods):
        vals = [T1_RES[mkey][d] for d in dims]
        offset = (idx - (len(methods) - 1) / 2.0) * w
        bars = ax1.bar(x + offset, vals, width=w * 0.92, label=label, color=col, edgecolor="white", linewidth=0.6, zorder=3)
        if mkey in {"qg_3dgc_full36k", "qg_3dgc_qwen7b_lora"}:
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom",
                         fontsize=6.5, fontweight="bold", color=col, rotation=90)

    # Reference lines: random chance 25% & Oracle 84.23%
    ax1.axhline(25.0, color="#DC2626", ls=":", lw=1.1, zorder=2)
    ax1.text(4.42, 26.2, "Random (25%)", color="#DC2626", fontsize=7.3, ha="right", fontweight="bold")
    ax1.axhline(T1_RES["qwen72b_oracle_dense_ssc"]["overall_acc"], color="#059669", ls="--", lw=1.2, zorder=2)
    ax1.text(4.42, 85.4, "Oracle Dense SSC (84.23%)", color="#059669", fontsize=7.5, ha="right", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(dim_labels, fontweight="bold")
    ax1.set_ylabel("Accuracy (%) on Official Val Seq 08 (N=6,514)")
    ax1.set_ylim(0, 110)
    ax1.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax1.set_title("(a) Multi-Dimension Accuracy Across 6,514 Val Samples")
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=7.2)

    # Panel (b): Epistemic Calibration Frontier (Epi AUROC vs. Epi F1, annotated with Dist MAE)
    pts = [
        ("qwen7b_rgb_2d_only", "7B RGB", "#64748B", "o", (-24, 14)),
        ("qwen7b_sparse_surface_only", "7B Sparse", "#475569", "s", (10, -2)),
        ("qwen72b_rgb_2d_only", "72B RGB", "#F59E0B", "o", (10, 4)),
        ("qwen72b_sparse_surface_only", "72B Sparse", "#3B82F6", "s", (10, -8)),
        ("qwen72b_qg_3dgc_pred", "72B+3D Text", "#EC4899", "^", (-118, -22)),
        ("qwen72b_oracle_dense_ssc", "72B Oracle", "#059669", "D", (-116, -2)),
        ("qg_3dgc_full36k", "QG-3DGC (3D)", "#0D9488", "P", (-100, -44)),
        ("qg_3dgc_qwen7b_lora", "QG-3DGC+7B LoRA\n(Ours, MAE 0.45m)", "#7C3AED", "*", (-138, 12)),
    ]
    for mkey, lbl, col, mk, (dx, dy) in pts:
        r = T1_RES[mkey]
        au = r["epi_auroc"]
        f1 = r["epi_abstention_f1"]
        mae = r["dist_mae_m"]
        sz = 260 if mk == "*" else 110
        ax2.scatter(au, f1, s=sz, c=col, marker=mk, edgecolors="#0F172A", linewidths=0.9, zorder=5)
        use_arrow = mkey in {"qg_3dgc_qwen7b_lora", "qg_3dgc_full36k", "qwen72b_qg_3dgc_pred", "qwen72b_oracle_dense_ssc", "qwen7b_rgb_2d_only"}
        ax2.annotate(
            f"{lbl}" if mk == "*" else f"{lbl} ({mae:.2f}m)",
            xy=(au, f1), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.1, fontweight="bold" if mkey.startswith("qg_3dgc") else "normal",
            color=col if mkey.startswith("qg_3dgc") else "#1E293B",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.75) if use_arrow else None,
            zorder=6,
        )

    ax2.axvline(50.0, color="#DC2626", ls=":", lw=1.0, alpha=0.7)
    ax2.text(50.9, 64, "Random AUROC (50%)", color="#DC2626", fontsize=7.0, rotation=90)
    ax2.set_xlim(32, 104)
    ax2.set_ylim(18, 114)
    ax2.set_xlabel("Epistemic Uncertainty AUROC (%) ↑")
    ax2.set_ylabel("Epistemic Blind-Spot Abstention F1 (%) ↑")
    ax2.grid(True, ls="--", alpha=0.35, zorder=0)
    ax2.set_title("(b) Epistemic Calibration Pareto Frontier (Label = Dist MAE)")

    save_fig(fig, "fig3_main_comparison")


# ==============================================================================
# FIGURE 4: Surgical Ablations (Table 2) & Real 8-Epoch Full-36K Convergence
# ==============================================================================
def make_fig4_ablations_and_training() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28})

    # Panel (a): Grouped Ablation Bars (Overall Acc, Epi F1, BSHR)
    variants = [
        ("qg_3dgc_full36k", "Full QG-3DGC"),
        ("ablation_wo_ray_shadow", "w/o Ray-Shadow"),
        ("ablation_wo_frustum", "w/o Frustum Attn"),
        ("ablation_wo_gestalt", "w/o 3D Gestalt"),
        ("ablation_wo_epistemic", "w/o Epistemic Head"),
    ]
    y = np.arange(len(variants))
    ov = [T2_RES[k]["overall_acc"] for k, _ in variants]
    au = [T2_RES[k]["epi_auroc"] for k, _ in variants]
    bshr = [T2_RES[k]["bshr_down"] for k, _ in variants]

    h = 0.25
    b1 = ax1.barh(y - h, ov, height=h, color=PAL["teal"], label="Overall Acc (%) ↑", zorder=3)
    b2 = ax1.barh(y, au, height=h, color=PAL["purple"], label="Epi AUROC (%) ↑", zorder=3)
    b3 = ax1.barh(y + h, bshr, height=h, color=PAL["crimson"], label="BSHR Hallucination (%) ↓", zorder=3)

    for bars, col in [(b1, "#0F766E"), (b2, "#5B21B6"), (b3, "#B91C1C")]:
        for bar in bars:
            val = bar.get_width()
            ax1.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%",
                     va="center", ha="left", fontsize=7.2, fontweight="bold", color=col)

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in variants], fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("Metric Value (%) on Full Official Val Seq 08 (N=6,514)")
    ax1.set_title("(a) Surgical 4-Variant Ablation Study (Table 2)")
    ax1.grid(axis="x", ls="--", alpha=0.35, zorder=0)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.6)

    # Panel (b): Real 8-Epoch Full-36K Convergence Curves
    eps = [r["epoch"] for r in TR_HIST]
    tr_acc = [r["train_acc"] for r in TR_HIST]
    val_acc = [r["val_acc"] for r in TR_HIST]
    epi_acc = [r["val_epi_acc"] for r in TR_HIST]
    ssc_iou = [r["val_ssc_occ_iou"] for r in TR_HIST]
    loss_v = [r["train_loss"] for r in TR_HIST]

    ax2.plot(eps, epi_acc, "-o", color=PAL["purple"], lw=2.0, ms=5.5, label="Val Epistemic Acc (%)")
    ax2.plot(eps, tr_acc, "--s", color=PAL["blue"], lw=1.8, ms=4.8, label="Train VQA Acc (%)")
    ax2.plot(eps, val_acc, "-D", color=PAL["teal"], lw=2.2, ms=5.5, label="Val VQA Acc (N=6,514, %)")
    ax2.plot(eps, ssc_iou, "-^", color=PAL["amber"], lw=2.0, ms=5.5, label="Val 3D SSC Occ IoU (%)")

    ax2.set_xlabel("Training Epoch (Full 29,620 Train / 6,514 Val, 128×128×16 BF16)")
    ax2.set_ylabel("Accuracy / 3D Completion IoU (%)")
    ax2.set_xticks(eps)
    ax2.set_ylim(34, 108)
    ax2.grid(True, ls="--", alpha=0.35)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(eps, loss_v, ":x", color=PAL["crimson"], lw=1.8, ms=5.5, label="Train Joint Loss")
    ax2_r.set_ylabel("Joint Multi-Task Loss", color=PAL["crimson"])
    ax2_r.tick_params(axis="y", labelcolor=PAL["crimson"])
    ax2_r.set_ylim(3.0, 14.2)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=6.9)
    ax2.set_title("(b) Full-36K High-Res QG-3DGC Convergence (66.4GB A800)")

    save_fig(fig, "fig4_ablations_and_training")


# ==============================================================================
# APPENDIX FIGURE 5: 12-Method x 8-Subtask Fine-Grained Heatmap (N=6,514)
# ==============================================================================
def make_fig5_subtask_heatmap() -> None:
    subtypes = ["T1-VOL", "T1-ORI", "T2-SHD", "T2-EMG", "T3-COR", "T3-CLR", "T4-ABS", "T4-BND"]
    rows = [
        ("qwen7b_text_only", "Qwen2.5-VL-7B (Text-Only)"),
        ("qwen7b_rgb_2d_only", "Qwen2.5-VL-7B (RGB-2D)"),
        ("qwen7b_sparse_surface_only", "Qwen2.5-VL-7B (Sparse LiDAR)"),
        ("qwen7b_qg_3dgc_pred", "Qwen2.5-VL-7B + 3D Text Prompt"),
        ("qwen72b_text_only", "Qwen2.5-VL-72B (Text-Only)"),
        ("qwen72b_rgb_2d_only", "Qwen2.5-VL-72B (RGB-2D)"),
        ("qwen72b_sparse_surface_only", "Qwen2.5-VL-72B (Sparse LiDAR)"),
        ("qwen72b_qg_3dgc_pred", "Qwen2.5-VL-72B + 3D Text Prompt"),
        ("qg_3dgc_full36k", "QG-3DGC (Ours, 3D High-Res)"),
        ("qg_3dgc_qwen7b_lora", "QG-3DGC + Qwen7B LoRA (Ours)"),
        ("qwen7b_oracle_dense_ssc", "Qwen2.5-VL-7B (Oracle SSC)"),
        ("qwen72b_oracle_dense_ssc", "Qwen2.5-VL-72B (Oracle SSC)"),
    ]
    mat = np.array([[AUDITS["subtask_acc"][k][st] for st in subtypes] for k, _ in rows])

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=10, vmax=100)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Subtask Accuracy (%) on Official Val Seq 08 (N=6,514)")

    ax.set_xticks(np.arange(len(subtypes)))
    ax.set_xticklabels(subtypes, fontweight="bold")
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([lbl for _, lbl in rows], fontweight="bold", fontsize=8.4)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_c = "white" if v >= 58 else "#0F172A"
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", color=txt_c,
                    fontsize=8.0, fontweight="bold" if i in {8, 9} else "normal")

    # Highlight our two rows
    ax.add_patch(patches.Rectangle((-0.5, 7.5), 8.0, 2.0, fill=False, ec="#DC2626", lw=2.2, zorder=5))
    ax.set_title("Fine-Grained Per-Subtask Accuracy Matrix Across All 12 Methods (Official Val Seq 08, N=6,514)")
    save_fig(fig, "fig5_subtask_heatmap_appendix")


# ==============================================================================
# APPENDIX FIGURE 6: Full 36,134-Sample Dataset Physical Geometry Anatomy
# ==============================================================================
def make_fig6_dataset_anatomy() -> None:
    an = AUDITS["dataset_anatomy"]
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 6.8), gridspec_kw={"wspace": 0.24, "hspace": 0.34})

    # (a) Per-Sequence Sample Count (00-10, highlighting Val Seq 08)
    ax = axes[0, 0]
    seqs = sorted(an["by_sequence"].keys())
    cnts = [an["by_sequence"][s] for s in seqs]
    cols = [PAL["crimson"] if s == "08" else PAL["blue"] for s in seqs]
    bars = ax.bar(seqs, cnts, color=cols, edgecolor="white", zorder=3)
    for b, c in zip(bars, cnts):
        ax.text(b.get_x() + b.get_width() / 2, c + 120, f"{c}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_title("(a) Samples per SemanticKITTI Sequence (Total 36,134; Red = Val 08)")
    ax.set_xlabel("SemanticKITTI Sequence ID")
    ax.set_ylabel("Physics-Verified QA Pairs")
    ax.set_ylim(0, 8400)
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)

    # (b) Physical Voxel Occlusion Ratio Distribution
    ax = axes[0, 1]
    he = np.array(an["hist_occlusion"]["edges"])
    hc = np.array(an["hist_occlusion"]["counts"])
    centers = 0.5 * (he[:-1] + he[1:]) * 100
    ax.bar(centers, hc, width=4.2, color=PAL["purple"], edgecolor="white", alpha=0.88, zorder=3)
    st_o = an["stats_occlusion_ratio"]
    ax.axvline(st_o["mean"] * 100, color="#DC2626", ls="--", lw=1.4)
    ax.text(st_o["mean"] * 100 - 2, max(hc) * 0.88, f"Mean: {st_o['mean']*100:.1f}%\nMedian: {st_o['p50']*100:.1f}%",
            ha="right", fontsize=8.0, fontweight="bold", color="#991B1B")
    ax.set_title("(b) Target 3D Voxel Occlusion Ratio (1 - ρ_vis)")
    ax.set_xlabel("Physical Voxel Occlusion Ratio (%)")
    ax.set_ylabel("Sample Count")
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)

    # (c) Spherical Shadow Cone Volume Distribution
    ax = axes[1, 0]
    he = np.array(an["hist_shadow_vol"]["edges"])
    hc = np.array(an["hist_shadow_vol"]["counts"])
    centers = 0.5 * (he[:-1] + he[1:])
    ax.bar(centers, hc, width=42.0, color=PAL["amber"], edgecolor="white", alpha=0.9, zorder=3)
    st_s = an["stats_shadow_vol_m3"]
    ax.axvline(st_s["p50"], color=PAL["navy"], ls="--", lw=1.4)
    ax.text(st_s["p50"] + 30, max(hc) * 0.82, f"Median: {st_s['p50']:.1f} m³\nMean: {st_s['mean']:.1f} m³",
            fontsize=8.0, fontweight="bold", color=PAL["navy"])
    ax.set_title("(c) Ray-Cast 3D Shadow Cone Volume Distribution (m³)")
    ax.set_xlabel("Occluded Shadow Cone Volume (m³, clipped at 1100)")
    ax.set_xlim(0, 1140)
    ax.set_ylabel("Sample Count")
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)

    # (d) Metric 3D Traversable Corridor Bottleneck Clearance
    ax = axes[1, 1]
    he = np.array(an["hist_clearance"]["edges"])
    hc = np.array(an["hist_clearance"]["counts"])
    centers = 0.5 * (he[:-1] + he[1:])
    ax.bar(centers, hc, width=0.42, color=PAL["teal"], edgecolor="white", alpha=0.9, zorder=3)
    st_c = an["stats_clearance_m"]
    ax.axvline(st_c["mean"], color="#DC2626", ls="--", lw=1.4)
    ax.text(st_c["mean"] + 0.3, max(hc) * 0.82, f"Mean: {st_c['mean']:.2f} m\nIQR: [{st_c['p25']:.2f}, {st_c['p75']:.2f}] m",
            fontsize=8.0, fontweight="bold", color="#991B1B")
    ax.set_title("(d) Metric 3D Traversable Corridor Clearance Width w_min (m)")
    ax.set_xlabel("Minimum Collision-Free Lateral Clearance (m)")
    ax.set_ylabel("Sample Count")
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)

    save_fig(fig, "fig6_dataset_anatomy_appendix")


# ==============================================================================
# APPENDIX FIGURE 7: Occlusion-Stratified Accuracy Decay Curves (N=6,514)
# ==============================================================================
def make_fig7_occlusion_decay() -> None:
    bins = AUDITS["occ_bins"]
    cnts = AUDITS["occ_bin_counts"]
    x = np.arange(len(bins))
    x_labels = [f"{b}\n(n={c})" for b, c in zip(bins, cnts)]

    curves = [
        ("qwen72b_oracle_dense_ssc", "Qwen2.5-VL-72B (Oracle SSC)", "#059669", "--", "D"),
        ("qg_3dgc_qwen7b_lora", "QG-3DGC + Qwen7B LoRA (Ours)", "#7C3AED", "-", "*"),
        ("qg_3dgc_full36k", "QG-3DGC (Ours, 3D High-Res)", "#0D9488", "-", "P"),
        ("qwen72b_sparse_surface_only", "Qwen2.5-VL-72B (Sparse LiDAR)", "#3B82F6", "-.", "s"),
        ("qwen72b_rgb_2d_only", "Qwen2.5-VL-72B (RGB-2D Only)", "#F59E0B", ":", "o"),
        ("qwen72b_text_only", "Qwen2.5-VL-72B (Text-Only)", "#94A3B8", ":", "x"),
    ]

    fig, ax = plt.subplots(figsize=(9.6, 4.9))
    for k, lbl, col, ls, mk in curves:
        vals = AUDITS["occ_stratified"][k]
        lw = 2.4 if k.startswith("qg_3dgc") else 1.7
        ms = 8.5 if mk == "*" else 6.0
        ax.plot(x, vals, linestyle=ls, marker=mk, color=col, lw=lw, ms=ms, label=lbl, zorder=4)
        if k in {"qg_3dgc_qwen7b_lora", "qwen72b_sparse_surface_only", "qwen72b_rgb_2d_only"}:
            for xi, v in zip(x, vals):
                if k == "qg_3dgc_qwen7b_lora":
                    dy = -6.8 if xi == 4 else (3.0 if xi != 0 else 3.2)
                elif k == "qwen72b_sparse_surface_only":
                    dy = 3.2 if xi in {0, 2, 4} else (-6.5 if xi == 1 else -6.8)
                else:
                    dy = -6.2 if xi != 3 else 3.0
                ax.text(xi, v + dy, f"{v:.1f}", ha="center", fontsize=7.3, fontweight="bold", color=col)

    ax.axhline(25.0, color="#DC2626", ls=":", lw=1.0, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontweight="bold")
    ax.set_xlabel("Physical Voxel Occlusion Regime (1 - ρ_vis) on Official Val Seq 08")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.grid(True, ls="--", alpha=0.35)
    ax.set_title("Accuracy Stratification Across Physical Occlusion Severity (N=6,514)", pad=46)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=True, facecolor="white", fontsize=7.5)
    save_fig(fig, "fig7_occlusion_decay_appendix")


# ==============================================================================
# APPENDIX FIGURE 8: Real Empirical Epistemic ROC Curves & ECE Comparison
# ==============================================================================
def make_fig8_roc_calibration() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.42})

    roc_list = [
        ("qg_3dgc_qwen7b_lora", "QG-3DGC + Qwen7B LoRA (Ours)", "#7C3AED", "-"),
        ("qg_3dgc_full36k", "QG-3DGC (Ours, 3D High-Res)", "#0D9488", "-"),
        ("qwen72b_oracle_dense_ssc", "Qwen2.5-VL-72B (Oracle SSC)", "#059669", "--"),
        ("qwen72b_rgb_2d_only", "Qwen2.5-VL-72B (RGB-2D)", "#F59E0B", "-."),
        ("qwen72b_sparse_surface_only", "Qwen2.5-VL-72B (Sparse LiDAR)", "#3B82F6", "-."),
        ("ablation_wo_epistemic", "Ablation: w/o Epistemic Head", "#DC2626", ":"),
    ]
    for k, lbl, col, ls in roc_list:
        rd = AUDITS["roc_data"][k]
        lw = 2.4 if k.startswith("qg_3dgc") else 1.7
        ax1.plot(rd["fpr"], rd["tpr"], linestyle=ls, color=col, lw=lw, label=f"{lbl} (AUROC={rd['auroc']:.2f}%)")
    ax1.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.0, label="Random Chance (50.0%)")
    ax1.set_xlabel("False Positive Rate (Flagging Observable/Gestalt as Blind Spot)")
    ax1.set_ylabel("True Positive Rate (Detecting Epistemic Blind Spot)")
    ax1.set_title("(a) Empirical Blind-Spot Detection ROC Curves (N=6,514)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.3)

    # Panel (b): Expected Calibration Error (ECE ↓) bar comparison
    ece_keys = [
        ("qg_3dgc_qwen7b_lora", "QG-3DGC + 7B LoRA\n(Ours)", "#7C3AED"),
        ("qg_3dgc_full36k", "QG-3DGC (3D)\n(Ours)", "#0D9488"),
        ("qwen72b_oracle_dense_ssc", "72B Oracle SSC", "#059669"),
        ("qwen72b_rgb_2d_only", "72B RGB-2D", "#F59E0B"),
        ("qwen72b_sparse_surface_only", "72B Sparse LiDAR", "#3B82F6"),
        ("qwen7b_rgb_2d_only", "7B RGB-2D", "#64748B"),
        ("ablation_wo_epistemic", "w/o Epistemic Head", "#DC2626"),
    ]
    vals = [AUDITS["roc_data"][k]["ece"] for k, _, _ in ece_keys]
    y = np.arange(len(ece_keys))
    bars = ax2.barh(y, vals, color=[c for _, _, c in ece_keys], edgecolor="white", height=0.6, zorder=3)
    for b, v in zip(bars, vals):
        ax2.text(v + 0.006, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.0, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl, _ in ece_keys], fontweight="bold", fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(vals) * 1.25)
    ax2.set_xlabel("Expected Calibration Error (ECE ↓, 10 Bins)")
    ax2.set_title("(b) Epistemic Uncertainty Calibration Error (ECE ↓)")
    ax2.grid(axis="x", ls="--", alpha=0.35, zorder=0)

    save_fig(fig, "fig8_roc_calibration_appendix")


# ==============================================================================
# APPENDIX FIGURE 9: Real Qualitative Multi-Method Case Study Matrix
# ==============================================================================
def make_fig9_qualitative_cases() -> None:
    cases = AUDITS["qualitative_cases"][:4]  # T1-VOL, T2-SHD, T3-COR, T3-CLR (or pick T1-VOL, T2-SHD, T3-COR, T4-ABS)
    by_st = {c["task_subtype"]: c for c in AUDITS["qualitative_cases"]}
    chosen = [by_st[st] for st in ["T1-VOL", "T2-SHD", "T3-COR", "T4-ABS"] if st in by_st]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 6.8), gridspec_kw={"wspace": 0.12, "hspace": 0.16})
    for ax, c in zip(axes.flat, chosen):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6.4)
        ax.axis("off")

        _box(ax, 0.1, 0.1, 9.8, 6.2, "#FFFFFF", "#94A3B8", lw=1.3, r=0.18, zorder=1)
        _box(ax, 0.25, 5.55, 9.5, 0.58, PAL["navy"], "#0F172A", lw=0.8, r=0.10, zorder=2)
        ax.text(0.45, 5.84, f"[{c['task_subtype']}] Val Seq {c['sequence_id']} | Frame {c['frame_id']} | GT={c['gt_answer']} ({c['gt_epistemic']})",
                color="white", fontsize=8.4, fontweight="bold", va="center", zorder=3)

        # Wrap question text cleanly
        q = c["question"]
        words = q.split()
        lines, cur = [], ""
        for w in words:
            if len(cur) + len(w) + 1 > 68:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        if cur:
            lines.append(cur)
        q_str = "\n".join(lines[:3])
        _box(ax, 0.30, 4.18, 9.4, 1.22, "#F8FAFC", "#CBD5E1", lw=0.9, r=0.10, zorder=2)
        ax.text(0.45, 5.22, f"Q: {q_str}", color="#0F172A", fontsize=7.5, va="top", zorder=3)

        gt_opt_text = c["options"][c["gt_answer"]]
        if len(gt_opt_text) > 58:
            gt_opt_text = gt_opt_text[:55] + "..."
        ax.text(0.42, 3.88, f"GT ({c['gt_answer']}): {gt_opt_text}", color="#065F46", fontsize=7.1, fontweight="bold", va="center", zorder=3)

        # 4 method comparison rows
        state_map = {
            "gestalt_recoverable": "Gestalt",
            "epistemic_blind_spot": "Blind-Spot",
            "observable": "Visible",
        }
        comp_rows = [
            ("Qwen2.5-VL-72B (RGB-2D)", c["pred_qwen72b_rgb"]),
            ("Qwen2.5-VL-72B (Sparse LiDAR)", c["pred_qwen72b_sparse"]),
            ("QG-3DGC (Ours, 3D High-Res)", c["pred_qg3dgc"]),
            ("QG-3DGC + Qwen7B LoRA (Ours)", c["pred_qg3dgc_lora"]),
        ]
        y0 = 3.22
        for m_name, p in comp_rows:
            ok = p["choice"] == c["gt_answer"]
            fc = "#ECFDF5" if ok else "#FEF2F2"
            ec = "#10B981" if ok else "#F87171"
            mark = "CORRECT" if ok else "WRONG"
            mc = "#047857" if ok else "#B91C1C"
            _box(ax, 0.32, y0 - 0.56, 9.36, 0.62, fc, ec, lw=1.0, r=0.08, zorder=2)
            ax.text(0.46, y0 - 0.25, m_name, color="#1E293B", fontsize=7.1, fontweight="bold", va="center", zorder=3)
            u_s = f"{p['u_epi']:.2f}" if isinstance(p.get("u_epi"), (int, float)) else "-"
            st_short = state_map.get(p.get("epi_state", ""), str(p.get("epi_state", "-"))[:10])
            ax.text(4.62, y0 - 0.25, f"Pred: {p['choice']} | U_epi: {u_s} | {st_short}",
                    color="#334155", fontsize=6.95, va="center", zorder=3)
            ax.text(9.52, y0 - 0.25, mark, color=mc, fontsize=7.3, fontweight="bold", ha="right", va="center", zorder=3)
            y0 -= 0.74

    fig.suptitle("Real Qualitative Multi-Method Comparison on Official SemanticKITTI Val Seq 08",
                 fontsize=11.5, fontweight="bold", y=0.98)
    save_fig(fig, "fig9_qualitative_cases_appendix")


def main() -> None:
    print("[Figures] Generating 9 ICML publication-grade figures (PDF + 300 DPI PNG)...")
    make_fig1_teaser()
    make_fig2_architecture()
    make_fig3_main_comparison()
    make_fig4_ablations_and_training()
    make_fig5_subtask_heatmap()
    make_fig6_dataset_anatomy()
    make_fig7_occlusion_decay()
    make_fig8_roc_calibration()
    make_fig9_qualitative_cases()
    print("[Figures] ALL 9 FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
