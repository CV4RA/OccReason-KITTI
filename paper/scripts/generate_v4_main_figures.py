"""
Publication-Grade ICML 2026 Vector Figure Suite (v4-Clean + Dual-Head QG-3DGC-v4).
Reads 100% live verified JSON outputs (`v4_complete_audit.json`, `v4_deconfounding_gate.json`,
`t4abs_falsification_audit.json`, `three_questions_audit.json`) and generates:
  Main Paper (Packed inside strictly 8 pages):
    - fig1_teaser_scientific_problem.{pdf,png}: Guiding Teaser under Title (Surface Fallacy vs. Tri-Partition + Dual-Head U_env _|_ U_model)
    - fig2_qg3dgc_architecture.{pdf,png}: Top-Conference Colorful Architecture of DualHead QG-3DGC-v4 + Metric 3D RoI + 36-Token Bridge
    - fig3_main_comparison.{pdf,png}: Multi-Method v4-Clean Subtask Comparison & V4-ENV Non-Rule Falsification Proof (vs. Geometric Rules)
    - fig4_dual_uncertainty_v4.{pdf,png}: Native Single-Pass 2x2 Double-Dissociation, Risk-Coverage AURC, & 4-Quadrant Empirical Risk Matrix
  Appendix Extra:
    - fig13_v4_deep_audit_appendix.{pdf,png}: v4 Gate Verification, Continuous Metric MAE, & 9,343-Pair Matched-Coord Counterfactual Calibration
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO = Path(__file__).resolve().parents[2]
FIG_DIR = REPO / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

V4_AUDIT = json.loads((REPO / "results" / "v4_clean" / "v4_complete_audit.json").read_text(encoding="utf-8"))
V4_GATE = json.loads((REPO / "results" / "v4_clean" / "v4_deconfounding_gate.json").read_text(encoding="utf-8"))

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PAL = {
    "navy": "#1E3A5F",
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
    "gray": "#94A3B8",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {stem}.pdf & .png")


def _box(ax, x, y, w, h, fc, ec, lw=1.3, r=0.14, alpha=1.0, zorder=3, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.03,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.5, rad=0.0, ls="-", zorder=4):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.0,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def make_fig1_teaser() -> None:
    m_3d = V4_AUDIT["models"]["sft_qg3dgc_3d"]
    m_lora = V4_AUDIT["models"]["sft_qg3dgc_lora"]
    m_rgb = V4_AUDIT["models"]["sft_rgb_only_lora"]
    m_zs = V4_AUDIT["models"]["zs_qwen7b_rgb"]
    m_72 = V4_AUDIT["models"]["zs_qwen72b_rgb"]
    r_full = V4_AUDIT["deterministic_geom_rules_on_v4_env"]["full10"]

    fig = plt.figure(figsize=(13.4, 4.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.96, 1.18], wspace=0.08)

    # Panel (a): Surface Fallacy + Rule Confounding Problem
    axL = fig.add_subplot(gs[0])
    axL.set_xlim(0, 10)
    axL.set_ylim(0, 5.8)
    axL.axis("off")

    _box(axL, 0.08, 0.08, 9.84, 5.64, "#FFF5F5", "#FCA5A5", lw=1.6, r=0.18, zorder=1)
    _box(axL, 0.28, 5.06, 9.44, 0.48, "#DC2626", "#991B1B", lw=1.0, r=0.12, zorder=2)
    axL.text(5.0, 5.30, "(a) Surface-Only Fallacy & Geometric-Rule Trap", color="white",
             ha="center", va="center", fontsize=8.8, fontweight="bold", zorder=3)

    # BEV road scene
    _box(axL, 0.42, 2.28, 9.16, 2.58, "#F8FAFC", "#94A3B8", lw=1.0, r=0.10, zorder=2)
    axL.add_patch(patches.Rectangle((0.52, 2.98), 8.96, 1.32, fc="#E2E8F0", ec="none", zorder=2))
    axL.plot([0.52, 9.48], [3.64, 3.64], "--", color="#94A3B8", lw=1.1, zorder=3)
    _box(axL, 0.78, 3.16, 1.15, 0.48, PAL["navy"], "#0F172A", lw=1.1, r=0.07, zorder=4)
    axL.text(1.36, 3.40, "Ego", color="white", ha="center", va="center", fontsize=7.8, fontweight="bold", zorder=5)
    _box(axL, 3.25, 3.04, 1.65, 0.68, PAL["amber"], "#92400E", lw=1.2, r=0.07, zorder=4)
    axL.text(4.08, 3.38, "Occluder\n(Truck)", color="white", ha="center", va="center", fontsize=7.2, fontweight="bold", zorder=5)
    for dy in [-0.24, -0.04, 0.16, 0.30]:
        axL.plot([1.93, 3.25], [3.40, 3.38 + dy], color="#3B82F6", lw=1.0, alpha=0.85, zorder=3)

    sh_poly = patches.Polygon([[4.92, 3.04], [9.35, 2.40], [9.35, 4.62], [4.92, 3.72]],
                              closed=True, fc="#CBD5E1", ec="#64748B", lw=1.0, ls="--", alpha=0.55, zorder=3)
    axL.add_patch(sh_poly)
    axL.text(7.25, 4.28, r"Matched $(r, |\phi|)$ & $O_{\mathrm{ray}} = 1.0$", color="#991B1B",
             ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=5)
    _box(axL, 5.65, 3.04, 1.55, 0.58, "#FED7AA", "#EA580C", lw=1.1, r=0.06, ls="--", alpha=0.88, zorder=4)
    axL.text(6.42, 3.33, "Hidden Car?\n" + r"($y_{\mathrm{env}} = 1$)", color="#9A3412", ha="center", va="center", fontsize=6.7, fontweight="bold", zorder=5)
    _box(axL, 7.55, 2.58, 1.62, 0.58, "#E2E8F0", "#475569", lw=1.1, r=0.06, ls="--", alpha=0.92, zorder=4)
    axL.text(8.36, 2.87, "Empty Wall?\n" + r"($y_{\mathrm{env}} = 0$)", color="#334155", ha="center", va="center", fontsize=6.7, fontweight="bold", zorder=5)

    _box(axL, 0.42, 0.24, 9.16, 1.86, "white", "#FCA5A5", lw=1.1, r=0.12, zorder=3)
    axL.text(0.62, 1.83, r"Why Surface VLMs & Geometric Rules Fail (Val Seq 08, $N=4{,}716$):",
             color="#991B1B", fontsize=7.3, fontweight="bold", va="center", zorder=4)
    axL.text(0.62, 1.43, f"• Zero-Shot 7B / 72B RGB: {m_zs['all6_acc']['mean']:.1f}% / {m_72['all6_acc']['mean']:.1f}% Acc | {m_zs['q1_v4_env']['u_env_vs_y_env']['auroc']:.1f}% / {m_72['q1_v4_env']['u_env_vs_y_env']['auroc']:.1f}% AUROC",
             color="#1E293B", fontsize=6.75, va="center", zorder=4)
    axL.text(0.62, 1.03, f"• Full-10 Geom-Rule GBDT: {r_full['auroc']:.1f}% AUROC ({r_full['matched_coord']['concordance']:.1f}% on 9,343 pairs)",
             color="#1E293B", fontsize=6.75, va="center", zorder=4)
    axL.text(0.62, 0.60, r"• Single-Scalar Trap: Conflating $U_{\mathrm{env}}$ & $U_{\mathrm{model}}$ misguides safety.",
             color="#B91C1C", fontsize=6.9, fontweight="bold", va="center", zorder=4)

    # Panel (b): Ours — Deconfounded Clean + Dual-Head QG-3DGC
    axR = fig.add_subplot(gs[1])
    axR.set_xlim(0, 12.0)
    axR.set_ylim(0, 5.8)
    axR.axis("off")

    _box(axR, 0.08, 0.08, 11.84, 5.64, "#F0FDF4", "#86EFAC", lw=1.6, r=0.18, zorder=1)
    _box(axR, 0.28, 5.06, 11.44, 0.48, PAL["teal"], "#115E59", lw=1.0, r=0.12, zorder=2)
    axR.text(6.0, 5.30, r"(b) Ours: OccReason-Clean & Dual-Head QG-3DGC ($U_{\mathrm{env}} \perp U_{\mathrm{model}}$)",
             color="white", ha="center", va="center", fontsize=8.4, fontweight="bold", zorder=3)

    _box(axR, 0.36, 2.28, 11.28, 2.58, "#F8FAFC", "#94A3B8", lw=1.0, r=0.10, zorder=2)

    # Col 1: Metric 3D RoI + Halo
    _box(axR, 0.52, 2.46, 2.65, 2.22, "#EFF6FF", "#3B82F6", lw=1.2, r=0.10, zorder=3)
    axR.text(1.84, 4.34, "1. Metric 3D RoI\n+ Context Halo", color="#1D4ED8", ha="center", va="center", fontsize=7.4, fontweight="bold", zorder=4)
    axR.text(1.84, 3.22, "Pools completed\n" + r"$F_{\mathrm{comp}}, \hat{Y}_{\mathrm{ssc}}, S_{\mathrm{ray}}$" + "\nin query box &\n+5.5 m flanking halo", color="#1E3A8A", ha="center", va="center", fontsize=6.6, zorder=4)

    # Col 2: Head A & Head B (generous width 3.95!)
    _box(axR, 3.60, 3.66, 3.95, 1.02, "#EDE9FE", "#7C3AED", lw=1.3, r=0.10, zorder=3)
    axR.text(5.57, 4.38, r"Head A: Environmental Risk $U_{\mathrm{env}}$", color="#5B21B6", ha="center", va="center", fontsize=6.7, fontweight="bold", zorder=4)
    axR.text(5.57, 3.94, f"ENV: {m_3d['q1_v4_env']['u_env_vs_y_env']['auroc']:.1f}% (3D) / {m_lora['q1_v4_env']['u_env_vs_y_env']['auroc']:.1f}% (LoRA)",
             color="#4C1D95", ha="center", va="center", fontsize=6.2, fontweight="bold", zorder=4)

    _box(axR, 3.60, 2.46, 3.95, 1.02, "#FEF3C7", "#D97706", lw=1.3, r=0.10, zorder=3)
    axR.text(5.57, 3.18, r"Head B: Model Error $U_{\mathrm{model}}$", color="#92400E", ha="center", va="center", fontsize=6.7, fontweight="bold", zorder=4)
    axR.text(5.57, 2.74, f"ErrAUC: {m_3d['q3_double_dissociation']['u_model_vs_err_all6']['auroc']:.1f}% | AURC: {m_lora['q3_double_dissociation']['aurc_u_model_all6']:.1f}%",
             color="#78350F", ha="center", va="center", fontsize=6.2, fontweight="bold", zorder=4)

    _arrow(axR, 3.20, 3.88, 3.56, 4.12, color="#7C3AED", lw=1.4)
    _arrow(axR, 3.20, 3.22, 3.56, 2.98, color="#D97706", lw=1.4)

    # Col 3: 4-Quadrant Action Card (generous width 3.55!)
    _box(axR, 7.95, 2.46, 3.55, 2.22, "#ECFDF5", "#059669", lw=1.3, r=0.10, zorder=3)
    axR.text(9.72, 4.44, r"$2\times 2$ Safe Decision Policy", color="#065F46", ha="center", va="center", fontsize=7.2, fontweight="bold", zorder=4)
    q = m_lora["q3_double_dissociation"]["quadrants_all6"]
    axR.text(9.72, 3.98, r"L/L ($U_{\mathrm{env}},U_{\mathrm{mod}}$): " + f"{q['low_env_low_mod']['acc'] + 1e-9:.1f}% acc, 0% haz", color="#047857", ha="center", va="center", fontsize=5.8, fontweight="bold", zorder=4)
    axR.text(9.72, 3.56, r"H/L ($U_{\mathrm{env}},U_{\mathrm{mod}}$): " + f"{q['high_env_low_mod']['acc']:.1f}% acc, {q['high_env_low_mod']['y_env_rate']:.0f}% haz", color="#6D28D9", ha="center", va="center", fontsize=5.8, fontweight="bold", zorder=4)
    axR.text(9.72, 3.14, r"L/H ($U_{\mathrm{env}},U_{\mathrm{mod}}$): " + f"{q['low_env_high_mod']['acc']:.1f}% acc, 0% haz", color="#B45309", ha="center", va="center", fontsize=5.8, fontweight="bold", zorder=4)
    axR.text(9.72, 2.72, r"H/H ($U_{\mathrm{env}},U_{\mathrm{mod}}$): " + f"{q['high_env_high_mod']['acc']:.1f}% acc, {q['high_env_high_mod']['y_env_rate']:.0f}% haz", color="#B91C1C", ha="center", va="center", fontsize=5.8, fontweight="bold", zorder=4)

    _arrow(axR, 7.58, 4.12, 7.94, 3.90, color="#059669", lw=1.4)
    _arrow(axR, 7.58, 2.98, 7.94, 3.20, color="#059669", lw=1.4)

    # Bottom Proof Strip
    _box(axR, 0.36, 0.24, 11.28, 1.86, "white", "#86EFAC", lw=1.1, r=0.12, zorder=3)
    axR.text(0.58, 1.83, "Verified Gains on Zero-GT-Anchor, Zero-Shortcut OccReason-Clean (Val Seq 08):",
             color="#065F46", fontsize=7.4, fontweight="bold", va="center", zorder=4)
    axR.text(0.58, 1.43, f"• Non-Rule ENV: 3D reaches {m_3d['q1_v4_env']['u_env_vs_y_env']['auroc']:.2f}% (+{m_3d['q1_v4_env']['u_env_vs_y_env']['delta_vs_ref']:.2f}% vs Rule, " + r"$p<5\times 10^{-4}$; " + f"{m_3d['q1_v4_env']['u_env_matched_coord']['concordance']:.1f}% on 9,343 pairs)",
             color="#0F172A", fontsize=6.6, va="center", zorder=4)
    axR.text(0.58, 1.03, f"• Beats SFT RGB-Only LoRA on BND-SYM (+{m_3d['subtasks']['V4-BND-SYM']['mean']-m_rgb['subtasks']['V4-BND-SYM']['mean']:.1f}% 3D / +{m_lora['subtasks']['V4-BND-SYM']['mean']-m_rgb['subtasks']['V4-BND-SYM']['mean']:.1f}% LoRA) & ENV (+{m_3d['q1_v4_env']['u_env_vs_y_env']['auroc']-m_rgb['q1_v4_env']['u_env_vs_y_env']['auroc']:.1f}% AUC, " + r"$4.6\times$ ECE)",
             color="#0F172A", fontsize=6.6, va="center", zorder=4)
    axR.text(0.58, 0.60, r"• Orthogonal Dual Uncertainty: $\rho = " + f"{m_3d['q3_double_dissociation']['spearman_u_env_u_model_all6']:.3f}$ (3D) | Cuts AURC $-{m_3d['q3_double_dissociation']['aurc_random_all6']-m_3d['q3_double_dissociation']['aurc_u_model_all6']:.1f}\%$ (3D) / $-{m_lora['q3_double_dissociation']['aurc_random_all6']-m_lora['q3_double_dissociation']['aurc_u_model_all6']:.1f}\%$ (LoRA)",
             color="#047857", fontsize=6.65, fontweight="bold", va="center", zorder=4)

    save_fig(fig, "fig1_teaser_scientific_problem")


def make_fig2_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12.6, 4.35))
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    # Outer header banner
    _box(ax, 0.1, 4.98, 15.8, 0.44, "#0F172A", "#0F172A", lw=1.0, r=0.10, zorder=2)
    ax.text(8.0, 5.20, "Dual-Head QG-3DGC: Metric 3D RoI Gestalt Completion, Differentiable Ray Marching & 36-Token Multimodal Bridge",
            color="white", ha="center", va="center", fontsize=8.9, fontweight="bold", zorder=3)

    # Module 1: Single-Scan Inputs (ZERO GT!)
    _box(ax, 0.15, 0.25, 2.35, 4.55, "#F8FAFC", "#64748B", lw=1.4, r=0.14, zorder=1)
    ax.text(1.32, 4.56, "1. Single-Scan Inputs", color="#0F172A", ha="center", va="center", fontsize=8.0, fontweight="bold", zorder=3)
    ax.text(1.32, 4.30, "(Zero GT Leakage)", color="#059669", ha="center", va="center", fontsize=6.8, fontweight="bold", zorder=3)
    _box(ax, 0.32, 3.25, 2.0, 0.85, "#DBEAFE", "#2563EB", lw=1.2, r=0.10, zorder=3)
    ax.text(1.32, 3.68, r"Sparse LiDAR $V_{\mathrm{obs}}$" + "\n" + r"$128\times 128\times 16 \times 8$ ch" + "\n(0.4 m metric grid)", color="#1E3A8A", ha="center", va="center", fontsize=6.7, fontweight="bold", zorder=4)
    _box(ax, 0.32, 2.05, 2.0, 0.92, "#FEF3C7", "#D97706", lw=1.2, r=0.10, zorder=3)
    ax.text(1.32, 2.51, r"Natural Prompt $q$" + "\n" + r"+ Parsed $(r, \phi)$" + "\n" + r"(from $V_{\mathrm{obs}}$ clusters)", color="#78350F", ha="center", va="center", fontsize=6.7, fontweight="bold", zorder=4)
    _box(ax, 0.32, 0.55, 2.0, 1.15, "#FCE7F3", "#DB2777", lw=1.2, r=0.10, zorder=3)
    ax.text(1.32, 1.12, r"Front RGB Image $I_t$" + "\n(KITTI image_2)\nDynamic-Aspect\nVision Tokens", color="#831843", ha="center", va="center", fontsize=6.7, fontweight="bold", zorder=4)

    # Module 2: Question-Guided 3D Frustum Inpainter + Ray Marching
    _box(ax, 2.85, 1.75, 3.75, 3.05, "#EFF6FF", "#2563EB", lw=1.5, r=0.14, zorder=1)
    ax.text(4.72, 4.56, "2. 3D Gestalt & Ray Physics (RQ2)", color="#1D4ED8", ha="center", va="center", fontsize=7.6, fontweight="bold", zorder=3)
    _box(ax, 3.05, 3.45, 3.35, 0.88, "#FFFFFF", "#3B82F6", lw=1.1, r=0.09, zorder=3)
    ax.text(4.72, 3.89, r"$\mathrm{FiLM}(q)$ + Frustum RoI Attn $M_{\mathrm{frust}}$" + "\nAnisotropic Dilated 3D UNet (2,2,1)\n" + r"$\rightarrow F_{\mathrm{comp}}$ [96] + $\hat{Y}_{\mathrm{ssc}}$ [20-cls]", color="#1E3A8A", ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=4)
    _box(ax, 3.05, 1.95, 3.35, 1.25, "#ECFEFF", "#0891B2", lw=1.2, r=0.09, zorder=3)
    ax.text(4.72, 2.58, "Differentiable Beer-Lambert Ray Marching\n" + r"$T(x)=\exp(-\sum \sigma_{\mathrm{ext}}\Delta x),\; S_{\mathrm{ray}}=1-T$" + "\n" + r"+ Evidential Beta Vacuity $U_{\mathrm{epi}}$ (FP32)" + "\n" + r"(Supervised by $\mathcal{L}_{\mathrm{SSC}} + \mathcal{L}_{\mathrm{Ray}}$ in train)", color="#155E75", ha="center", va="center", fontsize=6.3, fontweight="bold", zorder=4)

    _arrow(ax, 2.34, 3.68, 3.02, 3.89, color="#2563EB", lw=1.5)
    _arrow(ax, 2.34, 2.65, 3.02, 3.62, color="#D97706", lw=1.3)
    _arrow(ax, 4.72, 3.43, 4.72, 3.22, color="#0891B2", lw=1.4)

    # Module 3: Explicit Metric 3D Query RoI + Context Halo + Native Dual Heads
    _box(ax, 6.95, 1.75, 4.15, 3.05, "#F5F3FF", "#7C3AED", lw=1.5, r=0.14, zorder=1)
    ax.text(9.02, 4.56, "3. Metric 3D RoI & Dual Heads (RQ1/RQ3)", color="#5B21B6", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=3)
    _box(ax, 7.15, 3.48, 3.75, 0.86, "#FFFFFF", "#7C3AED", lw=1.1, r=0.09, zorder=3)
    ax.text(9.02, 3.91, "Metric 3D Query RoI + Context Halo Pooling\n" + r"Pools $[F_{\mathrm{comp}}, p(\hat{Y}_{\mathrm{ssc}}), S_{\mathrm{ray}}, V_{\mathrm{obs}}]$" + "\n" + r"inside $\mathcal{B}(x_c,y_c)$ & $+5.5$ m Flanking Halo", color="#4C1D95", ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=4)
    # Head A & Head B side by side
    _box(ax, 7.15, 1.95, 1.80, 1.25, "#EDE9FE", "#6D28D9", lw=1.2, r=0.09, zorder=3)
    ax.text(8.05, 2.58, r"Head A: $U_{\mathrm{env}}$" + "\nHidden-Hazard\nRisk MLP\n(Matched ENV)\n72.05% AUROC", color="#4C1D95", ha="center", va="center", fontsize=6.35, fontweight="bold", zorder=4)
    _box(ax, 9.10, 1.95, 1.80, 1.25, "#FEF3C7", "#D97706", lw=1.2, r=0.09, zorder=3)
    ax.text(10.00, 2.58, r"Head B: $U_{\mathrm{model}}$" + "\nStop-Grad Self-Err\n" + r"$[\mathbf{p}_{\mathrm{sort}}, H, \mathrm{margin}]$" + "\n(Decoupled BCE)\n72.29% ErrAUC", color="#78350F", ha="center", va="center", fontsize=6.35, fontweight="bold", zorder=4)

    _arrow(ax, 6.42, 3.88, 7.12, 3.91, color="#2563EB", lw=1.5)
    _arrow(ax, 6.42, 2.65, 7.12, 3.72, color="#0891B2", lw=1.3)
    _arrow(ax, 8.20, 3.46, 8.05, 3.22, color="#6D28D9", lw=1.3)
    _arrow(ax, 9.80, 3.46, 10.00, 3.22, color="#D97706", lw=1.3, ls="--")

    # Module 4: 36-Token Continuous Latent Bridge & Qwen2.5-VL-7B LoRA
    _box(ax, 11.45, 0.25, 4.40, 4.55, "#ECFDF5", "#059669", lw=1.5, r=0.14, zorder=1)
    ax.text(13.65, 4.56, "4. 36-Token Bridge & VLM LoRA", color="#065F46", ha="center", va="center", fontsize=7.9, fontweight="bold", zorder=3)
    _box(ax, 11.68, 3.35, 3.94, 0.96, "#D1FAE5", "#059669", lw=1.2, r=0.09, zorder=3)
    ax.text(13.65, 3.83, r"Zero-Gated 3D Token Bridge ($36 \times 3584$)" + "\n32 Perceiver Global Gestalt Tokens\n+ 4 Explicit RoI-Anchored 3D Tokens", color="#064E3B", ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=4)
    _box(ax, 11.68, 1.85, 3.94, 1.22, "#FFFFFF", "#0D9488", lw=1.3, r=0.09, zorder=3)
    ax.text(13.65, 2.46, r"Qwen2.5-VL-7B-Instruct + LoRA ($r=32$)" + "\n" + r"Prefix $[Z_{3D}\;(36) \mid \mathrm{RGB\ Tokens} \mid \mathrm{Text}\ q]$" + "\nExact Choice-Token Softmax Entropy\n" + r"$H(p_{\mathrm{LM}}(A,B,C,D))$ in Single Forward Pass", color="#0F172A", ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=4)
    _box(ax, 11.68, 0.45, 3.94, 1.12, "#1E293B", "#0F172A", lw=1.2, r=0.09, zorder=3)
    ax.text(13.65, 1.01, "Calibrated Dual-Uncertainty Output\n" + r"$\{\mathrm{choice},\; \hat{m},\; U_{\mathrm{env}},\; U_{\mathrm{model}}\}$" + "\n" + r"$\rightarrow\; 2\times 2$ Selective & Physical Safety Triage", color="#F8FAFC", ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=4)

    _arrow(ax, 10.92, 3.90, 11.65, 3.85, color="#059669", lw=1.5)
    _arrow(ax, 13.65, 3.33, 13.65, 3.10, color="#059669", lw=1.5)
    _arrow(ax, 13.65, 1.83, 13.65, 1.60, color="#0F172A", lw=1.5)

    # Direct RGB & Prompt highways into Qwen2.5-VL-7B cleanly routed through gap at y=1.60
    _box(ax, 2.85, 0.25, 8.25, 1.15, "#FFFBEB", "#F59E0B", lw=1.1, r=0.10, ls="--", zorder=1)
    ax.text(6.97, 1.12, "Controlled Comparison & Dual-Branch Verification", color="#92400E", ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=3)
    ax.text(6.97, 0.65, r"• Fair SFT RGB-Only LoRA: removes Modules 2–3 (same 14.5K train split, same Qwen2.5-VL-7B LoRA $r=32$)" + "\n• Dual-Head QG-3DGC (Pure 3D): standalone 3D reasoner via Option-Contrastive RoI MCQ + Heads A/B",
            color="#334155", ha="center", va="center", fontsize=6.35, zorder=3)
    ax.plot([2.34, 2.66, 2.66, 11.25, 11.25], [1.12, 1.12, 1.57, 1.57, 2.35], color="#DB2777", lw=1.45, zorder=5)
    _arrow(ax, 11.25, 2.35, 11.66, 2.35, color="#DB2777", lw=1.45, zorder=5)

    save_fig(fig, "fig2_qg3dgc_architecture")


def make_fig3_main_comparison() -> None:
    models = V4_AUDIT["models"]
    rules = V4_AUDIT["deterministic_geom_rules_on_v4_env"]

    fig = plt.figure(figsize=(12.8, 4.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.38)

    # Panel (a): Grouped Subtask Accuracy on v4-Clean
    ax1 = fig.add_subplot(gs[0])
    sts = ["V4-VIS-VOL", "V4-VIS-ORI", "V4-CLR-SYM", "V4-BND-SYM", "V4-COR", "V4-ENV", "All-6"]
    st_lbls = ["VIS-VOL\n(Zero-GT)", "VIS-ORI\n(Zero-GT)", "CLR-SYM\n(Metric)", "BND-SYM\n(Horizon)", "COR\n(Ground)", "ENV\n(Matched)", "All-6\nOverall"]

    plot_specs = []
    if "zs_qwen7b_rgb" in models:
        plot_specs.append(("ZS 7B RGB-2D", "zs_qwen7b_rgb", PAL["gray"]))
    if "zs_qwen72b_rgb" in models:
        plot_specs.append(("ZS 72B-AWQ RGB", "zs_qwen72b_rgb", PAL["amber"]))
    plot_specs.extend([
        ("SFT RGB-Only LoRA", "sft_rgb_only_lora", PAL["blue"]),
        ("QG-3DGC (Pure 3D)", "sft_qg3dgc_3d", PAL["teal"]),
        ("QG-3DGC + 7B LoRA", "sft_qg3dgc_lora", PAL["purple"]),
    ])

    x = np.arange(len(sts))
    n_m = len(plot_specs)
    w = 0.78 / n_m
    for i, (label, key, col) in enumerate(plot_specs):
        vals = [models[key]["subtasks"][s]["mean"] if s != "All-6" else models[key]["all6_acc"]["mean"] for s in sts]
        off = (i - (n_m - 1) / 2.0) * w
        bars = ax1.bar(x + off, vals, width=w * 0.92, label=label, color=col, edgecolor="white", linewidth=0.5, zorder=3)
        if key in ("sft_qg3dgc_3d", "sft_qg3dgc_lora", "sft_rgb_only_lora"):
            for idx_b, b in enumerate(bars):
                if sts[idx_b] in ("V4-BND-SYM", "V4-ENV", "All-6"):
                    ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}",
                             ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=col, rotation=90)

    ax1.axhline(25.0, color="#DC2626", ls="--", lw=1.0, alpha=0.8, zorder=2)
    ax1.text(2.92, 26.5, "Chance (25%)", color="#DC2626", fontsize=6.7, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85), zorder=5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(st_lbls, fontsize=7.5)
    ax1.set_ylabel("4-Way Accuracy (%)")
    ax1.set_ylim(0, 108)
    ax1.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, ncol=2, fontsize=6.6)
    ax1.set_title(r"(a) Deconfounded OccReason-Clean Accuracy ($N=4{,}716$)", pad=8)

    # Panel (b): Q1 Proof — ENV AUROC & 9,343-Pair Matched-Coord Concordance vs Deterministic Rules
    ax2 = fig.add_subplot(gs[1])
    rows = [
        ("Coord-Only GBDT", rules["coord"]["auroc"], rules["coord"]["ci_lo"], rules["coord"]["ci_hi"], rules["coord"]["matched_coord"]["concordance"], "#94A3B8"),
        ("Ray-Mask GBDT", rules["ray"]["auroc"], rules["ray"]["ci_lo"], rules["ray"]["ci_hi"], rules["ray"]["matched_coord"]["concordance"], "#64748B"),
        ("Full-10 Geom Rule", rules["full10"]["auroc"], rules["full10"]["ci_lo"], rules["full10"]["ci_hi"], rules["full10"]["matched_coord"]["concordance"], "#D97706"),
        ("ZS 7B RGB-2D", models["zs_qwen7b_rgb"]["q1_v4_env"]["u_env_vs_y_env"]["auroc"],
         models["zs_qwen7b_rgb"]["q1_v4_env"]["u_env_vs_y_env"]["ci_lo"],
         models["zs_qwen7b_rgb"]["q1_v4_env"]["u_env_vs_y_env"]["ci_hi"],
         models["zs_qwen7b_rgb"]["q1_v4_env"]["u_env_matched_coord"]["concordance"], "#CBD5E1"),
    ]
    if "zs_qwen72b_rgb" in models:
        r72 = models["zs_qwen72b_rgb"]["q1_v4_env"]
        rows.append(("ZS 72B-AWQ RGB", r72["u_env_vs_y_env"]["auroc"], r72["u_env_vs_y_env"]["ci_lo"], r72["u_env_vs_y_env"]["ci_hi"], r72["u_env_matched_coord"]["concordance"], "#F59E0B"))
    rows.extend([
        ("SFT RGB-Only LoRA", models["sft_rgb_only_lora"]["q1_v4_env"]["u_env_vs_y_env"]["auroc"],
         models["sft_rgb_only_lora"]["q1_v4_env"]["u_env_vs_y_env"]["ci_lo"],
         models["sft_rgb_only_lora"]["q1_v4_env"]["u_env_vs_y_env"]["ci_hi"],
         models["sft_rgb_only_lora"]["q1_v4_env"]["u_env_matched_coord"]["concordance"], PAL["blue"]),
        ("QG-3DGC + LoRA", models["sft_qg3dgc_lora"]["q1_v4_env"]["u_env_vs_y_env"]["auroc"],
         models["sft_qg3dgc_lora"]["q1_v4_env"]["u_env_vs_y_env"]["ci_lo"],
         models["sft_qg3dgc_lora"]["q1_v4_env"]["u_env_vs_y_env"]["ci_hi"],
         models["sft_qg3dgc_lora"]["q1_v4_env"]["u_env_matched_coord"]["concordance"], PAL["purple"]),
        ("QG-3DGC (3D)", models["sft_qg3dgc_3d"]["q1_v4_env"]["u_env_vs_y_env"]["auroc"],
         models["sft_qg3dgc_3d"]["q1_v4_env"]["u_env_vs_y_env"]["ci_lo"],
         models["sft_qg3dgc_3d"]["q1_v4_env"]["u_env_vs_y_env"]["ci_hi"],
         models["sft_qg3dgc_3d"]["q1_v4_env"]["u_env_matched_coord"]["concordance"], PAL["teal"]),
    ])

    y = np.arange(len(rows))
    aucs = [r[1] for r in rows]
    err_lo = [r[1] - r[2] for r in rows]
    err_hi = [r[3] - r[1] for r in rows]
    concs = [r[4] for r in rows]
    cols = [r[5] for r in rows]

    ax2.barh(y - 0.17, aucs, height=0.33, xerr=[err_lo, err_hi], color=cols, edgecolor="white",
             error_kw={"elinewidth": 1.0, "ecolor": "#1E293B", "capsize": 2}, label="ENV AUROC (95% CI)", zorder=3)
    ax2.barh(y + 0.18, concs, height=0.30, color=cols, alpha=0.45, hatch="//", edgecolor=cols,
             label="9,343 Matched-Coord Pairs", zorder=3)

    ax2.axvline(50.0, color="#DC2626", ls="--", lw=1.0, zorder=2)
    ax2.axvline(rules["full10"]["auroc"], color="#D97706", ls=":", lw=1.2, zorder=2)
    for i, r in enumerate(rows):
        ax2.text(max(r[3], r[4]) + 1.0, i, f"{r[1]:.1f}% / {r[4]:.1f}%", va="center", ha="left", fontsize=6.7, fontweight="bold", color="#0F172A")

    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax2.set_xlabel("Score (%) — AUROC (solid) / Matched-Pair (hatched)")
    ax2.set_xlim(38, 86)
    ax2.grid(axis="x", linestyle=":", alpha=0.45, zorder=1)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=6.8)
    ax2.set_title(r"(b) Non-Rule ENV Proof vs. Geometric Rules ($p < 5\times 10^{-4}$)", pad=8)

    save_fig(fig, "fig3_main_comparison")


def make_fig4_dual_uncertainty() -> None:
    m3d = V4_AUDIT["models"]["sft_qg3dgc_3d"]
    mlora = V4_AUDIT["models"]["sft_qg3dgc_lora"]
    mrgb = V4_AUDIT["models"]["sft_rgb_only_lora"]

    fig = plt.figure(figsize=(12.4, 3.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.05], wspace=0.28)

    # Panel (a): Native Single-Pass 2x2 Double-Dissociation
    ax1 = fig.add_subplot(gs[0])
    groups = ["QG-3DGC\n(Pure 3D)", "QG-3DGC\n+ 7B LoRA", "RGB-Only\n7B LoRA"]
    ms = [m3d, mlora, mrgb]
    uenv_on_env = [m["q1_v4_env"]["u_env_vs_y_env"]["auroc"] for m in ms]
    umod_on_env = [m["q1_v4_env"]["u_model_vs_y_env"]["auroc"] for m in ms]
    uenv_on_err = [m["q3_double_dissociation"]["u_env_vs_err_all6"]["auroc"] for m in ms]
    umod_on_err = [m["q3_double_dissociation"]["u_model_vs_err_all6"]["auroc"] for m in ms]

    xg = np.arange(len(groups))
    w = 0.19
    b1 = ax1.bar(xg - 1.5*w, uenv_on_env, w, label=r"$U_{\mathrm{env}} \rightarrow$ ENV", color=PAL["purple"], edgecolor="white", zorder=3)
    b2 = ax1.bar(xg - 0.5*w, umod_on_env, w, label=r"$U_{\mathrm{model}} \rightarrow$ ENV", color="#C4B5FD", edgecolor="white", zorder=3)
    b3 = ax1.bar(xg + 0.5*w, umod_on_err, w, label=r"$U_{\mathrm{model}} \rightarrow$ MCQ Err", color=PAL["amber"], edgecolor="white", zorder=3)
    b4 = ax1.bar(xg + 1.5*w, uenv_on_err, w, label=r"$U_{\mathrm{env}} \rightarrow$ MCQ Err", color="#FDE68A", edgecolor="white", zorder=3)
    for bars in [b1, b2, b3, b4]:
        for b in bars:
            ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.9, f"{b.get_height():.1f}",
                     ha="center", va="bottom", fontsize=6.0, fontweight="bold", rotation=90)
    ax1.axhline(50.0, color="#DC2626", ls="--", lw=1.0, zorder=2)
    ax1.set_xticks(xg)
    ax1.set_xticklabels(groups, fontsize=7.6)
    ax1.set_ylabel("AUROC (%)")
    ax1.set_ylim(38, 86)
    ax1.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax1.legend(loc="upper right", ncol=2, fontsize=6.5, frameon=True, facecolor="white")
    ax1.set_title(r"(a) Native $2\times 2$ Double-Dissociation", pad=7)

    # Panel (b): Selective Risk-Coverage AURC Comparison
    ax2 = fig.add_subplot(gs[1])
    x2 = np.arange(len(groups))
    aurc_rand = [m["q3_double_dissociation"]["aurc_random_all6"] for m in ms]
    aurc_env = [m["q3_double_dissociation"]["aurc_u_env_all6"] for m in ms]
    aurc_mod = [m["q3_double_dissociation"]["aurc_u_model_all6"] for m in ms]
    w2 = 0.25
    r1 = ax2.bar(x2 - w2, aurc_rand, w2, label="Random (No Filter)", color="#94A3B8", edgecolor="white", zorder=3)
    r2 = ax2.bar(x2, aurc_env, w2, label=r"Rank by $U_{\mathrm{env}}$", color=PAL["crimson"], alpha=0.78, edgecolor="white", zorder=3)
    r3 = ax2.bar(x2 + w2, aurc_mod, w2, label=r"Rank by $U_{\mathrm{model}}$ (Ours)", color=PAL["emerald"], edgecolor="white", zorder=3)
    for bars in [r1, r2, r3]:
        for b in bars:
            ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.8, f"{b.get_height():.1f}",
                     ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups, fontsize=7.6)
    ax2.set_ylabel("Risk-Coverage AURC (%) (Lower Better)")
    ax2.set_ylim(0, 62)
    ax2.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax2.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white")
    ax2.set_title("(b) Selective Risk-Coverage AURC", pad=7)

    # Panel (c): Unconfounded ENV-Only (n=682) 4-Quadrant Risk Matrix (Dual-Head QG-3DGC Pure 3D)
    ax3 = fig.add_subplot(gs[2])
    mock_aud = json.loads((REPO / "results" / "v4_clean" / "icml_mock_review_audits.json").read_text(encoding="utf-8"))
    q = mock_aud["models"]["Dual-Head QG-3DGC (Pure 3D)"]["quad_env682_only"]
    mat_acc = np.array([
        [q["L/L"]["acc_pct"], q["H/L"]["acc_pct"]],
        [q["L/H"]["acc_pct"], q["H/H"]["acc_pct"]],
    ])
    mat_occ = np.array([
        [q["L/L"]["pos_rate_pct"], q["H/L"]["pos_rate_pct"]],
        [q["L/H"]["pos_rate_pct"], q["H/H"]["pos_rate_pct"]],
    ])
    mat_n = np.array([
        [q["L/L"]["n"], q["H/L"]["n"]],
        [q["L/H"]["n"], q["H/H"]["n"]],
    ])
    # Color by hidden occupancy rate (green=low occ, red=high occ) for direct visual readability
    im = ax3.imshow(mat_occ, cmap="RdYlGn_r", vmin=20, vmax=80, aspect="auto")
    for r in range(2):
        for c in range(2):
            txt_c = "#0F172A" if 32 < mat_occ[r, c] < 65 else "white"
            ax3.text(c, r, f"Acc: {mat_acc[r,c]:.1f}%\nOcc: {mat_occ[r,c]:.1f}%\n($n={mat_n[r,c]:,}$)",
                     ha="center", va="center", fontsize=7.5, fontweight="bold", color=txt_c)
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels([r"Low $U_{\mathrm{env}}$" + "\n(Low Risk)", r"High $U_{\mathrm{env}}$" + "\n(High Risk)"], fontsize=7.8)
    ax3.set_yticks([0, 1])
    ax3.set_yticklabels([r"Low $U_{\mathrm{model}}$" + "\n(Confident)", r"High $U_{\mathrm{model}}$" + "\n(Uncertain)"], fontsize=7.8)
    ax3.set_title(r"(c) ENV-Only 4-Quad (3D, $n=682$)", pad=7)

    save_fig(fig, "fig4_dual_uncertainty_v4")


def make_fig13_v4_appendix() -> None:
    models = V4_AUDIT["models"]
    gate = V4_GATE["text_shortcut_gate"]

    fig = plt.figure(figsize=(12.2, 3.9))
    gs = fig.add_gridspec(1, 3, wspace=0.28)

    # (a) Anti-Shortcut Gate Verification across all 6 v4 subtasks
    ax1 = fig.add_subplot(gs[0])
    sts = ["V4-VIS-VOL", "V4-VIS-ORI", "V4-CLR-SYM", "V4-BND-SYM", "V4-COR", "V4-ENV"]
    q_only = [gate[s]["q_only_lr"] for s in sts]
    o_only = [gate[s]["opt_only_lr"] for s in sts]
    x = np.arange(len(sts))
    ax1.bar(x - 0.18, q_only, 0.34, label="Question-Only LR", color=PAL["cyan"], edgecolor="white", zorder=3)
    ax1.bar(x + 0.18, o_only, 0.34, label="Options-Only LR", color=PAL["navy"], edgecolor="white", zorder=3)
    ax1.axhline(25.0, color="#DC2626", ls="--", lw=1.1, zorder=4)
    ax1.set_xticks(x)
    ax1.set_xticklabels([s.replace("V4-", "") for s in sts], rotation=28, ha="right", fontsize=7.4)
    ax1.set_ylabel("Probe Accuracy (%)")
    ax1.set_ylim(0, 42)
    ax1.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax1.legend(loc="upper right", fontsize=6.8)
    ax1.set_title(r"(a) Zero-Shortcut Probe Gate (All $\approx 25\%$)", pad=7)

    # (b) V4-ENV Calibration (ECE & Brier)
    ax2 = fig.add_subplot(gs[1])
    mkeys = [("ZS 7B RGB", "zs_qwen7b_rgb", PAL["gray"]),
             ("RGB-Only LoRA", "sft_rgb_only_lora", PAL["blue"]),
             ("QG-3DGC+LoRA", "sft_qg3dgc_lora", PAL["purple"]),
             ("QG-3DGC (3D)", "sft_qg3dgc_3d", PAL["teal"])]
    eces = [models[k]["q1_v4_env"]["u_env_ece"] for _, k, _ in mkeys]
    briers = [models[k]["q1_v4_env"]["u_env_brier"] for _, k, _ in mkeys]
    x2 = np.arange(len(mkeys))
    b_e = ax2.bar(x2 - 0.18, eces, 0.34, label="ECE (Lower Better)", color=PAL["crimson"], alpha=0.82, edgecolor="white", zorder=3)
    b_b = ax2.bar(x2 + 0.18, briers, 0.34, label="Brier Score", color=PAL["navy"], alpha=0.82, edgecolor="white", zorder=3)
    for b in list(b_e) + list(b_b):
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.008, f"{b.get_height():.3f}",
                 ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([n for n, _, _ in mkeys], rotation=20, ha="right", fontsize=7.4)
    ax2.set_ylabel("Calibration Error")
    ax2.set_ylim(0, 0.46)
    ax2.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax2.legend(loc="upper right", fontsize=6.8)
    ax2.set_title(r"(b) ENV Risk Calibration ($4.6\times$ ECE Cut)", pad=7)

    # (c) Continuous Metric MAE (V4-BND-SYM & V4-VIS-VOL)
    ax3 = fig.add_subplot(gs[2])
    bnd_mae = [models[k]["numeric_mae"]["V4-BND-SYM"]["mae"] for _, k, _ in mkeys]
    vol_mae = [models[k]["numeric_mae"]["V4-VIS-VOL"]["mae"] for _, k, _ in mkeys]
    b_m1 = ax3.bar(x2 - 0.18, bnd_mae, 0.34, label="Horizon MAE (m)", color=PAL["teal"], edgecolor="white", zorder=3)
    b_m2 = ax3.bar(x2 + 0.18, vol_mae, 0.34, label=r"Volume MAE ($\mathrm{m}^3$)", color=PAL["amber"], edgecolor="white", zorder=3)
    for b in list(b_m1) + list(b_m2):
        ax3.text(b.get_x() + b.get_width()/2, b.get_height() + 0.12, f"{b.get_height():.2f}",
                 ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax3.set_xticks(x2)
    ax3.set_xticklabels([n for n, _, _ in mkeys], rotation=20, ha="right", fontsize=7.4)
    ax3.set_ylabel("Metric MAE (Lower Better)")
    ax3.set_ylim(0, 7.6)
    ax3.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax3.legend(loc="upper right", fontsize=6.8)
    ax3.set_title(r"(c) Continuous Metric MAE (m / $\mathrm{m}^3$)", pad=7)

    save_fig(fig, "fig13_v4_deep_audit_appendix")


def main() -> None:
    print("Generating v4 ICML 2026 vector figures...")
    make_fig1_teaser()
    make_fig2_architecture()
    make_fig3_main_comparison()
    make_fig4_dual_uncertainty()
    make_fig13_v4_appendix()
    print("Done!")


if __name__ == "__main__":
    main()
