"""
Generate Figure 12 (fig12_three_questions_audit_appendix.pdf & .png):
3-Panel Publication-Grade Diagnostic Chart directly grounded in paper/three_questions_audit.json:
  (a) Q1: Deconfounding Global/50-75% AUROC vs. Within-T4-ABS (AUROC & 3-Way Macro F1)
  (b) Q2: Exact Additive Point Attribution of LoRA's 60.13% Core-7 + Strict-Clean-5 / Zero-GT-2 Comparison
  (c) Q3: 2x2 Double-Dissociation Between Environmental Uncertainty (U_env) & Model Predictive Uncertainty (U_model)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
FIG_DIR = REPO / "paper" / "figures"
AUD = json.loads((REPO / "paper" / "three_questions_audit.json").read_text(encoding="utf-8"))

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "axes.labelweight": "bold",
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PAL = {
    "purple": "#7C3AED",
    "teal": "#0D9488",
    "blue": "#2563EB",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "slate": "#64748B",
    "emerald": "#059669",
    "pink": "#DB2777",
}


def make_fig12() -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.55), gridspec_kw={"width_ratios": [1.05, 1.12, 1.08], "wspace": 0.28})

    # ---- Panel (a): Q1 Deconfounding Audit (Within T4-ABS vs Confounded Probes) ----
    q1 = AUD["Q1_deconfounded_epistemic"]
    t4m = q1["within_t4abs"]["models"]
    bars_lbl = ["Subtype\nOnly\n(Global)", "Coord\nOnly\n(T4-ABS)", "72B\nRGB-2D", "72B\nSparse", "QG-3DGC\n(3D)", "QG-3DGC+\nLoRA"]
    au_vals = [
        q1["confounder_audit"]["task_subtype_only_global_auroc"],
        q1["within_t4abs"]["coord_only_blind_auroc"],
        t4m["qwen72b_rgb_2d_only"]["t4abs_blind_auroc"],
        t4m["qwen72b_sparse_surface_only"]["t4abs_blind_auroc"],
        t4m["qg_3dgc_full36k"]["t4abs_blind_auroc"],
        t4m["qg_3dgc_qwen7b_lora"]["t4abs_blind_auroc"],
    ]
    f1_vals = [
        0.0,
        0.0,
        t4m["qwen72b_rgb_2d_only"]["t4abs_3way_macro_f1"],
        t4m["qwen72b_sparse_surface_only"]["t4abs_3way_macro_f1"],
        t4m["qg_3dgc_full36k"]["t4abs_3way_macro_f1"],
        t4m["qg_3dgc_qwen7b_lora"]["t4abs_3way_macro_f1"],
    ]
    x = np.arange(len(bars_lbl))
    w = 0.36
    b_au = ax1.bar(x - w / 2, au_vals, width=w, color=[PAL["crimson"], PAL["amber"], PAL["slate"], PAL["blue"], PAL["teal"], PAL["purple"]], edgecolor="white", label="Blind-Spot AUROC (%)", zorder=3)
    b_f1 = ax1.bar(x[2:] + w / 2, f1_vals[2:], width=w, color="#10B981", alpha=0.82, hatch="//", edgecolor="white", label="T4-ABS 3-Way Macro F1 (%)", zorder=3)

    for b, v in zip(b_au, au_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    for b, v in zip(b_f1, f1_vals[2:]):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#047857")

    ax1.axvline(1.5, color="#94A3B8", ls="--", lw=1.1)
    ax1.text(0.5, 108, "Confounders", ha="center", fontsize=6.9, fontweight="bold", color=PAL["crimson"])
    ax1.text(3.5, 108, "Deconfounded T4-ABS (n=815)", ha="center", fontsize=6.9, fontweight="bold", color="#0F172A")
    ax1.axhline(50.0, color="#DC2626", ls=":", lw=0.9, alpha=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(bars_lbl, fontsize=6.8, fontweight="bold")
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 128)
    ax1.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax1.legend(loc="upper center", ncol=2, fontsize=6.2, frameon=True, facecolor="white")
    ax1.set_title("(a) Q1: Confounders vs. Within-T4-ABS")

    # ---- Panel (b): Q2 Deconfounded Benchmark Tiers (Core-7 vs Strict-Clean-5 vs Zero-GT-Clean-2) ----
    q2 = AUD["Q2_gt_anchors_and_numeric_audit"]["core7_exact_decomposition"]
    m_list = [
        ("qwen72b_rgb_2d_only", "72B RGB", PAL["amber"]),
        ("qwen72b_sparse_surface_only", "72B Sparse", PAL["blue"]),
        ("ablation_wo_gestalt", "w/o Gestalt", PAL["slate"]),
        ("qg_3dgc_full36k", "QG-3DGC 3D", PAL["teal"]),
        ("qg_3dgc_qwen7b_lora", "7B LoRA", PAL["purple"]),
    ]
    tiers = [
        ("Core-7 (N=5699, excl T2-SHD)", "Core-7\n(N=5,699)"),
        ("Strict-Clean-5 (N=4069, excl T2-SHD,T3-CLR,T4-BND)", "Strict-Clean-5\n(No Num-Spacing)"),
        ("Zero-GT-Anchor-Clean-2 (N=1630: T2-EMG,T3-COR)", "Zero-GT-2\n(T2-EMG, T3-COR)"),
    ]
    x2 = np.arange(len(tiers))
    w2 = 0.155
    for idx, (mk, lbl, col) in enumerate(m_list):
        vals = [q2[mk][tk] for tk, _ in tiers]
        off = (idx - (len(m_list) - 1) / 2.0) * w2
        bars = ax2.bar(x2 + off, vals, width=w2 * 0.90, color=col, label=lbl, edgecolor="white", zorder=3)
        if mk in {"ablation_wo_gestalt", "qg_3dgc_full36k", "qg_3dgc_qwen7b_lora"}:
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom",
                         fontsize=6.2, fontweight="bold", color=col, rotation=90)

    ax2.axhline(25.0, color=PAL["crimson"], ls=":", lw=1.0, alpha=0.65)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([tl for _, tl in tiers], fontsize=7.2, fontweight="bold")
    ax2.set_ylabel("Accuracy (%) ↑")
    ax2.set_ylim(0, 78)
    ax2.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax2.legend(loc="upper right", ncol=2, fontsize=6.5, frameon=True, facecolor="white")
    ax2.set_title("(b) Q2: Strict Deconfounded Subset Tiers")

    # ---- Panel (c): Q3 2x2 Double-Dissociation (T4-ABS Blind AUROC vs Strict-Clean-5 Error AUROC) ----
    dd = AUD["Q3_dual_uncertainty_dissociation"]["double_dissociation_matrix"]
    sigs = [
        ("U_env (LoRA Epistemic Head)", "U_env (LoRA)\nAURC=60.6%", PAL["teal"], "D", (-48, 12)),
        ("U_env (Pure-3D Epistemic Head)", "U_env (3D)\nAURC=58.6%", "#06B6D4", "s", (10, -14)),
        ("U_model (5-Model 3D Ensemble Entropy)", "U_model (5-Ens)\nAURC=43.2%, ρ=-0.13", PAL["blue"], "o", (8, -22)),
        ("U_model (6-Model Ensemble Entropy)", "U_model (6-Ens)\nAURC=39.4%", PAL["purple"], "^", (10, -2)),
        ("U_model (Frame-OOF Predictive Error Head -> LoRA)", "U_model (OOF Head)\nAURC=38.6%, R@60=38.8%", PAL["pink"], "*", (10, 4)),
    ]
    for sk, lbl, col, mkr, (dx, dy) in sigs:
        v = dd[sk]
        x_env = v["t4abs_blind_auroc"]
        y_err = v["lora_err_auroc_sc5"]
        sz = 220 if mkr == "*" else 110
        ax3.scatter(x_env, y_err, s=sz, c=col, marker=mkr, edgecolors="#0F172A", linewidths=0.9, zorder=5)
        ax3.annotate(lbl, xy=(x_env, y_err), xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.5, fontweight="bold" if sk.startswith("U_env (LoRA") or "OOF" in sk or "5-Model" in sk else "normal",
                     color=col, arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7), zorder=6)

    ax3.axvline(50.0, color="#94A3B8", ls=":", lw=1.0)
    ax3.axhline(50.0, color="#94A3B8", ls=":", lw=1.0)
    ax3.text(14, 75.5, "Model Predictive Uncertainty\n(High Error AUROC, Low AURC)", fontsize=6.5, fontweight="bold", color=PAL["pink"])
    ax3.text(54, 31.5, "Env. Blind-Spot\n(High T4-ABS AUROC)", fontsize=6.5, fontweight="bold", color=PAL["teal"])
    ax3.set_xlim(10, 92)
    ax3.set_ylim(29, 80)
    ax3.set_xlabel("Env. Blind-Spot AUROC (Within T4-ABS %) ↑")
    ax3.set_ylabel("Own MCQ Error AUROC (LoRA, SC-5 %) ↑")
    ax3.grid(True, ls="--", alpha=0.35, zorder=0)
    ax3.set_title("(c) Q3: 2×2 Double-Dissociation (U_env vs U_model)")

    fig.savefig(FIG_DIR / "fig12_three_questions_audit_appendix.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "fig12_three_questions_audit_appendix.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved fig12_three_questions_audit_appendix.pdf & .png")


if __name__ == "__main__":
    make_fig12()
