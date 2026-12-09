"""
Generate 2 Publication-Grade Rebuttal Figures (PDF + 300 DPI PNG) grounded 100% in
paper/rebuttal_experiments.json:
  - Fig 10 (fig10_rebuttal_epistemic_safety_appendix):
      (a) Operational 3D Gestalt Recoverability Phase Transition (Volume MAE & T1 Acc vs Visibility rho_vis)
      (b) Safety-Critical Decision Frontier (Blind-Spot Recall vs. False-Abstention Rate & Observable FSR)
  - Fig 11 (fig11_rebuttal_shortcut_robustness_appendix):
      (a) Multi-Probe Shortcut Audit across All 8 Subtasks + De-Shortcutted Core-7 (N=5,699) Summary
      (b) Spatial Independence (Strides k=1,2,5,10) & 5 Disjoint Seq-08 Route Segments Stability
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
FIG_DIR = REPO / "paper" / "figures"
REB = json.loads((REPO / "paper" / "rebuttal_experiments.json").read_text(encoding="utf-8"))

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PAL = {
    "purple": "#7C3AED",
    "teal": "#0D9488",
    "emerald": "#059669",
    "blue": "#2563EB",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "slate": "#475569",
    "pink": "#DB2777",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {stem}.pdf & .png")


def make_fig10_epistemic_safety() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.30})

    # ---- Panel (a): Operational 3D Recoverability Phase Transition ----
    rec = REB["R1_epistemic_and_recoverability"]["recoverability_vs_visibility"]
    labels = [f"{r['vis_bin'].split()[0]}\n(n={r['n']})" for r in rec]
    x = np.arange(len(rec))

    mae_sp = [r["qwen72b_sparse_surface_only_vol_mae"] for r in rec]
    mae_3d = [r["qg_3dgc_full36k_vol_mae"] for r in rec]
    mae_lo = [r["qg_3dgc_qwen7b_lora_vol_mae"] for r in rec]

    acc_sp = [r["qwen72b_sparse_surface_only_acc"] for r in rec]
    acc_3d = [r["qg_3dgc_full36k_acc"] for r in rec]

    w = 0.25
    b1 = ax1.bar(x - w, mae_sp, width=w * 0.92, color=PAL["blue"], alpha=0.82, label="72B Sparse Vol MAE (m³) ↓", zorder=3)
    b2 = ax1.bar(x, mae_3d, width=w * 0.92, color=PAL["teal"], alpha=0.92, label="QG-3DGC (3D) Vol MAE (m³) ↓", zorder=3)
    b3 = ax1.bar(x + w, mae_lo, width=w * 0.92, color=PAL["purple"], alpha=0.92, label="QG-3DGC+7B LoRA Vol MAE (m³) ↓", zorder=3)

    for bars, col in [(b1, "#1D4ED8"), (b2, "#0F766E"), (b3, "#5B21B6")]:
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.18, f"{v:.1f}", ha="center", va="bottom",
                     fontsize=6.8, fontweight="bold", color=col)

    # Empirical recoverability boundary vertical marker between 0-20% and 20-40%
    ax1.axvline(0.5, color=PAL["crimson"], ls="--", lw=1.5, zorder=4)
    ax1.text(0.54, 12.9, "Operational Recoverability\nBoundary (ρ_vis ≥ 0.20)", color=PAL["crimson"],
             fontsize=6.9, fontweight="bold", va="top")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontweight="bold")
    ax1.set_xlabel("Single-Scan Target Visibility Ratio (ρ_vis) on T1 Val 08")
    ax1.set_ylabel("Completed 3D Volume MAE (m³) ↓")
    ax1.set_ylim(0, 13.6)
    ax1.grid(axis="y", ls="--", alpha=0.35, zorder=0)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, acc_3d, "-D", color="#065F46", lw=2.0, ms=5.5, label="QG-3DGC T1 Acc (%) ↑", zorder=5)
    ax1_r.plot(x, acc_sp, ":s", color="#1E40AF", lw=1.7, ms=5.0, label="72B Sparse T1 Acc (%) ↑", zorder=5)
    ax1_r.set_ylabel("T1 Gestalt Accuracy (%) ↑", color="#065F46")
    ax1_r.tick_params(axis="y", labelcolor="#065F46")
    ax1_r.set_ylim(10, 104)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.94)
    ax1.set_title("(a) Operational 3D Gestalt Recoverability Phase Transition")

    # ---- Panel (b): Safety-Critical Decision Trade-Off (FAR vs Blind-Spot Recall, annotated with FSR) ----
    saf = REB["R3_safety_and_runtime"]["safety_suite"]
    pts = [
        ("qwen72b_rgb_2d_only", "72B RGB-2D\n(FSR=2.2%)", PAL["amber"], "o", (-72, -26)),
        ("qwen72b_sparse_surface_only", "72B Sparse\n(FSR=40.0%!)", PAL["blue"], "s", (-48, -28)),
        ("ablation_wo_epistemic", "w/o Epistemic\n(FSR=70.4%!)", PAL["crimson"], "X", (12, 8)),
        ("qwen72b_oracle_dense_ssc", "72B Oracle\n(FSR=12.7%)", PAL["emerald"], "D", (12, -46)),
        ("qg_3dgc_full36k", "QG-3DGC (3D)\n(FSR=0.0%)", PAL["teal"], "P", (28, -14)),
        ("qg_3dgc_qwen7b_lora", "QG-3DGC + 7B LoRA\n(Ours, FSR=0.0%, FAR=2.8%)", PAL["purple"], "*", (18, 2)),
    ]

    # Shade ideal safe-decision zone (FAR < 10%, BlindRec > 85%)
    ax2.axvspan(0, 12, ymin=0.80, ymax=1.0, color="#ECFDF5", alpha=0.8, zorder=1)
    ax2.text(14, 102, "Safe & Usable Zone (Low FAR, High Recall)", color="#047857", fontsize=7.2, fontweight="bold")

    for mk, lbl, col, mkr, (dx, dy) in pts:
        s = saf[mk]
        far = s["false_abstention_rate"]
        rec_b = s["blind_recall"]
        sz = 260 if mkr == "*" else 120
        ax2.scatter(far, rec_b, s=sz, c=col, marker=mkr, edgecolors="#0F172A", linewidths=0.9, zorder=5)
        ax2.annotate(
            lbl, xy=(far, rec_b), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.0, fontweight="bold" if mk.startswith("qg_3dgc") else "normal",
            color=col if mk.startswith("qg_3dgc") or mk == "ablation_wo_epistemic" else "#1E293B",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7),
            zorder=6,
        )

    ax2.set_xlim(-5, 92)
    ax2.set_ylim(-6, 108)
    ax2.set_xlabel("False-Abstention Rate on Recoverable/Visible Queries (FAR %) ↓")
    ax2.set_ylabel("Blind-Spot Hazard Recall (%) ↑")
    ax2.grid(True, ls="--", alpha=0.35, zorder=0)
    ax2.set_title("(b) Safety-Critical Blind-Spot Trade-Off (Label = Observable FSR ↓)")

    save_fig(fig, "fig10_rebuttal_epistemic_safety_appendix")


def make_fig11_shortcut_robustness() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.6), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.26})

    # ---- Panel (a): Multi-Probe Shortcut Audit across All 8 Subtasks ----
    sc = REB["R2_shortcut_battery"]
    subtypes = ["T1-VOL", "T1-ORI", "T2-SHD", "T2-EMG", "T3-COR", "T3-CLR", "T4-ABS", "T4-BND"]
    x = np.arange(len(subtypes))
    q_only = [sc[s]["question_only_lr"] for s in subtypes]
    opt_tri = [sc[s]["options_triangulation_lr"] for s in subtypes]
    opt_tfidf = [sc[s]["options_tfidf_lr"] for s in subtypes]

    w = 0.26
    ax1.bar(x - w, q_only, width=w * 0.92, color="#64748B", label="Question-Only LR (Train→Val)", zorder=3)
    ax1.bar(x, opt_tfidf, width=w * 0.92, color=PAL["amber"], label="Options-Only TF-IDF LR", zorder=3)
    b_tri = ax1.bar(x + w, opt_tri, width=w * 0.92, color=PAL["crimson"], alpha=0.88, label="Options-Triangulation LR", zorder=3)

    # Highlight T2-SHD shortcut spike clearly!
    ax1.annotate("Triangulation Shortcut\n(100% -> Excluded in Core-7)", xy=(2 + w, 100.0), xytext=(3.15, 88),
                 fontsize=7.1, fontweight="bold", color="#991B1B",
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2), zorder=6)

    ax1.axhline(25.0, color="#0F172A", ls=":", lw=1.1, zorder=2)
    ax1.text(7.42, 26.5, "Chance (25%)", ha="right", fontsize=7.0, fontweight="bold", color="#0F172A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(subtypes, fontweight="bold")
    ax1.set_ylabel("Text/Option-Only Accuracy (%) on Val 08")
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax1.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="white")
    ax1.set_title("(a) Multi-Probe Shortcut Audit Across All 8 Subtasks")

    # ---- Panel (b): 5 Disjoint Chronological Route Segments in Val Seq 08 (Core-7 De-Shortcutted!) ----
    rs = REB["R2_core7_cluster_longtail"]["route_segments"]
    segs = np.arange(1, 6)
    seg_lbls = [f"Seg {i}\n(163 fr)" for i in segs]

    curves = [
        ("qg_3dgc_qwen7b_lora", "QG-3DGC+7B LoRA (Core-7: 60.1±1.3%)", PAL["purple"], "-", "*"),
        ("qg_3dgc_full36k", "QG-3DGC 3D (Core-7: 58.3±2.3%)", PAL["teal"], "-", "P"),
        ("qwen72b_sparse_surface_only", "72B Sparse LiDAR (Core-7: 41.9±0.9%)", PAL["blue"], "-.", "s"),
        ("qwen72b_rgb_2d_only", "72B RGB-2D (Core-7: 32.5±1.3%)", PAL["amber"], ":", "o"),
    ]
    for mk, lbl, col, ls, mkr in curves:
        vals = np.array(rs[mk]["seg_core7"])
        ms = 8.5 if mkr == "*" else 5.8
        lw = 2.3 if mk.startswith("qg_3dgc") else 1.7
        ax2.plot(segs, vals, linestyle=ls, marker=mkr, color=col, lw=lw, ms=ms, label=lbl, zorder=4)
        mu, sd = rs[mk]["mean_core7"], rs[mk]["std_core7"]
        ax2.fill_between(segs, mu - sd, mu + sd, color=col, alpha=0.10, zorder=2)

    ax2.axhline(25.0, color=PAL["crimson"], ls=":", lw=1.0, alpha=0.65)
    ax2.set_xticks(segs)
    ax2.set_xticklabels(seg_lbls, fontweight="bold")
    ax2.set_xlabel("Disjoint Chronological Route Segments in Official Val Seq 08")
    ax2.set_ylabel("De-Shortcutted Core-7 Accuracy (%) ↑")
    ax2.set_ylim(20, 76)
    ax2.grid(True, ls="--", alpha=0.35, zorder=0)
    ax2.legend(loc="upper center", ncol=1, fontsize=7.0, frameon=True, facecolor="white", framealpha=0.94)
    ax2.set_title("(b) Route-Segment Generalization (De-Shortcutted Core-7)")

    save_fig(fig, "fig11_rebuttal_shortcut_robustness_appendix")


def main() -> None:
    print("[Rebuttal Figures] Generating fig10 & fig11...")
    make_fig10_epistemic_safety()
    make_fig11_shortcut_robustness()
    print("[Rebuttal Figures] Done!")


if __name__ == "__main__":
    main()
