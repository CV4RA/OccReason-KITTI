"""
Regenerate all OccReason-KITTI ICML 2027 figures cleanly in high-resolution vector PDF:
  - Subfigure titles (a), (b), (c), (d) placed centered BELOW each panel
  - Exact original filenames preserved in paper_icml2027/figures/ (Figure1.pdf, figure2.pdf..figure13.pdf)
  - Global Times New Roman + STIX math fonts (pdf.fonttype=42, zero DejaVu fallback)
  - Large, high-legibility publication typography at 600 DPI
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from matplotlib.patches import FancyBboxPatch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "paper_icml2027" / "figures"
ORIG_DIR = REPO / "scratch" / "orig_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

V4_AUDIT = json.loads((REPO / "results" / "v4_clean" / "v4_complete_audit.json").read_text(encoding="utf-8"))
V4_GATE = json.loads((REPO / "results" / "v4_clean" / "v4_deconfounding_gate.json").read_text(encoding="utf-8"))
MOCK_AUD = json.loads((REPO / "results" / "v4_clean" / "icml_mock_review_audits.json").read_text(encoding="utf-8"))
AUDITS = json.loads((REPO / "paper" / "computed_audits.json").read_text(encoding="utf-8"))
REB = json.loads((REPO / "paper" / "rebuttal_experiments.json").read_text(encoding="utf-8"))
THREE_Q = json.loads((REPO / "paper" / "three_questions_audit.json").read_text(encoding="utf-8"))

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman"],
    "mathtext.fontset": "stix",
    "font.size": 12.0,
    "axes.titlesize": 13.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 12.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 11.0,
    "ytick.labelsize": 11.0,
    "legend.fontsize": 10.0,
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


def save_pdf(fig: plt.Figure, filename: str, pad: float = 0.06) -> None:
    out_path = OUT_DIR / filename
    fig.savefig(out_path, bbox_inches="tight", pad_inches=pad, dpi=600)
    plt.close(fig)
    print(f"  Saved {filename} -> {out_path.stat().st_size:,} bytes")


def add_bottom_title(ax: plt.Axes, title: str, y: float = -0.22, fontsize: float = 13.2) -> None:
    ax.text(
        0.5, y, title,
        transform=ax.transAxes,
        ha="center", va="top",
        fontsize=fontsize, fontweight="bold", color="#0F172A",
    )


def _box(ax, x, y, w, h, fc, ec, lw=1.3, r=0.14, alpha=1.0, zorder=3, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.03,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(p)
    return p


# ==============================================================================
# Figure1.pdf (Lossless crop of top red/blue banners + crisp bottom TNR titles)
# ==============================================================================
def make_figure1() -> None:
    src_pdf = ORIG_DIR / "Figure1.pdf"
    if not src_pdf.exists():
        src_pdf = OUT_DIR / "Figure1.pdf"
    doc = pymupdf.open(str(src_pdf))
    xref = doc[0].get_images(full=True)[0][0]
    im = Image.open(io.BytesIO(doc.extract_image(xref)["image"])).convert("RGB")
    arr = np.array(im)

    # Crop out the top banner area (y=0..85) while keeping crisp outer framing
    cropped = arr[85:937, :, :].copy()
    h_c, w_c, _ = cropped.shape

    fig = plt.figure(figsize=(11.2, 6.2))
    ax = fig.add_axes([0.01, 0.09, 0.98, 0.89])
    ax.imshow(cropped, interpolation="none")
    ax.set_xlim(0, w_c - 1)
    ax.set_ylim(h_c - 1, 0)
    ax.axis("off")

    # Add subtle rounded/clean top border bars closing left red and right blue frames
    ax.plot([9, 829], [2.5, 2.5], color="#C93338", lw=2.2, solid_capstyle="round", zorder=5)
    ax.plot([846, 1662], [2.5, 2.5], color="#1F56C2", lw=2.2, solid_capstyle="round", zorder=5)

    # Bottom-centered Times New Roman bold titles directly below each panel
    ax.text(
        419 / w_c, -0.025,
        "(a) Existing Surface-Only Paradigm: Blind-Spot Fallacy",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=14.0, fontweight="bold", color="#991B1B",
    )
    ax.text(
        1254 / w_c, -0.025,
        "(b) Our Insight: Tri-Partition + Dual-Head QG-3DGC",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=14.0, fontweight="bold", color="#1E3A8A",
    )
    save_pdf(fig, "Figure1.pdf", pad=0.04)


# ==============================================================================
# figure3.pdf
# ==============================================================================
def make_figure3() -> None:
    models = V4_AUDIT["models"]
    rules = V4_AUDIT["deterministic_geom_rules_on_v4_env"]

    fig = plt.figure(figsize=(12.2, 4.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.38)

    # Panel (a)
    ax1 = fig.add_subplot(gs[0])
    sts = ["V4-VIS-VOL", "V4-VIS-ORI", "V4-CLR-SYM", "V4-BND-SYM", "V4-COR", "V4-ENV", "All-6"]
    st_lbls = [
        "VIS-VOL\n(Zero-GT)", "VIS-ORI\n(Zero-GT)", "CLR-SYM\n(Metric)",
        "BND-SYM\n(Horizon)", "COR\n(Ground)", "ENV\n(Matched)", "All-6\nOverall",
    ]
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
                    ax1.text(
                        b.get_x() + b.get_width() / 2, b.get_height() + 1.1,
                        f"{b.get_height():.1f}", ha="center", va="bottom",
                        fontsize=8.6, fontweight="bold", color=col, rotation=90,
                    )

    ax1.axhline(25.0, color="#DC2626", ls="--", lw=1.2, alpha=0.85, zorder=2)
    ax1.text(
        2.85, 26.8, "Chance (25%)", color="#DC2626", fontsize=9.2, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88), zorder=5,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(st_lbls, fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("4-Way Accuracy (%)", fontsize=12.5)
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, ncol=2, fontsize=8.8)
    add_bottom_title(ax1, r"(a) Deconfounded OccReason-Clean Accuracy ($N=4{,}716$)", y=-0.19, fontsize=12.8)

    # Panel (b)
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
             error_kw={"elinewidth": 1.1, "ecolor": "#1E293B", "capsize": 2.2}, label="ENV AUROC (95% CI)", zorder=3)
    ax2.barh(y + 0.18, concs, height=0.30, color=cols, alpha=0.45, hatch="//", edgecolor=cols,
             label="9,343 Matched-Coord Pairs", zorder=3)

    ax2.axvline(50.0, color="#DC2626", ls="--", lw=1.1, zorder=2)
    ax2.axvline(rules["full10"]["auroc"], color="#D97706", ls=":", lw=1.3, zorder=2)
    for i, r in enumerate(rows):
        ax2.text(max(r[3], r[4]) + 1.0, i, f"{r[1]:.1f}% / {r[4]:.1f}%",
                 va="center", ha="left", fontsize=9.0, fontweight="bold", color="#0F172A")

    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("Score (%) — AUROC / Matched-Pair", fontsize=11.8)
    ax2.set_xlim(38, 102)
    ax2.grid(axis="x", linestyle=":", alpha=0.45, zorder=1)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.5)
    add_bottom_title(ax2, r"(b) Non-Rule ENV Proof vs. Geom. Rules ($p < 5\times 10^{-4}$)", y=-0.19, fontsize=12.8)

    save_pdf(fig, "figure3.pdf")


# ==============================================================================
# figure4.pdf
# ==============================================================================
def make_figure4() -> None:
    m3d = V4_AUDIT["models"]["sft_qg3dgc_3d"]
    mlora = V4_AUDIT["models"]["sft_qg3dgc_lora"]
    mrgb = V4_AUDIT["models"]["sft_rgb_only_lora"]

    fig = plt.figure(figsize=(12.6, 4.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.05], wspace=0.32)

    groups = ["QG-3DGC\n(Pure 3D)", "QG-3DGC\n+ 7B LoRA", "RGB-Only\n7B LoRA"]
    ms = [m3d, mlora, mrgb]

    # Panel (a)
    ax1 = fig.add_subplot(gs[0])
    uenv_on_env = [m["q1_v4_env"]["u_env_vs_y_env"]["auroc"] for m in ms]
    umod_on_env = [m["q1_v4_env"]["u_model_vs_y_env"]["auroc"] for m in ms]
    uenv_on_err = [m["q3_double_dissociation"]["u_env_vs_err_all6"]["auroc"] for m in ms]
    umod_on_err = [m["q3_double_dissociation"]["u_model_vs_err_all6"]["auroc"] for m in ms]

    xg = np.arange(len(groups))
    w = 0.19
    b1 = ax1.bar(xg - 1.5*w, uenv_on_env, w, label=r"$U_{\mathrm{env}} \rightarrow$ ENV", color=PAL["purple"], edgecolor="white", zorder=3)
    b2 = ax1.bar(xg - 0.5*w, umod_on_env, w, label=r"$U_{\mathrm{model}} \rightarrow$ ENV", color="#C4B5FD", edgecolor="white", zorder=3)
    b3 = ax1.bar(xg + 0.5*w, umod_on_err, w, label=r"$U_{\mathrm{model}} \rightarrow$ Err", color=PAL["amber"], edgecolor="white", zorder=3)
    b4 = ax1.bar(xg + 1.5*w, uenv_on_err, w, label=r"$U_{\mathrm{env}} \rightarrow$ Err", color="#FDE68A", edgecolor="white", zorder=3)
    for bars in [b1, b2, b3, b4]:
        for b in bars:
            ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.9, f"{b.get_height():.1f}",
                     ha="center", va="bottom", fontsize=8.8, fontweight="bold", rotation=90)
    ax1.axhline(50.0, color="#DC2626", ls="--", lw=1.1, zorder=2)
    ax1.set_xticks(xg)
    ax1.set_xticklabels(groups, fontsize=10.2, fontweight="bold")
    ax1.set_ylabel("AUROC (%)", fontsize=12.5)
    ax1.set_ylim(38, 93)
    ax1.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.6, frameon=True, facecolor="white")
    add_bottom_title(ax1, r"(a) Native $2\times 2$ Double-Dissociation", y=-0.20, fontsize=12.6)

    # Panel (b)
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
            ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 0.9, f"{b.get_height():.1f}",
                     ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups, fontsize=10.2, fontweight="bold")
    ax2.set_ylabel("Risk-Coverage AURC (%) (Lower Better)", fontsize=11.8)
    ax2.set_ylim(0, 69)
    ax2.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax2.legend(loc="upper right", fontsize=9.0, frameon=True, facecolor="white")
    add_bottom_title(ax2, "(b) Selective Risk-Coverage AURC", y=-0.20, fontsize=12.6)

    # Panel (c)
    ax3 = fig.add_subplot(gs[2])
    q = MOCK_AUD["models"]["Dual-Head QG-3DGC (Pure 3D)"]["quad_env682_only"]
    mat_acc = np.array([[q["L/L"]["acc_pct"], q["H/L"]["acc_pct"]], [q["L/H"]["acc_pct"], q["H/H"]["acc_pct"]]])
    mat_occ = np.array([[q["L/L"]["pos_rate_pct"], q["H/L"]["pos_rate_pct"]], [q["L/H"]["pos_rate_pct"], q["H/H"]["pos_rate_pct"]]])
    mat_n = np.array([[q["L/L"]["n"], q["H/L"]["n"]], [q["L/H"]["n"], q["H/H"]["n"]]])
    ax3.imshow(mat_occ, cmap="RdYlGn_r", vmin=20, vmax=80, aspect="auto")
    for r in range(2):
        for c in range(2):
            txt_c = "#0F172A" if 32 < mat_occ[r, c] < 65 else "white"
            ax3.text(c, r, f"Acc: {mat_acc[r,c]:.1f}%\nOcc: {mat_occ[r,c]:.1f}%\n($n={mat_n[r,c]:,}$)",
                     ha="center", va="center", fontsize=10.5, fontweight="bold", color=txt_c)
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels([r"Low $U_{\mathrm{env}}$" + "\n(Low Risk)", r"High $U_{\mathrm{env}}$" + "\n(High Risk)"], fontsize=10.2, fontweight="bold")
    ax3.set_yticks([0, 1])
    ax3.set_yticklabels([r"Low $U_{\mathrm{model}}$" + "\n(Confident)", r"High $U_{\mathrm{model}}$" + "\n(Uncertain)"], fontsize=10.0, fontweight="bold")
    add_bottom_title(ax3, r"(c) ENV-Only 4-Quad (3D, $n=682$)", y=-0.20, fontsize=12.6)

    save_pdf(fig, "figure4.pdf")


# ==============================================================================
# figure5.pdf
# ==============================================================================
def make_figure5() -> None:
    models = V4_AUDIT["models"]
    gate = V4_GATE["text_shortcut_gate"]

    fig = plt.figure(figsize=(12.6, 4.4))
    gs = fig.add_gridspec(1, 3, wspace=0.30)

    # (a)
    ax1 = fig.add_subplot(gs[0])
    sts = ["V4-VIS-VOL", "V4-VIS-ORI", "V4-CLR-SYM", "V4-BND-SYM", "V4-COR", "V4-ENV"]
    q_only = [gate[s]["q_only_lr"] for s in sts]
    o_only = [gate[s]["opt_only_lr"] for s in sts]
    x = np.arange(len(sts))
    ax1.bar(x - 0.18, q_only, 0.34, label="Question-Only LR", color=PAL["cyan"], edgecolor="white", zorder=3)
    ax1.bar(x + 0.18, o_only, 0.34, label="Options-Only LR", color=PAL["navy"], edgecolor="white", zorder=3)
    ax1.axhline(25.0, color="#DC2626", ls="--", lw=1.2, zorder=4)
    ax1.set_xticks(x)
    ax1.set_xticklabels([s.replace("V4-", "") for s in sts], rotation=24, ha="right", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("Probe Accuracy (%)", fontsize=12.5)
    ax1.set_ylim(0, 44)
    ax1.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax1.legend(loc="upper right", fontsize=9.2, frameon=True, facecolor="white")
    add_bottom_title(ax1, r"(a) Zero-Shortcut Probe Gate (All $\approx 25\%$)", y=-0.26, fontsize=12.4)

    # (b)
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
                 ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([n for n, _, _ in mkeys], rotation=18, ha="right", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Calibration Error", fontsize=12.5)
    ax2.set_ylim(0, 0.49)
    ax2.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax2.legend(loc="upper right", fontsize=9.2, frameon=True, facecolor="white")
    add_bottom_title(ax2, r"(b) ENV Risk Calibration ($4.6\times$ ECE Cut)", y=-0.26, fontsize=12.4)

    # (c)
    ax3 = fig.add_subplot(gs[2])
    bnd_mae = [models[k]["numeric_mae"]["V4-BND-SYM"]["mae"] for _, k, _ in mkeys]
    vol_mae = [models[k]["numeric_mae"]["V4-VIS-VOL"]["mae"] for _, k, _ in mkeys]
    b_m1 = ax3.bar(x2 - 0.18, bnd_mae, 0.34, label="Horizon MAE (m)", color=PAL["teal"], edgecolor="white", zorder=3)
    b_m2 = ax3.bar(x2 + 0.18, vol_mae, 0.34, label=r"Volume MAE ($\mathrm{m}^3$)", color=PAL["amber"], edgecolor="white", zorder=3)
    for b in list(b_m1) + list(b_m2):
        ax3.text(b.get_x() + b.get_width()/2, b.get_height() + 0.14, f"{b.get_height():.2f}",
                 ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax3.set_xticks(x2)
    ax3.set_xticklabels([n for n, _, _ in mkeys], rotation=18, ha="right", fontsize=9.8, fontweight="bold")
    ax3.set_ylabel("Metric MAE (Lower Better)", fontsize=12.5)
    ax3.set_ylim(0, 8.2)
    ax3.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax3.legend(loc="upper right", fontsize=9.2, frameon=True, facecolor="white")
    add_bottom_title(ax3, r"(c) Continuous Metric MAE (m / $\mathrm{m}^3$)", y=-0.26, fontsize=12.4)

    save_pdf(fig, "figure5.pdf")


# ==============================================================================
# figure6.pdf (Dataset Anatomy 2x2)
# ==============================================================================
def make_figure6() -> None:
    an = AUDITS["dataset_anatomy"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8), gridspec_kw={"wspace": 0.25, "hspace": 0.46})

    # (a)
    ax = axes[0, 0]
    seqs = sorted(an["by_sequence"].keys())
    cnts = [an["by_sequence"][s] for s in seqs]
    cols = [PAL["crimson"] if s == "08" else PAL["blue"] for s in seqs]
    bars = ax.bar(seqs, cnts, color=cols, edgecolor="white", zorder=3)
    for b, c in zip(bars, cnts):
        ax.text(b.get_x() + b.get_width() / 2, c + 120, f"{c}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax.set_xlabel("SemanticKITTI Sequence ID", fontsize=12.0)
    ax.set_ylabel("Physics-Verified QA Pairs", fontsize=12.0)
    ax.set_ylim(0, 8600)
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    add_bottom_title(ax, "(a) Samples per SemanticKITTI Sequence (Total 36,134; Red = Val 08)", y=-0.24, fontsize=12.4)

    # (b)
    ax = axes[0, 1]
    he = np.array(an["hist_occlusion"]["edges"])
    hc = np.array(an["hist_occlusion"]["counts"])
    centers = 0.5 * (he[:-1] + he[1:]) * 100
    ax.bar(centers, hc, width=4.2, color=PAL["purple"], edgecolor="white", alpha=0.88, zorder=3)
    st_o = an["stats_occlusion_ratio"]
    ax.axvline(st_o["mean"] * 100, color="#DC2626", ls="--", lw=1.6)
    ax.text(st_o["mean"] * 100 - 2.5, max(hc) * 0.88, f"Mean: {st_o['mean']*100:.1f}%\nMedian: {st_o['p50']*100:.1f}%",
            ha="right", fontsize=10.5, fontweight="bold", color="#991B1B")
    ax.set_xlabel("Physical Voxel Occlusion Ratio (%)", fontsize=12.0)
    ax.set_ylabel("Sample Count", fontsize=12.0)
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    add_bottom_title(ax, r"(b) Target 3D Voxel Occlusion Ratio ($1 - \rho_{\mathrm{vis}}$)", y=-0.24, fontsize=12.4)

    # (c)
    ax = axes[1, 0]
    he = np.array(an["hist_shadow_vol"]["edges"])
    hc = np.array(an["hist_shadow_vol"]["counts"])
    centers = 0.5 * (he[:-1] + he[1:])
    ax.bar(centers, hc, width=42.0, color=PAL["amber"], edgecolor="white", alpha=0.9, zorder=3)
    st_s = an["stats_shadow_vol_m3"]
    ax.axvline(st_s["p50"], color=PAL["navy"], ls="--", lw=1.6)
    ax.text(st_s["p50"] + 35, max(hc) * 0.82,
            f"Median: {st_s['p50']:.1f} $\\mathrm{{m}}^3$\nMean: {st_s['mean']:.1f} $\\mathrm{{m}}^3$",
            fontsize=10.5, fontweight="bold", color=PAL["navy"])
    ax.set_xlabel(r"Occluded Shadow Cone Volume ($\mathrm{m}^3$, clipped at 1100)", fontsize=12.0)
    ax.set_xlim(0, 1140)
    ax.set_ylabel("Sample Count", fontsize=12.0)
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    add_bottom_title(ax, r"(c) Ray-Cast 3D Shadow Cone Volume ($\mathrm{m}^3$)", y=-0.24, fontsize=12.4)

    # (d)
    ax = axes[1, 1]
    he = np.array(an["hist_clearance"]["edges"])
    hc = np.array(an["hist_clearance"]["counts"])
    centers = 0.5 * (he[:-1] + he[1:])
    ax.bar(centers, hc, width=0.42, color=PAL["teal"], edgecolor="white", alpha=0.9, zorder=3)
    st_c = an["stats_clearance_m"]
    ax.axvline(st_c["mean"], color="#DC2626", ls="--", lw=1.6)
    ax.text(st_c["mean"] + 0.35, max(hc) * 0.82,
            f"Mean: {st_c['mean']:.2f} m\nIQR: [{st_c['p25']:.2f}, {st_c['p75']:.2f}] m",
            fontsize=10.5, fontweight="bold", color="#991B1B")
    ax.set_xlabel("Minimum Collision-Free Lateral Clearance (m)", fontsize=12.0)
    ax.set_ylabel("Sample Count", fontsize=12.0)
    ax.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    add_bottom_title(ax, r"(d) Traversable Corridor Clearance Width $w_{\min}$ (m)", y=-0.24, fontsize=12.4)

    save_pdf(fig, "figure6.pdf")


# ==============================================================================
# figure7.pdf (Single-panel 12x8 Accuracy Heatmap)
# ==============================================================================
def make_figure7() -> None:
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

    fig, ax = plt.subplots(figsize=(11.2, 6.4))
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=10, vmax=100)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(r"Subtask Accuracy (%) on Official Val Seq 08 ($N=6{,}514$)", fontsize=12.0, fontweight="bold")
    cbar.ax.tick_params(labelsize=11.0)

    ax.set_xticks(np.arange(len(subtypes)))
    ax.set_xticklabels(subtypes, fontweight="bold", fontsize=11.2)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([lbl for _, lbl in rows], fontweight="bold", fontsize=11.2)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_c = "white" if v >= 58 else "#0F172A"
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", color=txt_c,
                    fontsize=11.0, fontweight="bold" if i in {8, 9} else "normal")

    ax.add_patch(patches.Rectangle((-0.5, 7.5), 8.0, 2.0, fill=False, ec="#DC2626", lw=2.4, zorder=5))
    add_bottom_title(
        ax,
        r"Fine-Grained Per-Subtask Accuracy Matrix Across All 12 Methods (Val Seq 08, $N=6{,}514$)",
        y=-0.09, fontsize=13.2,
    )
    save_pdf(fig, "figure7.pdf")


# ==============================================================================
# figure8.pdf (Single-panel Occlusion-Stratified Curves)
# ==============================================================================
def make_figure8() -> None:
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

    fig, ax = plt.subplots(figsize=(10.2, 5.5))
    for k, lbl, col, ls, mk in curves:
        vals = AUDITS["occ_stratified"][k]
        lw = 2.6 if k.startswith("qg_3dgc") else 1.8
        ms = 9.5 if mk == "*" else 6.8
        ax.plot(x, vals, linestyle=ls, marker=mk, color=col, lw=lw, ms=ms, label=lbl, zorder=4)
        if k in {"qg_3dgc_qwen7b_lora", "qwen72b_sparse_surface_only", "qwen72b_rgb_2d_only"}:
            for xi, v in zip(x, vals):
                if k == "qg_3dgc_qwen7b_lora":
                    dy = -8.0 if xi in {3, 4} else (3.3 if xi != 0 else 3.5)
                elif k == "qwen72b_sparse_surface_only":
                    dy = -7.8 if xi in {1, 3, 4} else 3.5
                else:
                    dy = 3.5 if xi in {2, 4} else (-6.8 if xi != 3 else 3.3)
                ax.text(xi, v + dy, f"{v:.1f}", ha="center", fontsize=9.8, fontweight="bold", color=col,
                        bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.72), zorder=6)

    ax.axhline(25.0, color="#DC2626", ls=":", lw=1.2, alpha=0.65)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontweight="bold", fontsize=11.0)
    ax.set_xlabel(r"Physical Voxel Occlusion Regime ($1 - \rho_{\mathrm{vis}}$) on Official Val Seq 08", fontsize=12.5)
    ax.set_ylabel("Accuracy (%)", fontsize=12.5)
    ax.set_ylim(0, 108)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.19), ncol=2, frameon=True, facecolor="white", fontsize=9.8)
    add_bottom_title(
        ax,
        r"Accuracy Stratification Across Physical Occlusion Severity ($N=6{,}514$)",
        y=-0.20, fontsize=13.2,
    )
    save_pdf(fig, "figure8.pdf")


# ==============================================================================
# figure9.pdf (ROC & ECE)
# ==============================================================================
def make_figure9() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.44})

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
        lw = 2.6 if k.startswith("qg_3dgc") else 1.8
        ax1.plot(rd["fpr"], rd["tpr"], linestyle=ls, color=col, lw=lw, label=f"{lbl} (AUROC={rd['auroc']:.2f}%)")
    ax1.plot([0, 1], [0, 1], "--", color="#94A3B8", lw=1.1, label="Random Chance (50.0%)")
    ax1.set_xlabel("False Positive Rate (Flagging Observable/Gestalt)", fontsize=12.0)
    ax1.set_ylabel("True Positive Rate (Blind-Spot Recall)", fontsize=12.0)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=9.0)
    add_bottom_title(ax1, r"(a) Empirical Blind-Spot Detection ROC Curves ($N=6{,}514$)", y=-0.19, fontsize=12.8)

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
        ax2.text(v + 0.006, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=10.5, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl, _ in ece_keys], fontweight="bold", fontsize=10.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(vals) * 1.28)
    ax2.set_xlabel(r"Expected Calibration Error (ECE $\downarrow$, 10 Bins)", fontsize=12.0)
    ax2.grid(axis="x", ls="--", alpha=0.35, zorder=0)
    add_bottom_title(ax2, r"(b) Epistemic Uncertainty Calibration Error (ECE $\downarrow$)", y=-0.19, fontsize=12.8)

    save_pdf(fig, "figure9.pdf")


# ==============================================================================
# figure10.pdf (Qualitative Comparison Matrix 2x2)
# ==============================================================================
def make_figure10() -> None:
    by_st = {c["task_subtype"]: c for c in AUDITS["qualitative_cases"]}
    chosen = [by_st[st] for st in ["T1-VOL", "T2-SHD", "T3-COR", "T4-ABS"] if st in by_st]
    card_subtitles = [
        "(a) T1-VOL (Gestalt-Recoverable Volume)",
        "(b) T2-SHD (Epistemic Shadow Cone)",
        "(c) T3-COR (Occluded Corridor Completion)",
        "(d) T4-ABS (Blind-Spot Presence / State)",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 7.9), gridspec_kw={"wspace": 0.08, "hspace": 0.16})
    for idx, (ax, c) in enumerate(zip(axes.flat, chosen)):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6.5)
        ax.axis("off")

        _box(ax, 0.08, 0.08, 9.84, 6.34, "#FFFFFF", "#94A3B8", lw=1.4, r=0.16, zorder=1)
        _box(ax, 0.22, 5.66, 9.56, 0.62, PAL["navy"], "#0F172A", lw=0.8, r=0.10, zorder=2)
        ax.text(
            0.40, 5.97,
            f"[{c['task_subtype']}] Val Seq {c['sequence_id']} | Frame {c['frame_id']} | GT={c['gt_answer']} ({c['gt_epistemic']})",
            color="white", fontsize=10.6, fontweight="bold", va="center", zorder=3,
        )

        # Wrap question text cleanly for large Times New Roman
        words = c["question"].split()
        lines, cur = [], ""
        for w in words:
            if len(cur) + len(w) + 1 > 58:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        if cur:
            lines.append(cur)
        q_str = "\n".join(lines[:3])
        _box(ax, 0.25, 4.18, 9.50, 1.34, "#F8FAFC", "#CBD5E1", lw=0.9, r=0.10, zorder=2)
        ax.text(0.40, 5.38, f"Q: {q_str}", color="#0F172A", fontsize=9.6, va="top", zorder=3)

        gt_opt_text = c["options"][c["gt_answer"]]
        if len(gt_opt_text) > 52:
            gt_opt_text = gt_opt_text[:49] + "..."
        ax.text(0.38, 3.86, f"GT ({c['gt_answer']}): {gt_opt_text}", color="#065F46", fontsize=9.5, fontweight="bold", va="center", zorder=3)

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
            _box(ax, 0.28, y0 - 0.56, 9.44, 0.64, fc, ec, lw=1.0, r=0.08, zorder=2)
            ax.text(0.42, y0 - 0.24, m_name, color="#1E293B", fontsize=9.4, fontweight="bold", va="center", zorder=3)
            u_s = f"{p['u_epi']:.2f}" if isinstance(p.get("u_epi"), (int, float)) else "-"
            st_short = state_map.get(p.get("epi_state", ""), str(p.get("epi_state", "-"))[:10])
            ax.text(4.85, y0 - 0.24, rf"Pred: {p['choice']} | $U_{{\mathrm{{epi}}}}$: {u_s} | {st_short}",
                    color="#334155", fontsize=9.2, va="center", zorder=3)
            ax.text(9.56, y0 - 0.24, mark, color=mc, fontsize=9.6, fontweight="bold", ha="right", va="center", zorder=3)
            y0 -= 0.76

        add_bottom_title(ax, card_subtitles[idx], y=-0.02, fontsize=12.6)

    save_pdf(fig, "figure10.pdf")


# ==============================================================================
# figure11.pdf (Operational Recoverability & Safety Trade-Off)
# ==============================================================================
def make_figure11() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.1), gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.34})

    rec = REB["R1_epistemic_and_recoverability"]["recoverability_vs_visibility"]
    labels = [f"{r['vis_bin'].split()[0]}\n(n={r['n']})" for r in rec]
    x = np.arange(len(rec))

    mae_sp = [r["qwen72b_sparse_surface_only_vol_mae"] for r in rec]
    mae_3d = [r["qg_3dgc_full36k_vol_mae"] for r in rec]
    mae_lo = [r["qg_3dgc_qwen7b_lora_vol_mae"] for r in rec]
    acc_sp = [r["qwen72b_sparse_surface_only_acc"] for r in rec]
    acc_3d = [r["qg_3dgc_full36k_acc"] for r in rec]

    w = 0.25
    b1 = ax1.bar(x - w, mae_sp, width=w * 0.92, color=PAL["blue"], alpha=0.82, label=r"72B Sparse Vol MAE ($\mathrm{m}^3$) $\downarrow$", zorder=3)
    b2 = ax1.bar(x, mae_3d, width=w * 0.92, color=PAL["teal"], alpha=0.92, label=r"QG-3DGC (3D) Vol MAE ($\mathrm{m}^3$) $\downarrow$", zorder=3)
    b3 = ax1.bar(x + w, mae_lo, width=w * 0.92, color=PAL["purple"], alpha=0.92, label=r"QG-3DGC+7B LoRA Vol MAE ($\mathrm{m}^3$) $\downarrow$", zorder=3)

    for bars, col in [(b1, "#1D4ED8"), (b2, "#0F766E"), (b3, "#5B21B6")]:
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.18, f"{v:.1f}", ha="center", va="bottom",
                     fontsize=9.2, fontweight="bold", color=col)

    ax1.axvline(0.5, color=PAL["crimson"], ls="--", lw=1.6, zorder=4)
    ax1.text(0.55, 14.3, "Recoverability\nBoundary\n" + r"($\rho_{\mathrm{vis}} \geq 0.20$)",
             color=PAL["crimson"], fontsize=9.4, fontweight="bold", va="top")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontweight="bold", fontsize=10.6)
    ax1.set_xlabel(r"Single-Scan Target Visibility Ratio ($\rho_{\mathrm{vis}}$) on T1 Val 08", fontsize=11.8)
    ax1.set_ylabel(r"Completed 3D Volume MAE ($\mathrm{m}^3$) $\downarrow$", fontsize=11.8)
    ax1.set_ylim(0, 15.0)
    ax1.grid(axis="y", ls="--", alpha=0.35, zorder=0)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, acc_3d, "-D", color="#065F46", lw=2.2, ms=6.2, label=r"QG-3DGC T1 Acc (%) $\uparrow$", zorder=5)
    ax1_r.plot(x, acc_sp, ":s", color="#1E40AF", lw=1.8, ms=5.5, label=r"72B Sparse T1 Acc (%) $\uparrow$", zorder=5)
    ax1_r.set_ylabel(r"T1 Gestalt Accuracy (%) $\uparrow$", color="#065F46", fontsize=11.8)
    ax1_r.tick_params(axis="y", labelcolor="#065F46", labelsize=10.8)
    ax1_r.set_ylim(10, 108)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)
    add_bottom_title(ax1, "(a) Operational 3D Gestalt Recoverability Phase Transition", y=-0.22, fontsize=12.6)

    # Panel (b)
    saf = REB["R3_safety_and_runtime"]["safety_suite"]
    pts = [
        ("qwen72b_rgb_2d_only", "72B RGB-2D\n(FSR=2.2%)", PAL["amber"], "o", (-86, -26)),
        ("qwen72b_sparse_surface_only", "72B Sparse\n(FSR=40.0%!)", PAL["blue"], "s", (-58, -32)),
        ("ablation_wo_epistemic", "w/o Epistemic\n(FSR=70.4%!)", PAL["crimson"], "X", (12, 10)),
        ("qwen72b_oracle_dense_ssc", "72B Oracle\n(FSR=12.7%)", PAL["emerald"], "D", (10, -52)),
        ("qg_3dgc_full36k", "QG-3DGC (3D)\n(FSR=0.0%)", PAL["teal"], "P", (34, -22)),
        ("qg_3dgc_qwen7b_lora", "QG-3DGC + 7B LoRA\n(Ours, FSR=0.0%, FAR=2.8%)", PAL["purple"], "*", (16, -4)),
    ]
    ax2.axvspan(0, 12, ymin=0.78, ymax=1.0, color="#ECFDF5", alpha=0.85, zorder=1)
    ax2.text(15, 105, "Safe & Usable Zone (Low FAR, High Recall)", color="#047857", fontsize=9.4, fontweight="bold")

    for mk, lbl, col, mkr, (dx, dy) in pts:
        s = saf[mk]
        far = s["false_abstention_rate"]
        rec_b = s["blind_recall"]
        sz = 300 if mkr == "*" else 140
        ax2.scatter(far, rec_b, s=sz, c=col, marker=mkr, edgecolors="#0F172A", linewidths=1.0, zorder=5)
        ax2.annotate(
            lbl, xy=(far, rec_b), xytext=(dx, dy), textcoords="offset points",
            fontsize=9.2, fontweight="bold" if mk.startswith("qg_3dgc") else "normal",
            color=col if mk.startswith("qg_3dgc") or mk == "ablation_wo_epistemic" else "#1E293B",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8), zorder=6,
        )

    ax2.set_xlim(-6, 94)
    ax2.set_ylim(-6, 110)
    ax2.set_xlabel(r"False-Abstention Rate on Recoverable Queries (FAR %) $\downarrow$", fontsize=11.4)
    ax2.set_ylabel(r"Blind-Spot Hazard Recall (%) $\uparrow$", fontsize=11.8)
    ax2.grid(True, ls="--", alpha=0.35, zorder=0)
    add_bottom_title(ax2, r"(b) Safety-Critical Blind-Spot Trade-Off (Label = FSR $\downarrow$)", y=-0.22, fontsize=12.6)

    save_pdf(fig, "figure11.pdf")


# ==============================================================================
# figure12.pdf (Shortcut Audit & Disjoint Route Segments)
# ==============================================================================
def make_figure12() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.26})

    sc = REB["R2_shortcut_battery"]
    subtypes = ["T1-VOL", "T1-ORI", "T2-SHD", "T2-EMG", "T3-COR", "T3-CLR", "T4-ABS", "T4-BND"]
    x = np.arange(len(subtypes))
    q_only = [sc[s]["question_only_lr"] for s in subtypes]
    opt_tri = [sc[s]["options_triangulation_lr"] for s in subtypes]
    opt_tfidf = [sc[s]["options_tfidf_lr"] for s in subtypes]

    w = 0.26
    ax1.bar(x - w, q_only, width=w * 0.92, color="#64748B", label=r"Question-Only LR (Train$\rightarrow$Val)", zorder=3)
    ax1.bar(x, opt_tfidf, width=w * 0.92, color=PAL["amber"], label="Options-Only TF-IDF LR", zorder=3)
    ax1.bar(x + w, opt_tri, width=w * 0.92, color=PAL["crimson"], alpha=0.88, label="Options-Triangulation LR", zorder=3)

    ax1.annotate(
        "Triangulation Shortcut\n(100% $\\rightarrow$ Excluded in Core-7)",
        xy=(2 + w, 100.0), xytext=(3.10, 86),
        fontsize=9.6, fontweight="bold", color="#991B1B",
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3), zorder=6,
    )
    ax1.axhline(25.0, color="#0F172A", ls=":", lw=1.2, zorder=2)
    ax1.text(5.0, 27.2, "Chance (25%)", ha="center", fontsize=9.4, fontweight="bold", color="#0F172A",
             bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88), zorder=5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(subtypes, fontweight="bold", fontsize=10.2, rotation=16, ha="right")
    ax1.set_ylabel("Text/Option-Only Accuracy (%) on Val 08", fontsize=11.8)
    ax1.set_ylim(0, 118)
    ax1.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax1.legend(loc="upper right", fontsize=9.2, frameon=True, facecolor="white")
    add_bottom_title(ax1, "(a) Multi-Probe Shortcut Audit Across All 8 Subtasks", y=-0.22, fontsize=12.8)

    rs = REB["R2_core7_cluster_longtail"]["route_segments"]
    segs = np.arange(1, 6)
    seg_lbls = [f"Seg {i}\n(163 fr)" for i in segs]
    curves = [
        ("qg_3dgc_qwen7b_lora", r"QG-3DGC+7B LoRA (60.1$\pm$1.3%)", PAL["purple"], "-", "*"),
        ("qg_3dgc_full36k", r"QG-3DGC 3D (58.3$\pm$2.3%)", PAL["teal"], "-", "P"),
        ("qwen72b_sparse_surface_only", r"72B Sparse LiDAR (41.9$\pm$0.9%)", PAL["blue"], "-.", "s"),
        ("qwen72b_rgb_2d_only", r"72B RGB-2D (32.5$\pm$1.3%)", PAL["amber"], ":", "o"),
    ]
    for mk, lbl, col, ls, mkr in curves:
        vals = np.array(rs[mk]["seg_core7"])
        ms = 9.5 if mkr == "*" else 6.5
        lw = 2.5 if mk.startswith("qg_3dgc") else 1.8
        ax2.plot(segs, vals, linestyle=ls, marker=mkr, color=col, lw=lw, ms=ms, label=lbl, zorder=4)
        mu, sd = rs[mk]["mean_core7"], rs[mk]["std_core7"]
        ax2.fill_between(segs, mu - sd, mu + sd, color=col, alpha=0.10, zorder=2)

    ax2.axhline(25.0, color=PAL["crimson"], ls=":", lw=1.1, alpha=0.7)
    ax2.set_xticks(segs)
    ax2.set_xticklabels(seg_lbls, fontweight="bold", fontsize=10.4)
    ax2.set_xlabel("Disjoint Route Segments in Official Val Seq 08", fontsize=11.8)
    ax2.set_ylabel(r"De-Shortcutted Core-7 Accuracy (%) $\uparrow$", fontsize=11.8)
    ax2.set_ylim(20, 85)
    ax2.grid(True, ls="--", alpha=0.35, zorder=0)
    ax2.legend(loc="upper center", ncol=1, fontsize=9.0, frameon=True, facecolor="white", framealpha=0.94)
    add_bottom_title(ax2, "(b) Route-Segment Generalization (De-Shortcutted Core-7)", y=-0.22, fontsize=12.8)

    save_pdf(fig, "figure12.pdf")


# ==============================================================================
# figure13.pdf (Three-Questions Diagnostic Audit)
# ==============================================================================
def make_figure13() -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(14.4, 5.1), gridspec_kw={"width_ratios": [1.05, 1.12, 1.12], "wspace": 0.30}
    )

    # (a)
    q1 = THREE_Q["Q1_deconfounded_epistemic"]
    t4m = q1["within_t4abs"]["models"]
    bars_lbl = ["Subtype\nOnly\n(Global)", "Coord\nOnly\n(T4-ABS)", "72B\nRGB-2D", "72B\nSparse", "QG-3DGC\n(3D)", "3DGC+\nLoRA"]
    au_vals = [
        q1["confounder_audit"]["task_subtype_only_global_auroc"],
        q1["within_t4abs"]["coord_only_blind_auroc"],
        t4m["qwen72b_rgb_2d_only"]["t4abs_blind_auroc"],
        t4m["qwen72b_sparse_surface_only"]["t4abs_blind_auroc"],
        t4m["qg_3dgc_full36k"]["t4abs_blind_auroc"],
        t4m["qg_3dgc_qwen7b_lora"]["t4abs_blind_auroc"],
    ]
    f1_vals = [
        0.0, 0.0,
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
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    for b, v in zip(b_f1, f1_vals[2:]):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#047857")

    ax1.axvline(1.5, color="#94A3B8", ls="--", lw=1.2)
    ax1.text(0.5, 107, "Confounders", ha="center", fontsize=9.4, fontweight="bold", color=PAL["crimson"])
    ax1.text(3.5, 107, "Deconfounded T4-ABS (n=815)", ha="center", fontsize=9.4, fontweight="bold", color="#0F172A")
    ax1.axhline(50.0, color="#DC2626", ls=":", lw=1.0, alpha=0.65)
    ax1.set_xticks(x)
    ax1.set_xticklabels(bars_lbl, fontsize=9.0, fontweight="bold")
    ax1.set_ylabel("Score (%)", fontsize=12.0)
    ax1.set_ylim(0, 134)
    ax1.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax1.legend(loc="upper center", ncol=1, fontsize=8.6, frameon=True, facecolor="white")
    add_bottom_title(ax1, "(a) Q1: Confounders vs. Within-T4-ABS", y=-0.24, fontsize=12.4)

    # (b)
    q2 = THREE_Q["Q2_gt_anchors_and_numeric_audit"]["core7_exact_decomposition"]
    m_list = [
        ("qwen72b_rgb_2d_only", "72B RGB", PAL["amber"]),
        ("qwen72b_sparse_surface_only", "72B Sparse", PAL["blue"]),
        ("ablation_wo_gestalt", "w/o Gestalt", PAL["slate"]),
        ("qg_3dgc_full36k", "QG-3DGC 3D", PAL["teal"]),
        ("qg_3dgc_qwen7b_lora", "7B LoRA", PAL["purple"]),
    ]
    tiers = [
        ("Core-7 (N=5699, excl T2-SHD)", "Core-7\n(N=5,699)"),
        ("Strict-Clean-5 (N=4069, excl T2-SHD,T3-CLR,T4-BND)", "Strict-Clean-5\n(No Num.)"),
        ("Zero-GT-Anchor-Clean-2 (N=1630: T2-EMG,T3-COR)", "Zero-GT-2\n(EMG, COR)"),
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
                         fontsize=8.6, fontweight="bold", color=col, rotation=90)

    ax2.axhline(25.0, color=PAL["crimson"], ls=":", lw=1.1, alpha=0.65)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([tl for _, tl in tiers], fontsize=9.6, fontweight="bold")
    ax2.set_ylabel(r"Accuracy (%) $\uparrow$", fontsize=12.0)
    ax2.set_ylim(0, 82)
    ax2.grid(axis="y", ls="--", alpha=0.35, zorder=0)
    ax2.legend(loc="upper right", ncol=2, fontsize=8.6, frameon=True, facecolor="white")
    add_bottom_title(ax2, "(b) Q2: Strict Deconfounded Subset Tiers", y=-0.24, fontsize=12.4)

    # (c)
    dd = THREE_Q["Q3_dual_uncertainty_dissociation"]["double_dissociation_matrix"]
    sigs = [
        ("U_env (LoRA Epistemic Head)", r"$U_{\mathrm{env}}$ (LoRA)" + "\nAURC=60.6%", PAL["teal"], "D", (-54, 16)),
        ("U_env (Pure-3D Epistemic Head)", r"$U_{\mathrm{env}}$ (3D)" + "\nAURC=58.6%", "#06B6D4", "s", (-46, -24)),
        ("U_model (5-Model 3D Ensemble Entropy)", r"$U_{\mathrm{model}}$ (5-Ens)" + "\nAURC=43.2%, " + r"$\rho=-0.13$", PAL["blue"], "o", (12, -22)),
        ("U_model (6-Model Ensemble Entropy)", r"$U_{\mathrm{model}}$ (6-Ens)" + "\nAURC=39.4%", PAL["purple"], "^", (12, -16)),
        ("U_model (Frame-OOF Predictive Error Head -> LoRA)", r"$U_{\mathrm{model}}$ (OOF Head)" + "\nAURC=38.6%, R@60=38.8%", PAL["magenta"], "*", (10, 6)),
    ]
    for sk, lbl, col, mkr, (dx, dy) in sigs:
        v = dd[sk]
        x_env = v["t4abs_blind_auroc"]
        y_err = v["lora_err_auroc_sc5"]
        sz = 260 if mkr == "*" else 125
        ax3.scatter(x_env, y_err, s=sz, c=col, marker=mkr, edgecolors="#0F172A", linewidths=0.9, zorder=5)
        ax3.annotate(
            lbl, xy=(x_env, y_err), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.8, fontweight="bold" if sk.startswith("U_env (LoRA") or "OOF" in sk or "5-Model" in sk else "normal",
            color=col, arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8), zorder=6,
        )

    ax3.axvline(50.0, color="#94A3B8", ls=":", lw=1.1)
    ax3.axhline(50.0, color="#94A3B8", ls=":", lw=1.1)
    ax3.text(13, 75.5, "Model Predictive Uncertainty\n(High Error AUROC, Low AURC)", fontsize=8.8, fontweight="bold", color=PAL["magenta"])
    ax3.text(53, 30.2, "Env. Blind-Spot\n(High T4-ABS AUROC)", fontsize=8.8, fontweight="bold", color=PAL["teal"])
    ax3.set_xlim(10, 94)
    ax3.set_ylim(29, 82)
    ax3.set_xlabel(r"Env. Blind-Spot AUROC (Within T4-ABS %) $\uparrow$", fontsize=11.4)
    ax3.set_ylabel(r"Own MCQ Error AUROC (LoRA, SC-5 %) $\uparrow$", fontsize=11.4)
    ax3.grid(True, ls="--", alpha=0.35, zorder=0)
    add_bottom_title(ax3, r"(c) Q3: $2\times 2$ Double-Dissociation ($U_{\mathrm{env}}$ vs. $U_{\mathrm{model}}$)", y=-0.24, fontsize=12.4)

    save_pdf(fig, "figure13.pdf")


def main() -> None:
    print("Regenerating 12 figures in paper_icml2027/figures/ with bottom-centered Times New Roman titles...")
    make_figure1()
    make_figure3()
    make_figure4()
    make_figure5()
    make_figure6()
    make_figure7()
    make_figure8()
    make_figure9()
    make_figure10()
    make_figure11()
    make_figure12()
    make_figure13()
    print("ALL 12 FIGURES REGENERATED!")


if __name__ == "__main__":
    main()
