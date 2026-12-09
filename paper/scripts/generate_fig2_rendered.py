"""
Top-Conference Publication-Grade Rendered Architecture Figure (Figure 2)
for Native Dual-Head QG-3DGC + 36-Token Multimodal LoRA Fusion.

Combines:
  - Authentic SemanticKITTI front RGB image & 3D isometric sparse LiDAR voxel render
  - Rendered 3D/BEV frustum Gestalt inpainting visual (F_comp, Y_ssc, M_frust)
  - Rendered Beer-Lambert ray-marching transmittance T(x), shadow S_ray, & vacuity U_epi
  - Rendered BEV Metric 3D Query RoI + 5.5m Context Halo visual
  - Rendered 36-Token Continuous Latent Bridge heatmap (32 Perceiver + 4 RoI)
  - Embedded single-pass choice-token softmax entropy bar H(p_LM) & 2x2 Safety Triage matrix
  - 100% crisp vector STIX LaTeX math typography (zero typos, zero raw underscores).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO / "paper" / "figures" / "_kitti_assets"
OUT_PAPER = REPO / "paper" / "figures"
OUT_ICML = REPO / "paper_icml2027" / "figures"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _box(ax, x, y, w, h, fc, ec, lw=1.2, r=0.12, alpha=1.0, zorder=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _arrow(ax, x0, y0, x1, y1, color="#334155", lw=1.6, rad=0.0, ls="-", zorder=6, head=5.2):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=f"-|>,head_length={head},head_width={head*0.62}",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def _make_bev_inpaint_image() -> np.ndarray:
    """Render a crisp 2D/BEV frustum Gestalt inpainting visual (sparse blue LiDAR -> completed amber/teal voxels)."""
    fig = plt.figure(figsize=(3.2, 1.45), dpi=300)
    ax = fig.add_axes([0.02, 0.05, 0.96, 0.90])
    ax.set_xlim(0, 32)
    ax.set_ylim(-9, 9)
    ax.set_facecolor("#F8FAFC")

    # Subtle metric grid
    for gx in range(0, 33, 4):
        ax.axvline(gx, color="#E2E8F0", lw=0.5, zorder=0)
    for gy in range(-8, 9, 4):
        ax.axhline(gy, color="#E2E8F0", lw=0.5, zorder=0)

    # Frustum attention cone M_frust
    cone = patches.Polygon([[1.2, 0.0], [31.5, 8.2], [31.5, -8.2]],
                           closed=True, fc="#DBEAFE", ec="#3B82F6", lw=0.9, ls="--", alpha=0.45, zorder=1)
    ax.add_patch(cone)

    # Ego marker
    ego = patches.FancyBboxPatch((0.4, -1.1), 2.2, 2.2, boxstyle="round,pad=0.1,rounding_size=0.3",
                                 fc="#0F172A", ec="white", lw=0.8, zorder=5)
    ax.add_patch(ego)
    ax.text(1.5, 0.0, "Ego", color="white", fontsize=6.0, fontweight="bold", ha="center", va="center", zorder=6)

    # Road / curb completed static voxels (teal)
    rng = np.random.default_rng(7)
    for y_curb in [-6.8, 6.8]:
        xs = np.arange(5, 30, 1.2)
        ax.scatter(xs, np.full_like(xs, y_curb) + rng.normal(0, 0.12, len(xs)),
                   s=12, marker="s", color="#14B8A6", alpha=0.72, edgecolors="none", zorder=2)

    # Foreground occluder vehicle (front face observed blue, rear completed amber)
    obs_x = [8.8, 8.8, 8.8, 9.5, 10.2, 10.9, 11.6]
    obs_y = [-1.4, -0.4, 0.6, -1.5, -1.5, -1.5, -1.5]
    comp_x = [9.6, 10.4, 11.2, 12.0, 12.8, 12.8, 12.8, 12.0, 11.2, 10.4, 9.6]
    comp_y = [0.7, 0.7, 0.7, 0.7, 0.6, -0.4, -1.4, -0.4, -0.4, -0.4, -0.4]
    ax.scatter(comp_x, comp_y, s=22, marker="s", color="#F59E0B", alpha=0.92, edgecolors="#B45309", lw=0.35, zorder=3)
    ax.scatter(obs_x, obs_y, s=22, marker="s", color="#2563EB", alpha=0.95, edgecolors="#1E3A8A", lw=0.35, zorder=4)

    # Partially occluded target vehicle (further down road, partial blue flank + completed amber Gestalt)
    t_obs_x = [18.5, 18.5, 19.3, 20.1]
    t_obs_y = [2.4, 3.3, 2.3, 2.3]
    t_comp_x = [19.3, 20.1, 20.9, 21.7, 22.5, 22.5, 21.7, 20.9, 19.3, 20.1, 20.9, 21.7]
    t_comp_y = [3.3, 3.3, 3.3, 3.3, 3.3, 2.4, 2.4, 2.4, 4.1, 4.1, 4.1, 4.1]
    ax.scatter(t_comp_x, t_comp_y, s=22, marker="s", color="#F59E0B", alpha=0.92, edgecolors="#B45309", lw=0.35, zorder=3)
    ax.scatter(t_obs_x, t_obs_y, s=22, marker="s", color="#2563EB", alpha=0.95, edgecolors="#1E3A8A", lw=0.35, zorder=4)

    # Extra background sparse LiDAR hits
    bg_x = rng.uniform(5, 29, 32)
    bg_y = rng.choice([-7.6, 7.6], size=32) + rng.normal(0, 0.35, 32)
    ax.scatter(bg_x, bg_y, s=9, marker="s", color="#60A5FA", alpha=0.75, edgecolors="none", zorder=2)

    # Compact legend cleanly above lower curb
    ax.add_patch(patches.FancyBboxPatch((20.0, -5.8), 11.2, 2.2, boxstyle="round,pad=0.1,rounding_size=0.3",
                                        fc="white", ec="#CBD5E1", lw=0.6, alpha=0.92, zorder=5))
    ax.scatter([21.2], [-4.7], s=18, marker="s", color="#2563EB", zorder=6)
    ax.text(22.0, -4.7, "Obs.", fontsize=5.6, color="#1E3A8A", va="center", fontweight="bold", zorder=6)
    ax.scatter([25.6], [-4.7], s=18, marker="s", color="#F59E0B", zorder=6)
    ax.text(26.4, -4.7, "Inpainted", fontsize=5.6, color="#92400E", va="center", fontweight="bold", zorder=6)

    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#93C5FD")
        sp.set_linewidth(0.8)

    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return arr


def _make_ray_marching_image() -> np.ndarray:
    """Render Beer-Lambert ray marching transmittance T(x), shadow S_ray, and BEV shadow field."""
    fig = plt.figure(figsize=(3.2, 1.50), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.14, left=0.13, right=0.97, top=0.94, bottom=0.06)

    # Top: 1D Beer-Lambert physics curve along ego depth x
    ax1 = fig.add_subplot(gs[0])
    xs = np.linspace(0, 30, 300)
    sigma = np.where((xs >= 9.0) & (xs <= 13.0), 0.72, 0.012)
    tau = np.cumsum(sigma) * (xs[1] - xs[0])
    T = np.exp(-tau)
    S = 1.0 - T
    ax1.axvspan(9.0, 13.0, color="#FED7AA", alpha=0.65, zorder=1)
    ax1.plot(xs, T, color="#0284C7", lw=1.6, label=r"$T(x)$", zorder=3)
    ax1.plot(xs, S, color="#7C3AED", lw=1.6, ls="--", label=r"$S_{\mathrm{ray}}$", zorder=3)
    ax1.text(11.0, 0.50, r"$\sigma_{\mathrm{ext}}$", color="#9A3412", fontsize=6.4, fontweight="bold", ha="center", va="center")
    ax1.set_xlim(0, 30)
    ax1.set_ylim(-0.05, 1.12)
    ax1.set_yticks([0, 1])
    ax1.set_xticks([])
    ax1.tick_params(axis="y", labelsize=5.8, length=2, pad=1)
    ax1.legend(loc="center right", fontsize=5.6, frameon=True, facecolor="white", framealpha=0.9, borderpad=0.25, handlelength=1.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Bottom: 2D BEV transmittance / shadow field render
    ax2 = fig.add_subplot(gs[1])
    gx, gy = np.meshgrid(np.linspace(0, 30, 160), np.linspace(-8, 8, 80))
    # Ray angle relative to ego (0,0)
    ang = np.arctan2(gy, np.maximum(gx, 0.5))
    # Occluder box at x in [9, 13], y in [-1.8, 1.8]
    ang_lo = np.arctan2(-1.8, 9.0)
    ang_hi = np.arctan2(1.8, 9.0)
    in_cone = (gx > 9.0) & (ang >= ang_lo) & (ang <= ang_hi)
    depth_past = np.clip((gx - 9.0) / 3.2, 0.0, 1.0)
    s_field = np.where(in_cone, 0.15 + 0.82 * (1.0 - np.exp(-2.4 * depth_past)), 0.06 * np.clip(gx / 30.0, 0, 1))
    ax2.imshow(s_field, extent=[0, 30, -8, 8], origin="lower", cmap="Purples", vmin=0, vmax=1.05, aspect="auto")
    # Occluder rectangle
    occ = patches.Rectangle((9.0, -1.8), 4.0, 3.6, fc="#F59E0B", ec="#78350F", lw=0.9, zorder=4)
    ax2.add_patch(occ)
    # Rays from ego
    for a in np.linspace(ang_lo * 0.85, ang_hi * 0.85, 5):
        ax2.plot([0.5, 9.0], [0.0, 9.0 * np.tan(a)], color="#0284C7", lw=0.75, alpha=0.85, zorder=3)
    ax2.text(22.0, 0.0, r"Shadow $S_{\mathrm{ray}}\!\to\!1$", color="white", fontsize=6.0, fontweight="bold", ha="center", va="center", zorder=5)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor("#67E8F9")
        sp.set_linewidth(0.8)

    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return arr


def _make_roi_halo_image() -> np.ndarray:
    """Render Metric 3D Query RoI Box + 5.5m Flanking Context Halo over completed semantic BEV."""
    fig = plt.figure(figsize=(3.4, 1.48), dpi=300)
    ax = fig.add_axes([0.02, 0.04, 0.96, 0.92])
    ax.set_xlim(0, 32)
    ax.set_ylim(-9, 9)
    ax.set_facecolor("#F5F3FF")

    # Road corridor surface
    ax.add_patch(patches.Rectangle((0, -5.2), 32, 10.4, fc="#E2E8F0", ec="none", zorder=1))
    ax.plot([0, 32], [0, 0], "--", color="#94A3B8", lw=0.8, zorder=2)

    # Shadow cone behind foreground truck
    cone = patches.Polygon([[11.0, -2.0], [32.0, -6.2], [32.0, 4.8], [11.0, 1.8]],
                           closed=True, fc="#A78BFA", ec="#7C3AED", lw=0.8, ls=":", alpha=0.38, zorder=2)
    ax.add_patch(cone)

    # Foreground occluder
    ax.add_patch(patches.FancyBboxPatch((7.2, -1.9), 3.8, 3.6, boxstyle="round,pad=0.08,rounding_size=0.3",
                                        fc="#EA580C", ec="#7C2D12", lw=0.9, zorder=4))
    ax.text(9.1, -0.1, "Occ.", color="white", fontsize=5.8, fontweight="bold", ha="center", va="center", zorder=5)

    # Completed flanking parked cars in the +5.5m Context Halo (green semantic context!)
    for px, py in [(16.5, 4.2), (22.5, 4.2), (18.2, -4.6)]:
        ax.add_patch(patches.FancyBboxPatch((px, py - 0.9), 3.6, 1.8, boxstyle="round,pad=0.05,rounding_size=0.25",
                                            fc="#10B981", ec="#065F46", lw=0.8, alpha=0.85, zorder=4))
    ax.text(20.0, 6.8, "Flanking Completed Corridor Semantics", color="#065F46", fontsize=5.7, fontweight="bold", ha="center", va="center", zorder=6)

    # Outer +5.5m Context Halo (dashed glowing purple/teal box)
    halo = patches.FancyBboxPatch((13.4, -6.0), 13.6, 11.8, boxstyle="round,pad=0.05,rounding_size=0.45",
                                  fc="#DDD6FE", ec="#6D28D9", lw=1.4, ls="--", alpha=0.32, zorder=3)
    ax.add_patch(halo)
    ax.text(14.0, -4.6, r"$+5.5\,$m Halo" + "\n" + r"($\mathbf{h}_{\mathrm{halo}}$)", color="#5B21B6",
            fontsize=5.6, fontweight="bold", ha="left", va="center", zorder=6)

    # Inner Metric 3D Query RoI Box B(x_c, y_c, w)
    roi = patches.FancyBboxPatch((17.8, -2.2), 5.4, 4.2, boxstyle="round,pad=0.04,rounding_size=0.25",
                                 fc="#FEF3C7", ec="#D97706", lw=1.6, alpha=0.92, zorder=5)
    ax.add_patch(roi)
    ax.text(20.5, -0.1, "Query RoI\n" + r"$\mathcal{B}(x_c,y_c)$" + "\n" + r"($\mathbf{h}_{\mathrm{target}}$)",
            color="#92400E", fontsize=5.8, fontweight="bold", ha="center", va="center", zorder=6)

    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#C4B5FD")
        sp.set_linewidth(0.8)

    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return arr


def _make_token_heatmap_image() -> np.ndarray:
    """Render 36-Token Continuous Latent Bridge Heatmap (32 Global Perceiver + 4 RoI-Anchored)."""
    fig = plt.figure(figsize=(3.5, 1.05), dpi=300)
    ax = fig.add_axes([0.16, 0.22, 0.81, 0.62])
    rng = np.random.default_rng(42)
    # 4 feature channels x 36 tokens
    mat = np.zeros((4, 36))
    mat[0, :32] = np.clip(0.35 + 0.45 * rng.random(32), 0.1, 0.9)  # Gestalt F_comp
    mat[1, :32] = np.clip(0.20 + 0.60 * np.linspace(0.2, 1.0, 32) * rng.uniform(0.7, 1.0, 32), 0.1, 0.95)  # SSC
    mat[2, :32] = np.clip(0.15 + 0.70 * rng.beta(1.5, 2.0, 32), 0.05, 0.95)  # S_ray
    mat[3, :32] = np.clip(0.25 + 0.55 * rng.random(32), 0.1, 0.9)  # U_epi
    # Last 4 RoI-anchored tokens strongly activated!
    mat[:, 32:] = np.array([
        [0.92, 0.88, 0.95, 0.90],
        [0.85, 0.93, 0.87, 0.94],
        [0.96, 0.91, 0.94, 0.98],
        [0.89, 0.95, 0.92, 0.96],
    ])
    ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=1.0, aspect="auto")
    # Vertical separator between 32 global Perceiver tokens & 4 RoI tokens
    ax.axvline(31.5, color="#DC2626", lw=1.6, zorder=5)
    # Highlight box around last 4 RoI tokens
    ax.add_patch(patches.Rectangle((31.5, -0.5), 4.0, 4.0, fill=False, ec="#DC2626", lw=1.5, zorder=6))
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels([r"$F_{\mathrm{comp}}$", r"$\hat{Y}_{\mathrm{ssc}}$", r"$S_{\mathrm{ray}}$", r"$U_{\mathrm{env}}$"], fontsize=5.8, fontweight="bold")
    ax.set_xticks([0, 15, 31, 33.5])
    ax.set_xticklabels(["1", "16", "32", "33–36\n(RoI)"], fontsize=5.5, fontweight="bold")
    ax.tick_params(length=1.5, pad=1.5)
    ax.set_title(r"Zero-Gated 3D Tokens $Z_{3D}\in\mathbb{R}^{36\times 3584}$ (32 Perceiver + 4 RoI)", fontsize=6.1, fontweight="bold", color="#064E3B", pad=3)

    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return arr


def _make_choice_entropy_bar() -> np.ndarray:
    """Mini single-pass 4-way choice-token softmax probability distribution bar."""
    fig = plt.figure(figsize=(1.45, 0.72), dpi=300)
    ax = fig.add_axes([0.14, 0.26, 0.82, 0.56])
    probs = [0.08, 0.14, 0.71, 0.07]
    cols = ["#CBD5E1", "#CBD5E1", "#0D9488", "#CBD5E1"]
    ax.bar(["A", "B", "C", "D"], probs, color=cols, edgecolor="#334155", lw=0.5, width=0.62)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=5.8, length=0, pad=1.5)
    ax.set_title(r"$p_{\mathrm{LM}}(A,B,C,D)\!\Rightarrow\!H$", fontsize=5.6, fontweight="bold", color="#0F172A", pad=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return arr


def build_rendered_fig2() -> None:
    # Load authentic KITTI RGB & 3D Sparse LiDAR voxel renders extracted from uploaded figure2.pdf
    rgb_img = np.asarray(Image.open(ASSETS / "img_4_465x228.jpeg").transpose(Image.FLIP_TOP_BOTTOM))
    lidar_img = np.asarray(Image.open(ASSETS / "img_5_465x224.jpeg"))

    bev_inpaint = _make_bev_inpaint_image()
    ray_march = _make_ray_marching_image()
    roi_halo = _make_roi_halo_image()
    tok_heat = _make_token_heatmap_image()
    ent_bar = _make_choice_entropy_bar()

    fig, ax = plt.subplots(figsize=(13.6, 5.25), dpi=300)
    ax.set_xlim(0, 17.0)
    ax.set_ylim(0, 6.55)
    ax.axis("off")

    # Top Title Banner
    _box(ax, 0.08, 6.02, 16.84, 0.44, "#0F172A", "#0F172A", lw=1.0, r=0.10, zorder=2)
    ax.text(8.50, 6.24,
            "Native Dual-Head QG-3DGC: Question-Guided 3D Gestalt Completion, Differentiable Ray Physics, Metric RoI+Halo & 36-Token VLM Bridge",
            color="white", ha="center", va="center", fontsize=8.6, fontweight="bold", zorder=3)

    # =========================================================================
    # MODULE 1: Single-Scan Inputs (Zero GT Leakage)
    # =========================================================================
    _box(ax, 0.12, 0.22, 3.00, 5.62, "#F8FAFC", "#64748B", lw=1.4, r=0.14, zorder=1)
    ax.text(1.62, 5.62, "1. Single-Scan Inputs", color="#0F172A", ha="center", va="center", fontsize=8.2, fontweight="bold", zorder=3)
    ax.text(1.62, 5.36, "(Strictly Zero GT at Inference)", color="#059669", ha="center", va="center", fontsize=6.7, fontweight="bold", zorder=3)

    # 1a: Real 3D Sparse LiDAR Voxel Cloud
    _box(ax, 0.26, 3.56, 2.72, 1.62, "#FFFFFF", "#3B82F6", lw=1.2, r=0.10, zorder=2)
    ax.text(1.62, 5.02, r"Sparse LiDAR Voxels $V_{\mathrm{obs}}$", color="#1E3A8A", ha="center", va="center", fontsize=6.9, fontweight="bold", zorder=4)
    ax.imshow(lidar_img, extent=[0.36, 2.88, 3.78, 4.88], aspect="auto", zorder=3)
    ax.text(1.62, 3.67, r"$128\times 128\times 16 \times 8$ ch (0.4 m)", color="#334155", ha="center", va="center", fontsize=6.1, zorder=4)

    # 1b: Natural Query Prompt q
    _box(ax, 0.26, 2.26, 2.72, 1.12, "#FFFBEB", "#D97706", lw=1.2, r=0.10, zorder=2)
    ax.text(1.62, 3.21, r"Query $q$ + Parsed $(r, \phi)$", color="#92400E", ha="center", va="center", fontsize=6.9, fontweight="bold", zorder=4)
    ax.text(1.62, 2.68, "“Inspect occluded zone at\n" + r"$(r,\phi)$; assess hidden-hazard" + "\nrisk & completed 3D geometry.”",
            color="#78350F", ha="center", va="center", fontsize=6.0, style="italic", zorder=4)

    # 1c: Real SemanticKITTI Front RGB Image
    _box(ax, 0.26, 0.42, 2.72, 1.66, "#FFFFFF", "#DB2777", lw=1.2, r=0.10, zorder=2)
    ax.text(1.62, 1.92, r"Front RGB Image $I_t$ (KITTI)", color="#9D174D", ha="center", va="center", fontsize=6.9, fontweight="bold", zorder=4)
    ax.imshow(rgb_img, extent=[0.36, 2.88, 0.64, 1.78], aspect="auto", zorder=3)
    ax.text(1.62, 0.53, "Dynamic-Aspect Vision Tokens", color="#831843", ha="center", va="center", fontsize=6.1, zorder=4)

    # =========================================================================
    # MODULE 2: 3D Gestalt Completion & Beer-Lambert Ray Physics (RQ2)
    # =========================================================================
    _box(ax, 3.46, 1.56, 3.88, 4.28, "#EFF6FF", "#2563EB", lw=1.5, r=0.14, zorder=1)
    ax.text(5.40, 5.62, "2. 3D Gestalt & Ray Physics (RQ2)", color="#1D4ED8", ha="center", va="center", fontsize=7.9, fontweight="bold", zorder=3)

    # 2a: Question-Guided Frustum Inpainting Render
    _box(ax, 3.62, 3.70, 3.56, 1.72, "#FFFFFF", "#3B82F6", lw=1.1, r=0.09, zorder=2)
    ax.text(5.40, 5.27, r"$\mathrm{FiLM}(q)$ + Frustum Attn $M_{\mathrm{frust}}$ $\rightarrow$ 3D UNet", color="#1E3A8A", ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=4)
    ax.imshow(bev_inpaint, extent=[3.72, 7.08, 3.92, 5.14], aspect="auto", zorder=3)
    ax.text(5.40, 3.81, r"Outputs $F_{\mathrm{comp}}$ [96-ch] + 20-cls SSC $\hat{Y}_{\mathrm{ssc}}$", color="#1E40AF", ha="center", va="center", fontsize=6.1, fontweight="bold", zorder=4)

    # 2b: Differentiable Beer-Lambert Ray Marching Render
    _box(ax, 3.62, 1.72, 3.56, 1.78, "#ECFEFF", "#0891B2", lw=1.2, r=0.09, zorder=2)
    ax.text(5.40, 3.35, "Beer-Lambert Ray Marching & Beta Head (FP32)", color="#155E75", ha="center", va="center", fontsize=6.0, fontweight="bold", zorder=4)
    ax.imshow(ray_march, extent=[3.72, 7.08, 1.98, 3.22], aspect="auto", zorder=3)
    ax.text(5.40, 1.84, r"$T=\exp(-\sum\sigma_{\mathrm{ext}}\Delta x),\; S_{\mathrm{ray}}=1-T,\; U_{\mathrm{epi}}\in(0,1]$", color="#0E7490", ha="center", va="center", fontsize=5.95, fontweight="bold", zorder=4)

    # Arrows 1 -> 2 & 2a -> 2b
    _arrow(ax, 3.00, 4.38, 3.60, 4.55, color="#2563EB", lw=1.6)
    _arrow(ax, 3.00, 2.86, 3.60, 4.18, color="#D97706", lw=1.4)
    _arrow(ax, 5.40, 3.68, 5.40, 3.52, color="#0891B2", lw=1.5)

    # =========================================================================
    # MODULE 3: Metric 3D Query RoI + Context Halo & Native Dual Heads (RQ1/RQ3)
    # =========================================================================
    _box(ax, 7.68, 1.56, 4.18, 4.28, "#F5F3FF", "#7C3AED", lw=1.5, r=0.14, zorder=1)
    ax.text(9.77, 5.62, "3. Metric 3D RoI & Dual Heads (RQ1/RQ3)", color="#5B21B6", ha="center", va="center", fontsize=7.8, fontweight="bold", zorder=3)

    # 3a: Rendered Metric 3D RoI + Context Halo BEV
    _box(ax, 7.84, 3.68, 3.86, 1.74, "#FFFFFF", "#7C3AED", lw=1.1, r=0.09, zorder=2)
    ax.text(9.77, 5.28, "Metric 3D Query RoI + Context Halo Pooling", color="#4C1D95", ha="center", va="center", fontsize=6.6, fontweight="bold", zorder=4)
    ax.imshow(roi_halo, extent=[7.94, 11.60, 3.92, 5.14], aspect="auto", zorder=3)
    ax.text(9.77, 3.80, r"$\mathbf{z}_{\mathrm{roi}} = [\mathbf{h}_{\mathrm{target}}, \mathbf{h}_{\mathrm{halo}}, \mathbf{g}_{\mathrm{global}}]$ over $[F_{\mathrm{comp}}, p(\hat{Y}_{\mathrm{ssc}}), S_{\mathrm{ray}}, V_{\mathrm{obs}}]$",
            color="#4C1D95", ha="center", va="center", fontsize=5.8, fontweight="bold", zorder=4)

    # 3b: Head A (U_env)
    _box(ax, 7.84, 1.72, 1.86, 1.72, "#EDE9FE", "#6D28D9", lw=1.3, r=0.09, zorder=2)
    ax.text(8.77, 3.24, r"Head A: $U_{\mathrm{env}}$", color="#4C1D95", ha="center", va="center", fontsize=6.9, fontweight="bold", zorder=4)
    ax.text(8.77, 2.94, "Hidden-Hazard Risk MLP", color="#5B21B6", ha="center", va="center", fontsize=5.8, fontweight="bold", zorder=4)
    # Crisp pill badge inside Head A
    _box(ax, 8.02, 2.50, 1.50, 0.28, "#7C3AED", "#5B21B6", lw=0.7, r=0.06, zorder=3)
    ax.text(8.77, 2.64, "72.05% AUROC", color="white", ha="center", va="center", fontsize=5.6, fontweight="bold", zorder=5)
    ax.text(8.77, 2.10, r"Matched $(r,|\phi|)$ ENV" + "\n70.19% Pair | ECE 0.060", color="#4C1D95", ha="center", va="center", fontsize=5.7, zorder=4)

    # 3c: Head B (Stop-Grad U_model)
    _box(ax, 9.84, 1.72, 1.86, 1.72, "#FEF3C7", "#D97706", lw=1.3, r=0.09, zorder=2)
    ax.text(10.77, 3.24, r"Head B: $U_{\mathrm{model}}$", color="#92400E", ha="center", va="center", fontsize=6.9, fontweight="bold", zorder=4)
    ax.text(10.77, 2.94, "Stop-Grad Self-Error", color="#B45309", ha="center", va="center", fontsize=5.8, fontweight="bold", zorder=4)
    # Crisp pill badge inside Head B
    _box(ax, 10.02, 2.50, 1.50, 0.28, "#D97706", "#92400E", lw=0.7, r=0.06, zorder=3)
    ax.text(10.77, 2.64, "72.29% ErrAUC", color="white", ha="center", va="center", fontsize=5.6, fontweight="bold", zorder=5)
    ax.text(10.77, 2.10, r"$\mathrm{sg}([\mathbf{p}_{\mathrm{sort}}, H, \mathrm{margin}])$" + "\n" + r"Orthogonal ($\rho=-0.024$)", color="#78350F", ha="center", va="center", fontsize=5.7, zorder=4)

    # Arrows 2 -> 3 & 3a -> Heads A/B
    _arrow(ax, 7.20, 4.55, 7.82, 4.55, color="#2563EB", lw=1.6)
    _arrow(ax, 7.20, 2.65, 7.82, 4.22, color="#0891B2", lw=1.4)
    _arrow(ax, 8.95, 3.66, 8.77, 3.46, color="#6D28D9", lw=1.4)
    _arrow(ax, 10.55, 3.66, 10.77, 3.46, color="#D97706", lw=1.4, ls="--")
    ax.text(11.12, 3.56, "sg()", color="#B45309", fontsize=5.6, fontweight="bold", ha="center", va="center", zorder=6)

    # =========================================================================
    # MODULE 4: 36-Token Continuous Bridge & Qwen2.5-VL-7B LoRA
    # =========================================================================
    _box(ax, 12.20, 0.22, 4.68, 5.62, "#ECFDF5", "#059669", lw=1.5, r=0.14, zorder=1)
    ax.text(14.54, 5.62, "4. 36-Token Bridge & VLM LoRA", color="#065F46", ha="center", va="center", fontsize=8.0, fontweight="bold", zorder=3)

    # 4a: Rendered 36-Token Feature Heatmap
    _box(ax, 12.38, 4.02, 4.32, 1.40, "#FFFFFF", "#059669", lw=1.2, r=0.09, zorder=2)
    ax.imshow(tok_heat, extent=[12.46, 16.62, 4.08, 5.36], aspect="auto", zorder=3)

    # 4b: Qwen2.5-VL-7B + LoRA (r=32) + Choice-Token Softmax Entropy Bar
    _box(ax, 12.38, 2.24, 4.32, 1.54, "#FFFFFF", "#0D9488", lw=1.3, r=0.09, zorder=2)
    ax.text(13.86, 3.55, r"Qwen2.5-VL-7B + LoRA ($r=32$)", color="#0F172A", ha="center", va="center", fontsize=6.9, fontweight="bold", zorder=4)
    ax.text(13.86, 3.16, r"Prefix $[Z_{3D}\;(36) \mid \mathrm{RGB} \mid q]$", color="#0F766E", ha="center", va="center", fontsize=6.3, fontweight="bold", zorder=4)
    ax.text(13.86, 2.66, "Single-pass exact 4-way\nchoice-token softmax entropy\n" + r"$H(p_{\mathrm{LM}})$ fused w/ $\hat{U}_{\mathrm{model}}^{(3D)}$",
            color="#334155", ha="center", va="center", fontsize=5.85, zorder=4)
    # Embedded choice-token softmax bar on right side of box 4b
    ax.imshow(ent_bar, extent=[15.22, 16.62, 2.38, 3.60], aspect="auto", zorder=4)

    # 4c: Calibrated Dual-Uncertainty Output & 2x2 Safety Triage
    _box(ax, 12.38, 0.38, 4.32, 1.62, "#1E293B", "#0F172A", lw=1.2, r=0.09, zorder=2)
    ax.text(14.54, 1.82, r"Calibrated Output: $\{\mathrm{choice},\; \hat{m},\; U_{\mathrm{env}},\; U_{\mathrm{model}}\}$",
            color="#F8FAFC", ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=4)
    # Mini 2x2 color-coded safety triage grid inside 4c (2-line crisp labels, zero overflow!)
    cells = [
        (12.52, 1.08, "#059669", "L/L: Safe Execute\n75.9% acc | 0% haz"),
        (14.60, 1.08, "#7C3AED", "H/L: Slow Down\n60.9% acc | 49.8% haz"),
        (12.52, 0.48, "#D97706", "L/H: Model Abstain\n46.9% acc | 0% haz"),
        (14.60, 0.48, "#DC2626", "H/H: Dual Escalate\n42.9% acc | 65.2% haz"),
    ]
    for cx, cy, cc, clbl in cells:
        _box(ax, cx, cy, 1.96, 0.50, cc, "white", lw=0.6, r=0.06, alpha=0.94, zorder=3)
        ax.text(cx + 0.98, cy + 0.25, clbl, color="white", ha="center", va="center", fontsize=5.35, fontweight="bold", zorder=4)

    # Arrows 3 -> 4 & internal 4a -> 4b -> 4c
    _arrow(ax, 11.72, 4.55, 12.36, 4.65, color="#059669", lw=1.6)
    _arrow(ax, 14.54, 4.00, 14.54, 3.80, color="#059669", lw=1.5)
    _arrow(ax, 14.54, 2.22, 14.54, 2.02, color="#0F172A", lw=1.5)

    # =========================================================================
    # BOTTOM CONTROLLED COMPARISON STRIP + RGB HIGHWAY
    # =========================================================================
    _box(ax, 3.46, 0.22, 8.40, 1.02, "#FFFBEB", "#F59E0B", lw=1.1, r=0.10, ls="--", zorder=1)
    ax.text(7.66, 1.02, "Controlled Fairness & Dual-Branch Verification Protocol", color="#92400E", ha="center", va="center", fontsize=7.3, fontweight="bold", zorder=3)
    ax.text(7.66, 0.56,
            r"• Identically-Supervised RGB-Only LoRA: removes Modules 2–3 (same 14.5K split, same Qwen2.5-VL-7B LoRA $r=32$)"
            + "\n"
            + r"• Dual-Head QG-3DGC (Pure 3D): standalone 3D reasoner via Option-Contrastive RoI MCQ + Heads A/B (4.82M params)",
            color="#334155", ha="center", va="center", fontsize=6.15, zorder=3)

    # Clean pink RGB highway routing from Module 1c -> gap y=1.38 -> Module 4b
    ax.plot([2.98, 3.26, 3.26, 12.02, 12.02], [1.18, 1.18, 1.39, 1.39, 2.95], color="#DB2777", lw=1.6, zorder=5)
    _arrow(ax, 12.02, 2.95, 12.36, 2.95, color="#DB2777", lw=1.6, zorder=6)
    ax.text(7.66, 1.46, r"Front RGB $I_t$ + Prompt $q$ Highway", color="#BE185D", fontsize=5.8, fontweight="bold",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9), zorder=6)

    # Save to both paper/figures and paper_icml2027/figures
    fig.savefig(OUT_PAPER / "fig2_qg3dgc_architecture.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PAPER / "fig2_qg3dgc_architecture.png", bbox_inches="tight", dpi=300)
    fig.savefig(OUT_ICML / "figure2.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved top-conference rendered Figure 2 to paper/figures/ and paper_icml2027/figures/figure2.pdf")


if __name__ == "__main__":
    build_rendered_fig2()
