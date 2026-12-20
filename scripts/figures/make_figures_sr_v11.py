# -*- coding: utf-8 -*-
"""Generate all 7 publication-grade figures (600 dpi RGB PNG, PDF, and SVG).

Loads all numerical values directly from ``results_ssot/`` JSON/NPZ manifests
and writes outputs to ``figures_out/`` (configurable via environment variables).
"""
import csv
import json
import os
import pathlib
import random
import numpy as np
from scipy import stats as sp_stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib import font_manager
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE_OUT = pathlib.Path(os.environ.get("FIG_OUT_ROOT", str(REPO_ROOT)))
DATA_DIR = pathlib.Path(os.environ.get("RESULTS_SSOT_DIR", str(REPO_ROOT / "results_ssot")))
FIG_DIR = pathlib.Path(os.environ.get("FIG_OUT_DIR", str(BASE_OUT / "figures_out")))
FIG_DIR.mkdir(parents=True, exist_ok=True)

GRAPE_DIR = pathlib.Path(os.environ.get("DOMAIN_A_DIR", str(REPO_ROOT / "datasets" / "domain_a")))
ADATA_DIR = pathlib.Path(os.environ.get("DOMAIN_S_IMAGES_DIR", str(REPO_ROOT / "raw_data" / "domain_s" / "images")))
FRCNN_RUN = pathlib.Path(os.environ.get("FRCNN_RUN_DIR", str(REPO_ROOT / "runs" / "fasterrcnn")))
RETINA_RUN = pathlib.Path(os.environ.get("RETINA_RUN_DIR", str(REPO_ROOT / "runs" / "retinanet")))
FIELD_RAW = pathlib.Path(os.environ.get("FIELD_IMAGES_DIR", str(REPO_ROOT / "raw_data" / "field_images")))

_font_dir = os.path.join(os.environ.get("WINDIR", ""), "Fonts") if os.environ.get("WINDIR") else ""
_arial_ttf = os.path.join(_font_dir, "arial.ttf") if _font_dir else ""
for fp in ([os.path.join(_font_dir, f) for f in ("arial.ttf", "arialbd.ttf", "ariali.ttf")] if _font_dir else []):
    if os.path.isfile(fp):
        font_manager.fontManager.addfont(fp)

plt.rcParams.update({
    "font.family": "Arial" if (_arial_ttf and os.path.isfile(_arial_ttf)) else "DejaVu Sans",
    "mathtext.fontset": "stixsans",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
    "font.size": 7.5,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "legend.frameon": True,
    "legend.edgecolor": "#CCCCCC",
    "legend.facecolor": "white",
    "legend.framealpha": 0.94,
})

# Semantic Disease Stage Palette (Fig. 1, Fig. 4b)
C_BLUE = "#0072B2"
C_LBLUE = "#6BAED6"
C_RED = "#D55E00"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_GRAY = "#7A7A7A"

# Independent Dataset-Split Palette (Fig. 3a — decoupled from Disease Stages)
C_SPLIT_VAL = "#6B84B4"      # Steel Indigo (hatched)
C_SPLIT_VAL_DARK = "#2B4270"
C_SPLIT_TEST = "#9E2A47"     # Deep Burgundy (solid)
C_SPLIT_TEST_DARK = "#751730"

# Independent Metric Palette (Fig. 3b)
C_MET_50 = "#3D5A80"
C_MET_95 = "#4B9B8E"
C_MET_REC = "#C8963E"

CROSSBG_DIR = DATA_DIR / "crossbg"
CROSSBG_MATRIX = {
    f"{tag}_on_{b}": json.loads((CROSSBG_DIR / f"eval_{tag}_on_{b}.json").read_text(encoding="utf-8"))
    for tag in ("Base_paperA", "Proposed_paperA", "Base_trainABC", "Proposed_trainABC")
    for b in ("A", "B", "C", "S")
}
P1_2_100EP = json.loads((DATA_DIR / "p1_2_compute_matched_100ep.json").read_text(encoding="utf-8"))["models"]["proposed"]["domains"]
MULTISEED_VAL = json.loads((DATA_DIR / "multiseed_ablation.json").read_text(encoding="utf-8"))
P0_TESTA = json.loads((DATA_DIR / "p0_multiseed_testA.json").read_text(encoding="utf-8"))
P0_ABC = json.loads((DATA_DIR / "p0_multiabc_ood.json").read_text(encoding="utf-8"))
P0_3_CAM = json.loads((DATA_DIR / "p0_3_lsk_p4_cam_audit.json").read_text(encoding="utf-8"))
P0_3_NPZ = np.load(DATA_DIR / "p0_3_lsk_p4_cam_arrays.npz")
P1_1 = json.loads((DATA_DIR / "p1_1_cost_sensitive_calibration.json").read_text(encoding="utf-8"))
SUMMARY = {r["name"]: r for r in json.loads((DATA_DIR / "all_models_summary.json").read_text(encoding="utf-8"))}
TRACE = json.loads((DATA_DIR / "trace_diag.json").read_text(encoding="utf-8"))
TEST_CURVES = json.loads((DATA_DIR / "test_curves.json").read_text(encoding="utf-8"))
FRCNN_TEST = json.loads((DATA_DIR / "frcnn_test.json").read_text(encoding="utf-8"))
RETINA_TEST = json.loads((DATA_DIR / "retinanet_test.json").read_text(encoding="utf-8"))
REJECT = json.loads((DATA_DIR / "reject_metrics.json").read_text(encoding="utf-8"))
FIELD_DET = json.loads((DATA_DIR / "field_detections.json").read_text(encoding="utf-8"))
REC_CURVES = json.loads((DATA_DIR / "recovered_fig5_curves.json").read_text(encoding="utf-8"))
SPEED_T1 = json.loads((DATA_DIR / "tier1_v12" / "p1_6_7_speed_bench.json").read_text(encoding="utf-8"))
T1_SPEED_MAP = {r["name"]: r for r in SPEED_T1["e2e_n200_results"]}


def save_fig(fig, stem, out_dir=FIG_DIR):
    png_p = out_dir / f"{stem}.png"
    fig.savefig(png_p, dpi=600, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    with Image.open(png_p) as im:
        if im.mode != "RGB":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            if im.mode in ("RGBA", "LA"):
                bg.paste(im, mask=im.split()[-1])
            else:
                bg.paste(im.convert("RGB"))
            im_rgb = bg
        else:
            im_rgb = im.copy()
    im_rgb.save(png_p, format="PNG", dpi=(600, 600))
    print(f"[OK] {stem} (RGB 600 DPI)")


def panel_label(ax, letter, x=-0.14, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top", ha="left", color="black")


# ==============================================================================
# Figure 1: Dataset Synthesis, Whole-Leaf Annotations, & Bounding-Box Geometry
# ==============================================================================
def make_fig1():
    random.seed(7)
    classes = ["Fresh", "Stage-1", "Stage-2", "Stage-3"]
    per_cls = {k: [] for k in range(4)}
    for f in sorted((GRAPE_DIR / "train" / "images").glob("*.jpg")):
        lp = GRAPE_DIR / "train" / "labels" / f"{f.stem}.txt"
        first = lp.read_text(encoding="utf-8").splitlines()[0].split()
        per_cls[int(float(first[0]))].append(f.name)

    fig = plt.figure(figsize=(7.2, 5.15), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.36, 1.0], hspace=0.30)

    # Tight centered inner grid for portrait 3:4 leaves so inter-column gaps are compact
    gs_a_outer = gs[0].subgridspec(1, 3, width_ratios=[0.04, 0.92, 0.04], wspace=0.0)
    gs_a = gs_a_outer[0, 1].subgridspec(2, 4, hspace=0.06, wspace=0.05)
    cls_cols = [C_BLUE, C_TEAL, C_AMBER, C_RED]
    ax_a0 = None
    for k in range(4):
        fname = random.choice(per_cls[k])
        stem = os.path.splitext(fname)[0]
        _, cx, cy, bw, bh = map(float, (GRAPE_DIR / "train" / "labels" / f"{stem}.txt").read_text().split()[:5])
        im_s = Image.open(ADATA_DIR / fname).convert("RGB")
        im_a = Image.open(GRAPE_DIR / "train" / "images" / fname).convert("RGB")
        W, H = im_a.size
        x1, y1 = (cx - bw / 2) * W, (cy - bh / 2) * H
        x2, y2 = (cx + bw / 2) * W, (cy + bh / 2) * H

        for r_idx, im in enumerate([im_s, im_a]):
            ax = fig.add_subplot(gs_a[r_idx, k])
            ax.imshow(im)
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=cls_cols[k], linewidth=1.3))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("#888888")
            if r_idx == 0:
                ax.set_title(classes[k], fontsize=8.0, fontweight="bold", pad=3, color=cls_cols[k])
            if k == 0 and r_idx == 0:
                ax_a0 = ax
                ax.set_ylabel("Raw source (S)\nLight-studio bg", fontsize=7.0, fontweight="bold", labelpad=4)
            if k == 0 and r_idx == 1:
                ax.set_ylabel("Composite (A)\nSingle foliage bg", fontsize=7.0, fontweight="bold", labelpad=4)

    gs_b = gs[1].subgridspec(1, 2, wspace=0.30)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    xs, ys, ws, hs, areas, clss = [], [], [], [], [], []
    for sp in ["train", "valid", "test"]:
        for lp in (GRAPE_DIR / sp / "labels").glob("*.txt"):
            c, x, y, w, h = map(float, lp.read_text().split()[:5])
            clss.append(int(c)); xs.append(x); ys.append(y); ws.append(w); hs.append(h); areas.append(w * h)
    ws, hs, areas, clss = np.array(ws), np.array(hs), np.array(areas), np.array(clss)

    for k in range(4):
        m = clss == k
        ax_b1.scatter(ws[m], hs[m], s=5, alpha=0.35, color=cls_cols[k], edgecolors="none", label=classes[k])
    ax_b1.axvline(ws.mean(), color="#444444", ls="--", lw=0.8, zorder=1.5)
    ax_b1.axhline(hs.mean(), color="#444444", ls="--", lw=0.8, zorder=1.5)
    ax_b1.set_xlabel(r"Normalized width ($w$)", fontsize=7.5)
    ax_b1.set_ylabel(r"Normalized height ($h$)", fontsize=7.5)
    ax_b1.set_xlim(0.60, 0.94); ax_b1.set_ylim(0.64, 0.94)
    ax_b1.tick_params(labelsize=6.8)
    ax_b1.grid(True, color="#ECECEC", lw=0.5, zorder=0)
    leg_b1 = ax_b1.legend(fontsize=6.2, loc="lower right", markerscale=2.0, ncol=2, handletextpad=0.2,
                          columnspacing=0.6, facecolor="white", framealpha=1.0, edgecolor="#CCCCCC")
    leg_b1.set_zorder(8)
    ax_b1.text(0.03, 0.95,
               f"Center ($x, y$) = ({np.mean(xs):.4f}±{np.std(xs,ddof=1):.4f}, {np.mean(ys):.4f}±{np.std(ys,ddof=1):.4f})\n"
               f"Size ($w, h$) = ({ws.mean():.3f}±{ws.std(ddof=1):.3f}, {hs.mean():.3f}±{hs.std(ddof=1):.3f})",
               transform=ax_b1.transAxes, va="top", ha="left", fontsize=5.9, zorder=8,
               bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CCCCCC", lw=0.6, alpha=1.0))
    # Align panel labels a and b to the exact same figure x-coordinate
    fig.canvas.draw()
    x_left_fig = ax_b1.get_position().x0 - 0.088
    fig.text(x_left_fig, ax_a0.get_position().y1 + 0.028, "a", fontsize=10.5, fontweight="bold", va="top", ha="left", color="black")
    fig.text(x_left_fig, ax_b1.get_position().y1 + 0.028, "b", fontsize=10.5, fontweight="bold", va="top", ha="left", color="black")

    data_cls = [areas[clss == k] * 100 for k in range(4)]
    bp = ax_b2.boxplot(data_cls, labels=classes, widths=0.48, patch_artist=True,
                       showfliers=False, medianprops=dict(color="black", lw=1.2))
    for patch, col in zip(bp["boxes"], cls_cols):
        patch.set_facecolor(col); patch.set_alpha(0.65); patch.set_linewidth(0.75)
    for k in range(4):
        med = np.median(data_cls[k])
        whi_top = float(bp["whiskers"][2 * k + 1].get_ydata()[1])
        ax_b2.text(k + 1, max(med + 1.4, whi_top + 0.55), f"{med:.1f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax_b2.set_ylabel("Box-to-image area ratio (%)", fontsize=7.5)
    ax_b2.set_ylim(54, 76)
    ax_b2.tick_params(labelsize=6.8)
    ax_b2.grid(axis="y", color="#ECECEC", lw=0.5, zorder=0)
    q25_all, q75_all = np.percentile(areas * 100, [25, 75])
    ax_b2.text(0.04, 0.06, f"All 4,000 annotations:\nMedian area = {np.median(areas)*100:.1f}%  |  IQR = {q25_all:.1f}%–{q75_all:.1f}%",
               transform=ax_b2.transAxes, va="bottom", ha="left", fontsize=6.2, zorder=8,
               bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CCCCCC", lw=0.6, alpha=1.0))
    fig.text(ax_b2.get_position().x0 - 0.088, ax_b2.get_position().y1 + 0.028, "c",
             fontsize=10.5, fontweight="bold", va="top", ha="left", color="black")

    save_fig(fig, "Fig1_dataset_and_geometry")


# ==============================================================================
# Figure 2 (v1.2 REDESIGN): Nature-Grade Architectural Schematic (>=5 pt print)
# ==============================================================================
def make_fig2():
    fig, ax = plt.subplots(figsize=(8.0, 6.75), dpi=300)
    ax.set_xlim(0, 120); ax.set_ylim(0, 93.5); ax.axis("off")

    P_BB_BG, P_BB_HDR, P_BB_FILL, P_BB_EC = "#F2F7FC", "#1B4F72", "#D4E6F6", "#2E6F9E"
    P_FPN_BG, P_FPN_HDR, P_FPN_FILL, P_FPN_EC = "#F0F9F5", "#146C53", "#D2EFE2", "#248A6B"
    P_PAN_BG, P_PAN_HDR = "#FDF5F1", "#9C3213"
    P_LSK_FILL, P_LSK_EC = "#FBD6CC", "#C0392B"
    P_ECA_FILL, P_ECA_EC, P_ECA_HDR = "#FDEBD0", "#B9770E", "#9A6008"
    P_DET_BG, P_DET_HDR, P_DET_FILL, P_DET_EC = "#F6F1FA", "#5B2C6F", "#E6D6F0", "#76448A"
    P_CONV_FILL, P_CONV_EC = "#F2F4F7", "#8B95A5"
    P_OP_FILL, P_OP_EC = "#FFFFFF", "#5C6B7A"
    LINE_C = "#475569"

    def shadow_box(x, y, w, h, fc, ec, lw=0.80, rad=0.35, sh_dx=0.25, sh_dy=-0.25, z=3, pad=0.05):
        if sh_dx or sh_dy:
            ax.add_patch(FancyBboxPatch((x + sh_dx, y + sh_dy), w, h,
                                        boxstyle=f"round,pad={pad},rounding_size={rad}",
                                        fc="#00000014", ec="none", zorder=z - 1))
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle=f"round,pad={pad},rounding_size={rad}",
                                    fc=fc, ec=ec, lw=lw, zorder=z))

    def stage_card(x, y, w, h, title, bg, hdr_col, hdr_fs=6.8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.85",
                                    fc=bg, ec=hdr_col, lw=0.8, ls="-", alpha=0.92, zorder=1))
        ax.add_patch(FancyBboxPatch((x + 0.1, y + h - 3.1), w - 0.2, 3.0,
                                    boxstyle="round,pad=0.05,rounding_size=0.65",
                                    fc=hdr_col, ec="none", zorder=2))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="center",
                fontsize=hdr_fs, fontweight="bold", color="white", zorder=3)

    def node(x, y, w, h, txt, fc, ec, fs=6.2, bold=False, lw=0.80, accent=None, glyph=None, z=4, ls_txt=1.10):
        shadow_box(x, y, w, h, fc, ec, lw=lw, rad=0.35, sh_dx=0.22, sh_dy=-0.22, z=z, pad=0.05)
        if accent:
            ax.add_patch(FancyBboxPatch((x + 0.12, y + 0.12), 0.65, h - 0.24,
                                        boxstyle="round,pad=0.02,rounding_size=0.2",
                                        fc=accent, ec="none", zorder=z + 1))
        tx = x + w / 2 + (1.15 if glyph == "lsk" else (0.95 if glyph else (0.20 if accent else 0.0)))
        ax.text(tx, y + h / 2, txt, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color="#1A202C", linespacing=ls_txt, zorder=z + 2)
        if glyph == "ca":
            gx, gy = x + 1.65, y + h / 2
            ax.plot([gx - 0.58, gx + 0.58], [gy, gy], color=accent, lw=0.85, zorder=z + 2)
            ax.plot([gx, gx], [gy - 0.55, gy + 0.55], color=accent, lw=0.85, zorder=z + 2)
            ax.add_patch(Circle((gx, gy), 0.22, fc=accent, ec="none", zorder=z + 3))
        elif glyph == "eca":
            gx, gy = x + 1.65, y + h / 2
            for dx_b, bh_b in [(-0.50, 0.50), (-0.16, 0.92), (0.16, 0.70), (0.50, 0.42)]:
                ax.plot([gx + dx_b, gx + dx_b], [gy - bh_b / 2, gy + bh_b / 2], color=accent, lw=1.0, zorder=z + 2)
        elif glyph == "lsk":
            gx, gy = x + 1.78, y + h / 2
            ax.add_patch(Rectangle((gx - 0.72, gy - 0.72), 1.44, 1.44, fill=False, ec=accent, lw=0.80, ls="--", zorder=z + 2))
            ax.add_patch(Rectangle((gx - 0.34, gy - 0.34), 0.68, 0.68, fc=accent, ec="none", alpha=0.85, zorder=z + 3))
        elif glyph == "conv":
            gx, gy = x + 1.25, y + h / 2
            ax.add_patch(Rectangle((gx - 0.46, gy - 0.46), 0.92, 0.92, fill=False, ec="#64748B", lw=0.60, zorder=z + 2))
            ax.plot([gx - 0.46, gx + 0.46], [gy, gy], color="#94A3B8", lw=0.45, zorder=z + 2)
            ax.plot([gx, gx], [gy - 0.46, gy + 0.46], color="#94A3B8", lw=0.45, zorder=z + 2)

    def op_circle(cx, cy, sym, fc="white", ec=LINE_C, r=1.05, fs=6.8, z=6):
        ax.add_patch(Circle((cx, cy), r, fc=fc, ec=ec, lw=0.85, zorder=z))
        ax.text(cx, cy - 0.04, sym, ha="center", va="center", fontsize=fs, fontweight="bold", color=ec, zorder=z + 1)

    def arrow(p1, p2, ls="-", c=LINE_C, lw=0.90, rad=0.0, ms=6.8, z=5, sa=0.9, sb=0.9):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=ms,
                                     color=c, lw=lw, linestyle=ls, shrinkA=sa, shrinkB=sb,
                                     connectionstyle=f"arc3,rad={rad}", zorder=z))

    def draw_tensor_prism(x, y, w, h, d, fc, ec, z=4):
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=0.65, zorder=z))
        top_poly = Polygon([(x, y + h), (x + d, y + h + d * 0.7), (x + w + d, y + h + d * 0.7), (x + w, y + h)],
                           closed=True, fc=fc, ec=ec, lw=0.55, alpha=0.82, zorder=z)
        side_poly = Polygon([(x + w, y), (x + w + d, y + d * 0.7), (x + w + d, y + h + d * 0.7), (x + w, y + h)],
                            closed=True, fc=ec, ec=ec, lw=0.55, alpha=0.35, zorder=z)
        ax.add_patch(top_poly); ax.add_patch(side_poly)

    # Panel a vertical offset (+11.5) to give Panel b generous breathing room & >=6.5-7 pt formulas
    Y0 = 11.5
    prop_fps = T1_SPEED_MAP["Proposed"]["fps"]

    # Panel label a (clean Nature style matching Figs. 1, 3-6)
    ax.text(1.0, 80.6 + Y0, "a", fontsize=10.5, fontweight="bold", va="center", ha="left", color="#111111")
    ax.text(3.8, 80.6 + Y0, f"YOLOv8n-CA-ECA-LSK (24 Blocks 0–23  |  3.09M Params  |  8.43 GFLOPs  |  {prop_fps:.2f} FPS)",
            fontsize=7.3, fontweight="bold", va="center", ha="left", color="#1A202C")

    # ── 4 Stage Cards (all aligned cleanly to y=42.5 .. 90.1) ────────────────
    stage_card(1.0, 31.0 + Y0, 26.2, 47.6, "Backbone (C2f → C2fCA)", P_BB_BG, P_BB_HDR)
    stage_card(30.4, 31.0 + Y0, 22.8, 47.6, "FPN Neck (Top-Down)", P_FPN_BG, P_FPN_HDR)
    stage_card(56.6, 31.0 + Y0, 24.4, 47.6, "PAN Neck (Bottom-Up)", P_PAN_BG, P_PAN_HDR)
    stage_card(84.4, 31.0 + Y0, 34.6, 47.6, "Decoupled Heads (B23)", P_DET_BG, P_DET_HDR)

    # 1. Backbone Column
    bx, bw = 2.1, 24.0
    shadow_box(bx, 70.2 + Y0, bw, 4.3, "#FFFFFF", P_BB_HDR, lw=0.85, rad=0.35, sh_dx=0.2, sh_dy=-0.2, z=4)
    leaf_sample = GRAPE_DIR / "train" / "images" / "Stage-2_617.jpg"
    if leaf_sample.exists():
        im_in = Image.open(leaf_sample).convert("RGB").resize((46, 60), Image.Resampling.LANCZOS)
        ab = AnnotationBbox(OffsetImage(im_in, zoom=0.25), (bx + 2.4, 72.35 + Y0), frameon=True, pad=0.04,
                            bboxprops=dict(edgecolor=P_BB_HDR, lw=0.55), zorder=6)
        ax.add_artist(ab)
        ax.text(bx + 13.8, 72.35 + Y0, "Input Leaf Image\n640×640×3 (RGB)", ha="center", va="center",
                fontsize=6.2, fontweight="bold", color="#1A202C", zorder=6)
    else:
        ax.text(bx + bw / 2, 72.35 + Y0, "Input 640×640×3 (RGB)", ha="center", va="center", fontsize=6.3, fontweight="bold", zorder=6)

    bb_seq = [
        ("B0–1: 2× Conv 3×3/2 (32)", P_CONV_FILL, P_CONV_EC, False, None, "conv", "160²"),
        ("B2: C2fCA ×1 (32)", P_BB_FILL, P_BB_EC, True, P_BB_HDR, "ca", "160²"),
        ("B3: Conv 3×3/2 (64)", P_CONV_FILL, P_CONV_EC, False, None, "conv", "80²"),
        ("B4: C2fCA ×2 [P3]", P_BB_FILL, P_BB_EC, True, P_BB_HDR, "ca", "80²"),
        ("B5: Conv 3×3/2 (128)", P_CONV_FILL, P_CONV_EC, False, None, "conv", "40²"),
        ("B6: C2fCA ×2 [P4]", P_BB_FILL, P_BB_EC, True, P_BB_HDR, "ca", "40²"),
        ("B7: Conv 3×3/2 (256)", P_CONV_FILL, P_CONV_EC, False, None, "conv", "20²"),
        ("B8: C2fCA ×1 (256)", P_BB_FILL, P_BB_EC, True, P_BB_HDR, "ca", "20²"),
        ("B9: SPPF-ECA (256)", P_ECA_FILL, P_ECA_EC, True, P_ECA_HDR, "eca", "20²"),
    ]
    y_cur = 65.8 + Y0; step_y = 4.15; nh = 3.05; bb_ys = []
    for idx_b, (txt, fc, ec, bd, acc, gly, res_tag) in enumerate(bb_seq):
        node(bx, y_cur, bw - 3.0, nh, txt, fc, ec, fs=5.75, bold=bd, accent=acc, glyph=gly)
        ry_off = 1.15 if idx_b in (3, 5, 8) else 0.0
        ax.text(bx + bw - 1.4, y_cur + nh / 2 + ry_off, res_tag, ha="center", va="center",
                fontsize=5.6, color="#4A5568", fontweight="bold", zorder=6)
        bb_ys.append(y_cur)
        y_cur -= step_y
    arrow((bx + (bw - 3.0) / 2, 70.2 + Y0), (bx + (bw - 3.0) / 2, bb_ys[0] + nh))
    for i in range(len(bb_ys) - 1):
        arrow((bx + (bw - 3.0) / 2, bb_ys[i]), (bx + (bw - 3.0) / 2, bb_ys[i + 1] + nh))

    y_p3_bb = bb_ys[3] + nh / 2
    y_p4_bb = bb_ys[5] + nh / 2
    y_sppf = bb_ys[8] + nh / 2

    # 2. FPN Neck Column (Top-Down) + Compact Module Legend at Bottom (above y_sppf routing bus!)
    nx, nw = 31.6, 20.4
    node(nx, 68.4 + Y0, nw, 3.2, "B10–11: Upsample×2 + Cat", P_OP_FILL, P_OP_EC, fs=5.75)
    node(nx, 60.8 + Y0, nw, 3.5, "B12: C2fCA ×1 (128)", P_FPN_FILL, P_FPN_EC, fs=5.85, bold=True, accent=P_FPN_HDR, glyph="ca")
    node(nx, 53.2 + Y0, nw, 3.2, "B13–14: Upsample×2 + Cat", P_OP_FILL, P_OP_EC, fs=5.75)
    node(nx, 45.6 + Y0, nw, 3.5, "B15: C2fCA ×1 [P3]", P_FPN_FILL, P_FPN_EC, fs=5.85, bold=True, accent=P_FPN_HDR, glyph="ca")
    arrow((nx + nw / 2, 68.4 + Y0), (nx + nw / 2, 64.3 + Y0))
    arrow((nx + nw / 2, 60.8 + Y0), (nx + nw / 2, 56.4 + Y0))
    arrow((nx + nw / 2, 53.2 + Y0), (nx + nw / 2, 49.1 + Y0))

    shadow_box(nx, 34.4 + Y0, nw, 8.8, "#FFFFFF", "#B7D9CC", lw=0.7, rad=0.35, sh_dx=0, sh_dy=0, z=4)
    ax.text(nx + nw / 2, 41.9 + Y0, "Module Key", ha="center", va="center",
            fontsize=5.9, fontweight="bold", color=P_FPN_HDR, zorder=5)
    leg_items = [
        (39.8 + Y0, P_BB_FILL, P_BB_HDR, "C2fCA (8 blocks, +25.5k)"),
        (37.8 + Y0, P_ECA_FILL, P_ECA_HDR, "SPPF-ECA (B9, +5)"),
        (35.8 + Y0, P_LSK_FILL, P_LSK_EC, "LSKBlock (B19, +52.3k)"),
    ]
    for ly, lfc, lec, ltxt in leg_items:
        ax.add_patch(Rectangle((nx + 0.8, ly - 0.58), 1.8, 1.16, fc=lfc, ec=lec, lw=0.75, zorder=5))
        ax.text(nx + 3.2, ly, ltxt, ha="left", va="center", fontsize=5.55, color="#1A202C", zorder=5)

    # Skip connections Backbone -> FPN
    ax.plot([bx + bw - 2.9, 28.1, 28.1], [y_sppf, y_sppf, 70.5 + Y0], color=P_ECA_HDR, lw=0.95, ls="--", zorder=4)
    arrow((28.1, 70.5 + Y0), (nx, 70.5 + Y0), ls="--", c=P_ECA_HDR, lw=0.95)
    ax.plot([bx + bw - 2.9, 29.0, 29.0], [y_p4_bb, y_p4_bb, 69.3 + Y0], color=P_BB_HDR, lw=0.90, ls="--", zorder=4)
    arrow((29.0, 69.3 + Y0), (nx, 69.3 + Y0), ls="--", c=P_BB_HDR, lw=0.90)
    ax.plot([bx + bw - 2.9, 29.7, 29.7], [y_p3_bb, y_p3_bb, 54.8 + Y0], color=P_BB_HDR, lw=0.90, ls="--", zorder=4)
    arrow((29.7, 54.8 + Y0), (nx, 54.8 + Y0), ls="--", c=P_BB_HDR, lw=0.90)

    # 3. PAN Neck Column (Bottom-Up)
    px, pw = 57.9, 21.8
    node(px, 65.2 + Y0, pw, 3.2, "B16–17: Conv 3×3/2 + Cat", P_OP_FILL, P_OP_EC, fs=5.75)
    node(px, 57.6 + Y0, pw, 3.5, "B18: C2fCA ×1 (128)", P_FPN_FILL, P_FPN_EC, fs=5.85, bold=True, accent=P_FPN_HDR, glyph="ca")
    ax.add_patch(FancyBboxPatch((px - 0.45, 48.6 + Y0), pw + 0.9, 5.2,
                                boxstyle="round,pad=0.1,rounding_size=0.55",
                                fc="#FDEAE5", ec="#E74C3C", lw=1.05, ls=":", zorder=3))
    node(px, 49.2 + Y0, pw, 4.0, "B19: LSKBlock@P4\n23×23 RF | P4+P5 Hub", P_LSK_FILL, P_LSK_EC,
         fs=5.75, bold=True, lw=1.35, accent=P_LSK_EC, glyph="lsk", z=5)
    node(px, 41.2 + Y0, pw, 3.2, "B20–21: Conv 3×3/2 + Cat", P_OP_FILL, P_OP_EC, fs=5.75)
    node(px, 33.4 + Y0, pw, 3.5, "B22: C2fCA ×1 [P5]", P_FPN_FILL, P_FPN_EC, fs=5.85, bold=True, accent=P_FPN_HDR, glyph="ca")

    arrow((px + pw / 2, 65.2 + Y0), (px + pw / 2, 61.1 + Y0))
    arrow((px + pw / 2, 57.6 + Y0), (px + pw / 2, 53.2 + Y0))
    arrow((px + pw / 2, 49.2 + Y0), (px + pw / 2, 44.4 + Y0))
    arrow((px + pw / 2, 41.2 + Y0), (px + pw / 2, 36.9 + Y0))

    # FPN -> PAN & Backbone B9 -> PAN B20-21
    ax.plot([nx + nw, 54.6, 54.6], [62.55 + Y0, 62.55 + Y0, 67.3 + Y0], color=P_FPN_HDR, lw=0.90, ls="--", zorder=4)
    arrow((54.6, 67.3 + Y0), (px, 67.3 + Y0), ls="--", c=P_FPN_HDR, lw=0.90)
    ax.plot([nx + nw, 55.4, 55.4], [47.35 + Y0, 47.35 + Y0, 66.1 + Y0], color=LINE_C, lw=0.90, zorder=4)
    arrow((55.4, 66.1 + Y0), (px, 66.1 + Y0), c=LINE_C, lw=0.90)
    ax.plot([bx + bw - 2.9, 28.1, 28.1, 55.8, 55.8], [y_sppf, y_sppf, 32.3 + Y0, 32.3 + Y0, 42.8 + Y0], color=P_ECA_HDR, lw=0.95, ls="--", zorder=4)
    arrow((55.8, 42.8 + Y0), (px, 42.8 + Y0), ls="--", c=P_ECA_HDR, lw=0.95)
    ax.scatter([28.1], [y_sppf], s=12, color=P_ECA_HDR, zorder=6)

    # 4. Decoupled Heads & Output Column
    dx, dw = 85.8, 29.8
    draw_tensor_prism(dx + 0.4, 68.1 + Y0, 2.7, 3.2, 0.8, "#C5B0D5", P_DET_HDR, z=5)
    node(dx + 4.5, 67.6 + Y0, dw - 4.5, 4.6, "Detect P3 (80×80×64)\nReg (DFL)  |  Cls (4-stage)",
         P_DET_FILL, P_DET_EC, fs=6.1, bold=True, accent=P_DET_HDR)
    draw_tensor_prism(dx + 0.7, 56.6 + Y0, 2.3, 2.6, 1.0, "#F5B7B1", P_LSK_EC, z=5)
    node(dx + 4.5, 56.0 + Y0, dw - 4.5, 4.6, "Detect P4 (40×40×128)\nLSK-Enhanced Mid-Scale",
         "#F8E1EE", P_LSK_EC, fs=6.1, bold=True, lw=1.15, accent=P_LSK_EC)
    draw_tensor_prism(dx + 1.0, 45.2 + Y0, 1.9, 2.1, 1.1, "#D2B4DE", P_DET_HDR, z=5)
    node(dx + 4.5, 44.4 + Y0, dw - 4.5, 4.6, "Detect P5 (20×20×256)\nPrimary Whole-Leaf Head",
         P_DET_FILL, P_DET_EC, fs=6.1, bold=True, accent=P_DET_HDR)

    ax.plot([nx + nw, 53.7, 53.7], [47.35 + Y0, 47.35 + Y0, 69.9 + Y0], color=P_DET_HDR, lw=1.0, zorder=4)
    ax.scatter([53.7], [47.35 + Y0], s=12, color=P_DET_HDR, zorder=6)
    arrow((53.7, 69.9 + Y0), (dx + 0.3, 69.9 + Y0), c=P_DET_HDR, lw=1.0)
    ax.plot([px + pw, 82.4, 82.4], [51.2 + Y0, 51.2 + Y0, 58.3 + Y0], color=P_LSK_EC, lw=1.25, zorder=4)
    arrow((82.4, 58.3 + Y0), (dx + 0.6, 58.3 + Y0), c=P_LSK_EC, lw=1.25)
    ax.plot([px + pw, 83.2, 83.2], [35.15 + Y0, 35.15 + Y0, 46.7 + Y0], color=P_DET_HDR, lw=1.0, zorder=4)
    arrow((83.2, 46.7 + Y0), (dx + 0.9, 46.7 + Y0), c=P_DET_HDR, lw=1.0)

    bus_x = dx + dw + 1.7
    for hy, hc in [(69.9 + Y0, P_DET_HDR), (58.3 + Y0, P_LSK_EC), (46.7 + Y0, P_DET_HDR)]:
        ax.plot([dx + dw, bus_x], [hy, hy], color=hc, lw=0.95, zorder=4)
    ax.plot([bus_x, bus_x], [69.9 + Y0, 36.2 + Y0], color=P_DET_HDR, lw=1.05, zorder=4)
    arrow((bus_x, 36.2 + Y0), (dx + dw - 0.3, 36.2 + Y0), c=P_DET_HDR, lw=1.05)

    shadow_box(dx + 0.3, 32.5 + Y0, dw - 0.8, 6.8, "#FFFFFF", P_DET_HDR, lw=0.95, rad=0.45, z=5)
    ax.text(dx + dw / 2, 37.6 + Y0, "Multi-Scale NMS + Ordinal Grading", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=P_DET_HDR, zorder=6)
    pill_specs = [("Fresh", C_BLUE), ("Stage-1", C_TEAL), ("Stage-2", C_AMBER), ("Stage-3", C_RED)]
    pw_p = 6.55
    for pi, (plbl, pcol) in enumerate(pill_specs):
        px_p = dx + 1.0 + pi * (pw_p + 0.55)
        ax.add_patch(FancyBboxPatch((px_p, 33.4 + Y0), pw_p, 2.3, boxstyle="round,pad=0.05,rounding_size=0.35",
                                    fc=pcol, ec="none", alpha=0.92, zorder=6))
        ax.text(px_p + pw_p / 2, 34.55 + Y0, plbl, ha="center", va="center", fontsize=5.9,
                fontweight="bold", color="white", zorder=7)

    # ── Bottom Micro-Block Visual Schematics (y=0.6 .. 40.3, zero-collision planar layout) ──
    ax.text(1.0, 40.3, "b", fontsize=10.5, fontweight="bold", va="center", ha="left", color="#111111")
    ax.text(3.8, 40.3, "Attention Module Computational Graphs",
            fontsize=7.3, fontweight="bold", va="center", ha="left", color="#1A202C")

    CARD_Y, CARD_H = 11.4, 27.4

    # Card 1: C2fCA (x=1.0 .. 40.8, w=39.8)
    c1x, c1w = 1.0, 39.8
    stage_card(c1x, CARD_Y, c1w, CARD_H, "C2fCA | Spatial (+25.5k params, 8 blocks)", "#F5F9FD", P_BB_HDR, hdr_fs=6.4)
    node(c1x + 0.8, 20.6, 4.0, 5.6, "C2f\nOut\n" + r"$\mathbf{X}$", "#FFFFFF", P_BB_HDR, fs=5.8, bold=True)
    ax.plot([c1x + 2.8, c1x + 2.8, c1x + 33.0], [26.25, 32.8, 32.8], color=P_BB_HDR, lw=0.90, zorder=4)
    arrow((c1x + 33.0, 32.8), (c1x + 33.0, 24.55), c=P_BB_HDR, lw=0.90, ms=6.0, sa=0.2, sb=0.6)
    node(c1x + 6.2, 24.8, 6.3, 4.8, "AvgPool\n(" + r"$H\times 1$" + ")", P_BB_FILL, P_BB_EC, fs=5.8, bold=True)
    node(c1x + 6.2, 17.2, 6.3, 4.8, "AvgPool\n(" + r"$1\times W$" + ")", P_BB_FILL, P_BB_EC, fs=5.8, bold=True)
    arrow((c1x + 4.85, 24.4), (c1x + 6.15, 27.1), c=LINE_C, ms=5.8, sa=0.8, sb=0.8)
    arrow((c1x + 4.85, 22.4), (c1x + 6.15, 19.7), c=LINE_C, ms=5.8, sa=0.8, sb=0.8)
    op_circle(c1x + 14.8, 23.4, "C", fc="#FFFFFF", ec=P_BB_HDR, r=1.08, fs=6.4)
    arrow((c1x + 12.55, 27.2), (c1x + 13.85, 24.2), c=LINE_C, ms=5.6, sa=0.8, sb=0.8)
    arrow((c1x + 12.55, 19.6), (c1x + 13.85, 22.6), c=LINE_C, ms=5.6, sa=0.8, sb=0.8)
    node(c1x + 17.1, 18.8, 6.8, 9.2, "Conv1×1\n" + r"$C\to C_{\mathrm{mid}}$" + "\nBN+SiLU", "#EBF4FB", P_BB_EC, fs=5.8, bold=True, ls_txt=1.22)
    arrow((c1x + 15.9, 23.4), (c1x + 17.05, 23.4), c=LINE_C, ms=5.6, sa=0.4, sb=0.8)
    node(c1x + 25.3, 24.7, 5.5, 5.1, "1×1+" + r"$\sigma$" + "\n" + r"$\mathbf{a}^h$", P_BB_FILL, P_BB_EC, fs=5.75, bold=True, ls_txt=1.20)
    node(c1x + 25.3, 17.0, 5.5, 5.1, "1×1+" + r"$\sigma^\top$" + "\n" + r"$\mathbf{a}^w$", P_BB_FILL, P_BB_EC, fs=5.75, bold=True, ls_txt=1.22)
    arrow((c1x + 23.95, 24.8), (c1x + 25.25, 27.1), c=LINE_C, ms=5.6, sa=0.8, sb=0.8)
    arrow((c1x + 23.95, 22.0), (c1x + 25.25, 19.7), c=LINE_C, ms=5.6, sa=0.8, sb=0.8)
    op_circle(c1x + 33.0, 23.4, "×", fc="#FFF7E6", ec=P_BB_HDR, r=1.10, fs=7.8)
    arrow((c1x + 30.85, 27.2), (c1x + 32.05, 24.25), c=LINE_C, ms=5.6, sa=0.8, sb=0.8)
    arrow((c1x + 30.85, 19.6), (c1x + 32.05, 22.55), c=LINE_C, ms=5.6, sa=0.8, sb=0.8)
    node(c1x + 35.1, 20.6, 3.9, 5.6, r"$\mathbf{Y}_{\mathrm{CA}}$", "#D4E6F6", P_BB_HDR, fs=6.4, bold=True)
    arrow((c1x + 34.12, 23.4), (c1x + 35.05, 23.4), c=P_BB_HDR, ms=5.8, sa=0.4, sb=0.8)
    ax.text(c1x + c1w / 2, 13.4, "Directional 1D pooling along leaf margins",
            ha="center", va="center", fontsize=6.0, style="italic", color="#475569", zorder=5)

    # Card 2: SPPF-ECA (B9) (x=41.8 .. 75.6, w=33.8) — generous inter-box gaps & wide Y_ECA box
    c2x, c2w = 41.8, 33.8
    stage_card(c2x, CARD_Y, c2w, CARD_H, "SPPF-ECA (B9) | Channel (+5 params)", "#FFFBF3", P_ECA_HDR, hdr_fs=6.3)
    node(c2x + 0.8, 20.1, 6.2, 6.6, "SPPF\nk=5, n=3\n" + r"$\mathbf{X}_{\mathrm{SPPF}}$", P_ECA_FILL, P_ECA_EC, fs=5.55, bold=True, ls_txt=1.18)
    ax.plot([c2x + 3.9, c2x + 3.9, c2x + 26.5], [26.75, 31.8, 31.8], color=P_ECA_HDR, lw=0.90, zorder=4)
    arrow((c2x + 26.5, 31.8), (c2x + 26.5, 24.55), c=P_ECA_HDR, lw=0.90, ms=6.0, sa=0.2, sb=0.6)
    node(c2x + 8.5, 20.8, 4.8, 5.2, "GAP\n256×1", "#FFFFFF", P_ECA_EC, fs=5.6, bold=True, ls_txt=1.18)
    node(c2x + 14.8, 20.1, 5.4, 6.6, "Conv1D\nk=5\nno bias", P_ECA_FILL, P_ECA_EC, fs=5.55, bold=True, ls_txt=1.18)
    node(c2x + 21.6, 21.3, 2.4, 4.2, r"$\sigma$", "#FFF3CD", P_ECA_EC, fs=6.8, bold=True)
    op_circle(c2x + 26.5, 23.4, "×", fc="#FFF7E6", ec=P_ECA_HDR, r=1.08, fs=7.6)
    node(c2x + 28.8, 20.6, 4.1, 5.6, r"$\mathbf{Y}_{\mathrm{ECA}}$", P_ECA_FILL, P_ECA_HDR, fs=6.1, bold=True)
    arrow((c2x + 7.08, 23.4), (c2x + 8.42, 23.4), c=LINE_C, ms=5.5, sa=0.8, sb=0.8)
    arrow((c2x + 13.38, 23.4), (c2x + 14.72, 23.4), c=LINE_C, ms=5.5, sa=0.8, sb=0.8)
    arrow((c2x + 20.28, 23.4), (c2x + 21.52, 23.4), c=LINE_C, ms=5.5, sa=0.8, sb=0.8)
    arrow((c2x + 24.08, 23.4), (c2x + 25.40, 23.4), c=LINE_C, ms=5.5, sa=0.8, sb=0.6)
    arrow((c2x + 27.60, 23.4), (c2x + 28.72, 23.4), c=P_ECA_HDR, ms=5.5, sa=0.5, sb=0.8)
    ax.text(c2x + c2w / 2, 13.4, "No channel squeeze (in = out = 1)",
            ha="center", va="center", fontsize=6.0, style="italic", color="#475569", zorder=5)

    # Card 3: LSKBlock@P4 (B19) (x=76.6 .. 119.0, w=42.4) — planar 2-tier flow, zero crossings, explicit U1->S1,S2 skip
    c3x, c3w = 76.6, 42.4
    stage_card(c3x, CARD_Y, c3w, CARD_H, "LSKBlock@P4 (B19) | Scale (+52.3k, 23×23 RF)", "#FEF6F5", P_LSK_EC, hdr_fs=6.2)

    # Top tier (y=25.8..31.6, h=5.8, cy=28.7): X -> U1 -> U2 -> 1x1 C/2 (S1, S2)
    node(c3x + 0.9, 25.8, 4.7, 5.8, r"$\mathbf{X}$" + "\n(128)", "#FFFFFF", P_LSK_EC, fs=5.8, bold=True, ls_txt=1.18)
    node(c3x + 7.4, 25.8, 9.0, 5.8, "1×1→DW5\nBN+SiLU\n" + r"$(\mathbf{U}_1)$", P_LSK_FILL, P_LSK_EC, fs=5.45, bold=True, ls_txt=1.16)
    node(c3x + 18.2, 25.8, 9.8, 5.8, "DW7 (r=3)\nBN+SiLU\n" + r"$(\mathbf{U}_2, 23^2)$", "#F7B9AA", P_LSK_EC, fs=5.45, bold=True, ls_txt=1.16)
    node(c3x + 29.8, 25.8, 8.2, 5.8, "1×1 C/2\n" + r"$(\mathbf{S}_1,\mathbf{S}_2)$", "#FFFFFF", P_LSK_EC, fs=5.75, bold=True, ls_txt=1.18)
    arrow((c3x + 5.68, 28.7), (c3x + 7.32, 28.7), c=LINE_C, ms=5.6, sa=0.8, sb=0.8)
    arrow((c3x + 16.48, 28.7), (c3x + 18.12, 28.7), c=LINE_C, ms=5.6, sa=0.8, sb=0.8)
    arrow((c3x + 28.08, 28.7), (c3x + 29.72, 28.7), c=LINE_C, ms=5.6, sa=0.8, sb=0.8)

    # Explicit parallel branch U1 -> 1x1 C/2 (S1, S2) cleanly arched ABOVE DW7 (y=33.85)
    ax.plot([c3x + 11.9, c3x + 11.9, c3x + 33.9], [31.68, 33.85, 33.85], color=P_LSK_EC, lw=0.95, zorder=4)
    arrow((c3x + 33.9, 33.85), (c3x + 33.9, 31.68), c=P_LSK_EC, lw=0.95, ms=5.8, sa=0.2, sb=0.6)
    ax.text(c3x + 23.1, 33.85, r"$\mathbf{U}_1$ branch", ha="center", va="center", fontsize=5.4, fontweight="bold",
            color=P_LSK_EC, zorder=6, bbox=dict(boxstyle="round,pad=0.14", fc="#FEF6F5", ec="none", alpha=1.0))

    # Middle corridor (y=23.2): (S1, S2) feeds both Softmax Gate and Sigma fusion
    ax.plot([c3x + 33.9, c3x + 33.9, c3x + 13.0], [25.72, 23.25, 23.25], color=LINE_C, lw=0.90, zorder=4)
    arrow((c3x + 13.0, 23.25), (c3x + 13.0, 21.02), c=LINE_C, lw=0.90, ms=5.6, sa=0.2, sb=0.6)
    arrow((c3x + 23.4, 23.25), (c3x + 23.4, 18.88), c=LINE_C, lw=0.90, ms=5.6, sa=0.2, sb=0.6)
    ax.scatter([c3x + 23.4], [23.25], s=11, color=LINE_C, zorder=6)
    ax.text(c3x + 28.7, 23.25, r"$\mathbf{S}_1,\mathbf{S}_2$", ha="center", va="center", fontsize=5.4, fontweight="bold",
            color="#334155", zorder=6, bbox=dict(boxstyle="round,pad=0.12", fc="#FEF6F5", ec="none", alpha=1.0))

    # Bottom tier (y=14.6..20.9, h=6.3, cy=17.75): Gate -> Sigma -> 1x1, BN -> + -> SiLU Y_LSK
    node(c3x + 5.2, 14.6, 15.6, 6.3, "[Mean, Max]\n→ Conv7×7\n→ Softmax " + r"$(\mathbf{G}_1,\mathbf{G}_2)$",
         "#FFF0EC", P_LSK_EC, fs=5.35, bold=True, ls_txt=1.18)
    op_circle(c3x + 23.4, 17.75, r"$\Sigma$", fc="#FFF7E6", ec=P_LSK_EC, r=1.06, fs=7.0)
    arrow((c3x + 20.88, 17.75), (c3x + 22.32, 17.75), c=P_LSK_EC, ms=5.5, sa=0.6, sb=0.5)

    node(c3x + 25.9, 15.0, 4.4, 5.5, "1×1,\nBN", "#FFFFFF", P_LSK_EC, fs=5.75, bold=True, ls_txt=1.18)
    arrow((c3x + 24.48, 17.75), (c3x + 25.82, 17.75), c=LINE_C, ms=5.5, sa=0.5, sb=0.6)

    op_circle(c3x + 32.8, 17.75, "+", fc="#FBD6CC", ec=P_LSK_EC, r=1.06, fs=7.8)
    arrow((c3x + 30.38, 17.75), (c3x + 31.72, 17.75), c=LINE_C, ms=5.5, sa=0.6, sb=0.5)

    node(c3x + 35.4, 15.0, 5.9, 5.5, "SiLU\n" + r"$\mathbf{Y}_{\mathrm{LSK}}$", P_LSK_FILL, P_LSK_EC, fs=5.8, bold=True, ls_txt=1.18)
    arrow((c3x + 33.88, 17.75), (c3x + 35.32, 17.75), c=P_LSK_EC, ms=5.5, sa=0.5, sb=0.6)

    # Outer additive residual skip X -> + cleanly routed along left & bottom rail (y=12.6, zero crossings!)
    ax.plot([c3x + 3.25, c3x + 3.25, c3x + 32.8], [25.72, 12.65, 12.65], color=P_LSK_EC, lw=0.95, zorder=4)
    arrow((c3x + 32.8, 12.65), (c3x + 32.8, 16.65), c=P_LSK_EC, lw=0.95, ms=5.8, sa=0.2, sb=0.5)
    ax.text(c3x + 17.5, 12.65, r"outer residual $\mathbf{X}$", ha="center", va="center", fontsize=5.35, style="italic",
            color=P_LSK_EC, zorder=6, bbox=dict(boxstyle="round,pad=0.14", fc="#FEF6F5", ec="none", alpha=1.0))

    # Full-width Bottom Formula Strip (y=0.6..10.2, h=9.6) — prints at ~6.9 pt in PDF page 5!
    shadow_box(1.0, 0.6, 118.0, 9.6, "#FFFFFF", "#CBD5E1", lw=0.80, rad=0.55, sh_dx=0, sh_dy=0, z=4, pad=0.06)
    formula_rows = [
        (8.15, P_BB_HDR, "C2fCA",
         r"$\mathbf{Y}_{\mathrm{CA}} = \mathbf{X}\odot \mathbf{a}^h\odot \mathbf{a}^w, \quad C_{\mathrm{mid}} = \max(8, \lfloor C/32 \rfloor)$"),
        (5.40, P_ECA_HDR, "SPPF-ECA",
         r"$\mathbf{Y}_{\mathrm{ECA}} = \mathbf{X}_{\mathrm{SPPF}}\odot \sigma\!\left(\mathrm{Conv1D}_{k=5}\!\left(\mathrm{GAP}(\mathbf{X}_{\mathrm{SPPF}})\right)\right)$"),
        (2.65, P_LSK_EC, "LSKBlock@P4",
         r"$\mathbf{Y}_{\mathrm{LSK}} = \mathrm{SiLU}\!\left(\mathrm{BN}\!\left(\mathrm{Conv}_{1\times 1}(\mathbf{G}_1\odot\mathbf{S}_1+\mathbf{G}_2\odot\mathbf{S}_2)\right)+\mathbf{X}\right)$"),
    ]
    for fy, fcol, ftag, feq in formula_rows:
        ax.add_patch(FancyBboxPatch((2.2, fy - 0.92), 14.2, 1.84, boxstyle="round,pad=0.04,rounding_size=0.35",
                                    fc=fcol, ec="none", alpha=0.92, zorder=5))
        ax.text(9.3, fy, ftag, ha="center", va="center", fontsize=7.4, fontweight="bold", color="white", zorder=6)
        ax.text(18.0, fy, feq, ha="left", va="center", fontsize=8.8, color="#1A202C", zorder=6)

    save_fig(fig, "Fig2_architecture")


# ==============================================================================
# Figure 3: Multi-seed Ablation (Color-Harmonized), LSK, Curves, Pareto
# ==============================================================================
def make_fig3():
    fig = plt.figure(figsize=(7.6, 6.45), dpi=300)
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28)

    # Panel a: Independent Split Palette (Steel Indigo vs. Deep Burgundy — decoupled from Fig. 1!)
    ax1 = fig.add_subplot(gs[0, 0])
    ms_v = MULTISEED_VAL["configs"]
    ms_t = P0_TESTA["testA_multiseed"]
    matched_seeds = ("0", "90", "200")
    v_base3 = np.array([ms_v["base"]["per_seed"][s] for s in matched_seeds], dtype=float)
    v_prop3 = np.array([ms_v["CA+ECA+LSK"]["per_seed"][s] for s in matched_seeds], dtype=float)
    t_base3 = np.array([ms_t["base"]["per_seed"][s]["mAP50"] for s in matched_seeds], dtype=float)
    t_prop3 = np.array([ms_t["CA+ECA+LSK"]["per_seed"][s]["mAP50"] for s in matched_seeds], dtype=float)
    val_diff = float(np.mean(v_prop3 - v_base3))
    _, val_p = sp_stats.ttest_rel(v_prop3, v_base3)
    test_diff = float(np.mean(t_prop3 - t_base3))
    _, test_p = sp_stats.ttest_rel(t_prop3, t_base3)
    cfgs = ["base", "CA", "CA+ECA", "CA+ECA+LSK"]
    xlabs = ["YOLOv8n\n(n=5)", "+C2fCA\n(n=3)", "+C2fCA+ECA\n(n=3)", "Proposed\n(n=3)"]
    v_means = [ms_v[c]["mean"] for c in cfgs]
    v_stds = [ms_v[c]["std"] for c in cfgs]
    t_means = [ms_t[c]["mAP50_mean"] for c in cfgs]
    t_stds = [ms_t[c]["mAP50_std"] for c in cfgs]
    x = np.arange(4); wb = 0.34
    ax1.bar(x - wb / 2, v_means, yerr=v_stds, width=wb, capsize=2.4, color=C_SPLIT_VAL, alpha=0.86,
            edgecolor="black", linewidth=0.6, hatch="///", error_kw=dict(lw=0.8, capthick=0.8),
            label="Validation (N=400)", zorder=3)
    ax1.bar(x + wb / 2, t_means, yerr=t_stds, width=wb, capsize=2.4, color=C_SPLIT_TEST, alpha=0.88,
            edgecolor="black", linewidth=0.6, error_kw=dict(lw=0.8, capthick=0.8),
            label="Test A (N=800)", zorder=3)

    v_b3 = float(np.mean(v_base3))
    t_b3 = float(np.mean(t_base3))
    # Unified high-contrast white-backed charcoal dashed reference markers matching legend icon
    ax1.plot([-wb + 0.02, -0.02], [v_b3, v_b3], color="white", ls="-", lw=2.3, zorder=5)
    ax1.plot([-wb + 0.02, -0.02], [v_b3, v_b3], color="#111111", ls="--", lw=1.25, zorder=6,
             label=f"Matched 3-seed base ({v_b3:.2f} / {t_b3:.2f})")
    ax1.plot([0.02, wb - 0.02], [t_b3, t_b3], color="white", ls="-", lw=2.3, zorder=5)
    ax1.plot([0.02, wb - 0.02], [t_b3, t_b3], color="#111111", ls="--", lw=1.25, zorder=6)

    for i, c in enumerate(cfgs):
        v_pts = list(ms_v[c]["per_seed"].values())
        t_pts = [ms_t[c]["per_seed"][s]["mAP50"] for s in sorted(ms_t[c]["per_seed"].keys(), key=int)]
        ax1.scatter(np.linspace(i - wb / 2 - 0.065, i - wb / 2 + 0.065, len(v_pts)), v_pts,
                    color="#111111", s=10.5, zorder=6, edgecolors="white", linewidths=0.35)
        ax1.scatter(np.linspace(i + wb / 2 - 0.065, i + wb / 2 + 0.065, len(t_pts)), t_pts,
                    color="#111111", s=10.5, zorder=6, edgecolors="white", linewidths=0.35)
        vy_top = max(v_means[i] + v_stds[i], max(v_pts)) + 0.40
        ty_top = max(t_means[i] + t_stds[i], max(t_pts)) + 0.40
        vx_pos = i - wb / 2 - (0.04 if i == 1 else 0.0)
        tx_pos = i + wb / 2 + (0.07 if i in (1, 2) else 0.0)
        ax1.text(vx_pos, vy_top, f"{v_means[i]:.2f}", ha="center", va="bottom",
                 fontsize=6.0, color=C_SPLIT_VAL_DARK, fontweight="bold")
        ax1.text(tx_pos, ty_top, f"{t_means[i]:.2f}", ha="center", va="bottom",
                 fontsize=6.0, color=C_SPLIT_TEST_DARK, fontweight="bold")

    p_bonf_raw = min(1.0, 3.0 * float(test_p))
    ax1.plot([0 + wb/2, 0 + wb/2, 3 + wb/2, 3 + wb/2], [98.10, 98.36, 98.36, 98.10], lw=0.8, color=C_SPLIT_TEST)
    ax1.text(1.5 + wb/2, 98.42,
             f"Matched 3-seed Δ: +{test_diff:.2f} pp ($p$={float(test_p):.3f}*, $p_{{\\mathrm{{adj}}}}$={p_bonf_raw:.3f}*)",
             ha="center", va="bottom", fontsize=5.8, color=C_SPLIT_TEST_DARK, fontweight="bold")
    ax1.plot([0 - wb/2, 0 - wb/2, 3 - wb/2, 3 - wb/2], [99.55, 99.80, 99.80, 99.55], lw=0.8, color=C_SPLIT_VAL_DARK)
    ax1.text(1.5 - wb/2, 99.86,
             f"Val matched 3-seed Δ: +{val_diff:.2f} pp ($p$={float(val_p):.3f}*)",
             ha="center", va="bottom", fontsize=5.8, color=C_SPLIT_VAL_DARK)
    ax1.set_xticks(x); ax1.set_xticklabels(xlabs, fontsize=6.5)
    ax1.set_ylabel("Multi-seed mAP@0.5 (%)", fontsize=7.4)
    ax1.set_ylim(89.8, 101.4); ax1.set_yticks([90, 92, 94, 96, 98, 100])
    ax1.tick_params(labelsize=6.6); ax1.grid(axis="y", color="#ECECEC", lw=0.5, zorder=0)
    ax1.legend(fontsize=5.8, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False,
               handlelength=1.2, columnspacing=0.6, labelspacing=0.22)
    panel_label(ax1, "a", x=-0.18, y=1.20)

    # Panel b: LSK placement (Legend cleanly above plot; LSKBlock@P4 unified with Table S2 & text)
    ax2 = fig.add_subplot(gs[0, 1])
    lsk = TRACE["lsk_pos"]
    order = ["LSK-S@P3", "LSK-S@P4", "LSK-S@P5", "LSK@P4+P3(双插入)", "LSK@P4(本文)"]
    xl2 = ["LSK-S\n@P3", "LSK-S\n@P4", "LSK-S\n@P5", "LSK\n@P4+P3\n(Dual)", "LSKBlock@P4\n(Proposed)"]
    m50 = [round(lsk[k]["m50"], 2) for k in order]
    m95 = [round(lsk[k]["m"], 2) for k in order]
    rec = [round(lsk[k]["R"], 2) for k in order]
    x2 = np.arange(5); w2 = 0.25
    ax2.bar(x2 - w2, m50, w2, label="mAP@0.5", color=C_MET_50, edgecolor="black", lw=0.5, zorder=3)
    ax2.bar(x2, m95, w2, label="mAP@0.5:0.95", color=C_MET_95, edgecolor="black", lw=0.5, zorder=3)
    ax2.bar(x2 + w2, rec, w2, label="Recall", color=C_MET_REC, edgecolor="black", lw=0.5, zorder=3)
    for i in range(5):
        ax2.text(i - w2, m50[i] + 0.18, f"{m50[i]:.2f}", ha="center", va="bottom", fontsize=5.9, rotation=90)
        ax2.text(i, m95[i] + 0.18, f"{m95[i]:.2f}", ha="center", va="bottom", fontsize=5.9, rotation=90)
        ax2.text(i + w2, rec[i] + 0.18, f"{rec[i]:.2f}", ha="center", va="bottom", fontsize=5.9, rotation=90)
    ax2.set_xticks(x2); ax2.set_xticklabels(xl2, fontsize=5.8)
    ax2.set_xlim(-0.55, 4.70)
    ax2.set_ylabel("Validation score (%)", fontsize=7.4)
    ax2.set_ylim(84.8, 100.3)
    ax2.tick_params(labelsize=6.6); ax2.grid(axis="y", color="#ECECEC", lw=0.5, zorder=0)
    ax2.legend(fontsize=6.0, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False,
               handletextpad=0.3, columnspacing=0.65)
    panel_label(ax2, "b", x=-0.16, y=1.20)

    # Panel c: Uniformly smoothed 300-epoch validation mAP@0.5 curves (all 8 detectors)
    ax3 = fig.add_subplot(gs[1, 0])
    style_map = [
        ("YOLOv5s", "#8C6239", ":"),
        ("YOLOv8n", C_GRAY, "--"),
        ("YOLOv10n", C_TEAL, "-."),
        ("YOLO11n", C_AMBER, "--"),
        ("YOLO26n", C_PURPLE, ":"),
        ("Faster R-CNN", "#2E7D32", (0, (1, 1.5))),
        ("RetinaNet", C_BLUE, "-."),
        ("Proposed", C_RED, "-"),
    ]
    for nm, col, ls in style_map:
        d = REC_CURVES[nm]
        ax3.plot(d["epochs"], d["mAP50_smoothed"], color=col, ls=ls,
                 lw=1.5 if nm == "Proposed" else 1.05, label=nm, zorder=5 if nm == "Proposed" else 3)

    ax3.set_xlim(0, 300); ax3.set_ylim(48, 99)
    ax3.set_xlabel("Training epoch", fontsize=7.4)
    ax3.set_ylabel("Validation mAP@0.5 (%)", fontsize=7.4)
    ax3.tick_params(labelsize=6.6); ax3.grid(True, color="#ECECEC", lw=0.5, zorder=0)
    ax3.legend(fontsize=5.8, loc="lower right", ncol=2, handlelength=1.4, columnspacing=0.55, borderpad=0.25)

    ax_in = ax3.inset_axes([0.45, 0.36, 0.52, 0.30])
    ax_in.set_facecolor("white")
    for nm, col, ls in style_map:
        d = REC_CURVES[nm]
        ax_in.plot(d["epochs"], d["mAP50_smoothed"], color=col, ls=ls, lw=1.3 if nm == "Proposed" else 0.85)
    ax_in.set_xlim(150, 300); ax_in.set_ylim(90.0, 98.2)
    ax_in.set_xticks([150, 225, 300]); ax_in.set_yticks([90, 94, 98])
    ax_in.tick_params(labelsize=5.8, pad=1.2)
    ax_in.set_title("Epochs 150–300", fontsize=6.0, pad=1.5)
    panel_label(ax3, "c", x=-0.18, y=1.08)

    # Panel d: Test Accuracy vs End-to-End Latency Pareto Trade-off (ALL 8 detectors, unified same-session n=200)
    ax4 = fig.add_subplot(gs[1, 1])
    t1_map = {k: v["ms_per_image"] for k, v in T1_SPEED_MAP.items()}
    pareto_pts = [
        ("YOLOv8n", t1_map["YOLOv8n_trained"], SUMMARY["YOLOv8n（基线）"]["test"]["mAP50"], 3.01, 8.20, C_GRAY, (8, -14), "left", False),
        ("YOLOv5s†", t1_map["YOLOv5s"], SUMMARY["YOLOv5s"]["test"]["mAP50"], 9.12, 24.05, "#8C6239", (10, -2), "left", True),
        ("YOLOv10n†", t1_map["YOLOv10n"], SUMMARY["YOLOv10n"]["test"]["mAP50"], 2.71, 8.40, C_TEAL, (8, -5), "left", True),
        ("YOLO11n†", t1_map["YOLO11n"], SUMMARY["YOLO11n"]["test"]["mAP50"], 2.59, 6.44, C_AMBER, (10, -14), "left", True),
        ("YOLO26n", t1_map["YOLO26n"], SUMMARY["YOLO26n"]["test"]["mAP50"], 2.51, 5.78, C_PURPLE, (9, -3), "left", False),
        ("Proposed", t1_map["Proposed"], SUMMARY["本文 Proposed"]["test"]["mAP50"], 3.09, 8.43, C_RED, (8, 4), "left", False),
        ("RetinaNet", RETINA_TEST["speed"]["ms_per_image"], RETINA_TEST["mAP50"] * 100, 32.26, 163.00, C_BLUE, (0, 17), "center", False),
        ("Faster R-CNN", FRCNN_TEST["speed"]["ms_per_image"], FRCNN_TEST["mAP50"] * 100, 41.31, 181.45, "#2E7D32", (-4, -27), "center", False),
    ]
    for nm, lat, acc, prm, flp, col, (dx, dy), ha, is_iso in pareto_pts:
        ax4.scatter(
            lat, acc, s=prm * 8.5 + 18, color=col, alpha=0.84,
            edgecolors="black", linewidths=0.9 if is_iso else 0.8,
            linestyles="--" if is_iso else "-", zorder=4,
        )
        ax4.annotate(f"{nm}\n({prm:.2f}M, {flp + 1e-6:.1f}G)", xy=(lat, acc), xytext=(dx, dy),
                     textcoords="offset points", ha=ha, fontsize=5.6, fontweight="bold" if nm == "Proposed" else "normal",
                     color=col if nm == "Proposed" else "#222222")
    ax4.set_xscale("log")
    ax4.set_xticks([6, 10, 20, 40, 80, 100])
    ax4.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax4.set_xlim(5.0, 165); ax4.set_ylim(90.2, 97.5)
    ax4.set_xlabel("Controlled end-to-end latency (ms, log scale)", fontsize=7.4)
    ax4.set_ylabel("Independent test mAP@0.5 (%)", fontsize=7.4)
    ax4.tick_params(labelsize=6.6); ax4.grid(True, which="major", color="#ECECEC", lw=0.5, zorder=0)
    ax4.axvline(40.0, color="#999999", ls=":", lw=0.8)
    ax4.text(38.0, 90.8, "25 FPS real-time (40 ms)", rotation=90, va="bottom", ha="right", fontsize=6.0, color="#666666")
    panel_label(ax4, "d", x=-0.16, y=1.08)

    save_fig(fig, "Fig3_ablation_benchmark_pareto")


# ==============================================================================
# Figure 4: Test-Set Per-Class AP, PR Curves, & Standard Confusion Matrix
# ==============================================================================
def make_fig4():
    fig = plt.figure(figsize=(7.6, 3.25), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 0.90, 1.24], wspace=0.45)
    classes = ["Fresh", "Stage-1", "Stage-2", "Stage-3"]

    ax1 = fig.add_subplot(gs[0, 0])
    models_a = [
        ("YOLOv8n", SUMMARY["YOLOv8n（基线）"]["test"]["per_class_AP50"], C_GRAY),
        ("YOLO11n", SUMMARY["YOLO11n"]["test"]["per_class_AP50"], C_AMBER),
        ("YOLO26n", SUMMARY["YOLO26n"]["test"]["per_class_AP50"], C_PURPLE),
        ("RetinaNet", SUMMARY["RetinaNet（R50-FPN）"]["test"]["per_class_AP50"], C_BLUE),
        ("Proposed", SUMMARY["本文 Proposed"]["test"]["per_class_AP50"], C_RED),
    ]
    x = np.arange(4); n = len(models_a); w = 0.78 / n
    for k, (lbl, dct, col) in enumerate(models_a):
        vals = [dct[c] for c in classes]
        off = (k - (n - 1) / 2) * w
        ax1.bar(x + off, vals, w * 0.92, label=lbl, color=col, edgecolor="black", lw=0.45, zorder=3)
    ax1.text(2 + 2 * w, SUMMARY["本文 Proposed"]["test"]["per_class_AP50"]["Stage-2"] + 0.4,
             "92.66", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_RED)
    ax1.set_xticks(x); ax1.set_xticklabels(classes, fontsize=6.6)
    ax1.set_ylabel("Test per-class AP@0.5 (%)", fontsize=7.4)
    ax1.set_ylim(80, 101.8); ax1.set_yticks([80, 85, 90, 95, 100])
    ax1.tick_params(labelsize=6.6); ax1.grid(axis="y", color="#ECECEC", lw=0.5, zorder=0)
    ax1.legend(fontsize=5.8, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
               frameon=False, handletextpad=0.3, columnspacing=0.55)
    panel_label(ax1, "a", x=-0.18, y=1.18)

    # Panel b: Align 4 disease-stage colors strictly with Fig. 1 (Blue/Teal/Amber/Red; All = Charcoal dashed)
    ax2 = fig.add_subplot(gs[0, 1])
    pr_c = [C_BLUE, C_TEAL, C_AMBER, C_RED]
    for s in TEST_CURVES["curves"][0]["series"]:
        lbl = s["label"]
        is_all = lbl == "All classes"
        col = "#222222" if is_all else pr_c[classes.index(lbl)]
        lbl_disp = "All (0.960)" if is_all else f"{lbl} ({TEST_CURVES['per_class'][lbl]['AP50']:.3f})"
        ax2.plot(s["x"], s["y"], color=col, ls="--" if is_all else "-", lw=1.45 if is_all else 1.05, label=lbl_disp)
    ax2.set_xlabel("Recall", fontsize=7.4); ax2.set_ylabel("Precision", fontsize=7.4)
    ax2.set_xlim(0, 1.0); ax2.set_ylim(0, 1.02)
    ax2.tick_params(labelsize=6.6); ax2.grid(True, color="#ECECEC", lw=0.5, zorder=0)
    ax2.legend(fontsize=5.8, loc="lower left")
    panel_label(ax2, "b", x=-0.22, y=1.18)

    ax3 = fig.add_subplot(gs[0, 2])
    raw_cnt = np.array(TEST_CURVES["confusion_matrix_counts"])
    cm_std = raw_cnt.T
    norm_rows = np.zeros((5, 5), dtype=float)
    for i in range(4):
        s = cm_std[i, :4].sum()
        norm_rows[i, :] = cm_std[i, :] / s if s > 0 else 0
    tot_fp = cm_std[4, :4].sum()
    norm_rows[4, :4] = cm_std[4, :4] / tot_fp if tot_fp > 0 else 0

    im = ax3.imshow(norm_rows, cmap="Blues", vmin=0, vmax=1.0, aspect="equal")
    # Crisp dashed divider isolating 4x4 ground-truth leaf matrix from BG surplus row/column
    ax3.axhline(3.5, color="#333333", ls="--", lw=0.95, zorder=4)
    ax3.axvline(3.5, color="#333333", ls="--", lw=0.95, zorder=4)
    for i in range(5):
        for j in range(5):
            cnt_val = int(cm_std[i, j])
            pct_val = norm_rows[i, j] * 100
            txt = f"{cnt_val}\n({pct_val:.1f}%)" if (cnt_val > 0 or (i < 4 and j < 4)) else "0"
            if i == 4 and j == 4:
                txt = "—"
            ax3.text(j, i, txt, ha="center", va="center", fontsize=5.8,
                     color="white" if norm_rows[i, j] > 0.55 else "black")
    labs = classes + ["BG"]
    ax3.set_xticks(range(5)); ax3.set_xticklabels(labs, fontsize=6.4, rotation=25, ha="right")
    ax3.set_yticks(range(5)); ax3.set_yticklabels(labs, fontsize=6.4)
    ax3.set_xlabel("Predicted label (conf = 0.25)", fontsize=7.4)
    ax3.set_ylabel("Ground-truth label", fontsize=7.4)
    for sp in ax3.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.75)
    cb = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6.0)
    cb.set_label("Row proportion", fontsize=6.2, labelpad=2.5)
    # Strictly align panel label c vertically with a and b
    fig.canvas.draw()
    y_top4 = ax1.get_position().y1 + 0.145
    fig.text(ax3.get_position().x0 - 0.088, y_top4, "c", fontsize=10.5, fontweight="bold", va="top", ha="left", color="black")

    save_fig(fig, "Fig4_test_grading_confusion")


# ==============================================================================
# Figure 5: Controlled 2x2 Cross-Background Disentanglement
# ==============================================================================
def make_fig5():
    cbg = CROSSBG_MATRIX
    p12 = P1_2_100EP
    bgs = ["A", "B", "C", "S"]
    bg_labs = [
        "Domain A\nIn-dist foliage",
        "Domain B\nNon-semantic photo",
        "Domain C\nProcedural dry soil",
        "Domain S\nUnseen light-studio",
    ]
    models = [
        ("Base_paperA", "YOLOv8n (Single-A, 300 ep)", "#BDBDBD", None),
        ("Proposed_paperA", "Proposed (Single-A, 300 ep)", C_LBLUE, None),
        ("Proposed_100ep", "Proposed (Multi-ABC, 100 ep 1:1)", C_TEAL, "///"),
        ("Proposed_trainABC", "Proposed (Multi-ABC, 300 ep)", C_BLUE, None),
        ("Base_trainABC", "YOLOv8n (Multi-ABC, 300 ep)", "#525252", None),
    ]

    def get_map50(tag, b):
        if tag == "Proposed_100ep":
            return p12[b]["mAP50"]
        return cbg[f"{tag}_on_{b}"]["mAP50"]

    fig = plt.figure(figsize=(7.0, 5.25), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.05, 1.0], hspace=0.46, wspace=0.34)

    ax1 = fig.add_subplot(gs[0, :])
    x = np.arange(4); n = len(models); w = 0.80 / n
    for k, (tag, lbl, col, ht) in enumerate(models):
        vals = [get_map50(tag, b) for b in bgs]
        off = (k - (n - 1) / 2) * w
        ax1.bar(x + off, vals, w * 0.90, label=lbl, color=col, hatch=ht, edgecolor="black", lw=0.45, zorder=3)
        for xi, v in zip(x + off, vals):
            ax1.text(xi, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2,
                     fontweight="bold" if tag in ("Proposed_100ep", "Proposed_trainABC") else "normal", rotation=90)
    ax1.set_xticks(x); ax1.set_xticklabels(bg_labs, fontsize=6.8)
    ax1.set_ylabel("Test mAP@0.5 (%)", fontsize=7.6)
    ax1.set_ylim(0, 118); ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.spines["left"].set_bounds(0, 100)
    ax1.tick_params(labelsize=6.8); ax1.grid(axis="y", color="#ECECEC", lw=0.5, zorder=0)
    ax1.legend(fontsize=6.3, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
               handlelength=1.4, columnspacing=0.85)
    panel_label(ax1, "a", x=-0.08, y=1.22)

    ax2 = fig.add_subplot(gs[1, 0])
    deltas, m95_s = [], []
    for tag, lbl, col, ht in models:
        if tag == "Proposed_100ep":
            deltas.append(p12["delta_gap_pp"])
            m95_s.append(p12["S"]["mAP50_95"])
        else:
            seen = [cbg[f"{tag}_on_{b}"]["mAP50"] for b in (["A", "B", "C"] if "ABC" in tag else ["A"])]
            deltas.append(sum(seen) / len(seen) - cbg[f"{tag}_on_S"]["mAP50"])
            m95_s.append(cbg[f"{tag}_on_S"]["mAP50-95"])
    yb = np.arange(5)[::-1]
    for yi, dv, m95, (_, _, col, ht) in zip(yb, deltas, m95_s, models):
        ax2.barh(yi, dv, 0.58, color=col, hatch=ht, edgecolor="black", lw=0.5, zorder=3)
        ax2.text(dv + 1.5, yi, rf"$\Delta_{{\mathrm{{bg}}}}$ = {dv:.2f} pp (S mAP50:95: {m95:.2f}%)", va="center", ha="left", fontsize=5.9)
    ax2.axhline(2.5, color="#888888", ls="--", lw=0.75, zorder=2)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([
        "YOLOv8n (Single-A)",
        "Proposed (Single-A)",
        "Proposed (ABC 100 ep)",
        "Proposed (ABC 300 ep)",
        "YOLOv8n (ABC 300 ep)",
    ], fontsize=6.4)
    ax2.set_xlabel(r"Cross-background gap $\Delta_{\mathrm{bg}}$ (pp)", fontsize=7.4)
    ax2.set_xlim(0, 128)
    ax2.set_xticks([0, 20, 40, 60])
    ax2.spines["bottom"].set_bounds(0, 60)
    ax2.xaxis.set_label_coords(30.0 / 128.0, -0.15)
    ax2.tick_params(labelsize=6.6)
    ax2.grid(axis="x", color="#ECECEC", lw=0.5, zorder=0)
    panel_label(ax2, "b", x=-0.38, y=1.18)

    ax3 = fig.add_subplot(gs[1, 1])
    classes = ["Fresh", "Stage-1", "Stage-2", "Stage-3"]
    rows_c = [
        ("Single-A → A", cbg["Proposed_paperA_on_A"]["per_class_AP50"], C_LBLUE, "-", "o"),
        ("Single-A → C", cbg["Proposed_paperA_on_C"]["per_class_AP50"], C_RED, "-", "o"),
        ("Single-A → S", cbg["Proposed_paperA_on_S"]["per_class_AP50"], C_AMBER, "--", "o"),
        ("ABC 300 ep → C", cbg["Proposed_trainABC_on_C"]["per_class_AP50"], C_BLUE, "-.", "o"),
        ("ABC 300 ep → S", cbg["Proposed_trainABC_on_S"]["per_class_AP50"], C_TEAL, "-", "o"),
        ("ABC 100 ep → S", p12["S"]["per_class_AP50"], "#006B4E", ":", "D"),
    ]
    xc = np.arange(4)
    for lbl, dct, col, ls, mk in rows_c:
        ys = [dct[c] for c in classes]
        ax3.plot(xc, ys, marker=mk, ms=3.8, lw=1.35, ls=ls, color=col, label=lbl)
    ax3.annotate("0.0% Fresh AP\non dry soil C", xy=(0.06, 0.5), xytext=(0.68, 10.0),
                 ha="left", va="center",
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95, shrinkA=2, shrinkB=2),
                 fontsize=6.2, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#F2C6B4", lw=0.6, alpha=0.94))
    ax3.set_xticks(xc); ax3.set_xticklabels(classes, fontsize=6.6)
    ax3.set_ylabel("Per-class AP@0.5 (%)", fontsize=7.4)
    ax3.set_ylim(-5, 106); ax3.set_yticks([0, 20, 40, 60, 80, 100])
    ax3.spines["left"].set_bounds(0, 100)
    ax3.tick_params(labelsize=6.6); ax3.grid(True, color="#ECECEC", lw=0.5, zorder=0)
    ax3.legend(fontsize=6.0, loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False,
               handlelength=1.4, columnspacing=0.6, labelspacing=0.22)
    panel_label(ax3, "c", x=-0.22, y=1.18)

    save_fig(fig, "Fig5_cross_background_disentanglement")


# ==============================================================================
# Figure 6: Cross-Scale P3 vs LSK@P4 Grad-CAM, Field Boxes, Dual Gates
# ==============================================================================
def make_fig6():
    fig = plt.figure(figsize=(7.6, 6.60), dpi=300)
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.46)
    gs_top = gs_outer[0].subgridspec(1, 2, width_ratios=[1.18, 1.05], wspace=0.56)
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.18, 1.05], wspace=0.30)

    gs_a_wrap = gs_top[0, 0].subgridspec(1, 2, width_ratios=[1.0, 0.055], wspace=0.05)
    gs_a = gs_a_wrap[0, 0].subgridspec(2, 4, hspace=0.06, wspace=0.04)
    cmap = plt.get_cmap("turbo")

    probes_meta = P0_3_CAM["probes"]
    ax_a00 = None
    for col_idx, rec in enumerate(probes_meta):
        fname = rec["file"]
        stem = pathlib.Path(fname).stem
        im_rgb = np.array(Image.open(GRAPE_DIR / "test" / "images" / fname).convert("RGB")) / 255.0
        for row_idx, (suf, layer_key) in enumerate([("gcam_p3", "gradcam_P3_L15"), ("gcam_p4", "gradcam_P4_L19_LSK")]):
            ax = fig.add_subplot(gs_a[row_idx, col_idx])
            cam = P0_3_NPZ[f"{stem}_{suf}"].astype(np.float32) / 255.0
            heat = cmap(cam)[..., :3]
            alpha = np.clip(cam * 0.72, 0.0, 0.72)[..., None]
            blend = im_rgb * (1.0 - alpha) + heat * alpha
            ax.imshow(blend)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_lw(0.45); sp.set_color("#777777")
            if row_idx == 0:
                ax.set_title(rec["class"], fontsize=6.6, fontweight="bold", pad=2.5)
            if col_idx == 0:
                ax.set_ylabel("P3 (B15)\n80×80" if row_idx == 0 else "LSK@P4\nB19 40×40",
                              fontsize=6.2, fontweight="bold", labelpad=3)
            if row_idx == 0 and col_idx == 0:
                ax_a00 = ax
            if row_idx == 1:
                e_p3 = rec["gradcam_P3_L15"]["in_box_energy_pct"]
                e_p4 = rec["gradcam_P4_L19_LSK"]["in_box_energy_pct"]
                ax.set_xlabel(f"P4 E:{e_p4:.0f}%\n(P3:{e_p3:.0f}%)", fontsize=6.0, labelpad=2.0)

    cax = fig.add_subplot(gs_a_wrap[0, 1])
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=6.0, length=2.2, pad=1.5)
    cb.set_label("Norm. CAM", fontsize=6.2, labelpad=2.0)

    # Panel b: 100% CC BY 4.0 copyright-clean quantitative paired dumbbell plot of ALL 11 field probes
    ax_b = fig.add_subplot(gs_top[0, 1])
    short_names = {
        "Wine-leafes-autumn.jpg": "Autumn foliage #1",
        "Vine_leaf_in_the_afternoon_sun.jpg": "Backlit single leaf",
        "Beilstein_-_Maad_-_buntes_Weinlaub_im_Gegenlicht.jpg": "Autumn foliage #2",
        "Vitis_vinifera_Wildbacher_Herbstbl_tter_und_Trauben_01.jpg": "Autumn + cluster*",
        "Weinblatt-P7089806PS.jpg": "Field green leaf",
        "New_grape_vine_Vitis_vinifera_leaves_Ponte_de_Sor_Portugal_approx._GPS_location_julesvernex2.jpg": "Young vine shoots",
        "Yellow_common_grape_vine_leaf_Vitis_vinifera_Ponte_de_Sor_Portugal_approx._GPS_location_julesvernex2.jpg": "Senescent yellow leaf",
        "Wilder_Wein_Am_H_uslesacker_Neuendettelsau_20250626_143917.jpg": r"Non-$\mathit{Vitis}$ climber",
        "Frostberegnung_2016_30_S_dtirol.JPG": "Frost-iced shoot",
        "Backlit_common_grape_vine_Vitis_vinifera_leaves_intertwined_with_a_wire_fence_Ponte_de_Sor_Portugal_.jpg": "Trellised canopy*",
        "DSC06582_Wine_Leaves_at_Sunset_Gumpoldskirchen_2023-10.jpg": "Sunset canopy",
    }
    cls_abbr = {"Fresh": "F", "Stage-1": "S1", "Stage-2": "S2", "Stage-3": "S3"}
    sa_map = {r["file"]: r for r in FIELD_DET["records"]}
    abc_map = {r["file"]: r for r in P0_ABC["multiabc_field_detections_conf025"]["records"]}
    rows_b = []
    for fn, sa_r in sa_map.items():
        abc_r = abc_map[fn]
        rows_b.append((
            short_names.get(fn, fn[:18]),
            float(sa_r["top"]["conf"]),
            int(sa_r["n_det"]),
            cls_abbr[sa_r["top"]["name"]],
            float(abc_r["top_conf"]),
            int(abc_r["n_det"]),
            cls_abbr[abc_r["top_cls"]],
        ))
    rows_b.sort(key=lambda t: t[1], reverse=True)
    yb = np.arange(len(rows_b))[::-1]
    for yi, (nm, ca, na, la, cabc, nabc, labc) in zip(yb, rows_b):
        ax_b.plot([ca, cabc], [yi, yi], color="#94A3B8", lw=1.0, zorder=2)
        ax_b.scatter(ca, yi, s=28 if na > 1 else 22, marker="*" if na > 1 else "o",
                     color=C_AMBER, edgecolor="black", lw=0.45, zorder=4)
        ax_b.scatter(cabc, yi, s=20, marker="s", color=C_BLUE, edgecolor="black", lw=0.45, zorder=4)
        # Compact predicted stage tag at right side
        tag = f"{la}" if la == labc else f"{la}→{labc}"
        ax_b.text(1.03, yi, tag, va="center", ha="left", fontsize=5.6, color="#333333")
    ax_b.axvline(0.25, color="#888888", ls=":", lw=0.85, zorder=1)
    ax_b.axvline(0.942, color=C_AMBER, ls="--", lw=0.85, alpha=0.85, zorder=1)
    ax_b.axvline(0.684, color=C_BLUE, ls="--", lw=0.85, alpha=0.85, zorder=1)
    ax_b.text(0.285, 9.65, "conf=0.25", fontsize=5.5, color="#555555", va="center", ha="left",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92), zorder=5)
    ax_b.text(0.93, 0.15, "0.94", fontsize=5.5, fontweight="bold", color="#B87A00", va="bottom", ha="right")
    ax_b.text(0.67, 0.15, "0.68", fontsize=5.5, fontweight="bold", color=C_BLUE, va="bottom", ha="right")
    # Proxy legend handles
    ax_b.scatter([], [], s=22, marker="o", color=C_AMBER, edgecolor="black", lw=0.45, label="Single-A (med 0.942)")
    ax_b.scatter([], [], s=20, marker="s", color=C_BLUE, edgecolor="black", lw=0.45, label="Multi-ABC (med 0.684)")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in rows_b], fontsize=5.8)
    ax_b.set_xlim(0.20, 1.18)
    ax_b.set_xticks([0.25, 0.50, 0.75, 1.00])
    ax_b.spines["bottom"].set_bounds(0.20, 1.00)
    ax_b.set_xlabel("Open-set probe top confidence (rect. letterbox)", fontsize=6.8)
    ax_b.tick_params(labelsize=6.2)
    ax_b.grid(axis="x", color="#ECECEC", lw=0.5, zorder=0)
    ax_b.legend(fontsize=5.6, loc="lower center", bbox_to_anchor=(0.45, 1.01), ncol=1, frameon=False,
                handletextpad=0.3, labelspacing=0.18)

    ax_c = fig.add_subplot(gs_bot[0, 0])
    scores = ["max_conf", "neg_entropy", "neg_energy", "neg_maha"]
    s_labs = [r"$S_{\mathrm{conf}}$" + "\nMax Conf", r"$S_{\mathrm{ent}}$" + "\nNeg Entropy", r"$S_{\mathrm{ene}}$" + "\nNeg Energy", r"$S_{\mathrm{maha}}$" + "\nSPPF"]
    rej_s_a = [REJECT["auroc"][s]["reject_S_pct"] for s in scores]
    rej_f_a = [REJECT["auroc"][s]["reject_field_pct"] for s in scores]
    abc_au = P0_ABC["multiabc_id_ABC"]["auroc"]
    rej_s_abc = [abc_au[s]["reject_S_pct"] for s in scores]
    rej_f_abc = [abc_au[s]["reject_field_pct"] for s in scores]
    xc = np.arange(4); wc = 0.20
    ax_c.bar(xc - 1.5*wc, rej_s_a, wc, label="Single-A → Test S", color=C_LBLUE, edgecolor="black", lw=0.45, zorder=3)
    ax_c.bar(xc - 0.5*wc, rej_f_a, wc, label="Single-A → Field (n=11)", color=C_AMBER, edgecolor="black", lw=0.45, zorder=3)
    ax_c.bar(xc + 0.5*wc, rej_s_abc, wc, label="Multi-ABC → Test S", color=C_BLUE, edgecolor="black", lw=0.45, hatch="///", zorder=3)
    ax_c.bar(xc + 1.5*wc, rej_f_abc, wc, label="Multi-ABC → Field (n=11)", color=C_RED, edgecolor="black", lw=0.45, hatch="///", zorder=3)
    for i in range(4):
        for off, val in [(-1.5*wc, rej_s_a[i]), (-0.5*wc, rej_f_a[i]), (0.5*wc, rej_s_abc[i]), (1.5*wc, rej_f_abc[i])]:
            ax_c.text(i + off, val + 1.8, f"{val:.0f}", ha="center", va="bottom", fontsize=6.0, rotation=90)
    ax_c.set_xticks(xc); ax_c.set_xticklabels(s_labs, fontsize=6.4)
    ax_c.set_ylabel("OOD rejection @95% ID (%)", fontsize=7.2)
    ax_c.set_ylim(0, 124); ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.spines["left"].set_bounds(0, 100)
    ax_c.tick_params(labelsize=6.6); ax_c.grid(axis="y", color="#ECECEC", lw=0.5, zorder=0)
    ax_c.legend(fontsize=5.9, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
                handlelength=1.1, columnspacing=0.55)

    ax_d = fig.add_subplot(gs_bot[0, 1])
    covs = [100, 95, 90, 80, 70, 50]
    keys = ["1.00", "0.95", "0.90", "0.80", "0.70", "0.50"]
    acc_conf_sa = [REJECT["risk_coverage"]["max_conf"][k] for k in keys]
    acc_maha_sa = [REJECT["risk_coverage"]["neg_maha"][k] for k in keys]
    rc_id_abc = P0_ABC["multiabc_id_ABC"]["risk_coverage_ID"]
    rc_s_abc = P0_ABC["multiabc_id_ABC"]["risk_coverage_S"]
    acc_conf_abc = [rc_id_abc["max_conf"][k] for k in keys]
    acc_maha_abc = [rc_id_abc["neg_maha"][k] for k in keys]
    acc_conf_s = [rc_s_abc["max_conf"][k] for k in keys]
    acc_maha_s = [rc_s_abc["neg_maha"][k] for k in keys]
    ax_d.plot(covs, acc_conf_abc, "o-", color=C_TEAL, lw=1.45, ms=3.8, label=r"ABC ID: $S_{\mathrm{conf}}$ (98.9% @70%)")
    ax_d.plot(covs, acc_maha_abc, "s--", color=C_TEAL, lw=1.05, ms=3.0, alpha=0.75, label=r"ABC ID: $S_{\mathrm{maha}}$ (flat)")
    ax_d.plot(covs, acc_conf_sa, "o-", color=C_RED, lw=1.35, ms=3.6, label=r"Single-A: $S_{\mathrm{conf}}$ (98.0% @70%)")
    ax_d.plot(covs, acc_maha_sa, "s--", color=C_RED, lw=1.0, ms=2.8, alpha=0.70, label=r"Single-A: $S_{\mathrm{maha}}$ (flat)")
    ax_d.plot(covs, acc_conf_s, "^-", color=C_PURPLE, lw=1.25, ms=3.6, label=r"ABC S: $S_{\mathrm{conf}}$ (97.5% @70%)")
    ax_d.plot(covs, acc_maha_s, "^:", color=C_PURPLE, lw=1.0, ms=2.8, alpha=0.75, label=r"ABC S: $S_{\mathrm{maha}}$ (flat)")
    ax_d.invert_xaxis()
    ax_d.set_xlabel("Retained test coverage (%)", fontsize=7.2)
    ax_d.set_ylabel("Accepted image accuracy (%)", fontsize=7.2)
    ax_d.set_xlim(103, 47); ax_d.set_ylim(87.0, 100.8)
    ax_d.tick_params(labelsize=6.6); ax_d.grid(True, color="#ECECEC", lw=0.5, zorder=0)
    ax_d.legend(fontsize=6.0, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False,
                handlelength=1.15, handletextpad=0.35, columnspacing=0.65, labelspacing=0.22)

    # Strictly align panel labels a=b horizontally and c=d horizontally!
    fig.canvas.draw()
    y_top = max(ax_a00.get_position().y1, ax_b.get_position().y1) + 0.048
    y_bot = max(ax_c.get_position().y1, ax_d.get_position().y1) + 0.068
    fig.text(ax_c.get_position().x0 - 0.078, y_top, "a", fontsize=10.5, fontweight="bold", va="top", ha="left", color="black")
    fig.text(ax_b.get_position().x0 - 0.145, y_top, "b", fontsize=10.5, fontweight="bold", va="top", ha="left", color="black")
    fig.text(ax_c.get_position().x0 - 0.078, y_bot, "c", fontsize=10.5, fontweight="bold", va="top", ha="left", color="black")
    fig.text(ax_d.get_position().x0 - 0.072, y_bot, "d", fontsize=10.5, fontweight="bold", va="top", ha="left", color="black")

    save_fig(fig, "Fig6_interpretability_and_ood_abstention")


# ==============================================================================
# Figure P1-1 (English): Temperature-Scaled Asymmetric Cost Calibration
# ==============================================================================
def make_fig_p1_1_en():
    alpha_grid = P1_1["protocol"]["alpha_grid"]
    rec_alpha = P1_1["protocol"]["selected_alpha_star_linear"]
    bal_alpha = P1_1["protocol"]["balanced_alpha_linear"]
    base = P1_1["testA_3seed_baseline_argmax"]
    lin = P1_1["testA_3seed_temp_scaled_linear_curve"]
    quad = P1_1["testA_3seed_temp_scaled_quadratic_curve"]
    raw_lin = P1_1["testA_3seed_raw_sigmoid_linear_curve"]

    xs = np.array(alpha_grid, dtype=float)
    s1f = [lin[str(a)]["stage1_to_fresh_pct_mean"] for a in alpha_grid]
    f2s1 = [lin[str(a)]["fresh_to_stage1_pct_mean"] for a in alpha_grid]
    qwk = [lin[str(a)]["qwk_mean"] for a in alpha_grid]
    und_lin = [lin[str(a)]["under_share_pct_mean"] for a in alpha_grid]
    und_quad = [quad[str(a)]["under_share_pct_mean"] for a in alpha_grid]
    und_raw = [raw_lin[str(a)]["under_share_pct_mean"] for a in alpha_grid]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.55), dpi=300)
    fig.subplots_adjust(wspace=0.38)

    ax1.plot(xs, s1f, "o-", color=C_RED, lw=1.6, ms=4.2, label="Stage-1 → Fresh miss (%)")
    ax1.plot(xs, f2s1, "s--", color=C_BLUE, lw=1.45, ms=3.8, label="Fresh → Stage-1 false alarm (%)")
    ax1.axvline(rec_alpha, color=C_TEAL, ls=":", lw=1.4, label=r"Zero-severe $\alpha^*=2.0$ (0/2,400)")
    ax1.axvline(bal_alpha, color=C_PURPLE, ls="-.", lw=1.25, label=r"Balanced $\alpha_{\mathrm{bal}}=4.0$")
    ax1.set_xscale("log")
    tick_vals = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0]
    ax1.set_xticks(tick_vals)
    ax1.set_xticklabels([f"{v:g}" for v in tick_vals], fontsize=6.4)
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_xlim(0.90, 17.0)
    ax1.set_xlabel(r"Asymmetric penalty ratio $\alpha$ (log scale)", fontsize=7.2)
    ax1.set_ylabel("Quarantine boundary error (%)", fontsize=7.2)
    ax1.set_ylim(-0.5, max(max(s1f), max(f2s1)) + 4.5)
    ax1.tick_params(labelsize=6.6); ax1.grid(True, which="major", color="#ECECEC", lw=0.5)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_visible(True)
    ax1_r.spines["right"].set_color("#4A5568")
    ax1_r.spines["right"].set_linewidth(0.85)
    ax1_r.plot(xs, qwk, "^-.", color="#4A5568", lw=1.25, ms=3.8, label="QWK (right axis)")
    ax1_r.set_ylabel("Quadratic weighted kappa (QWK)", fontsize=7.0, color="#333333")
    ax1_r.tick_params(axis="y", labelsize=6.5, colors="#333333")
    ax1_r.set_ylim(min(qwk) - 0.012, max(qwk) + 0.022)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=6.0, loc="upper left", framealpha=0.94, labelspacing=0.22)
    panel_label(ax1, "a", x=-0.20, y=1.09)

    ax2.plot(xs, und_raw, "d--", color="#888888", lw=1.2, ms=3.5, label="Uncalibrated sigmoid")
    ax2.plot(xs, und_quad, "^:", color="#56B4E9", lw=1.25, ms=3.5, label=r"Temp-scaled + quadratic")
    ax2.plot(xs, und_lin, "o-", color=C_PURPLE, lw=1.7, ms=4.4, label=r"Temp-scaled + linear ($T^*=3.132$)")
    ax2.scatter([1.0], [base["under_share_pct_mean"]], marker="*", s=65, color="#111111", zorder=6,
                label=f"Raw argmax baseline ({base['under_share_pct_mean']:.1f}%)")
    ax2.axhline(50.0, color=C_TEAL, ls="--", lw=0.95, alpha=0.85, label="50% balanced reference")
    ax2.axvline(rec_alpha, color=C_TEAL, ls=":", lw=1.4)
    ax2.axvline(bal_alpha, color=C_PURPLE, ls="-.", lw=1.25)

    ax2.annotate(f"Raw: {base['under_share_pct_mean']:.1f}%\n" + r"Cal ($\alpha=1$): " + f"{und_lin[0]:.1f}%",
                 xy=(1.0, und_lin[0]), xytext=(1.18, 77.2),
                 arrowprops=dict(arrowstyle="->", color="#444444", lw=0.7),
                 fontsize=6.1, fontweight="bold", color="#222222",
                 bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CCCCCC", lw=0.5, alpha=0.95))
    ax2.annotate(r"63.7% ($\alpha^*=2.0$)", xy=(2.0, lin["2.0"]["under_share_pct_mean"]), xytext=(1.02, 55.2),
                 arrowprops=dict(arrowstyle="->", color="#9C2766", lw=0.75),
                 fontsize=6.0, fontweight="bold", color="#9C2766",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#E4B8CE", lw=0.5, alpha=0.95))
    ax2.annotate(r"45.7% ($\alpha_{\mathrm{bal}}=4.0$)", xy=(4.0, lin["4.0"]["under_share_pct_mean"]), xytext=(5.2, 43.0),
                 arrowprops=dict(arrowstyle="->", color="#9C2766", lw=0.75),
                 fontsize=6.0, fontweight="bold", color="#9C2766",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#E4B8CE", lw=0.5, alpha=0.95))
    ax2.annotate(f"{und_lin[-1]:.1f}%", xy=(15.0, und_lin[-1]), xytext=(14.8, 25.0),
                 ha="right", arrowprops=dict(arrowstyle="->", color="#9C2766", lw=0.7),
                 fontsize=6.1, fontweight="bold", color="#9C2766",
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.90))

    ax2.set_xscale("log")
    ax2.set_xticks(tick_vals)
    ax2.set_xticklabels([f"{v:g}" for v in tick_vals], fontsize=6.4)
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlim(0.90, 17.0)
    ax2.set_xlabel(r"Asymmetric penalty ratio $\alpha$ (log scale)", fontsize=7.2)
    ax2.set_ylabel(r"Underestimation share $\lambda_{\mathrm{under}}$ (%)", fontsize=7.2)
    ax2.set_ylim(2, 88)
    ax2.tick_params(labelsize=6.6); ax2.grid(True, which="major", color="#ECECEC", lw=0.5)
    ax2.legend(fontsize=6.0, loc="lower left", framealpha=0.94, labelspacing=0.20)
    panel_label(ax2, "b", x=-0.20, y=1.09)

    save_fig(fig, "Supplementary_Fig_S1")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig_p1_1_en()
    print("REGENERATED ALL 7 ENGLISH FIGURES (v1.1, RGB 600 DPI) CLEANLY.")
