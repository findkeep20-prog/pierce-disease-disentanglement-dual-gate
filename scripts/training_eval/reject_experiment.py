# -*- coding: utf-8 -*-
"""Calibrate dual-gate thresholds on validation and evaluate OOD rejection & risk-coverage.

Protocol:
  - ID calibration : A_valid (400 images; 5th percentile for 95% ID retention).
  - ID evaluation  : A_test  (800 images).
  - OOD evaluation : S_test  (800 studio leaves) + field (11 Wikimedia vineyard scenes).

Usage:
  python reject_experiment.py
  python reject_experiment.py --no-figure
"""
import argparse
import io
import json
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
import numpy as np
from scipy.stats import rankdata

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SC = os.environ.get("REJECT_SCORES_DIR", os.path.join(REPO_ROOT, "work_reject", "scores"))
OUT = os.environ.get("REJECT_OUT_DIR", os.path.join(REPO_ROOT, "work_reject"))
NAMES = ["Fresh", "Stage-1", "Stage-2", "Stage-3"]
SCORES = ["max_conf", "neg_entropy", "neg_energy", "neg_maha"]
SCORE_LABEL = {
    "max_conf": "Pre-NMS max_conf",
    "neg_entropy": "Negative entropy",
    "neg_energy": "Negative free energy",
    "neg_maha": "Global SPPF Mahalanobis",
}


def load(name):
    p = os.path.join(SC, f"{name}.npz")
    if not os.path.isfile(p):
        raise SystemExit(f"Missing {p}. Run: python reject_scores.py --dataset {name}")
    d = np.load(p, allow_pickle=True)
    return {k: d[k] for k in d.files}


def gt_from_files(files):
    """Infer ground-truth class index from filename prefix (Fresh_*, Stage-1_*, ...)."""
    out = []
    for f in files:
        f = str(f)
        for i, n in enumerate(NAMES):
            if f.startswith(n):
                out.append(i)
                break
        else:
            out.append(-1)
    return np.array(out, dtype=int)


def auroc(pos, neg):
    """Exact rank-based AUROC (higher score = in-distribution)."""
    s = np.r_[pos, neg]
    r = rankdata(s)
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_maha(feat, lam=0.1):
    """Fit Ledoit-Wolf-style shrunk global covariance precision matrix."""
    mu = feat.mean(axis=0)
    cov = np.cov(feat - mu, rowvar=False)
    d = cov.shape[0]
    cov = (1 - lam) * cov + lam * np.trace(cov) / d * np.eye(d)
    return mu, np.linalg.pinv(cov)


def maha_score(feat, mu, P):
    """Negative squared Mahalanobis distance (higher = more in-distribution)."""
    x = feat - mu
    return -np.einsum("ij,jk,ik->i", x, P, x)


def main():
    ap = argparse.ArgumentParser(description="Evaluate dual-gate OOD rejection and risk-coverage.")
    ap.add_argument("--no-figure", action="store_true", help="Skip saving diagnostic figure")
    a = ap.parse_args()

    D = {k: load(k) for k in ("A_train", "A_valid", "A_test", "S_test", "field")}
    mu, P = fit_maha(D["A_train"]["feat"])
    for k in D:
        D[k]["neg_maha"] = maha_score(D[k]["feat"], mu, P)

    gt = {k: gt_from_files(D[k]["files"]) for k in ("A_test", "S_test")}
    for k in gt:
        D[k]["correct"] = (D[k]["pred_cls"] == gt[k]).astype(int)

    res = {}
    md = [
        "# Dual-Gate Selective Abstention & OOD Evaluation Report",
        "",
        "Threshold calibrated at the 5th percentile of `A_valid` (N=400; 95% ID target).",
        "",
        "## 1. Image-Level Accuracy (Pre-NMS Winning Anchor)",
        "",
        "| Split | N | Accuracy (%) |",
        "|---|---:|---:|",
    ]
    for k in ("A_test", "S_test"):
        acc = D[k]["correct"].mean() * 100
        md.append(f"| {k} | {len(D[k]['correct'])} | {acc:.2f} |")
        res.setdefault(k, {})["img_acc"] = round(float(acc), 2)

    target = 0.95
    md += [
        "", "## 2. OOD Separation (AUROC & Rejection at 95% ID Threshold)", "",
        "| Score | AUROC vs. S_test | AUROC vs. field | Rej. S_test (%) | Rej. field (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for sc in SCORES:
        auc_s = auroc(D["A_test"][sc], D["S_test"][sc])
        auc_f = auroc(D["A_test"][sc], D["field"][sc])
        thr = np.quantile(D["A_valid"][sc], 1 - target)
        rej_s = (D["S_test"][sc] < thr).mean() * 100
        rej_f = (D["field"][sc] < thr).mean() * 100
        cov_id = (D["A_test"][sc] >= thr).mean() * 100
        md.append(f"| {SCORE_LABEL[sc]} | **{auc_s:.4f}** | **{auc_f:.4f}** | {rej_s:.1f} | {rej_f:.1f} |")
        res.setdefault("auroc", {})[sc] = {
            "vs_S": round(auc_s, 4),
            "vs_field": round(auc_f, 4),
            "thr@95": round(float(thr), 4),
            "reject_S_pct": round(float(rej_s), 2),
            "reject_field_pct": round(float(rej_f), 2),
            "coverage_ID_pct": round(float(cov_id), 2),
        }

    md += [
        "", "## 3. Selective Risk-Coverage Curve on A_test", "",
        "| Coverage | max_conf Acc (%) | neg_maha Acc (%) | Baseline (%) |",
        "|---|---:|---:|---:|",
    ]
    base = D["A_test"]["correct"].mean() * 100
    rc = {}
    for c in (1.0, 0.95, 0.90, 0.80, 0.70, 0.50):
        row = [f"{c * 100:.0f}%"]
        for sc in ("max_conf", "neg_maha"):
            s = D["A_test"][sc]
            k = max(1, int(round(len(s) * c)))
            idx = np.argsort(-s)[:k]
            acc = D["A_test"]["correct"][idx].mean() * 100
            row.append(f"{acc:.2f}")
            rc.setdefault(sc, {})[f"{c:.2f}"] = round(float(acc), 2)
        row.append(f"{base:.2f}")
        md.append("| " + " | ".join(row) + " |")
    res["risk_coverage"] = rc
    res["base_acc"] = round(float(base), 2)

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "reject_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(OUT, "reject_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("\n".join(md))
    print(f"\n-> {os.path.join(OUT, 'reject_report.md')}")

    if not a.no_figure:
        make_fig(D, res)


def make_fig(D, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "svg.fonttype": "none",
        "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    })

    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9), dpi=300)
    for key, lab, col in (("A_test", "ID (Test A)", "#4878CF"),
                          ("S_test", "Unseen Studio (Test S)", "#8C8C8C"),
                          ("field", "Field Probes (n=11)", "#E69F00")):
        ax[0].hist(D[key]["max_conf"], bins=30, density=True, alpha=0.55, label=lab, color=col)
    ax[0].set_xlabel("Pre-NMS max_conf", fontsize=8)
    ax[0].set_ylabel("Density", fontsize=8)
    ax[0].legend(fontsize=6.4, frameon=False)
    ax[0].tick_params(labelsize=7)
    ax[0].text(-0.18, 1.04, "a", transform=ax[0].transAxes, fontsize=10, fontweight="bold", va="top")

    cov = np.linspace(0.05, 1.0, 40)
    for sc, lab, col in (("max_conf", "Pre-NMS max_conf", "#4878CF"), ("neg_maha", "SPPF Mahalanobis", "#E69F00")):
        accs = []
        for c in cov:
            k = max(1, int(round(len(D["A_test"][sc]) * c)))
            idx = np.argsort(-D["A_test"][sc])[:k]
            accs.append(D["A_test"]["correct"][idx].mean() * 100)
        ax[1].plot(cov * 100, accs, label=lab, color=col, lw=1.3)
    ax[1].axhline(res["base_acc"], color="0.5", ls="--", lw=0.9, label="No abstention")
    ax[1].set_xlabel("Retained Coverage (%)", fontsize=8)
    ax[1].set_ylabel("Accepted Accuracy (%)", fontsize=8)
    ax[1].legend(fontsize=6.4, frameon=False, loc="lower left")
    ax[1].tick_params(labelsize=7)
    ax[1].text(-0.18, 1.04, "b", transform=ax[1].transAxes, fontsize=10, fontweight="bold", va="top")
    fig.tight_layout()
    p = os.path.join(OUT, "reject_performance.png")
    fig.savefig(p, bbox_inches="tight")
    fig.savefig(p.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("->", p)


if __name__ == "__main__":
    main()
