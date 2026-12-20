# -*- coding: utf-8 -*-
"""Orchestrate cross-background evaluation, training, matrix reporting, and heatmap plotting.

Levels:
  Level 1 : Zero-training evaluation of existing Single-A checkpoints across A/B/C/S.
  Level 2 : Full factorial training ({base, proposed} x {A, B, C, ABC}) and cross-evaluation.

Usage:
  python crossbg_run_all.py --level 1
  python crossbg_run_all.py --level 2 --epochs 300
  python crossbg_run_all.py --report-only
"""
import argparse
import csv
import io
import json
import os
import subprocess
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crossbg_config as C

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
TEST_BGS = ["A", "B", "C", "S"]

PAPER_MODELS = {
    "Base_paperA": os.path.join(
        C.PAPER_DATASET, "runs", "detect", "640Grape_0YOLO8_SGD_A", "weights", "best.pt"
    ),
    "Proposed_paperA": os.path.join(
        C.REPO_ROOT, "checkpoints", "yolov8n_ca_eca_lsk_singleA_seed0.pt"
    ),
}


def sh(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=HERE)


def run_eval(weights, tag, test_bgs):
    return sh([
        PY, os.path.join(HERE, "crossbg_eval.py"),
        "--weights", weights, "--tag", tag, "--test-bg", ",".join(test_bgs),
    ])


def level1(dry=False):
    print("=" * 92)
    print(" Level 1: Cross-background evaluation of Single-A checkpoints")
    print("=" * 92, flush=True)
    for tag, w in PAPER_MODELS.items():
        if not os.path.isfile(w):
            print(f"[skip] Missing checkpoint: {w}")
            continue
        if dry:
            print(f"[dry-run] Would evaluate {tag} -> {TEST_BGS}")
        else:
            run_eval(w, tag, TEST_BGS)


def level2(epochs, archs, train_bgs, test_bgs, dry=False):
    print("=" * 92)
    print(f" Level 2: Train {archs} x {train_bgs} (epochs={epochs}) and evaluate on {test_bgs}")
    print("=" * 92, flush=True)
    for arch in archs:
        for tbg in train_bgs:
            name = C.run_name(arch, tbg)
            best = os.path.join(C.RUNS_DIR, name, "weights", "best.pt")
            if not os.path.isfile(best):
                if dry:
                    print(f"[dry-run] Would train {name}")
                else:
                    cmd = [
                        PY, os.path.join(HERE, "crossbg_train.py"),
                        "--arch", arch, "--train-bg", tbg, "--epochs", str(epochs), "--name", name,
                    ]
                    if sh(cmd) != 0:
                        print(f"[warn] Training failed for {name}; skipping evaluation")
                        continue
            else:
                print(f"[skip-train] Existing best.pt found for {name}")
            if os.path.isfile(best):
                tag = f"{C.ARCHS[arch]['tag']}_train{tbg}"
                if dry:
                    print(f"[dry-run] Would evaluate {tag} -> {test_bgs}")
                else:
                    run_eval(best, tag, test_bgs)


def report():
    """Aggregate crossbg_matrix.csv into Markdown tables, JSON summary, and heatmap."""
    csv_p = os.path.join(C.RESULT_DIR, "crossbg_matrix.csv")
    if not os.path.isfile(csv_p):
        print("No results yet:", csv_p)
        return
    with open(csv_p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("Empty results table.")
        return

    tags = list(dict.fromkeys(r["tag"] for r in rows))

    def get(tag, bg):
        for r in rows:
            if r["tag"] == tag and r["test_bg"] == bg:
                return float(r["mAP50"])
        return None

    def train_bg_of(t):
        if "trainABC" in t:
            return "ABC"
        for b in TEST_BGS:
            if f"train{b}" in t or f"paper{b}" in t:
                return b
        return None

    md = [
        "# Cross-Background Generalization Results",
        "",
        "Values denote Test mAP@0.5 (%). Gap Delta = Seen Mean - Unseen Mean (pp).",
        "",
        "## Table 1: Full Matrix",
        "",
        "| Tag | Train BG | " + " | ".join(f"Test {b}" for b in TEST_BGS) + " | Seen | Unseen Avg | Delta |",
        "|---|---|" + "---|" * (len(TEST_BGS) + 3),
    ]

    summ = {}
    for t in tags:
        tb = train_bg_of(t)
        vals = [get(t, b) for b in TEST_BGS]
        if tb == "ABC":
            seen = [v for b, v in zip(TEST_BGS, vals) if b in ("A", "B", "C") and v is not None]
            same = sum(seen) / len(seen) if seen else None
            cross = [get(t, "S")] if get(t, "S") is not None else []
        else:
            same = get(t, tb) if tb else None
            cross = [v for b, v in zip(TEST_BGS, vals) if v is not None and b != tb]
        avg = sum(cross) / len(cross) if cross else None
        drop = (same - avg) if (same is not None and avg is not None) else None
        md.append(
            f"| {t} | {tb or '-'} | "
            + " | ".join("-" if v is None else f"{v:.2f}" for v in vals)
            + f" | {'-' if same is None else f'{same:.2f}'}"
            + f" | {'-' if avg is None else f'{avg:.2f}'}"
            + f" | {'-' if drop is None else f'{drop:.2f}'} |"
        )
        summ[t] = dict(train_bg=tb, per_test=dict(zip(TEST_BGS, vals)), same=same, cross_avg=avg, drop=drop)

    # Head-to-head Proposed vs Baseline table
    pairs = [(a, b) for a in tags for b in tags if a != b and "roposed" in a and "ase" in b]
    if pairs:
        pa, ba = pairs[0]
        md += [
            "", "## Table 2: Proposed vs. Baseline (Per Domain)", "",
            "| Test BG | Proposed mAP@0.5 | Baseline mAP@0.5 | Diff | Proposed Delta | Baseline Delta | Regime |",
            "|---|---|---|---|---|---|---|",
        ]
        desc = {"A": "In-distribution", "B": "Moderate shift", "C": "Strong synthetic shift", "S": "Unseen real studio"}
        for b in TEST_BGS:
            v1 = summ.get(pa, {}).get("per_test", {}).get(b)
            v2 = summ.get(ba, {}).get("per_test", {}).get(b)
            if v1 is None or v2 is None:
                continue
            d1 = summ[pa]["same"] - v1 if (b != summ[pa]["train_bg"] and summ[pa]["same"]) else None
            d2 = summ[ba]["same"] - v2 if (b != summ[ba]["train_bg"] and summ[ba]["same"]) else None
            md.append(
                f"| {b} | {v1:.2f} | {v2:.2f} | **{v1 - v2:+.2f}** | "
                f"{'-' if d1 is None else f'{d1:.2f}'} | "
                f"{'-' if d2 is None else f'{d2:.2f}'} | {desc.get(b, '')} |"
            )

    op = C.guard_write(os.path.join(C.RESULT_DIR, "crossbg_matrix.md"))
    with open(op, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print("\n->", op)
    with open(C.guard_write(os.path.join(C.RESULT_DIR, "crossbg_summary.json")), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        mat = np.full((len(tags), len(TEST_BGS)), np.nan)
        for i, t in enumerate(tags):
            for j, b in enumerate(TEST_BGS):
                v = get(t, b)
                if v is not None:
                    mat[i, j] = v
        fig, ax = plt.subplots(figsize=(1.7 + 1.15 * len(TEST_BGS), 0.8 + 0.55 * len(tags)), dpi=300)
        im = ax.imshow(mat, cmap="RdYlGn", vmin=np.nanmin(mat) - 2, vmax=np.nanmax(mat) + 2)
        ax.set_xticks(range(len(TEST_BGS)))
        ax.set_xticklabels([f"Test {b}" for b in TEST_BGS], fontsize=8)
        ax.set_yticks(range(len(tags)))
        ax.set_yticklabels(tags, fontsize=8)
        for i in range(len(tags)):
            for j in range(len(TEST_BGS)):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
        ax.set_title("Cross-background generalization (Test mAP@0.5, %)", fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.85)
        fig.tight_layout()
        fp = C.guard_write(os.path.join(C.RESULT_DIR, "crossbg_heatmap.png"))
        fig.savefig(fp, bbox_inches="tight")
        plt.close(fig)
        print("-> Heatmap:", fp)
    except Exception as e:
        print("[info] Heatmap skipped:", type(e).__name__, str(e)[:120])


def main():
    ap = argparse.ArgumentParser(description="Run cross-background experiment pipeline.")
    ap.add_argument("--level", default="1", choices=["1", "2", "all"])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--archs", default="base,proposed")
    ap.add_argument("--train-bgs", default="")
    ap.add_argument("--test-bgs", default="A,B,C,S")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()

    C.ensure_dirs()
    if a.report_only:
        report()
        return
    tbg = [s for s in a.test_bgs.split(",") if s]
    if a.level in ("1", "all"):
        level1(a.dry_run)
    if a.level in ("2", "all"):
        tbs = [s for s in a.train_bgs.split(",") if s] or ["A", "B", "C", "ABC"]
        level2(a.epochs, [s for s in a.archs.split(",") if s], tbs, tbg, a.dry_run)
    if not a.dry_run:
        report()


if __name__ == "__main__":
    main()
