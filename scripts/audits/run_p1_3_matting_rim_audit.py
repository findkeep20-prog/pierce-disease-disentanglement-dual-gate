#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""U2-Net matting halo audit: 12-px leaf-margin rim vs. interior core decomposition.

Samples n=210 split-stratified leaves (70/split, seed=0) and partitions bright
studio-like pixels inside ``binary_fill_holes(alpha > 127)`` via exact 2D
Euclidean distance transform into margin annulus (dist <= 12 px) vs. interior
bleached/necrotic core (dist > 12 px), with sensitivity checks at 10 and 15 px.
"""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, distance_transform_edt

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AUDITS_OUT_DIR", str(REPO_ROOT / "work_audits")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "p1_3_matting_rim_audit.json"

REF_JSON = Path(os.environ.get("RESULTS_SSOT_DIR", str(REPO_ROOT / "results_ssot"))) / "bg_replacement_quality.json"
BASE = Path(os.environ.get("ANNOTATIONS_DIR", str(REPO_ROOT / "annotations")))
ORI = Path(os.environ.get("DOMAIN_S_IMAGES_DIR", str(REPO_ROOT / "raw_data" / "domain_s" / "images")))
MASK_DIR = Path(os.environ.get("MASK_DIR", str(REPO_ROOT / "work_crossbg" / "cache" / "masks")))

CLASSES = ["Fresh", "Stage-1", "Stage-2", "Stage-3"]
N_PER_SPLIT = 70
THR_SRC = 18
PATCH = 12
RIM_RADII = [10, 12, 15]
PRIMARY_RIM = 12


def summarize_vec(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 6),
        "median": round(float(np.median(a)), 6),
        "q25": round(float(np.quantile(a, 0.25)), 6),
        "q75": round(float(np.quantile(a, 0.75)), 6),
        "sd": round(float(a.std(ddof=1)), 6) if len(a) > 1 else 0.0,
        "max": round(float(a.max()), 6),
        "mean_pct": round(float(a.mean() * 100.0), 4),
        "median_pct": round(float(np.median(a) * 100.0), 4),
        "max_pct": round(float(a.max() * 100.0), 4),
    }


def main():
    t0 = time.time()
    print("=== P1-3: U2-Net Matting Halo 12 px Rim vs Interior Bleached Zone Audit (n=210, seed=0) ===", flush=True)
    ref = json.loads(REF_JSON.read_text(encoding="utf-8"))

    random.seed(0)
    samples = []
    for sp in ["train", "valid", "test"]:
        fs = sorted(f for f in os.listdir(BASE / sp / "labels") if f.endswith(".txt"))
        picks = random.sample(fs, min(N_PER_SPLIT, len(fs)))
        samples += [(sp, f[:-4]) for f in picks]

    rows = []
    max_partition_err = 0.0

    for i, (sp, stem) in enumerate(samples, 1):
        lp = BASE / sp / "labels" / f"{stem}.txt"
        cls = int(lp.read_text(encoding="utf-8").strip().splitlines()[0].split()[0])
        src = np.array(Image.open(ORI / f"{stem}.jpg").convert("RGB"))
        al = np.asarray(Image.open(MASK_DIR / f"{stem}.png"), dtype=np.uint8)
        if al.shape != src.shape[:2]:
            al = np.asarray(Image.fromarray(al).resize((src.shape[1], src.shape[0]), Image.LANCZOS), dtype=np.uint8)

        fg = al > 127
        filled = binary_fill_holes(fg)
        holes = filled & ~fg

        a = src.astype(np.int16)
        k = PATCH
        corners = np.concatenate([
            a[:k, :k].reshape(-1, 3),
            a[:k, -k:].reshape(-1, 3),
            a[-k:, :k].reshape(-1, 3),
            a[-k:, -k:].reshape(-1, 3),
        ])
        ref_rgb = np.median(corners, axis=0)
        is_bg_src = np.abs(a - ref_rgb).mean(axis=2) < THR_SRC
        residual = filled & is_bg_src

        # Exact Euclidean distance from exterior (~filled) inside filled leaf silhouette
        dist = distance_transform_edt(filled)

        leaf = max(1, int(fg.sum()))
        tot_res_px = int(residual.sum())
        tot_res_frac = float(tot_res_px) / leaf
        hole_frac = float(holes.sum()) / leaf

        rec = {
            "split": sp,
            "stem": stem,
            "cls": cls,
            "cls_name": CLASSES[cls],
            "leaf_px": leaf,
            "hole_frac": hole_frac,
            "total_residual_frac": tot_res_frac,
            "total_residual_px": tot_res_px,
        }
        for r in RIM_RADII:
            rim_mask = filled & (dist <= float(r))
            core_mask = filled & (dist > float(r))
            rim_px = int((residual & rim_mask).sum())
            core_px = int((residual & core_mask).sum())
            assert rim_px + core_px == tot_res_px, f"Partition mismatch on {stem} r={r}"
            rim_frac = float(rim_px) / leaf
            core_frac = float(core_px) / leaf
            max_partition_err = max(max_partition_err, abs((rim_frac + core_frac) - tot_res_frac))
            rec[f"rim_{r}px_frac"] = rim_frac
            rec[f"core_gt{r}px_frac"] = core_frac
            rec[f"rim_{r}px_px"] = rim_px
            rec[f"core_gt{r}px_px"] = core_px

        rows.append(rec)
        if i % 70 == 0:
            print(f"  Processed {i}/{len(samples)} ({time.time()-t0:.1f}s)", flush=True)

    def build_group(sub: list[dict], ref_entry: dict | None = None) -> dict:
        tot_vals = [x["total_residual_frac"] for x in sub]
        hole_vals = [x["hole_frac"] for x in sub]
        out_g = {
            "n": len(sub),
            "interior_hole": summarize_vec(hole_vals),
            "total_residual": summarize_vec(tot_vals),
        }
        if ref_entry is not None:
            diff_res = round(out_g["total_residual"]["mean"] - ref_entry["residual_mean"], 6)
            diff_hole = round(out_g["interior_hole"]["mean"] - ref_entry["hole_mean"], 6)
            out_g["parity_vs_bg_replacement_quality_json"] = {
                "ref_residual_mean": ref_entry["residual_mean"],
                "recomputed_residual_mean": out_g["total_residual"]["mean"],
                "diff_residual_mean": diff_res,
                "ref_hole_mean": ref_entry["hole_mean"],
                "recomputed_hole_mean": out_g["interior_hole"]["mean"],
                "diff_hole_mean": diff_hole,
                "exact_match": (abs(diff_res) <= 1e-6 and abs(diff_hole) <= 1e-6),
            }
        for r in RIM_RADII:
            rim_vals = [x[f"rim_{r}px_frac"] for x in sub]
            core_vals = [x[f"core_gt{r}px_frac"] for x in sub]
            s_rim = summarize_vec(rim_vals)
            s_core = summarize_vec(core_vals)
            tot_m = float(np.mean(tot_vals))
            rim_m = float(np.mean(rim_vals))
            core_m = float(np.mean(core_vals))
            sum_rim_px = sum(x[f"rim_{r}px_px"] for x in sub)
            sum_core_px = sum(x[f"core_gt{r}px_px"] for x in sub)
            sum_tot_px = sum(x["total_residual_px"] for x in sub)
            out_g[f"split_{r}px"] = {
                "rim_halo": s_rim,
                "core_bleached": s_core,
                "sum_check_rim_plus_core_mean": round(rim_m + core_m, 6),
                "rim_share_of_mean_pct": round(rim_m / max(tot_m, 1e-12) * 100.0, 2),
                "core_share_of_mean_pct": round(core_m / max(tot_m, 1e-12) * 100.0, 2),
                "rim_share_of_pooled_pixels_pct": round(sum_rim_px / max(sum_tot_px, 1) * 100.0, 2),
                "core_share_of_pooled_pixels_pct": round(sum_core_px / max(sum_tot_px, 1) * 100.0, 2),
            }
        return out_g

    by_stage = {c: build_group([x for x in rows if x["cls_name"] == c], ref["summary"][c]) for c in CLASSES}
    overall = build_group(rows, ref["overall"])

    top10 = sorted(rows, key=lambda x: -x["total_residual_frac"])[:10]
    top10_summary = [
        {
            "split": x["split"],
            "stem": x["stem"],
            "cls_name": x["cls_name"],
            "total_residual_pct": round(x["total_residual_frac"] * 100.0, 3),
            "rim_12px_pct": round(x["rim_12px_frac"] * 100.0, 3),
            "core_gt12px_pct": round(x["core_gt12px_frac"] * 100.0, 3),
            "core_share_pct": round(x["core_gt12px_frac"] / max(x["total_residual_frac"], 1e-12) * 100.0, 1),
        }
        for x in top10
    ]

    print("\n=== PRIMARY 12 px LEAF-MARGIN RING vs INTERIOR CORE DECOMPOSITION ===", flush=True)
    print(f"{'Stage':8s} {'n':>3s} | {'Total mean':>10s} {'Total med':>10s} | {'Rim<=12 mean':>12s} {'Rim med':>10s} | {'Core>12 mean':>12s} {'Core med':>10s} | {'Core%':>6s}", flush=True)
    for c in CLASSES:
        g = by_stage[c]
        s12 = g["split_12px"]
        print(
            f"{c:8s} {g['n']:>3d} | {g['total_residual']['mean_pct']:9.4f}% {g['total_residual']['median_pct']:9.4f}% | "
            f"{s12['rim_halo']['mean_pct']:11.4f}% {s12['rim_halo']['median_pct']:9.4f}% | "
            f"{s12['core_bleached']['mean_pct']:11.4f}% {s12['core_bleached']['median_pct']:9.4f}% | "
            f"{s12['core_share_of_mean_pct']:5.1f}%",
            flush=True,
        )
    s12_all = overall["split_12px"]
    print(
        f"{'OVERALL':8s} {overall['n']:>3d} | {overall['total_residual']['mean_pct']:9.4f}% {overall['total_residual']['median_pct']:9.4f}% | "
        f"{s12_all['rim_halo']['mean_pct']:11.4f}% {s12_all['rim_halo']['median_pct']:9.4f}% | "
        f"{s12_all['core_bleached']['mean_pct']:11.4f}% {s12_all['core_bleached']['median_pct']:9.4f}% | "
        f"{s12_all['core_share_of_mean_pct']:5.1f}%",
        flush=True,
    )

    out = {
        "experiment": "P1-3_matting_halo_rim_vs_interior_bleached_audit",
        "config": {
            "n_per_split": N_PER_SPLIT,
            "n_total": len(rows),
            "seed": 0,
            "thr_src": THR_SRC,
            "corner_patch_px": PATCH,
            "primary_rim_px": PRIMARY_RIM,
            "sensitivity_rim_px": RIM_RADII,
            "distance_metric": "Exact 2D Euclidean distance transform from ~filled inside binary_fill_holes(alpha > 127)",
            "mask_source": str(MASK_DIR),
            "max_partition_identity_error": max_partition_err,
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "overall": overall,
        "by_stage": by_stage,
        "top10_highest_residual_samples": top10_summary,
    }

    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {OUT_JSON} in {out['config']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
