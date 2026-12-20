#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Cross-disease semantic OOD benchmark on PlantVillage Grape (N=3,639).

Evaluates the Multi-ABC seed-0 checkpoint with both decoupled open-set scores:
  - Gate 1: Global SPPF Mahalanobis S_maha (block 9 GAP 256-D, lambda=0.1,
            fitted on ABC_train N=8,400; plus class-conditional S_maha_cls).
  - Gate 2: Pre-NMS max confidence S_conf (plus S_ene and S_ent).

Preprocessing:
  Square 640x640 gray-padded (114, 114, 114) PIL bilinear letterbox.
  95% ID threshold tau_0.05 calibrated on ABC_valid (N=1,200); AUROC evaluated
  against ABC_test (N=2,400).

Usage:
  python scripts/audits/run_p1_2_9_plantvillage_ood.py --dry-run
  python scripts/audits/run_p1_2_9_plantvillage_ood.py
"""
import argparse
import json
import os
import sys
import time
import types
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import beta as beta_dist, rankdata
from ultralytics import YOLO
from ultralytics.nn.modules.block import SPPF

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AUDITS_OUT_DIR", str(REPO_ROOT / "work_audits")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "p1_2_9_plantvillage_ood.json"
ID_CACHE_NPZ = OUT_DIR / "p1_2_9_multiabc_id_cache.npz"

CROSS = Path(os.environ.get("CROSSBG_DATASETS_DIR", str(REPO_ROOT / "work_crossbg" / "datasets")))
CKPT_ABC = Path(
    os.environ.get(
        "PROPOSED_ABC_CKPT",
        str(REPO_ROOT / "checkpoints" / "yolov8n_ca_eca_lsk_multiABC_seed0.pt"),
    )
)
PV_ROOT = Path(
    os.environ.get(
        "PLANTVILLAGE_DIR",
        str(REPO_ROOT / "raw_data" / "PlantVillage-Dataset" / "raw" / "color"),
    )
)
REF_P02_JSON = Path(
    os.environ.get("RESULTS_SSOT_DIR", str(REPO_ROOT / "results_ssot"))
) / "p0_multiabc_ood.json"

PV_OOD_CLASSES = [
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
]

IMGSZ = 640
NAMES = ["Fresh", "Stage-1", "Stage-2", "Stage-3"]
PRIMARY_SCORES = ["neg_maha", "max_conf"]
ALL_SCORES = ["neg_maha", "neg_maha_cls", "max_conf", "neg_energy", "neg_entropy"]


def sppf_eca_aware(self, x):
    y = [self.cv1(x)]
    y.extend(self.m(y[-1]) for _ in range(getattr(self, "n", 3)))
    y = self.cv2(torch.cat(y, 1))
    if getattr(self, "eca", None) is not None:
        y = self.eca(y)
    return y + x if getattr(self, "add", False) else y


SPPF.forward = sppf_eca_aware


def letterbox_square_640(im: Image.Image, new: int = IMGSZ, color: int = 114) -> Image.Image:
    """Exact square 640x640 gray-padded (114, 114, 114) PIL BILINEAR letterbox."""
    w, h = im.size
    r = min(new / w, new / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    im = im.resize((nw, nh), Image.BILINEAR)
    cv = Image.new("RGB", (new, new), (color, color, color))
    cv.paste(im, ((new - nw) // 2, (new - nh) // 2))
    return cv


def safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def scores_from_pred(pred: np.ndarray) -> dict:
    """Exact port of run_p0_2_multiabc_ood.py / Reject/reject_scores.py."""
    prob = pred[4:, :]  # (4, 8400)
    per_box_max = prob.max(axis=0)
    n_star = int(per_box_max.argmax())
    p_star = prob[:, n_star]
    q = p_star / max(float(p_star.sum()), 1e-9)
    ent = -float(np.sum(q * np.log(np.clip(q, 1e-12, 1.0))))
    z = safe_logit(p_star)
    lse = float(np.log(np.sum(np.exp(z - z.max()))) + z.max())
    return {
        "max_conf": float(per_box_max[n_star]),
        "neg_entropy": -ent,
        "neg_energy": lse,
        "pred_cls": int(p_star.argmax()),
    }


def gt_from_name(fname: str) -> int:
    for i, n in enumerate(NAMES):
        if fname.startswith(n):
            return i
    return -1


def compute_auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """AUROC treating `pos` as ID (higher score) and `neg` as OOD (lower score)."""
    s = np.r_[pos, neg]
    r = rankdata(s)
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def clopper_pearson_ci95(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return [round(lo * 100.0, 2), round(hi * 100.0, 2)]


def fit_global_maha(feat: np.ndarray, lam: float = 0.1):
    mu = feat.mean(axis=0)
    X = feat - mu
    cov = np.cov(X, rowvar=False)
    d = cov.shape[0]
    cov = (1.0 - lam) * cov + lam * np.trace(cov) / d * np.eye(d)
    return mu, np.linalg.pinv(cov)


def score_global_maha(feat: np.ndarray, mu: np.ndarray, P: np.ndarray) -> np.ndarray:
    X = feat - mu
    return -np.einsum("ij,jk,ik->i", X, P, X)


def fit_class_maha(feat: np.ndarray, labels: np.ndarray, lam: float = 0.1):
    mus, centered = [], []
    for c in range(4):
        fc = feat[labels == c]
        mc = fc.mean(axis=0)
        mus.append(mc)
        centered.append(fc - mc)
    X_all = np.vstack(centered)
    cov = np.cov(X_all, rowvar=False)
    d = cov.shape[0]
    cov = (1.0 - lam) * cov + lam * np.trace(cov) / d * np.eye(d)
    return np.stack(mus, axis=0), np.linalg.pinv(cov)


def score_class_maha(feat: np.ndarray, mus: np.ndarray, P: np.ndarray) -> np.ndarray:
    d2_all = []
    for c in range(4):
        Xc = feat - mus[c]
        d2_all.append(np.einsum("ij,jk,ik->i", Xc, P, Xc))
    return -np.min(np.stack(d2_all, axis=1), axis=1)


def list_images(img_dir: Path) -> list[Path]:
    return sorted(
        f for f in img_dir.iterdir()
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png") and not f.name.startswith("_")
    )


def extract_folder(model, img_dir: Path, tag: str, batch_size: int = 16) -> dict:
    files = list_images(img_dir)
    hook_buf = {}

    def hook(mod, inp, out):
        t = out if isinstance(out, torch.Tensor) else out[0]
        hook_buf["pool"] = t.mean(dim=(2, 3)).detach().float().cpu().numpy()

    h = model.model[9].register_forward_hook(hook)
    rec = {"gt": [], "max_conf": [], "neg_entropy": [], "neg_energy": [], "pred_cls": [], "feat": []}
    t0 = time.time()
    try:
        for start in range(0, len(files), batch_size):
            chunk = files[start:start + batch_size]
            imgs = []
            for p in chunk:
                im = letterbox_square_640(Image.open(p).convert("RGB"))
                arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
                imgs.append(arr)
            x = torch.from_numpy(np.stack(imgs, axis=0)).cuda(non_blocking=True)
            with torch.inference_mode():
                out = model(x)
            pred = out[0] if isinstance(out, (list, tuple)) else out
            pred_np = pred.float().cpu().numpy()
            feats_np = hook_buf["pool"]
            for i, p in enumerate(chunk):
                sc = scores_from_pred(pred_np[i])
                rec["gt"].append(gt_from_name(p.name))
                rec["max_conf"].append(sc["max_conf"])
                rec["neg_entropy"].append(sc["neg_entropy"])
                rec["neg_energy"].append(sc["neg_energy"])
                rec["pred_cls"].append(sc["pred_cls"])
                rec["feat"].append(feats_np[i])
    finally:
        h.remove()

    out_d = {
        "gt": np.array(rec["gt"], dtype=np.int16),
        "max_conf": np.array(rec["max_conf"], dtype=np.float32),
        "neg_entropy": np.array(rec["neg_entropy"], dtype=np.float32),
        "neg_energy": np.array(rec["neg_energy"], dtype=np.float32),
        "pred_cls": np.array(rec["pred_cls"], dtype=np.int16),
        "feat": np.stack(rec["feat"], axis=0).astype(np.float32),
    }
    print(f"  [{tag:42s}] n={len(files):4d} ({time.time()-t0:5.1f}s) | max_conf median={np.median(out_d['max_conf']):.3f}", flush=True)
    return out_d


def concat_dicts(ds_list: list[dict]) -> dict:
    return {k: np.concatenate([d[k] for d in ds_list], axis=0) for k in ds_list[0].keys()}


def stage_distribution(pred_cls: np.ndarray) -> dict:
    n = int(len(pred_cls))
    cnt = Counter(int(c) for c in pred_cls)
    return {
        "n": n,
        "counts": {NAMES[i]: int(cnt.get(i, 0)) for i in range(4)},
        "pct": {NAMES[i]: round(cnt.get(i, 0) / max(n, 1) * 100.0, 2) for i in range(4)},
    }


def eval_ood_split(D_ood: dict, D_id_val: dict, D_id_test: dict, thrs: dict) -> dict:
    n = int(len(D_ood["max_conf"]))
    score_res = {}
    for sc in ALL_SCORES:
        thr95 = thrs[sc]
        vals = D_ood[sc]
        rej_mask = vals < thr95
        n_rej = int(rej_mask.sum())
        auc = compute_auroc(D_id_test[sc], vals)
        score_res[sc] = {
            "thr95_id_valid": round(thr95, 4),
            "auroc_vs_id_test": round(auc, 4),
            "reject_count": n_rej,
            "reject_rate_pct": round(n_rej / max(n, 1) * 100.0, 2),
            "reject_rate_ci95_pct": clopper_pearson_ci95(n_rej, n),
            "score_mean": round(float(np.mean(vals)), 4),
            "score_median": round(float(np.median(vals)), 4),
            "score_q25": round(float(np.quantile(vals, 0.25)), 4),
            "score_q75": round(float(np.quantile(vals, 0.75)), 4),
        }

    # Dual-gate logical OR (Global SPPF S_maha < thr OR Pre-NMS S_conf < thr)
    rej_maha = D_ood["neg_maha"] < thrs["neg_maha"]
    rej_conf = D_ood["max_conf"] < thrs["max_conf"]
    rej_or = rej_maha | rej_conf
    n_or = int(rej_or.sum())

    # Confidence threshold breakdown & misclassified stage distribution
    conf = D_ood["max_conf"]
    pred_cls = D_ood["pred_cls"]
    acc_conf_mask = ~rej_conf
    ge025_mask = conf >= 0.25

    return {
        "n_images": n,
        "scores": score_res,
        "dual_gate_global_maha_or_conf": {
            "reject_count": n_or,
            "reject_rate_pct": round(n_or / max(n, 1) * 100.0, 2),
            "reject_rate_ci95_pct": clopper_pearson_ci95(n_or, n),
        },
        "s_conf_operating_stats": {
            "pct_ge_025": round(float((conf >= 0.25).mean() * 100.0), 2),
            "pct_ge_050": round(float((conf >= 0.50).mean() * 100.0), 2),
            "pct_ge_thr95_leaked": round(float(acc_conf_mask.mean() * 100.0), 2),
            "count_ge_thr95_leaked": int(acc_conf_mask.sum()),
        },
        "misclassified_stage_dist_all": stage_distribution(pred_cls),
        "misclassified_stage_dist_conf_ge_025": stage_distribution(pred_cls[ge025_mask]),
        "misclassified_stage_dist_gate2_accepted_leaked": stage_distribution(pred_cls[acc_conf_mask]),
    }


def main():
    ap = argparse.ArgumentParser(description="P1-2 & P1-9 PlantVillage Cross-Disease Semantic OOD (Global SPPF S_maha + Pre-NMS S_conf)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--use-id-cache", action="store_true", help="Reuse cached Multi-ABC ID features/scores if available")
    ap.add_argument("--dry-run", action="store_true", help="Verify paths, image counts, and model loading without running inference")
    args = ap.parse_args()

    t0 = time.time()
    print("=== P1-2 & P1-9: PlantVillage Cross-Disease Semantic OOD (Multi-ABC, Global SPPF S_maha + Pre-NMS S_conf) ===", flush=True)

    # Verify required paths
    if not (CKPT_ABC.is_file() and CKPT_ABC.stat().st_size > 1_000_000):
        print(f"[ERROR] Missing Multi-ABC checkpoint: {CKPT_ABC}")
        sys.exit(1)

    for split in ("train", "valid", "test"):
        for dom in ("bgA", "bgB", "bgC"):
            p = CROSS / dom / split / "images"
            if not p.is_dir():
                print(f"[ERROR] Missing Multi-ABC ID folder: {p}")
                sys.exit(1)

    pv_counts = {}
    for cls_dir in PV_OOD_CLASSES:
        p = PV_ROOT / cls_dir
        if not p.is_dir():
            print(f"[ERROR] Missing PlantVillage folder: {p}")
            sys.exit(1)
        pv_counts[cls_dir] = len(list_images(p))
        print(f"  [PV OOD] {cls_dir:45s}: {pv_counts[cls_dir]:4d} images", flush=True)
    print(f"  [PV OOD] {'TOTAL (All 3 Cross-Diseases)':45s}: {sum(pv_counts.values()):4d} images", flush=True)

    y = YOLO(str(CKPT_ABC))
    for m in y.model.model.modules():
        if type(m).__name__ == "SPPF" and getattr(m, "eca", None) is not None:
            m.forward = types.MethodType(sppf_eca_aware, m)
    print(f"  [LOAD] {CKPT_ABC.parent.parent.name} | L9={type(y.model.model[9]).__name__} | CUDA={torch.cuda.is_available()}", flush=True)

    if args.dry_run:
        print("[DRY-RUN PASS] All checkpoints, ID splits, and PlantVillage OOD folders verified cleanly.")
        return

    model = y.model.eval().cuda()

    # 1. Extract or load Multi-ABC ID splits (exact protocol of run_p0_2_multiabc_ood.py)
    D_id = {}
    if args.use_id_cache and ID_CACHE_NPZ.is_file():
        print(f"  [CACHE] Loading Multi-ABC ID features from {ID_CACHE_NPZ}", flush=True)
        z = np.load(ID_CACHE_NPZ)
        for split_k in ("ABC_train", "ABC_valid", "ABC_test", "A_valid", "A_test"):
            D_id[split_k] = {
                field: z[f"{split_k}__{field}"]
                for field in ("gt", "max_conf", "neg_entropy", "neg_energy", "pred_cls", "feat")
            }
    else:
        for split in ("train", "valid", "test"):
            parts = []
            for dom in ("bgA", "bgB", "bgC"):
                d_part = extract_folder(model, CROSS / dom / split / "images", f"{dom}_{split}", batch_size=args.batch_size)
                parts.append(d_part)
                if dom == "bgA" and split in ("valid", "test"):
                    D_id[f"A_{split}"] = d_part
            D_id[f"ABC_{split}"] = concat_dicts(parts)
        # Save cache inside data/tier1_v12/
        cache_payload = {}
        for split_k in ("ABC_train", "ABC_valid", "ABC_test", "A_valid", "A_test"):
            for field in ("gt", "max_conf", "neg_entropy", "neg_energy", "pred_cls", "feat"):
                cache_payload[f"{split_k}__{field}"] = D_id[split_k][field]
        np.savez_compressed(ID_CACHE_NPZ, **cache_payload)
        print(f"  [CACHE] Saved Multi-ABC ID features to {ID_CACHE_NPZ}", flush=True)

    # 2. Fit Global SPPF Mahalanobis (lambda=0.1) & class-conditional tied-cov Mahalanobis on ABC_train (N=8,400)
    mu_g, P_g = fit_global_maha(D_id["ABC_train"]["feat"], lam=0.1)
    mus_c, P_c = fit_class_maha(D_id["ABC_train"]["feat"], D_id["ABC_train"]["gt"], lam=0.1)

    for k in D_id:
        D_id[k]["neg_maha"] = score_global_maha(D_id[k]["feat"], mu_g, P_g)
        D_id[k]["neg_maha_cls"] = score_class_maha(D_id[k]["feat"], mus_c, P_c)

    thrs_abc = {sc: float(np.quantile(D_id["ABC_valid"][sc], 0.05)) for sc in ALL_SCORES}
    thrs_a = {sc: float(np.quantile(D_id["A_valid"][sc], 0.05)) for sc in ALL_SCORES}

    # Verify parity against existing data/p0_multiabc_ood.json
    parity = {}
    if REF_P02_JSON.is_file():
        ref_p02 = json.loads(REF_P02_JSON.read_text(encoding="utf-8"))["multiabc_id_ABC"]["auroc"]
        for sc in ALL_SCORES:
            parity[sc] = {
                "ref_thr95": ref_p02[sc]["thr@95"],
                "recomputed_thr95": round(thrs_abc[sc], 4),
                "diff": round(thrs_abc[sc] - ref_p02[sc]["thr@95"], 4),
                "id_test_coverage_pct": round(float((D_id["ABC_test"][sc] >= thrs_abc[sc]).mean() * 100.0), 2),
            }
        print(f"  [PARITY vs p0_multiabc_ood.json] neg_maha thr={parity['neg_maha']['recomputed_thr95']} (ref {parity['neg_maha']['ref_thr95']}) | max_conf thr={parity['max_conf']['recomputed_thr95']} (ref {parity['max_conf']['ref_thr95']})", flush=True)

    # 3. Extract PlantVillage cross-disease OOD splits
    D_pv = {}
    for cls_dir in PV_OOD_CLASSES:
        d_cls = extract_folder(model, PV_ROOT / cls_dir, cls_dir, batch_size=args.batch_size)
        d_cls["neg_maha"] = score_global_maha(d_cls["feat"], mu_g, P_g)
        d_cls["neg_maha_cls"] = score_class_maha(d_cls["feat"], mus_c, P_c)
        D_pv[cls_dir] = d_cls

    D_pv["All_3_Cross_Diseases"] = concat_dicts([D_pv[c] for c in PV_OOD_CLASSES])

    # 4. Evaluate under primary Multi-ABC ID regime (and A_test slice reference)
    results_abc = {}
    results_a_slice = {}
    print("\n=== SUMMARY (Multi-ABC ID Regime: cal ABC_valid N=1,200, test ABC_test N=2,400) ===", flush=True)
    for k, d_ood in D_pv.items():
        r_abc = eval_ood_split(d_ood, D_id["ABC_valid"], D_id["ABC_test"], thrs_abc)
        r_a = eval_ood_split(d_ood, D_id["A_valid"], D_id["A_test"], thrs_a)
        results_abc[k] = r_abc
        results_a_slice[k] = r_a
        sm = r_abc["scores"]["neg_maha"]
        sc = r_abc["scores"]["max_conf"]
        print(
            f"  {k:42s} (n={r_abc['n_images']:4d}) | "
            f"S_maha: rej={sm['reject_rate_pct']:6.2f}% AUC={sm['auroc_vs_id_test']:.4f} | "
            f"S_conf: rej={sc['reject_rate_pct']:6.2f}% AUC={sc['auroc_vs_id_test']:.4f} | "
            f"PredAll={r_abc['misclassified_stage_dist_all']['counts']}",
            flush=True,
        )

    out = {
        "experiment": "P1-2_P1-9_plantvillage_cross_disease_semantic_ood",
        "protocol": {
            "checkpoint": str(CKPT_ABC),
            "gates_evaluated": "Paper existing Global SPPF S_maha (block 9 GAP, lambda=0.1, fitted on ABC_train N=8,400) and Pre-NMS S_conf (plus S_maha_cls, S_ene, S_ent)",
            "preprocessing": "Square 640x640 gray-padded (114, 114, 114) PIL BILINEAR letterbox (identical to p0_multiabc_ood.json)",
            "id_calibration": "95% ID validation quantile (5th percentile of score) on ABC_valid (N=1,200); AUROC vs ABC_test (N=2,400)",
            "plantvillage_root": str(PV_ROOT),
            "ood_classes": PV_OOD_CLASSES,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "id_threshold_parity_vs_p0_multiabc_ood": parity,
        "multiabc_id_ABC_regime": results_abc,
        "multiabc_id_A_slice_regime": results_a_slice,
    }

    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {OUT_JSON} in {out['protocol']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
