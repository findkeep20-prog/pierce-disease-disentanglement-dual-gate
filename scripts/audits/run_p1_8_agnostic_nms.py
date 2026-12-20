#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare class-aware (agnostic_nms=False) vs. class-agnostic (agnostic_nms=True) NMS.

Evaluates three Proposed seeds {0, 90, 200} on Test A (N=800) at conf=0.25,
iou=0.70, max_det=300, auditing surplus cross-class boxes, deployment precision,
Macro-F1, Top-1 accuracy, QWK, and ordinal MAE.
"""
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.block import SPPF

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AUDITS_OUT_DIR", str(REPO_ROOT / "work_audits")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "p1_8_agnostic_nms.json"

DOMAIN_A = Path(os.environ.get("DOMAIN_A_DIR", str(REPO_ROOT / "datasets" / "domain_a")))
TEST_IMG_DIR = DOMAIN_A / "test" / "images"
TEST_LBL_DIR = Path(os.environ.get("ANNOTATIONS_DIR", str(REPO_ROOT / "annotations"))) / "test" / "labels"
RUNS_ROOT = Path(os.environ.get("RUNS_DIR", str(REPO_ROOT / "runs" / "detect")))
NAMES = ["Fresh", "Stage-1", "Stage-2", "Stage-3"]

CHECKPOINTS = {
    "seed0": Path(os.environ.get("PROPOSED_SINGLEA_CKPT", str(REPO_ROOT / "checkpoints" / "yolov8n_ca_eca_lsk_singleA_seed0.pt"))),
    "seed90": RUNS_ROOT / "640Grape_0YOLOv8n_CA_ECA_LSK_seed90" / "weights" / "best.pt",
    "seed200": RUNS_ROOT / "640Grape_0YOLOv8n_CA_ECA_LSK_seed200" / "weights" / "best.pt",
}


def sppf_eca_aware(self, x):
    y = [self.cv1(x)]
    y.extend(self.m(y[-1]) for _ in range(getattr(self, "n", 3)))
    y = self.cv2(torch.cat(y, 1))
    if getattr(self, "eca", None) is not None:
        y = self.eca(y)
    return y + x if getattr(self, "add", False) else y


SPPF.forward = sppf_eca_aware


def load_model_safe(ckpt: Path) -> YOLO:
    y = YOLO(str(ckpt))
    patched = False
    for m in y.model.model.modules():
        if type(m).__name__ == "SPPF" and getattr(m, "eca", None) is not None:
            m.forward = types.MethodType(sppf_eca_aware, m)
            patched = True
    print(f"  [LOAD] {ckpt.parent.parent.name} | L9={type(y.model.model[9]).__name__} | patched={patched}", flush=True)
    return y


def box_iou_xyxy(a, b) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ba = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ba - inter, 1e-9)


def eval_testA(model: YOLO, agnostic_nms: bool, conf_thr: float = 0.25, iou_thr: float = 0.70) -> dict:
    imgs = sorted(TEST_IMG_DIR.glob("*.jpg"))
    cm = np.zeros((4, 4), dtype=int)
    gt_counts = np.zeros(4, dtype=int)
    bg_fp = np.zeros(4, dtype=int)
    missed_fn = 0
    missed_by_gt = np.zeros(4, dtype=int)
    ious = []
    n_boxes_per_img = []

    for p in imgs:
        parts = (TEST_LBL_DIR / f"{p.stem}.txt").read_text(encoding="utf-8").strip().splitlines()[0].split()
        gt_cls = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:5])
        gt_counts[gt_cls] += 1

        res = model.predict(
            str(p),
            imgsz=640,
            conf=conf_thr,
            iou=iou_thr,
            max_det=300,
            agnostic_nms=agnostic_nms,
            device=0,
            verbose=False,
        )[0]
        H, W = res.orig_shape
        gt_box = [(xc - bw / 2.0) * W, (yc - bh / 2.0) * H, (xc + bw / 2.0) * W, (yc + bh / 2.0) * H]

        boxes = res.boxes
        nb = 0 if boxes is None else len(boxes)
        n_boxes_per_img.append(nb)
        if nb == 0:
            missed_fn += 1
            missed_by_gt[gt_cls] += 1
            continue

        xyxy = boxes.xyxy.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        cand_ious = [box_iou_xyxy(gt_box, b) for b in xyxy]
        best_i = int(np.argmax(cand_ious))

        if cand_ious[best_i] >= 0.5:
            cm[gt_cls, cls_arr[best_i]] += 1
            ious.append(float(cand_ious[best_i]))
            for k in range(nb):
                if k != best_i:
                    bg_fp[cls_arr[k]] += 1
        else:
            missed_fn += 1
            missed_by_gt[gt_cls] += 1
            for k in range(nb):
                bg_fp[cls_arr[k]] += 1

    N_gt = int(gt_counts.sum())
    N_matched = int(cm.sum())
    bg_fp_total = int(bg_fp.sum())
    total_pred_boxes = N_matched + bg_fp_total
    tp_total = int(np.trace(cm))

    # Deployment-level Precision & 4-class Macro-F1 (including surplus boxes and any missed FN)
    deploy_precision_pct = tp_total / max(total_pred_boxes, 1) * 100.0
    deploy_recall_pct = tp_total / max(N_gt, 1) * 100.0

    row_s = cm.sum(axis=1)
    col_s = cm.sum(axis=0)
    deploy_f1s = []
    matched_f1s = []
    for c in range(4):
        tp_c = int(cm[c, c])
        pred_c_deploy = int(col_s[c]) + int(bg_fp[c])
        gt_c_deploy = int(gt_counts[c])
        deploy_f1s.append(2.0 * tp_c / max(pred_c_deploy + gt_c_deploy, 1))
        matched_f1s.append(2.0 * tp_c / max(int(col_s[c]) + int(row_s[c]), 1))

    # Matched-leaf ordinal metrics
    E = np.outer(row_s, col_s) / max(N_matched, 1)
    w_q = np.array([[(j - k) ** 2 / 9.0 for k in range(4)] for j in range(4)])
    w_l = np.array([[abs(j - k) / 3.0 for k in range(4)] for j in range(4)])
    qwk = float(1.0 - (w_q * cm).sum() / max((w_q * E).sum(), 1e-12))
    lwk = float(1.0 - (w_l * cm).sum() / max((w_l * E).sum(), 1e-12))
    po = float(tp_total / max(N_matched, 1))
    pe = float(np.trace(E) / max(N_matched, 1))
    kappa = float((po - pe) / max(1.0 - pe, 1e-12))
    abs_err = np.array([[abs(j - k) for k in range(4)] for j in range(4)])
    mae = float((abs_err * cm).sum() / max(N_matched, 1))
    severe = int(sum(cm[j, k] for j in range(4) for k in range(4) if abs(j - k) >= 2))
    under = int(sum(cm[j, k] for j in range(4) for k in range(4) if k < j))
    over = int(sum(cm[j, k] for j in range(4) for k in range(4) if k > j))
    tot_err = under + over

    return {
        "N_gt": N_gt,
        "N_matched": N_matched,
        "gt_missed_fn": int(missed_fn),
        "missed_by_gt_class": {NAMES[i]: int(missed_by_gt[i]) for i in range(4)},
        "total_pred_boxes": int(total_pred_boxes),
        "bg_false_positives": bg_fp_total,
        "bg_fp_by_class": {NAMES[i]: int(bg_fp[i]) for i in range(4)},
        "n_images_with_multi_box": int(sum(1 for x in n_boxes_per_img if x > 1)),
        "deploy_precision_pct": round(deploy_precision_pct, 2),
        "deploy_recall_pct": round(deploy_recall_pct, 2),
        "deploy_macro_f1_4class_pct": round(float(np.mean(deploy_f1s)) * 100.0, 2),
        "deploy_per_class_f1_pct": {NAMES[i]: round(deploy_f1s[i] * 100.0, 2) for i in range(4)},
        "matched_top1_acc_pct": round(po * 100.0, 2),
        "matched_macro_f1_4class_pct": round(float(np.mean(matched_f1s)) * 100.0, 2),
        "matched_qwk": round(qwk, 4),
        "matched_lwk": round(lwk, 4),
        "matched_cohen_kappa": round(kappa, 4),
        "matched_ordinal_mae": round(mae, 4),
        "matched_severe_errors": severe,
        "matched_total_errors": tot_err,
        "matched_under_count": under,
        "matched_over_count": over,
        "matched_under_share_pct": round(under / max(tot_err, 1) * 100.0, 1),
        "stage1_to_fresh_pct": round(float(cm[1, 0] / max(row_s[1], 1) * 100.0), 2),
        "fresh_to_stage1_pct": round(float(cm[0, 1] / max(row_s[0], 1) * 100.0), 2),
        "iou_mean": round(float(np.mean(ious)), 4) if ious else 0.0,
        "iou_ge_095_pct": round(float(np.mean(np.array(ious) >= 0.95) * 100.0), 2) if ious else 0.0,
        "cm_rows_gt_cols_pred": cm.tolist(),
    }


def summarize_3seeds(per_seed_dict: dict, fields_dp: dict) -> dict:
    out = {}
    seeds = list(per_seed_dict.keys())
    for k, dp in fields_dp.items():
        vals = [float(per_seed_dict[s][k]) for s in seeds]
        out[k] = {
            "mean": round(float(np.mean(vals)), dp),
            "sd_ddof1": round(float(np.std(vals, ddof=1)), dp),
            "sum": int(sum(vals)) if dp == 0 or k in ("bg_false_positives", "gt_missed_fn", "matched_severe_errors", "n_images_with_multi_box") else None,
            "per_seed": {s: per_seed_dict[s][k] for s in seeds},
        }
        if out[k]["sum"] is None:
            del out[k]["sum"]
    return out


def main():
    t0 = time.time()
    print("=== P1-8: agnostic_nms=False vs True on Test A (N=800, 3 seeds Proposed) ===", flush=True)
    print(f"  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)

    for k, p in CHECKPOINTS.items():
        if not (p.is_file() and p.stat().st_size > 1_000_000):
            print(f"[ERROR] Missing or corrupted checkpoint {k}: {p}")
            sys.exit(1)

    per_seed = {}
    for sd, ckpt in CHECKPOINTS.items():
        print(f"\n--- {sd}: {ckpt.parent.parent.name} ---", flush=True)
        y = load_model_safe(ckpt)
        r_false = eval_testA(y, agnostic_nms=False)
        print(
            f"  [agnostic=False] bg_fp={r_false['bg_false_positives']:2d} missed={r_false['gt_missed_fn']} "
            f"deployP={r_false['deploy_precision_pct']:.2f}% deployF1={r_false['deploy_macro_f1_4class_pct']:.2f}% | "
            f"Top1={r_false['matched_top1_acc_pct']:.2f}% QWK={r_false['matched_qwk']:.4f} "
            f"MAE={r_false['matched_ordinal_mae']:.4f} severe={r_false['matched_severe_errors']}",
            flush=True,
        )
        r_true = eval_testA(y, agnostic_nms=True)
        print(
            f"  [agnostic=True ] bg_fp={r_true['bg_false_positives']:2d} missed={r_true['gt_missed_fn']} "
            f"deployP={r_true['deploy_precision_pct']:.2f}% deployF1={r_true['deploy_macro_f1_4class_pct']:.2f}% | "
            f"Top1={r_true['matched_top1_acc_pct']:.2f}% QWK={r_true['matched_qwk']:.4f} "
            f"MAE={r_true['matched_ordinal_mae']:.4f} severe={r_true['matched_severe_errors']}",
            flush=True,
        )
        delta = {
            "bg_false_positives": r_true["bg_false_positives"] - r_false["bg_false_positives"],
            "gt_missed_fn": r_true["gt_missed_fn"] - r_false["gt_missed_fn"],
            "deploy_precision_pp": round(r_true["deploy_precision_pct"] - r_false["deploy_precision_pct"], 2),
            "deploy_macro_f1_pp": round(r_true["deploy_macro_f1_4class_pct"] - r_false["deploy_macro_f1_4class_pct"], 2),
            "matched_top1_pp": round(r_true["matched_top1_acc_pct"] - r_false["matched_top1_acc_pct"], 2),
            "matched_qwk_diff": round(r_true["matched_qwk"] - r_false["matched_qwk"], 4),
            "matched_mae_diff": round(r_true["matched_ordinal_mae"] - r_false["matched_ordinal_mae"], 4),
            "matched_severe_diff": r_true["matched_severe_errors"] - r_false["matched_severe_errors"],
        }
        per_seed[sd] = {
            "checkpoint": str(ckpt),
            "agnostic_nms_false": r_false,
            "agnostic_nms_true": r_true,
            "delta_true_minus_false": delta,
        }
        del y
        torch.cuda.empty_cache()

    fields_dp = {
        "bg_false_positives": 2,
        "gt_missed_fn": 2,
        "n_images_with_multi_box": 2,
        "deploy_precision_pct": 2,
        "deploy_recall_pct": 2,
        "deploy_macro_f1_4class_pct": 2,
        "matched_top1_acc_pct": 2,
        "matched_macro_f1_4class_pct": 2,
        "matched_qwk": 4,
        "matched_lwk": 4,
        "matched_cohen_kappa": 4,
        "matched_ordinal_mae": 4,
        "matched_severe_errors": 2,
        "matched_under_share_pct": 1,
        "stage1_to_fresh_pct": 2,
        "fresh_to_stage1_pct": 2,
        "iou_mean": 4,
    }
    delta_dp = {
        "bg_false_positives": 2,
        "gt_missed_fn": 2,
        "deploy_precision_pp": 2,
        "deploy_macro_f1_pp": 2,
        "matched_top1_pp": 2,
        "matched_qwk_diff": 4,
        "matched_mae_diff": 4,
        "matched_severe_diff": 2,
    }

    out = {
        "experiment": "P1-8_agnostic_nms_comparison",
        "protocol": {
            "dataset": "Test A (N=800)",
            "imgsz": 640,
            "conf": 0.25,
            "iou": 0.70,
            "max_det": 300,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "matching": "Highest-IoU box matching against single GT leaf (IoU>=0.5); remaining post-NMS boxes counted as surplus bg_false_positives",
            "sd_note": "Sample standard deviation across 3 seeds (ddof=1)",
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "summary_3seed": {
            "agnostic_nms_false": summarize_3seeds({s: per_seed[s]["agnostic_nms_false"] for s in per_seed}, fields_dp),
            "agnostic_nms_true": summarize_3seeds({s: per_seed[s]["agnostic_nms_true"] for s in per_seed}, fields_dp),
            "delta_true_minus_false": summarize_3seeds({s: per_seed[s]["delta_true_minus_false"] for s in per_seed}, delta_dp),
        },
        "per_seed": per_seed,
    }

    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {OUT_JSON} in {out['protocol']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
