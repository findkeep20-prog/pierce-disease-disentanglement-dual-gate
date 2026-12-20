#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Prospective frozen-threshold selective grading verification (end-to-end & pre-NMS).

Evaluates the Multi-ABC seed-0 checkpoint on ABC_valid (N=1,200), ABC_test
(N=2,400), and unseen S_test (N=800) under both end-to-end class-agnostic NMS
(agnostic_nms=True, conf=0.25, iou=0.70) and pre-NMS square-letterbox scoring,
applying validation-calibrated frozen thresholds (tau_0.05, tau_0.30, etc.).
"""
import json
import os
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.nn.modules.block import SPPF

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AUDITS_OUT_DIR", str(REPO_ROOT / "work_audits")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "p1_11_e2e_prospective.json"
ID_CACHE_NPZ = OUT_DIR / "p1_2_9_multiabc_id_cache.npz"

CROSS = Path(os.environ.get("CROSSBG_DATASETS_DIR", str(REPO_ROOT / "work_crossbg" / "datasets")))
CKPT_ABC = Path(
    os.environ.get(
        "PROPOSED_ABC_CKPT",
        str(REPO_ROOT / "checkpoints" / "yolov8n_ca_eca_lsk_multiABC_seed0.pt"),
    )
)

NAMES = ["Fresh", "Stage-1", "Stage-2", "Stage-3"]
IMGSZ = 640
NOMINAL_COVS = [0.95, 0.90, 0.80, 0.70, 0.50]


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
    for m in y.model.model.modules():
        if type(m).__name__ == "SPPF" and getattr(m, "eca", None) is not None:
            m.forward = types.MethodType(sppf_eca_aware, m)
    return y


def box_iou_xyxy(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ba = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ba - inter, 1e-9)


def ordinal_metrics(y_true: np.ndarray, y_pred: np.ndarray, loc_ok: np.ndarray) -> dict:
    n = int(len(y_true))
    if n == 0:
        return {"n": 0}
    e2e_correct = loc_ok & (y_pred == y_true)
    e2e_acc = float(e2e_correct.mean() * 100.0)
    valid = loc_ok & (y_pred >= 0)
    n_valid = int(valid.sum())
    n_missed = int((~valid).sum())
    cm = np.zeros((4, 4), dtype=int)
    for yt, yp in zip(y_true[valid], y_pred[valid]):
        cm[int(yt), int(yp)] += 1
    row_s = cm.sum(axis=1)
    col_s = cm.sum(axis=0)
    E = np.outer(row_s, col_s) / max(n_valid, 1)
    w_q = np.array([[(j - k) ** 2 / 9.0 for k in range(4)] for j in range(4)])
    qwk = float(1.0 - (w_q * cm).sum() / max((w_q * E).sum(), 1e-12)) if n_valid > 0 else 0.0
    abs_err = np.array([[abs(j - k) for k in range(4)] for j in range(4)])
    mae = float((abs_err * cm).sum() / max(n_valid, 1)) if n_valid > 0 else 0.0
    severe = int(sum(cm[j, k] for j in range(4) for k in range(4) if abs(j - k) >= 2))
    matched_acc = float(np.trace(cm) / max(n_valid, 1) * 100.0)
    return {
        "n": n,
        "n_localized": n_valid,
        "n_missed_or_unlocalized": n_missed,
        "e2e_acc_pct": round(e2e_acc, 2),
        "e2e_err_pct": round(100.0 - e2e_acc, 2),
        "matched_top1_acc_pct": round(matched_acc, 2),
        "qwk": round(qwk, 4),
        "mae": round(mae, 4),
        "severe_errors": severe,
    }


def run_e2e_split(y: YOLO, domains: list[str], split: str, agnostic_nms: bool = True) -> dict:
    t0 = time.time()
    gts, preds, confs, loc_oks, n_boxes_list, ious = [], [], [], [], [], []
    surplus_total = 0
    for dom in domains:
        img_dir = CROSS / dom / split / "images"
        lbl_dir = CROSS / dom / split / "labels"
        imgs = sorted(img_dir.glob("*.jpg"))
        for p in imgs:
            parts = (lbl_dir / f"{p.stem}.txt").read_text(encoding="utf-8").strip().splitlines()[0].split()
            gt_cls = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:5])

            res = y.predict(
                str(p),
                imgsz=IMGSZ,
                conf=0.25,
                iou=0.70,
                max_det=300,
                agnostic_nms=agnostic_nms,
                device=0,
                verbose=False,
            )[0]
            H, W = res.orig_shape
            gt_box = [(xc - bw / 2.0) * W, (yc - bh / 2.0) * H, (xc + bw / 2.0) * W, (yc + bh / 2.0) * H]
            boxes = res.boxes
            nb = 0 if boxes is None else len(boxes)
            n_boxes_list.append(nb)
            if nb == 0:
                gts.append(gt_cls)
                preds.append(-1)
                confs.append(0.0)
                loc_oks.append(False)
                continue

            # Strictly deployable (GT-blind) selection: top-confidence post-NMS detection
            xyxy = boxes.xyxy.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            conf_arr = boxes.conf.cpu().numpy()
            top_i = int(np.argmax(conf_arr))
            iou_top = box_iou_xyxy(gt_box, xyxy[top_i])
            if iou_top >= 0.5:
                surplus_total += nb - 1
                ious.append(iou_top)
                loc_oks.append(True)
            else:
                surplus_total += nb
                loc_oks.append(False)

            gts.append(gt_cls)
            preds.append(int(cls_arr[top_i]))
            confs.append(float(conf_arr[top_i]))

    arr_gt = np.array(gts, dtype=int)
    arr_pred = np.array(preds, dtype=int)
    arr_conf = np.array(confs, dtype=np.float64)
    arr_loc = np.array(loc_oks, dtype=bool)
    arr_nb = np.array(n_boxes_list, dtype=int)
    tag = f"{'+'.join(domains)}_{split}_agn{int(agnostic_nms)}"
    print(
        f"  [{tag:24s}] n={len(arr_gt):4d} ({time.time()-t0:4.1f}s) | "
        f"surplus={surplus_total} multi_box={(arr_nb > 1).sum()} missed={(~arr_loc).sum()} | "
        f"e2e_acc={(arr_loc & (arr_pred == arr_gt)).mean()*100:.2f}%",
        flush=True,
    )
    return {
        "gt": arr_gt,
        "pred": arr_pred,
        "conf": arr_conf,
        "loc_ok": arr_loc,
        "n_boxes": arr_nb,
        "surplus_boxes": int(surplus_total),
        "n_images_multi_box": int((arr_nb > 1).sum()),
        "iou_mean": round(float(np.mean(ious)), 4) if ious else 0.0,
    }


def eval_prospective_and_retrospective(rec: dict, thrs_val: dict) -> dict:
    gt, pred, conf, loc_ok = rec["gt"], rec["pred"], rec["conf"], rec["loc_ok"]
    N = len(gt)
    base = ordinal_metrics(gt, pred, loc_ok)
    base_err = base["e2e_err_pct"]

    prospective = {}
    for cov_nom, thr in thrs_val.items():
        mask = conf >= thr
        m = ordinal_metrics(gt[mask], pred[mask], loc_ok[mask])
        cov_actual = float(mask.mean() * 100.0)
        err_red = round((1.0 - m["e2e_err_pct"] / max(base_err, 1e-9)) * 100.0, 2) if m["n"] > 0 else 0.0
        prospective[cov_nom] = {
            "val_threshold": round(float(thr), 4),
            "actual_coverage_pct": round(cov_actual, 2),
            "accepted_count": int(mask.sum()),
            "rejected_count": int((~mask).sum()),
            "error_reduction_pct": err_red,
            **m,
        }

    # Retrospective exact test-set ranking (identical to Geifman & El-Yaniv / p0_multiabc_ood.json)
    order = np.argsort(-conf)
    retrospective = {}
    for cov in [1.00, 0.95, 0.90, 0.80, 0.70, 0.50]:
        k = max(1, int(round(N * cov)))
        idx = order[:k]
        m = ordinal_metrics(gt[idx], pred[idx], loc_ok[idx])
        err_red = round((1.0 - m["e2e_err_pct"] / max(base_err, 1e-9)) * 100.0, 2)
        retrospective[f"{cov:.2f}"] = {
            "empirical_cutoff_score": round(float(conf[idx[-1]]), 4),
            "error_reduction_pct": err_red,
            **m,
        }

    return {
        "n_total": N,
        "surplus_boxes": rec["surplus_boxes"],
        "n_images_multi_box": rec["n_images_multi_box"],
        "iou_mean": rec["iou_mean"],
        "baseline_100pct": base,
        "prospective_frozen_val_thresholds": prospective,
        "retrospective_test_quantiles": retrospective,
    }


def letterbox_square_640(im: Image.Image, new: int = IMGSZ, color: int = 114) -> Image.Image:
    w, h = im.size
    r = min(new / w, new / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    im = im.resize((nw, nh), Image.BILINEAR)
    cv = Image.new("RGB", (new, new), (color, color, color))
    cv.paste(im, ((new - nw) // 2, (new - nh) // 2))
    return cv


def extract_prenms_S_test(y: YOLO, batch_size: int = 16) -> dict:
    model = y.model.eval().cuda()
    img_dir = CROSS / "bgS" / "test" / "images"
    files = sorted(img_dir.glob("*.jpg"))
    gts, confs, preds = [], [], []
    for start in range(0, len(files), batch_size):
        chunk = files[start:start + batch_size]
        imgs = []
        for p in chunk:
            im = letterbox_square_640(Image.open(p).convert("RGB"))
            imgs.append(np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0)
        x = torch.from_numpy(np.stack(imgs, axis=0)).cuda(non_blocking=True)
        with torch.inference_mode():
            out = model(x)
        pred = (out[0] if isinstance(out, (list, tuple)) else out).float().cpu().numpy()
        for i, p in enumerate(chunk):
            prob = pred[i, 4:, :]
            per_box_max = prob.max(axis=0)
            n_star = int(per_box_max.argmax())
            p_star = prob[:, n_star]
            gt_i = next(idx for idx, n in enumerate(NAMES) if p.name.startswith(n))
            gts.append(gt_i)
            confs.append(float(per_box_max[n_star]))
            preds.append(int(p_star.argmax()))
    return {
        "gt": np.array(gts, dtype=int),
        "pred": np.array(preds, dtype=int),
        "conf": np.array(confs, dtype=np.float64),
        "loc_ok": np.ones(len(gts), dtype=bool),
        "surplus_boxes": 0,
        "n_images_multi_box": 0,
        "iou_mean": 0.0,
    }


def main():
    t0 = time.time()
    print("=== P1-11: End-to-End (agnostic_nms=True) & Pre-NMS Prospective Selective Grading ===", flush=True)
    y = load_model_safe(CKPT_ABC)

    # 1. End-to-end post-NMS (agnostic_nms=True) on ABC_valid, ABC_test, S_test
    #    Plus quick agnostic_nms=False check on S_test to quantify surplus box removal under domain shift
    rec_val = run_e2e_split(y, ["bgA", "bgB", "bgC"], "valid", agnostic_nms=True)
    rec_abc = run_e2e_split(y, ["bgA", "bgB", "bgC"], "test", agnostic_nms=True)
    rec_s = run_e2e_split(y, ["bgS"], "test", agnostic_nms=True)
    rec_s_false = run_e2e_split(y, ["bgS"], "test", agnostic_nms=False)

    thrs_e2e = {f"tau_{1.0-c:.2f}_nom{int(c*100)}": float(np.quantile(rec_val["conf"], 1.0 - c)) for c in NOMINAL_COVS}
    e2e_abc = eval_prospective_and_retrospective(rec_abc, thrs_e2e)
    e2e_s = eval_prospective_and_retrospective(rec_s, thrs_e2e)

    # 2. Pre-NMS square-letterbox prospective verification (reusing cached ABC_valid / ABC_test)
    z = np.load(ID_CACHE_NPZ)
    pre_val_conf = z["ABC_valid__max_conf"].astype(np.float64)
    pre_abc = {
        "gt": z["ABC_test__gt"].astype(int),
        "pred": z["ABC_test__pred_cls"].astype(int),
        "conf": z["ABC_test__max_conf"].astype(np.float64),
        "loc_ok": np.ones(len(z["ABC_test__gt"]), dtype=bool),
        "surplus_boxes": 0,
        "n_images_multi_box": 0,
        "iou_mean": 0.0,
    }
    pre_s = extract_prenms_S_test(y)
    thrs_pre = {f"tau_{1.0-c:.2f}_nom{int(c*100)}": float(np.quantile(pre_val_conf, 1.0 - c)) for c in NOMINAL_COVS}
    prenms_abc = eval_prospective_and_retrospective(pre_abc, thrs_pre)
    prenms_s = eval_prospective_and_retrospective(pre_s, thrs_pre)

    print("\n=== SUMMARY: E2E (agnostic_nms=True) PROSPECTIVE ===", flush=True)
    for k in ("tau_0.05_nom95", "tau_0.30_nom70"):
        a = e2e_abc["prospective_frozen_val_thresholds"][k]
        s = e2e_s["prospective_frozen_val_thresholds"][k]
        print(
            f"  [E2E {k}] thr={a['val_threshold']:.4f} | "
            f"Test ABC: cov={a['actual_coverage_pct']:.2f}% acc={a['e2e_acc_pct']:.2f}% (errRed={a['error_reduction_pct']:.1f}%) | "
            f"Test S: cov={s['actual_coverage_pct']:.2f}% acc={s['e2e_acc_pct']:.2f}% (errRed={s['error_reduction_pct']:.1f}%)",
            flush=True,
        )
    print("=== SUMMARY: PRE-NMS SQUARE-LETTERBOX PROSPECTIVE ===", flush=True)
    for k in ("tau_0.05_nom95", "tau_0.30_nom70"):
        a = prenms_abc["prospective_frozen_val_thresholds"][k]
        s = prenms_s["prospective_frozen_val_thresholds"][k]
        print(
            f"  [PRE {k}] thr={a['val_threshold']:.4f} | "
            f"Test ABC: cov={a['actual_coverage_pct']:.2f}% acc={a['e2e_acc_pct']:.2f}% (errRed={a['error_reduction_pct']:.1f}%) | "
            f"Test S: cov={s['actual_coverage_pct']:.2f}% acc={s['e2e_acc_pct']:.2f}% (errRed={s['error_reduction_pct']:.1f}%)",
            flush=True,
        )

    out = {
        "experiment": "P1-11_e2e_agnostic_nms_and_prospective_selective_grading",
        "protocol": {
            "checkpoint": str(CKPT_ABC),
            "e2e_inference": "Ultralytics predict() imgsz=640, conf=0.25, iou=0.70, max_det=300, agnostic_nms=True; GT-blind top-confidence surviving box selection",
            "calibration_split": "ABC_valid (N=1,200)",
            "eval_splits": {"Test_ABC": 2400, "Test_S": 800},
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "e2e_agnostic_nms_true": {
            "val_thresholds_from_ABC_valid": {k: round(v, 4) for k, v in thrs_e2e.items()},
            "ABC_valid_summary": {
                "surplus_boxes": rec_val["surplus_boxes"],
                "baseline_100pct": ordinal_metrics(rec_val["gt"], rec_val["pred"], rec_val["loc_ok"]),
            },
            "Test_ABC": e2e_abc,
            "Test_S": e2e_s,
            "Test_S_agnostic_nms_false_ref": {
                "surplus_boxes": rec_s_false["surplus_boxes"],
                "n_images_multi_box": rec_s_false["n_images_multi_box"],
                "baseline_100pct": ordinal_metrics(rec_s_false["gt"], rec_s_false["pred"], rec_s_false["loc_ok"]),
            },
        },
        "prenms_square_letterbox": {
            "val_thresholds_from_ABC_valid": {k: round(v, 4) for k, v in thrs_pre.items()},
            "Test_ABC": prenms_abc,
            "Test_S": prenms_s,
        },
    }

    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {OUT_JSON} in {out['protocol']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
