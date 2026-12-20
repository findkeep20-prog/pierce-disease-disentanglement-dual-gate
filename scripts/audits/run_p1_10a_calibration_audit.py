#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Post-NMS 4-baseline ECE ablation, Bayesian asymmetric ordinal calibration, and seed-0 mAP check.

Computes per-seed and 3-seed mean +/- SD (ddof=1) on Domain A validation (N=400)
and Test A (N=800) across seeds {0, 90, 200}:
  1. 10-bin ECE across raw max-sigmoid, row-normalized sigmoid, untempered
     softmax (T=1.0), and validation-fitted temperature-scaled softmax (T*).
  2. Bayesian minimum expected risk decoding under linear and quadratic
     asymmetric underestimation penalties alpha in [1, 15].
  3. Standard mAP verification (conf=0.001, iou=0.70, max_det=300) for seed 0.
"""
import json
import os
import shutil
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
OUT_JSON = OUT_DIR / "p1_10a_calibration_audit.json"
TMP_VAL_PROJ = OUT_DIR / "_tmp_val_p1_10a"

GRAPE_ROOT = Path(os.environ.get("DOMAIN_A_DIR", str(REPO_ROOT / "datasets" / "domain_a")))
RUNS_ROOT = Path(os.environ.get("RUNS_DIR", str(REPO_ROOT / "runs" / "detect")))
DATA_YAML = str(GRAPE_ROOT / "data.yaml")
NAMES = ["Fresh", "Stage-1", "Stage-2", "Stage-3"]
ALPHA_GRID = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0]

CHECKPOINTS = {
    "seed0": Path(os.environ.get("PROPOSED_SINGLEA_CKPT", str(REPO_ROOT / "checkpoints" / "yolov8n_ca_eca_lsk_singleA_seed0.pt"))),
    "seed90": RUNS_ROOT / "640Grape_0YOLOv8n_CA_ECA_LSK_seed90" / "weights" / "best.pt",
    "seed200": RUNS_ROOT / "640Grape_0YOLOv8n_CA_ECA_LSK_seed200" / "weights" / "best.pt",
}
LOWGRAPE_SEED0 = Path(os.environ.get("LOWGRAPE_SEED0_CKPT", str(CHECKPOINTS["seed0"])))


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


def verify_seed0_tensor_identity() -> dict:
    c1 = torch.load(str(CHECKPOINTS["seed0"]), map_location="cpu", weights_only=False)
    c2 = torch.load(str(LOWGRAPE_SEED0), map_location="cpu", weights_only=False)
    sd1 = (c1.get("ema") or c1["model"]).state_dict()
    sd2 = (c2.get("ema") or c2["model"]).state_dict()
    max_diff = max(float((sd1[k].float() - sd2[k].float()).abs().max()) for k in sd1)
    return {
        "grape_seed0": str(CHECKPOINTS["seed0"]),
        "lowgrape_seed0": str(LOWGRAPE_SEED0),
        "n_state_keys": len(sd1),
        "max_tensor_abs_diff": max_diff,
        "identical_weights": max_diff == 0.0,
    }


def box_iou_xyxy(a, b) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ba = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ba - inter, 1e-9)


def extract_postnms_matched_probs(y: YOLO, split: str, conf_thr: float = 0.25, iou_thr: float = 0.70):
    img_dir = GRAPE_ROOT / split / "images"
    lbl_dir = GRAPE_ROOT / split / "labels"
    imgs = sorted(img_dir.glob("*.jpg"))

    hook_buf = {}

    def detect_hook(mod, inp, out):
        pred = out[0] if isinstance(out, (list, tuple)) else out
        hook_buf["raw"] = pred[0].detach().float().cpu().numpy()

    h_handle = y.model.model[-1].register_forward_hook(detect_hook)

    gts, probs, win_clss = [], [], []
    missed, bg_fp_total = 0, 0
    max_conf_diff = 0.0
    try:
        for p in imgs:
            parts = (lbl_dir / f"{p.stem}.txt").read_text(encoding="utf-8").strip().splitlines()[0].split()
            gt_cls = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:5])

            res = y.predict(str(p), imgsz=640, conf=conf_thr, iou=iou_thr, max_det=300, device=0, verbose=False)[0]
            H, W = res.orig_shape
            gt_box = [(xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H]

            raw = hook_buf["raw"]
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                missed += 1
                continue

            xyxy = boxes.xyxy.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            conf_arr = boxes.conf.cpu().numpy()
            cand_ious = [box_iou_xyxy(gt_box, b) for b in xyxy]
            best_i = int(np.argmax(cand_ious))
            if cand_ious[best_i] < 0.5:
                missed += 1
                bg_fp_total += len(xyxy)
                continue

            bg_fp_total += len(xyxy) - 1
            win_box = xyxy[best_i]
            win_cls = int(cls_arr[best_i])
            win_conf = float(conf_arr[best_i])

            cls_p = raw[4:, :]
            conf_diffs = np.abs(cls_p[win_cls, :] - win_conf)
            min_diff = float(conf_diffs.min())
            near = np.where(conf_diffs <= min_diff + 1e-4)[0]
            if len(near) == 1:
                anchor_idx = int(near[0])
            else:
                cx_norm_win = (win_box[0] + win_box[2]) / (2.0 * W)
                cy_norm_win = (win_box[1] + win_box[3]) / (2.0 * H)
                r_gain = min(640.0 / H, 640.0 / W)
                in_w = int(round(W * r_gain))
                in_h = int(round(H * r_gain))
                pad_w = ((32 - in_w % 32) % 32) / 2.0
                pad_h = ((32 - in_h % 32) % 32) / 2.0
                cx_exp = cx_norm_win * W * r_gain + pad_w
                cy_exp = cy_norm_win * H * r_gain + pad_h
                dist = (raw[0, near] - cx_exp) ** 2 + (raw[1, near] - cy_exp) ** 2
                anchor_idx = int(near[int(np.argmin(dist))])

            p_vec = cls_p[:, anchor_idx].copy()
            diff_val = abs(float(p_vec[win_cls]) - win_conf)
            max_conf_diff = max(max_conf_diff, diff_val)
            assert diff_val < 1e-3, f"Anchor back-match failed for {p.name}: diff={diff_val}"

            gts.append(gt_cls)
            probs.append(p_vec)
            win_clss.append(win_cls)
    finally:
        h_handle.remove()

    return (
        np.array(gts, dtype=int),
        np.stack(probs, axis=0),
        np.array(win_clss, dtype=int),
        missed,
        bg_fp_total,
        max_conf_diff,
    )


def probs_to_logits(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def softmax_temp(logits: np.ndarray, T: float) -> np.ndarray:
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def fit_temperature(y_val: np.ndarray, logits_val: np.ndarray) -> float:
    def nll(T):
        q = softmax_temp(logits_val, T)
        return float(-np.mean(np.log(np.clip(q[np.arange(len(y_val)), y_val], 1e-12, 1.0))))

    coarse = np.linspace(0.5, 10.0, 191)
    best_T = float(min(coarse, key=nll))
    fine = np.linspace(max(0.2, best_T - 0.15), best_T + 0.15, 301)
    best_T = float(min(fine, key=nll))
    return round(best_T, 4)


def compute_ece_from_conf_pred(y_true: np.ndarray, conf: np.ndarray, pred: np.ndarray, n_bins: int = 10) -> float:
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += float(m.mean()) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return round(ece, 4)


def compute_ece(y_true: np.ndarray, q: np.ndarray, n_bins: int = 10) -> float:
    return compute_ece_from_conf_pred(y_true, q.max(axis=1), q.argmax(axis=1), n_bins=n_bins)


def compute_nll_brier(y_true: np.ndarray, q: np.ndarray) -> dict:
    n = len(y_true)
    nll = float(-np.mean(np.log(np.clip(q[np.arange(n), y_true], 1e-12, 1.0))))
    oh = np.zeros_like(q)
    oh[np.arange(n), y_true] = 1.0
    brier = float(np.mean(np.sum((q - oh) ** 2, axis=1)))
    return {"nll": round(nll, 4), "brier": round(brier, 4)}


def cost_matrix(alpha: float, mode: str = "linear") -> np.ndarray:
    C = np.zeros((4, 4), dtype=float)
    power = 1 if mode == "linear" else 2
    for j in range(4):
        for k in range(4):
            if k < j:
                C[j, k] = alpha * (abs(j - k) ** power)
            elif k > j:
                C[j, k] = 1.0 * (abs(k - j) ** power)
    return C


def predict_bayes(q: np.ndarray, alpha: float, mode: str = "linear") -> np.ndarray:
    return np.argmin(q @ cost_matrix(alpha, mode=mode), axis=1)


def eval_ordinal(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    cm = np.zeros((4, 4), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        cm[yt, yp] += 1
    N = int(cm.sum())
    row_s = cm.sum(axis=1)
    col_s = cm.sum(axis=0)
    E = np.outer(row_s, col_s) / max(N, 1)
    w_q = np.array([[(j - k) ** 2 / 9.0 for k in range(4)] for j in range(4)])
    qwk = float(1.0 - (w_q * cm).sum() / max((w_q * E).sum(), 1e-12))
    po = float(np.trace(cm) / max(N, 1))
    abs_err = np.array([[abs(j - k) for k in range(4)] for j in range(4)])
    mae = float((abs_err * cm).sum() / max(N, 1))
    severe = int(sum(cm[j, k] for j in range(4) for k in range(4) if abs(j - k) >= 2))
    under = int(sum(cm[j, k] for j in range(4) for k in range(4) if k < j))
    over = int(sum(cm[j, k] for j in range(4) for k in range(4) if k > j))
    tot_err = under + over
    return {
        "N": N,
        "top1_acc_pct": round(po * 100.0, 2),
        "qwk": round(qwk, 4),
        "mae": round(mae, 4),
        "severe_errors": severe,
        "total_errors": tot_err,
        "under_count": under,
        "over_count": over,
        "under_share_pct": round(under / max(tot_err, 1) * 100.0, 1),
        "stage1_to_fresh_pct": round(float(cm[1, 0] / max(row_s[1], 1) * 100.0), 2),
        "fresh_to_stage1_pct": round(float(cm[0, 1] / max(row_s[0], 1) * 100.0), 2),
        "cm": cm.tolist(),
    }


def agg_metric_dict(rows_by_seed: dict, fields_dp: dict) -> dict:
    seeds = list(rows_by_seed.keys())
    out = {}
    for k, dp in fields_dp.items():
        vals = [float(rows_by_seed[s][k]) for s in seeds]
        entry = {
            "mean": round(float(np.mean(vals)), dp),
            "sd_ddof1": round(float(np.std(vals, ddof=1)), dp),
            "per_seed": {s: rows_by_seed[s][k] for s in seeds},
        }
        if k == "severe_errors":
            entry["total_3seed"] = int(sum(vals))
        out[k] = entry
    return out


def eval_seed0_map(y: YOLO) -> dict:
    TMP_VAL_PROJ.mkdir(parents=True, exist_ok=True)
    res = {}
    try:
        for split in ("val", "test"):
            m = y.val(
                data=DATA_YAML,
                split=split,
                imgsz=640,
                conf=0.001,
                iou=0.70,
                max_det=300,
                batch=16,
                device=0,
                workers=0,
                plots=False,
                save=False,
                verbose=False,
                project=str(TMP_VAL_PROJ),
                name=f"seed0_{split}",
                exist_ok=True,
            )
            res[split] = {
                "P": round(float(m.box.mp) * 100.0, 2),
                "R": round(float(m.box.mr) * 100.0, 2),
                "mAP50": round(float(m.box.map50) * 100.0, 2),
                "mAP50_95": round(float(m.box.map) * 100.0, 2),
                "per_class_AP50": {NAMES[i]: round(float(m.box.ap50[i]) * 100.0, 2) for i in range(4)},
            }
            print(
                f"  [seed0 mAP {split:4s}] P={res[split]['P']:.2f}% R={res[split]['R']:.2f}% "
                f"mAP@0.5={res[split]['mAP50']:.2f}% mAP@0.5:0.95={res[split]['mAP50_95']:.2f}% | "
                f"Stage-2={res[split]['per_class_AP50']['Stage-2']:.2f}%",
                flush=True,
            )
    finally:
        shutil.rmtree(TMP_VAL_PROJ, ignore_errors=True)
    return res


def main():
    t0 = time.time()
    print("=== P1-10a: Calibration Baseline Ablation, Per-Seed Mean±SD, & Seed-0 mAP ===", flush=True)

    id_check = verify_seed0_tensor_identity()
    print(f"  [IDENTITY] Grape seed0 vs lowGrape seed0 max_tensor_abs_diff = {id_check['max_tensor_abs_diff']}", flush=True)

    per_seed = {}
    seed0_map_eval = None

    for sd, ckpt in CHECKPOINTS.items():
        print(f"\n--- {sd}: {ckpt.parent.parent.name} ---", flush=True)
        y = load_model_safe(ckpt)

        if sd == "seed0":
            # Evaluate Test A & val mAP on the exact logit-archived seed-0 checkpoint
            # Note: load fresh copy for val() because val() fuses model slightly differently from predict? Actually same model!
            seed0_map_eval = eval_seed0_map(y)

        y_val, p_val, win_val, miss_val, bgfp_val, _ = extract_postnms_matched_probs(y, "valid")
        y_tst, p_tst, win_tst, miss_tst, bgfp_tst, _ = extract_postnms_matched_probs(y, "test")

        # 4 probability representations
        q_val_rownorm = p_val / np.maximum(p_val.sum(axis=1, keepdims=True), 1e-9)
        q_tst_rownorm = p_tst / np.maximum(p_tst.sum(axis=1, keepdims=True), 1e-9)

        z_val = probs_to_logits(p_val)
        z_tst = probs_to_logits(p_tst)

        q_val_sm_t1 = softmax_temp(z_val, 1.0)
        q_tst_sm_t1 = softmax_temp(z_tst, 1.0)

        T_star = fit_temperature(y_val, z_val)
        q_val_cal = softmax_temp(z_val, T_star)
        q_tst_cal = softmax_temp(z_tst, T_star)

        # 10-bin ECE across all 4 representations (valid & Test A)
        ece_val = {
            "raw_max_sigmoid": compute_ece_from_conf_pred(y_val, p_val.max(axis=1), p_val.argmax(axis=1)),
            "row_norm_sigmoid": compute_ece(y_val, q_val_rownorm),
            "untempered_softmax_T1": compute_ece(y_val, q_val_sm_t1),
            "temp_scaled_softmax_Tstar": compute_ece(y_val, q_val_cal),
        }
        ece_tst = {
            "raw_max_sigmoid": compute_ece_from_conf_pred(y_tst, p_tst.max(axis=1), p_tst.argmax(axis=1)),
            "row_norm_sigmoid": compute_ece(y_tst, q_tst_rownorm),
            "untempered_softmax_T1": compute_ece(y_tst, q_tst_sm_t1),
            "temp_scaled_softmax_Tstar": compute_ece(y_tst, q_tst_cal),
        }
        # Also verify mean confidence vs accuracy (overconfidence diagnostic)
        conf_diag_tst = {
            "accuracy": round(float(np.mean(win_tst == y_tst)), 4),
            "mean_conf_raw_max_sigmoid": round(float(p_tst.max(axis=1).mean()), 4),
            "mean_conf_row_norm_sigmoid": round(float(q_tst_rownorm.max(axis=1).mean()), 4),
            "mean_conf_untempered_softmax_T1": round(float(q_tst_sm_t1.max(axis=1).mean()), 4),
            "mean_conf_temp_scaled_Tstar": round(float(q_tst_cal.max(axis=1).mean()), 4),
        }
        proper_tst = {
            "row_norm_sigmoid": compute_nll_brier(y_tst, q_tst_rownorm),
            "untempered_softmax_T1": compute_nll_brier(y_tst, q_tst_sm_t1),
            "temp_scaled_softmax_Tstar": compute_nll_brier(y_tst, q_tst_cal),
        }

        print(
            f"  [ECE Test A] T*={T_star:.3f} | max_p={ece_tst['raw_max_sigmoid']:.4f} | "
            f"row_norm={ece_tst['row_norm_sigmoid']:.4f} | softmax(T=1)={ece_tst['untempered_softmax_T1']:.4f} | "
            f"softmax(T*)={ece_tst['temp_scaled_softmax_Tstar']:.4f}",
            flush=True,
        )

        tst_base = eval_ordinal(y_tst, win_tst)
        sweeps = {}
        for mode in ("linear", "quadratic"):
            sweeps[f"test_temp_scaled_{mode}"] = {
                str(a): eval_ordinal(y_tst, predict_bayes(q_tst_cal, a, mode)) for a in ALPHA_GRID
            }
            sweeps[f"test_untempered_T1_{mode}"] = {
                str(a): eval_ordinal(y_tst, predict_bayes(q_tst_sm_t1, a, mode)) for a in ALPHA_GRID
            }
            sweeps[f"test_raw_sigmoid_{mode}"] = {
                str(a): eval_ordinal(y_tst, predict_bayes(q_tst_rownorm, a, mode)) for a in ALPHA_GRID
            }

        per_seed[sd] = {
            "checkpoint": str(ckpt),
            "T_star_valid": T_star,
            "test_missed_fn": miss_tst,
            "test_bg_fp": bgfp_tst,
            "ece_valid": ece_val,
            "ece_testA": ece_tst,
            "confidence_diagnostics_testA": conf_diag_tst,
            "proper_scoring_testA": proper_tst,
            "test_baseline_argmax": tst_base,
            **sweeps,
        }
        del y
        torch.cuda.empty_cache()

    # Aggregate 3-seed mean ± SD
    ece_fields = {
        "raw_max_sigmoid": 4,
        "row_norm_sigmoid": 4,
        "untempered_softmax_T1": 4,
        "temp_scaled_softmax_Tstar": 4,
    }
    ord_fields = {
        "top1_acc_pct": 2,
        "qwk": 4,
        "mae": 4,
        "severe_errors": 2,
        "under_share_pct": 1,
        "stage1_to_fresh_pct": 2,
        "fresh_to_stage1_pct": 2,
    }

    ece_tst_agg = agg_metric_dict({s: per_seed[s]["ece_testA"] for s in per_seed}, ece_fields)
    ece_val_agg = agg_metric_dict({s: per_seed[s]["ece_valid"] for s in per_seed}, ece_fields)
    T_vals = [per_seed[s]["T_star_valid"] for s in per_seed]

    # Relative ECE reductions from each baseline
    m_cal = ece_tst_agg["temp_scaled_softmax_Tstar"]["mean"]
    ece_reductions_testA = {
        "vs_raw_max_sigmoid_pct": round((1.0 - m_cal / ece_tst_agg["raw_max_sigmoid"]["mean"]) * 100.0, 1),
        "vs_row_norm_sigmoid_pct": round((1.0 - m_cal / ece_tst_agg["row_norm_sigmoid"]["mean"]) * 100.0, 1),
        "vs_untempered_softmax_T1_pct": round((1.0 - m_cal / ece_tst_agg["untempered_softmax_T1"]["mean"]) * 100.0, 1),
        "normalization_alone_row_norm_to_T1_pct": round(
            (1.0 - ece_tst_agg["untempered_softmax_T1"]["mean"] / ece_tst_agg["row_norm_sigmoid"]["mean"]) * 100.0, 1
        ),
        "normalization_alone_max_p_to_T1_pct": round(
            (1.0 - ece_tst_agg["untempered_softmax_T1"]["mean"] / ece_tst_agg["raw_max_sigmoid"]["mean"]) * 100.0, 1
        ),
    }

    key_operating_points = {
        "baseline_argmax": agg_metric_dict({s: per_seed[s]["test_baseline_argmax"] for s in per_seed}, ord_fields),
        "temp_scaled_linear_a1.0": agg_metric_dict({s: per_seed[s]["test_temp_scaled_linear"]["1.0"] for s in per_seed}, ord_fields),
        "temp_scaled_linear_a2.0_star": agg_metric_dict({s: per_seed[s]["test_temp_scaled_linear"]["2.0"] for s in per_seed}, ord_fields),
        "temp_scaled_linear_a2.5_peak": agg_metric_dict({s: per_seed[s]["test_temp_scaled_linear"]["2.5"] for s in per_seed}, ord_fields),
        "temp_scaled_linear_a4.0_bal": agg_metric_dict({s: per_seed[s]["test_temp_scaled_linear"]["4.0"] for s in per_seed}, ord_fields),
        "temp_scaled_quadratic_a3.0": agg_metric_dict({s: per_seed[s]["test_temp_scaled_quadratic"]["3.0"] for s in per_seed}, ord_fields),
        "raw_sigmoid_linear_a2.0": agg_metric_dict({s: per_seed[s]["test_raw_sigmoid_linear"]["2.0"] for s in per_seed}, ord_fields),
        "raw_sigmoid_linear_a15.0": agg_metric_dict({s: per_seed[s]["test_raw_sigmoid_linear"]["15.0"] for s in per_seed}, ord_fields),
    }

    out = {
        "experiment": "P1-10a_calibration_baseline_ablation_and_per_seed_sd",
        "protocol": {
            "matching": "Post-NMS conf=0.25, iou=0.70, max_det=300 highest-IoU matching (100% aligned with run_p1_1_cost_sensitive_calibration.py)",
            "ece_bins": 10,
            "sd_note": "Sample standard deviation across 3 seeds (ddof=1)",
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "seed0_weight_identity_check": id_check,
        "seed0_retrained_checkpoint_map_eval": seed0_map_eval,
        "T_star_3seed": {
            "mean": round(float(np.mean(T_vals)), 3),
            "sd_ddof1": round(float(np.std(T_vals, ddof=1)), 3),
            "per_seed": {s: per_seed[s]["T_star_valid"] for s in per_seed},
        },
        "ece_valid_3seed": ece_val_agg,
        "ece_testA_3seed": ece_tst_agg,
        "ece_reductions_testA": ece_reductions_testA,
        "key_operating_points_testA_3seed": key_operating_points,
        "per_seed": per_seed,
    }

    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {OUT_JSON} in {out['protocol']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
