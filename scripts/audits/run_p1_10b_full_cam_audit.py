#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Full Test A (N=800) Grad-CAM & LayerCAM cross-scale audit with baseline control.

Evaluates P3 (B15), pre-LSK P4 (B18), and post-LSK P4 (B19) across Proposed
(seed 0, seed 90) and same-seed baseline YOLOv8n (seed 90; B15, B18), reporting
both per-image mean +/- SD and raw pixel-sum active area, in-box energy,
high-intensity containment, centroid placement, and winning anchor scale.
"""
import json
import os
import sys
import time
import types
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.nn.modules.block import SPPF

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AUDITS_OUT_DIR", str(REPO_ROOT / "work_audits")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "p1_10b_full_cam_audit.json"

DOMAIN_A = Path(os.environ.get("DOMAIN_A_DIR", str(REPO_ROOT / "datasets" / "domain_a")))
TEST_IMG_DIR = DOMAIN_A / "test" / "images"
TEST_LBL_DIR = Path(os.environ.get("ANNOTATIONS_DIR", str(REPO_ROOT / "annotations"))) / "test" / "labels"
RUNS_ROOT = Path(os.environ.get("RUNS_DIR", str(REPO_ROOT / "runs" / "detect")))

NAMES = ["Fresh", "Stage-1", "Stage-2", "Stage-3"]
PROBE_FILES = {"Fresh_64.jpg", "Stage-1_697.jpg", "Stage-2_685.jpg", "Stage-3_600.jpg"}
IMGSZ = 640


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


def letterbox_with_meta(img_rgb: np.ndarray, new_shape: int = IMGSZ):
    h0, w0 = img_rgb.shape[:2]
    r = min(new_shape / h0, new_shape / w0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    dw, dh = (new_shape - nw) / 2.0, (new_shape - nh) / 2.0
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, dict(h0=h0, w0=w0, r=r, top=top, left=left, nh=nh, nw=nw)


def unletterbox_cam(cam_640: np.ndarray, meta: dict) -> np.ndarray:
    t, l, nh, nw = meta["top"], meta["left"], meta["nh"], meta["nw"]
    cropped = cam_640[t:t + nh, l:l + nw]
    full = cv2.resize(cropped.astype(np.float32), (meta["w0"], meta["h0"]), interpolation=cv2.INTER_CUBIC)
    np.maximum(full, 0.0, out=full)
    mx = float(full.max())
    if mx > 1e-12:
        full /= mx
    return full


def make_layercam(act: torch.Tensor, grad: torch.Tensor) -> np.ndarray:
    w = torch.relu(grad)
    cam = torch.relu((w * act).sum(dim=1, keepdim=True))
    cam_640 = torch.nn.functional.interpolate(cam, size=(IMGSZ, IMGSZ), mode="bilinear", align_corners=False)
    arr = cam_640[0, 0].detach().cpu().numpy()
    mx = float(arr.max())
    return arr / mx if mx > 1e-12 else arr


def make_gradcam(act: torch.Tensor, grad: torch.Tensor) -> np.ndarray:
    w = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * act).sum(dim=1, keepdim=True))
    cam_640 = torch.nn.functional.interpolate(cam, size=(IMGSZ, IMGSZ), mode="bilinear", align_corners=False)
    arr = cam_640[0, 0].detach().cpu().numpy()
    mx = float(arr.max())
    return arr / mx if mx > 1e-12 else arr


def compute_cam_raw_stats(cam_hw: np.ndarray, gt_xyxy: tuple[int, int, int, int]) -> dict:
    H, W = cam_hw.shape
    x1, y1, x2, y2 = gt_xyxy
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)

    total_px = H * W
    box_px = max(0, y2 - y1) * max(0, x2 - x1)

    tot_energy = float(cam_hw.sum())
    in_box_energy = float(cam_hw[y1:y2, x1:x2].sum())
    in_box_energy_pct = (in_box_energy / tot_energy * 100.0) if tot_energy > 1e-12 else 0.0

    hot30 = cam_hw >= 0.30
    hot50 = cam_hw >= 0.50
    hot30_px = int(hot30.sum())
    hot50_px = int(hot50.sum())
    in_box_hot30_px = int(hot30[y1:y2, x1:x2].sum())
    in_box_hot50_px = int(hot50[y1:y2, x1:x2].sum())

    area_ge_30_pct = hot30_px / total_px * 100.0
    area_ge_50_pct = hot50_px / total_px * 100.0
    in_box_hot30_pct = (in_box_hot30_px / hot30_px * 100.0) if hot30_px > 0 else 0.0
    in_box_hot50_pct = (in_box_hot50_px / hot50_px * 100.0) if hot50_px > 0 else 0.0

    # Fast exact centroid via 1D axis sums (mathematically identical to mgrid)
    if tot_energy > 1e-12:
        ys = np.arange(H, dtype=np.float64)
        xs = np.arange(W, dtype=np.float64)
        cy = float(cam_hw.sum(axis=1, dtype=np.float64) @ ys / tot_energy)
        cx = float(cam_hw.sum(axis=0, dtype=np.float64) @ xs / tot_energy)
        centroid_in_gt = bool((x1 <= cx <= x2) and (y1 <= cy <= y2))
    else:
        cx, cy = 0.0, 0.0
        centroid_in_gt = False

    return {
        "total_px": total_px,
        "box_px": box_px,
        "tot_energy": tot_energy,
        "in_box_energy": in_box_energy,
        "hot30_px": hot30_px,
        "hot50_px": hot50_px,
        "in_box_hot30_px": in_box_hot30_px,
        "in_box_hot50_px": in_box_hot50_px,
        "area_ge_30_pct": area_ge_30_pct,
        "area_ge_50_pct": area_ge_50_pct,
        "in_box_energy_pct": in_box_energy_pct,
        "in_box_hot30_pct": in_box_hot30_pct,
        "in_box_hot50_pct": in_box_hot50_pct,
        "centroid_in_gt": centroid_in_gt,
        "nonempty_cam": tot_energy > 1e-12,
        "nonempty_hot30": hot30_px > 0,
        "nonempty_hot50": hot50_px > 0,
    }


def aggregate_stats(rows: list[dict]) -> dict:
    n = len(rows)
    sum_total_px = sum(r["total_px"] for r in rows)
    sum_box_px = sum(r["box_px"] for r in rows)
    sum_tot_energy = sum(r["tot_energy"] for r in rows)
    sum_in_box_energy = sum(r["in_box_energy"] for r in rows)
    sum_hot30_px = sum(r["hot30_px"] for r in rows)
    sum_hot50_px = sum(r["hot50_px"] for r in rows)
    sum_in_box_hot30_px = sum(r["in_box_hot30_px"] for r in rows)
    sum_in_box_hot50_px = sum(r["in_box_hot50_px"] for r in rows)

    def m_sd(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean": round(float(a.mean()), 4),
            "sd": round(float(a.std(ddof=1)), 4) if len(a) > 1 else 0.0,
            "median": round(float(np.median(a)), 4),
        }

    nonempty_h30 = [r["in_box_hot30_pct"] for r in rows if r["nonempty_hot30"]]
    nonempty_h50 = [r["in_box_hot50_pct"] for r in rows if r["nonempty_hot50"]]
    nonempty_cam = [r["in_box_energy_pct"] for r in rows if r["nonempty_cam"]]

    return {
        "n_images": n,
        "n_nonempty_cam": len(nonempty_cam),
        "n_nonempty_hot30": len(nonempty_h30),
        "n_nonempty_hot50": len(nonempty_h50),
        "per_image_mean": {
            "active_area_ge_030_pct": m_sd([r["area_ge_30_pct"] for r in rows]),
            "active_area_ge_050_pct": m_sd([r["area_ge_50_pct"] for r in rows]),
            "in_box_energy_pct": m_sd([r["in_box_energy_pct"] for r in rows]),
            "in_box_energy_pct_nonempty_only": m_sd(nonempty_cam) if nonempty_cam else {"mean": 0.0, "sd": 0.0, "median": 0.0},
            "in_box_hot_ge_030_pct": m_sd([r["in_box_hot30_pct"] for r in rows]),
            "in_box_hot_ge_030_pct_nonempty_only": m_sd(nonempty_h30) if nonempty_h30 else {"mean": 0.0, "sd": 0.0, "median": 0.0},
            "in_box_hot_ge_050_pct": m_sd([r["in_box_hot50_pct"] for r in rows]),
            "in_box_hot_ge_050_pct_nonempty_only": m_sd(nonempty_h50) if nonempty_h50 else {"mean": 0.0, "sd": 0.0, "median": 0.0},
            "centroid_in_gt_box_pct": round(sum(1 for r in rows if r["centroid_in_gt"]) / max(n, 1) * 100.0, 2),
        },
        "raw_pixel_sum": {
            "total_pixels": int(sum_total_px),
            "gt_box_area_pct": round(sum_box_px / max(sum_total_px, 1) * 100.0, 4),
            "hot_pixels_ge_030": int(sum_hot30_px),
            "hot_pixels_ge_050": int(sum_hot50_px),
            "in_box_hot_pixels_ge_030": int(sum_in_box_hot30_px),
            "in_box_hot_pixels_ge_050": int(sum_in_box_hot50_px),
            "active_area_ge_030_pct": round(sum_hot30_px / max(sum_total_px, 1) * 100.0, 4),
            "active_area_ge_050_pct": round(sum_hot50_px / max(sum_total_px, 1) * 100.0, 4),
            "in_box_energy_pct": round(sum_in_box_energy / max(sum_tot_energy, 1e-12) * 100.0, 4),
            "in_box_hot_ge_030_pct": round(sum_in_box_hot30_px / max(sum_hot30_px, 1) * 100.0, 4),
            "in_box_hot_ge_050_pct": round(sum_in_box_hot50_px / max(sum_hot50_px, 1) * 100.0, 4),
        },
    }


def run_model_audit(tag: str, ckpt: Path, layer_spec: dict[str, int], imgs_meta: list, device: torch.device) -> dict:
    t0 = time.time()
    print(f"\n=== [{tag}] {ckpt.parent.parent.name} | layers={layer_spec} ===", flush=True)
    y = load_model_safe(ckpt)

    # Phase 1: run standard post-NMS prediction for predicted class (before setting requires_grad=True; also fuses Conv+BN identically to run_p0_3!)
    pred_cache = {}
    n_no_box = 0
    for item in imgs_meta:
        res = y.predict(str(item["img_path"]), imgsz=IMGSZ, conf=0.25, iou=0.70, max_det=300, device=0, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            pred_cache[item["fname"]] = (int(res.boxes.cls[0].item()), float(res.boxes.conf[0].item()))
        else:
            pred_cache[item["fname"]] = (None, 0.0)
            n_no_box += 1
    print(f"  Phase 1 predict done ({time.time()-t0:.1f}s) | n_no_conf025_box={n_no_box}", flush=True)

    # Phase 2: Grad-CAM & LayerCAM across all N=800
    model = y.model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(True)

    layer_names = {k: type(model.model[idx]).__name__ for k, idx in layer_spec.items()}
    print(f"  Hooked layers verified: {layer_names}", flush=True)

    acts = {}

    def make_fwd_hook(key):
        def hook(mod, inp, out):
            acts[key] = out
            if out.requires_grad:
                out.retain_grad()
        return hook

    handles = [model.model[idx].register_forward_hook(make_fwd_hook(k)) for k, idx in layer_spec.items()]

    stats_by_method_layer = {
        f"{m}_{lk}": [] for m in ("gradcam", "layercam") for lk in layer_spec.keys()
    }
    stats_by_class = {
        c: {f"{m}_{lk}": [] for m in ("gradcam", "layercam") for lk in layer_spec.keys()}
        for c in NAMES
    }
    scale_counts = Counter()
    scale_by_class = {c: Counter() for c in NAMES}
    n_pos_anchors_list = []
    probe_records = {}

    t1 = time.time()
    try:
        for idx_i, item in enumerate(imgs_meta, 1):
            fname = item["fname"]
            gt_cls = item["gt_cls"]
            gt_xyxy = item["gt_xyxy"]
            padded = item["padded"]
            meta = item["meta"]

            x = torch.from_numpy(padded).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
            x.requires_grad_(True)

            model.zero_grad(set_to_none=True)
            acts.clear()
            out = model(x)
            cls_probs = out[0][0, 4:, :]  # (4, 8400)

            pred_cls, pred_conf = pred_cache[fname]
            if pred_cls is None:
                # Fallback to argmax across all anchors
                flat_max = cls_probs.max(dim=1).values
                pred_cls = int(torch.argmax(flat_max).item())
                pred_conf = float(flat_max[pred_cls].item())

            target_probs = cls_probs[pred_cls]
            top_anchor_idx = int(torch.argmax(target_probs).item())
            if top_anchor_idx < 6400:
                win_scale = "P3 (80x80)"
            elif top_anchor_idx < 8000:
                win_scale = "P4 (40x40)"
            else:
                win_scale = "P5 (20x20)"
            scale_counts[win_scale] += 1
            scale_by_class[NAMES[gt_cls]][win_scale] += 1

            clamped = target_probs.clamp(1e-6, 1.0 - 1e-6)
            target_logits = torch.log(clamped / (1.0 - clamped))
            pos_mask = target_probs >= 0.25
            n_pos = int(pos_mask.sum().item())
            n_pos_anchors_list.append(n_pos)
            score_scalar = target_logits[pos_mask].sum() if n_pos > 0 else target_logits[top_anchor_idx]
            score_scalar.backward()

            probe_entry = None
            if fname in PROBE_FILES:
                probe_entry = {
                    "file": fname,
                    "gt_class": NAMES[gt_cls],
                    "pred_class": NAMES[pred_cls],
                    "pred_conf": round(pred_conf, 4),
                    "top_anchor_scale": win_scale,
                    "n_pos_anchors_ge_025": n_pos,
                }

            for lk in layer_spec.keys():
                act = acts[lk].detach()
                grad = acts[lk].grad.detach()
                gcam = unletterbox_cam(make_gradcam(act, grad), meta)
                lcam = unletterbox_cam(make_layercam(act, grad), meta)

                mg = compute_cam_raw_stats(gcam, gt_xyxy)
                ml = compute_cam_raw_stats(lcam, gt_xyxy)
                stats_by_method_layer[f"gradcam_{lk}"].append(mg)
                stats_by_method_layer[f"layercam_{lk}"].append(ml)
                stats_by_class[NAMES[gt_cls]][f"gradcam_{lk}"].append(mg)
                stats_by_class[NAMES[gt_cls]][f"layercam_{lk}"].append(ml)

                if probe_entry is not None:
                    probe_entry[f"gradcam_{lk}"] = {
                        "active_area_ge_030_pct": round(mg["area_ge_30_pct"], 2),
                        "active_area_ge_050_pct": round(mg["area_ge_50_pct"], 2),
                        "in_box_energy_pct": round(mg["in_box_energy_pct"], 2),
                        "in_box_hot_ge_050_pct": round(mg["in_box_hot50_pct"], 2),
                    }
                    probe_entry[f"layercam_{lk}"] = {
                        "active_area_ge_030_pct": round(ml["area_ge_30_pct"], 2),
                        "active_area_ge_050_pct": round(ml["area_ge_50_pct"], 2),
                        "in_box_energy_pct": round(ml["in_box_energy_pct"], 2),
                        "in_box_hot_ge_050_pct": round(ml["in_box_hot50_pct"], 2),
                    }

            if probe_entry is not None:
                probe_records[fname] = probe_entry

            if idx_i % 200 == 0 or idx_i == len(imgs_meta):
                print(f"  [{tag}] {idx_i}/{len(imgs_meta)} ({time.time()-t1:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()

    agg_all = {k: aggregate_stats(v) for k, v in stats_by_method_layer.items()}
    agg_cls = {c: {k: aggregate_stats(v) for k, v in stats_by_class[c].items()} for c in NAMES}

    # Compute exact unrounded layer ratios within this model
    ratios = {}
    lks = list(layer_spec.keys())
    if "B15_P3" in lks and "B18_P4_preLSK" in lks and "B19_P4_LSK" in lks:
        pairs = [
            ("B19_over_B15", "B19_P4_LSK", "B15_P3"),
            ("B19_over_B18", "B19_P4_LSK", "B18_P4_preLSK"),
            ("B18_over_B15", "B18_P4_preLSK", "B15_P3"),
        ]
    elif "B15_P3" in lks and "B18_P4" in lks:
        pairs = [("B18_over_B15", "B18_P4", "B15_P3")]
    else:
        pairs = []

    for pname, num_l, den_l in pairs:
        ratios[pname] = {}
        for m in ("gradcam", "layercam"):
            a_num = agg_all[f"{m}_{num_l}"]
            a_den = agg_all[f"{m}_{den_l}"]
            ratios[pname][m] = {
                "per_image_mean_area30_x": round(a_num["per_image_mean"]["active_area_ge_030_pct"]["mean"] / max(a_den["per_image_mean"]["active_area_ge_030_pct"]["mean"], 1e-9), 2),
                "per_image_mean_area50_x": round(a_num["per_image_mean"]["active_area_ge_050_pct"]["mean"] / max(a_den["per_image_mean"]["active_area_ge_050_pct"]["mean"], 1e-9), 2),
                "raw_pixel_sum_area30_x": round(a_num["raw_pixel_sum"]["active_area_ge_030_pct"] / max(a_den["raw_pixel_sum"]["active_area_ge_030_pct"], 1e-9), 2),
                "raw_pixel_sum_area50_x": round(a_num["raw_pixel_sum"]["active_area_ge_050_pct"] / max(a_den["raw_pixel_sum"]["active_area_ge_050_pct"], 1e-9), 2),
                "per_image_mean_in_box_energy_delta_pp": round(a_num["per_image_mean"]["in_box_energy_pct"]["mean"] - a_den["per_image_mean"]["in_box_energy_pct"]["mean"], 2),
                "raw_pixel_sum_in_box_energy_delta_pp": round(a_num["raw_pixel_sum"]["in_box_energy_pct"] - a_den["raw_pixel_sum"]["in_box_energy_pct"], 2),
            }

    N = len(imgs_meta)
    scale_dist = {
        sc: {"count": int(scale_counts.get(sc, 0)), "pct": round(scale_counts.get(sc, 0) / N * 100.0, 2)}
        for sc in ("P3 (80x80)", "P4 (40x40)", "P5 (20x20)")
    }
    scale_dist_by_class = {
        c: {sc: int(scale_by_class[c].get(sc, 0)) for sc in ("P3 (80x80)", "P4 (40x40)", "P5 (20x20)")}
        for c in NAMES
    }

    del y, model
    torch.cuda.empty_cache()

    return {
        "checkpoint": str(ckpt),
        "layers": {k: {"index": idx, "module": layer_names[k]} for k, idx in layer_spec.items()},
        "n_images": N,
        "n_fallback_no_conf025_box": n_no_box,
        "n_pos_anchors_ge_025_mean": round(float(np.mean(n_pos_anchors_list)), 2),
        "n_pos_anchors_ge_025_median": round(float(np.median(n_pos_anchors_list)), 1),
        "top_anchor_scale_dist": scale_dist,
        "top_anchor_scale_by_class": scale_dist_by_class,
        "metrics_all_800": agg_all,
        "layer_ratios_all_800": ratios,
        "metrics_by_class": agg_cls,
        "probes_4leaf_parity": probe_records,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== P1-10b: Full Test A (N=800) Grad-CAM & LayerCAM Audit on {device} ===", flush=True)

    # Audit baseline seed0 disk file
    base_seed0_ckpt = RUNS_ROOT / "640Grape_0YOLO8_SGD_A" / "weights" / "best.pt"
    base_seed0_bytes = base_seed0_ckpt.stat().st_size if base_seed0_ckpt.is_file() else -1
    print(f"  [AUDIT] Requested baseline 640Grape_0YOLO8_SGD_A/weights/best.pt bytes = {base_seed0_bytes}", flush=True)

    # Pre-load & pre-letterbox all 800 Test A images once in RAM (~800 * 640 * 640 * 3 uint8 ≈ 980 MB -> fits easily in RAM!)
    print("  Pre-loading and letterbox-resizing all 800 Test A images...", flush=True)
    imgs_meta = []
    for p in sorted(TEST_IMG_DIR.glob("*.jpg")):
        lbl_path = TEST_LBL_DIR / f"{p.stem}.txt"
        parts = lbl_path.read_text(encoding="utf-8").strip().splitlines()[0].split()
        gt_cls = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:5])
        img_rgb = np.array(Image.open(p).convert("RGB"))
        h0, w0 = img_rgb.shape[:2]
        gt_xyxy = (
            int(round((xc - bw / 2.0) * w0)),
            int(round((yc - bh / 2.0) * h0)),
            int(round((xc + bw / 2.0) * w0)),
            int(round((yc + bh / 2.0) * h0)),
        )
        padded, meta = letterbox_with_meta(img_rgb, IMGSZ)
        imgs_meta.append({
            "img_path": p,
            "fname": p.name,
            "gt_cls": gt_cls,
            "gt_xyxy": gt_xyxy,
            "padded": padded,
            "meta": meta,
        })
    print(f"  Loaded {len(imgs_meta)} Test A images in {time.time()-t0:.1f}s.", flush=True)

    prop_seed0_ckpt = RUNS_ROOT / "640Grape_0YOLO8_C2FCA_ECA_2LSKP4_SGD_NoADD" / "weights" / "best.pt"
    base_seed90_ckpt = RUNS_ROOT / "640Grape_0YOLOv8n_base_seed90" / "weights" / "best.pt"
    prop_seed90_ckpt = RUNS_ROOT / "640Grape_0YOLOv8n_CA_ECA_LSK_seed90" / "weights" / "best.pt"

    res_prop_s0 = run_model_audit(
        "Proposed_seed0",
        prop_seed0_ckpt,
        {"B15_P3": 15, "B18_P4_preLSK": 18, "B19_P4_LSK": 19},
        imgs_meta,
        device,
    )
    res_base_s90 = run_model_audit(
        "Baseline_YOLOv8n_seed90",
        base_seed90_ckpt,
        {"B15_P3": 15, "B18_P4": 18},
        imgs_meta,
        device,
    )
    res_prop_s90 = run_model_audit(
        "Proposed_seed90",
        prop_seed90_ckpt,
        {"B15_P3": 15, "B18_P4_preLSK": 18, "B19_P4_LSK": 19},
        imgs_meta,
        device,
    )

    out = {
        "experiment": "P1-10b_full_testA_N800_gradcam_layercam_audit",
        "protocol": {
            "dataset": "Test A (N=800)",
            "imgsz": IMGSZ,
            "target_scalar": "Sum of pre-sigmoid class logits over positive-confidence anchors (p>=0.25) for predicted class (100% aligned with run_p0_3_lsk_p4_cam_audit.py)",
            "aggregation_dual": "Both per_image_mean (mean ± SD across N=800) and raw_pixel_sum (pooled numerator/denominator across N=800)",
            "baseline_checkpoint_audit": {
                "requested_seed0_path": str(base_seed0_ckpt),
                "requested_seed0_bytes": base_seed0_bytes,
                "status": "corrupted_0_bytes_2026_11_08" if base_seed0_bytes == 0 else "ok",
                "substitute_used": str(base_seed90_ckpt),
                "note": (
                    "640Grape_0YOLO8_SGD_A/weights/best.pt is 0 bytes on disk (2026-11-08 file truncation). "
                    "Used intact Single-A trained YOLOv8n baseline seed90 (Test A mAP@0.5 = 92.88%), "
                    "and additionally ran Proposed seed90 for an exact same-seed (seed90 vs seed90) paired comparison."
                ),
            },
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "total_elapsed_sec": round(time.time() - t0, 1),
        },
        "models": {
            "Proposed_seed0": res_prop_s0,
            "Baseline_YOLOv8n_seed90": res_base_s90,
            "Proposed_seed90": res_prop_s90,
        },
    }

    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {OUT_JSON} in {out['protocol']['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
