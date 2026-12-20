#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""True U2-Net foreground leaf-mask (M_fg) CAM energy audit on Test A (N=800).

Separates true leaf foreground energy (alpha > 127) from rectangular box-corner
background (GT_box \ M_fg) for both the 4 saved probe arrays and full Test A
across Proposed (seed 0, seed 90) and baseline YOLOv8n (seed 90).
"""
import json
import os
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_fill_holes
from ultralytics import YOLO
from ultralytics.nn.modules.block import SPPF

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AUDITS_OUT_DIR", str(REPO_ROOT / "work_audits")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "p1_12_cam_fg_mask_audit.json"

DOMAIN_A = Path(os.environ.get("DOMAIN_A_DIR", str(REPO_ROOT / "datasets" / "domain_a")))
TEST_IMG_DIR = DOMAIN_A / "test" / "images"
TEST_LBL_DIR = Path(os.environ.get("ANNOTATIONS_DIR", str(REPO_ROOT / "annotations"))) / "test" / "labels"
MASK_DIR = Path(os.environ.get("MASK_DIR", str(REPO_ROOT / "work_crossbg" / "cache" / "masks")))
RUNS_ROOT = Path(os.environ.get("RUNS_DIR", str(REPO_ROOT / "runs" / "detect")))
NPZ_4LEAF = Path(os.environ.get("RESULTS_SSOT_DIR", str(REPO_ROOT / "results_ssot"))) / "p0_3_lsk_p4_cam_arrays.npz"

NAMES = ["Fresh", "Stage-1", "Stage-2", "Stage-3"]
IMGSZ = 640
PROBES_4 = ["Fresh_64", "Stage-1_697", "Stage-2_685", "Stage-3_600"]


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


def load_gt_and_masks(stem: str, h0: int, w0: int):
    parts = (TEST_LBL_DIR / f"{stem}.txt").read_text(encoding="utf-8").strip().splitlines()[0].split()
    gt_cls = int(parts[0])
    xc, yc, bw, bh = map(float, parts[1:5])
    x1 = max(0, int(round((xc - bw / 2.0) * w0)))
    y1 = max(0, int(round((yc - bh / 2.0) * h0)))
    x2 = min(w0, int(round((xc + bw / 2.0) * w0)))
    y2 = min(h0, int(round((yc + bh / 2.0) * h0)))

    box_mask = np.zeros((h0, w0), dtype=bool)
    box_mask[y1:y2, x1:x2] = True

    al = np.asarray(Image.open(MASK_DIR / f"{stem}.png"), dtype=np.uint8)
    if al.shape != (h0, w0):
        al = cv2.resize(al, (w0, h0), interpolation=cv2.INTER_NEAREST)
    m_fg = al > 127
    m_fill = binary_fill_holes(m_fg)
    return gt_cls, (x1, y1, x2, y2), box_mask, m_fg, m_fill


def compute_mask_metrics_np(cam_hw: np.ndarray, box_mask: np.ndarray, m_fg: np.ndarray, m_fill: np.ndarray) -> dict:
    H, W = cam_hw.shape
    tot_px = H * W
    tot_e = float(cam_hw.sum())
    box_e = float(cam_hw[box_mask].sum())
    fg_e = float(cam_hw[m_fg].sum())
    fill_e = float(cam_hw[m_fill].sum())
    corner_mask = box_mask & (~m_fg)
    corner_e = float(cam_hw[corner_mask].sum())

    hot50 = cam_hw >= 0.50
    hot50_px = int(hot50.sum())
    fg_hot50_px = int((hot50 & m_fg).sum())
    box_hot50_px = int((hot50 & box_mask).sum())

    if tot_e > 1e-12:
        ys = np.arange(H, dtype=np.float64)
        xs = np.arange(W, dtype=np.float64)
        cy = int(round(float(cam_hw.sum(axis=1, dtype=np.float64) @ ys / tot_e)))
        cx = int(round(float(cam_hw.sum(axis=0, dtype=np.float64) @ xs / tot_e)))
        cy = min(max(cy, 0), H - 1)
        cx = min(max(cx, 0), W - 1)
        cent_in_fg = bool(m_fg[cy, cx])
        cent_in_fill = bool(m_fill[cy, cx])
    else:
        cent_in_fg = False
        cent_in_fill = False

    box_area_pct = float(box_mask.mean() * 100.0)
    fg_area_pct = float(m_fg.mean() * 100.0)
    fill_area_pct = float(m_fill.mean() * 100.0)
    corner_area_pct = float(corner_mask.mean() * 100.0)

    in_box_pct = (box_e / tot_e * 100.0) if tot_e > 1e-12 else 0.0
    in_fg_pct = (fg_e / tot_e * 100.0) if tot_e > 1e-12 else 0.0
    in_fill_pct = (fill_e / tot_e * 100.0) if tot_e > 1e-12 else 0.0
    corner_e_pct = (corner_e / tot_e * 100.0) if tot_e > 1e-12 else 0.0

    return {
        "box_area_pct": box_area_pct,
        "fg_area_pct": fg_area_pct,
        "fill_area_pct": fill_area_pct,
        "corner_bg_in_box_area_pct": corner_area_pct,
        "tot_e": tot_e,
        "box_e": box_e,
        "fg_e": fg_e,
        "fill_e": fill_e,
        "corner_e": corner_e,
        "in_box_energy_pct": in_box_pct,
        "in_fg_energy_pct": in_fg_pct,
        "in_fill_energy_pct": in_fill_pct,
        "corner_bg_in_box_energy_pct": corner_e_pct,
        "fg_enrichment_ratio": in_fg_pct / max(fg_area_pct, 1e-9),
        "box_enrichment_ratio": in_box_pct / max(box_area_pct, 1e-9),
        "hot50_px": hot50_px,
        "fg_hot50_px": fg_hot50_px,
        "box_hot50_px": box_hot50_px,
        "in_fg_hot50_pct": (fg_hot50_px / hot50_px * 100.0) if hot50_px > 0 else 0.0,
        "in_box_hot50_pct": (box_hot50_px / hot50_px * 100.0) if hot50_px > 0 else 0.0,
        "centroid_in_fg": cent_in_fg,
        "centroid_in_fill": cent_in_fill,
    }


def audit_4_probes_npz() -> dict:
    z = np.load(NPZ_4LEAF)
    per_probe = {}
    keys_spec = [("gradcam_B15_P3", "gcam_p3"), ("gradcam_B19_P4_LSK", "gcam_p4"),
                 ("layercam_B15_P3", "lcam_p3"), ("layercam_B19_P4_LSK", "lcam_p4")]
    grouped = {k: [] for k, _ in keys_spec}
    for stem in PROBES_4:
        cam_ref = z[f"{stem}_gcam_p4"]
        h0, w0 = cam_ref.shape
        _, _, box_mask, m_fg, m_fill = load_gt_and_masks(stem, h0, w0)
        entry = {
            "box_area_pct": round(float(box_mask.mean() * 100.0), 2),
            "fg_mask_area_pct": round(float(m_fg.mean() * 100.0), 2),
            "fill_mask_area_pct": round(float(m_fill.mean() * 100.0), 2),
            "corner_bg_in_box_area_pct": round(float((box_mask & (~m_fg)).mean() * 100.0), 2),
        }
        for label, suf in keys_spec:
            m = compute_mask_metrics_np(z[f"{stem}_{suf}"], box_mask, m_fg, m_fill)
            grouped[label].append(m)
            entry[label] = {
                "in_box_energy_pct": round(m["in_box_energy_pct"], 2),
                "in_fg_energy_pct": round(m["in_fg_energy_pct"], 2),
                "in_fill_energy_pct": round(m["in_fill_energy_pct"], 2),
                "corner_bg_in_box_energy_pct": round(m["corner_bg_in_box_energy_pct"], 2),
                "in_fg_hot50_pct": round(m["in_fg_hot50_pct"], 2),
                "fg_enrichment_x": round(m["fg_enrichment_ratio"], 2),
                "centroid_in_fg": m["centroid_in_fg"],
            }
        per_probe[stem] = entry

    summary = {}
    for label, rows in grouped.items():
        summary[label] = {
            "mean_box_area_pct": round(float(np.mean([r["box_area_pct"] for r in rows])), 2),
            "mean_fg_area_pct": round(float(np.mean([r["fg_area_pct"] for r in rows])), 2),
            "mean_in_box_energy_pct": round(float(np.mean([r["in_box_energy_pct"] for r in rows])), 2),
            "mean_in_fg_energy_pct": round(float(np.mean([r["in_fg_energy_pct"] for r in rows])), 2),
            "mean_in_fill_energy_pct": round(float(np.mean([r["in_fill_energy_pct"] for r in rows])), 2),
            "mean_corner_bg_in_box_energy_pct": round(float(np.mean([r["corner_bg_in_box_energy_pct"] for r in rows])), 2),
            "mean_in_fg_hot50_pct": round(float(np.mean([r["in_fg_hot50_pct"] for r in rows])), 2),
            "mean_fg_enrichment_x": round(float(np.mean([r["fg_enrichment_ratio"] for r in rows])), 2),
            "centroid_in_fg_pct": round(sum(r["centroid_in_fg"] for r in rows) / len(rows) * 100.0, 1),
        }
    return {"summary_4leaf": summary, "per_probe": per_probe}


def letterbox_with_meta(img_rgb: np.ndarray, new_shape: int = IMGSZ):
    h0, w0 = img_rgb.shape[:2]
    r = min(new_shape / h0, new_shape / w0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    dw, dh = (new_shape - nw) / 2.0, (new_shape - nh) / 2.0
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, dict(h0=h0, w0=w0, top=top, left=left, nh=nh, nw=nw)


def aggregate_rows(rows: list[dict]) -> dict:
    n = len(rows)
    def ms(key):
        a = np.array([r[key] for r in rows], dtype=np.float64)
        return {"mean": round(float(a.mean()), 2), "sd": round(float(a.std(ddof=1)), 2)}
    sum_tot = sum(r["tot_e"] for r in rows)
    sum_box = sum(r["box_e"] for r in rows)
    sum_fg = sum(r["fg_e"] for r in rows)
    sum_fill = sum(r["fill_e"] for r in rows)
    sum_corner = sum(r["corner_e"] for r in rows)
    sum_h50 = sum(r["hot50_px"] for r in rows)
    sum_fg_h50 = sum(r["fg_hot50_px"] for r in rows)
    sum_box_h50 = sum(r["box_hot50_px"] for r in rows)
    return {
        "n_images": n,
        "per_image": {
            "in_box_energy_pct": ms("in_box_energy_pct"),
            "in_fg_mask_energy_pct": ms("in_fg_energy_pct"),
            "in_fill_mask_energy_pct": ms("in_fill_energy_pct"),
            "corner_bg_in_box_energy_pct": ms("corner_bg_in_box_energy_pct"),
            "in_fg_hot50_pct": ms("in_fg_hot50_pct"),
            "in_box_hot50_pct": ms("in_box_hot50_pct"),
            "fg_enrichment_x": ms("fg_enrichment_ratio"),
            "box_enrichment_x": ms("box_enrichment_ratio"),
            "centroid_in_fg_pct": round(sum(r["centroid_in_fg"] for r in rows) / max(n, 1) * 100.0, 2),
            "centroid_in_fill_pct": round(sum(r["centroid_in_fill"] for r in rows) / max(n, 1) * 100.0, 2),
        },
        "raw_pixel_sum": {
            "in_box_energy_pct": round(sum_box / max(sum_tot, 1e-12) * 100.0, 2),
            "in_fg_mask_energy_pct": round(sum_fg / max(sum_tot, 1e-12) * 100.0, 2),
            "in_fill_mask_energy_pct": round(sum_fill / max(sum_tot, 1e-12) * 100.0, 2),
            "corner_bg_in_box_energy_pct": round(sum_corner / max(sum_tot, 1e-12) * 100.0, 2),
            "in_fg_hot50_pct": round(sum_fg_h50 / max(sum_h50, 1) * 100.0, 2),
            "in_box_hot50_pct": round(sum_box_h50 / max(sum_h50, 1) * 100.0, 2),
        },
    }


def run_gpu_n800_mask_audit(tag: str, ckpt: Path, layer_spec: dict[str, int], items: list, device: torch.device) -> dict:
    t0 = time.time()
    print(f"\n=== [{tag}] Full N=800 Mask CAM Audit ({layer_spec}) ===", flush=True)
    y = load_model_safe(ckpt)
    # Trigger standard Conv+BN fusion via one dummy predict call (identical to p1_10b)
    y.predict(str(items[0]["img_path"]), imgsz=IMGSZ, conf=0.25, iou=0.70, max_det=300, device=0, verbose=False)
    model = y.model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(True)

    acts = {}
    def make_hook(k):
        def hook(mod, inp, out):
            acts[k] = out
            if out.requires_grad:
                out.retain_grad()
        return hook
    handles = [model.model[idx].register_forward_hook(make_hook(k)) for k, idx in layer_spec.items()]

    rows_by_ml = {f"{m}_{lk}": [] for m in ("gradcam", "layercam") for lk in layer_spec}
    # Precompute 1D coordinate vectors on GPU for 480x640 active letterbox grid (exact 4:3 ratio of 900x1200)
    ys_640 = torch.arange(640, device=device, dtype=torch.float32)
    xs_480 = torch.arange(480, device=device, dtype=torch.float32)

    try:
        for idx_i, it in enumerate(items, 1):
            x = torch.from_numpy(it["padded"]).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
            x.requires_grad_(True)
            model.zero_grad(set_to_none=True)
            acts.clear()
            out = model(x)
            cls_probs = out[0][0, 4:, :]  # (4, 8400)
            flat_max = cls_probs.max(dim=1).values
            pred_cls = int(torch.argmax(flat_max).item())

            target_probs = cls_probs[pred_cls]
            clamped = target_probs.clamp(1e-6, 1.0 - 1e-6)
            target_logits = torch.log(clamped / (1.0 - clamped))
            pos_mask = target_probs >= 0.25
            score_scalar = target_logits[pos_mask].sum() if int(pos_mask.sum().item()) > 0 else target_logits[int(torch.argmax(target_probs).item())]
            score_scalar.backward()

            t, l, nh, nw = it["meta"]["top"], it["meta"]["left"], it["meta"]["nh"], it["meta"]["nw"]
            # Masks on exact unpadded letterbox grid (nh x nw = 640 x 480)
            b_t = torch.from_numpy(it["box_480"]).to(device)
            fg_t = torch.from_numpy(it["fg_480"]).to(device)
            fill_t = torch.from_numpy(it["fill_480"]).to(device)
            corner_t = b_t & (~fg_t)

            with torch.no_grad():
                for lk in layer_spec:
                    act = acts[lk].detach()
                    grad = acts[lk].grad.detach()
                    # Grad-CAM
                    w_g = grad.mean(dim=(2, 3), keepdim=True)
                    gc = torch.relu((w_g * act).sum(dim=1, keepdim=True))
                    # LayerCAM
                    lc = torch.relu((torch.relu(grad) * act).sum(dim=1, keepdim=True))

                    for mname, raw_cam in (("gradcam", gc), ("layercam", lc)):
                        cam_640 = F.interpolate(raw_cam, size=(IMGSZ, IMGSZ), mode="bilinear", align_corners=False)[0, 0]
                        crop = cam_640[t:t + nh, l:l + nw]
                        mx = float(crop.max().item())
                        if mx > 1e-12:
                            crop = crop / mx
                        tot_e = float(crop.sum().item())
                        box_e = float(crop[b_t].sum().item())
                        fg_e = float(crop[fg_t].sum().item())
                        fill_e = float(crop[fill_t].sum().item())
                        corner_e = float(crop[corner_t].sum().item())

                        h50 = crop >= 0.50
                        h50_px = int(h50.sum().item())
                        fg_h50_px = int((h50 & fg_t).sum().item())
                        box_h50_px = int((h50 & b_t).sum().item())

                        if tot_e > 1e-12:
                            cy = int(round(float((crop.sum(dim=1) @ ys_640).item() / tot_e)))
                            cx = int(round(float((crop.sum(dim=0) @ xs_480).item() / tot_e)))
                            cy = min(max(cy, 0), nh - 1)
                            cx = min(max(cx, 0), nw - 1)
                            c_fg = bool(fg_t[cy, cx].item())
                            c_fill = bool(fill_t[cy, cx].item())
                        else:
                            c_fg, c_fill = False, False

                        in_box_pct = (box_e / tot_e * 100.0) if tot_e > 1e-12 else 0.0
                        in_fg_pct = (fg_e / tot_e * 100.0) if tot_e > 1e-12 else 0.0
                        in_fill_pct = (fill_e / tot_e * 100.0) if tot_e > 1e-12 else 0.0
                        corner_e_pct = (corner_e / tot_e * 100.0) if tot_e > 1e-12 else 0.0

                        rows_by_ml[f"{mname}_{lk}"].append({
                            "tot_e": tot_e,
                            "box_e": box_e,
                            "fg_e": fg_e,
                            "fill_e": fill_e,
                            "corner_e": corner_e,
                            "in_box_energy_pct": in_box_pct,
                            "in_fg_energy_pct": in_fg_pct,
                            "in_fill_energy_pct": in_fill_pct,
                            "corner_bg_in_box_energy_pct": corner_e_pct,
                            "fg_enrichment_ratio": in_fg_pct / max(it["fg_area_pct"], 1e-9),
                            "box_enrichment_ratio": in_box_pct / max(it["box_area_pct"], 1e-9),
                            "hot50_px": h50_px,
                            "fg_hot50_px": fg_h50_px,
                            "box_hot50_px": box_h50_px,
                            "in_fg_hot50_pct": (fg_h50_px / h50_px * 100.0) if h50_px > 0 else 0.0,
                            "in_box_hot50_pct": (box_h50_px / h50_px * 100.0) if h50_px > 0 else 0.0,
                            "centroid_in_fg": c_fg,
                            "centroid_in_fill": c_fill,
                        })
            if idx_i % 400 == 0 or idx_i == len(items):
                print(f"  [{tag}] {idx_i}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()

    agg = {k: aggregate_rows(v) for k, v in rows_by_ml.items()}
    del y, model
    torch.cuda.empty_cache()
    return agg


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== P1-12: True U2-Net Foreground Mask (M_fg) CAM Energy Audit on {device} ===", flush=True)

    # Part 1: 4-leaf exact 1200x900 NPZ audit
    res_4leaf = audit_4_probes_npz()
    print("  [4-Leaf NPZ Summary]", flush=True)
    for k, v in res_4leaf["summary_4leaf"].items():
        print(
            f"    {k:20s}: in_box={v['mean_in_box_energy_pct']:5.2f}% | "
            f"in_M_fg={v['mean_in_fg_energy_pct']:5.2f}% (enrich {v['mean_fg_enrichment_x']:.2f}x) | "
            f"corner_bg={v['mean_corner_bg_in_box_energy_pct']:5.2f}% | hot50_in_fg={v['mean_in_fg_hot50_pct']:5.2f}%",
            flush=True,
        )

    # Part 2: Full Test A (N=800) with cached U2-Net masks
    print("\n  Pre-loading 800 Test A images + U2-Net masks...", flush=True)
    items = []
    box_areas, fg_areas, fill_areas, corner_areas = [], [], [], []
    for p in sorted(TEST_IMG_DIR.glob("*.jpg")):
        img_rgb = np.asarray(Image.open(p).convert("RGB"))
        h0, w0 = img_rgb.shape[:2]
        padded, meta = letterbox_with_meta(img_rgb, IMGSZ)
        _, _, box_mask, m_fg, m_fill = load_gt_and_masks(p.stem, h0, w0)
        nh, nw = meta["nh"], meta["nw"]
        box_480 = cv2.resize(box_mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
        fg_480 = cv2.resize(m_fg.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
        fill_480 = cv2.resize(m_fill.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)

        ba = float(box_480.mean() * 100.0)
        fa = float(fg_480.mean() * 100.0)
        fla = float(fill_480.mean() * 100.0)
        ca = float((box_480 & (~fg_480)).mean() * 100.0)
        box_areas.append(ba); fg_areas.append(fa); fill_areas.append(fla); corner_areas.append(ca)
        items.append({
            "img_path": p,
            "padded": padded,
            "meta": meta,
            "box_480": box_480,
            "fg_480": fg_480,
            "fill_480": fill_480,
            "box_area_pct": ba,
            "fg_area_pct": fa,
        })
    print(
        f"  Loaded {len(items)} leaves ({time.time()-t0:.1f}s) | "
        f"mean GT_box={np.mean(box_areas):.2f}% | mean M_fg={np.mean(fg_areas):.2f}% | "
        f"mean corner_bg_in_box={np.mean(corner_areas):.2f}%",
        flush=True,
    )

    prop_s0 = run_gpu_n800_mask_audit(
        "Proposed_seed0",
        RUNS_ROOT / "640Grape_0YOLO8_C2FCA_ECA_2LSKP4_SGD_NoADD" / "weights" / "best.pt",
        {"B15_P3": 15, "B18_P4_preLSK": 18, "B19_P4_LSK": 19},
        items,
        device,
    )
    base_s90 = run_gpu_n800_mask_audit(
        "Baseline_YOLOv8n_seed90",
        RUNS_ROOT / "640Grape_0YOLOv8n_base_seed90" / "weights" / "best.pt",
        {"B15_P3": 15, "B18_P4": 18},
        items,
        device,
    )
    prop_s90 = run_gpu_n800_mask_audit(
        "Proposed_seed90",
        RUNS_ROOT / "640Grape_0YOLOv8n_CA_ECA_LSK_seed90" / "weights" / "best.pt",
        {"B15_P3": 15, "B18_P4_preLSK": 18, "B19_P4_LSK": 19},
        items,
        device,
    )

    print("\n=== FULL N=800 M_fg MASK SUMMARY (per-image mean %) ===", flush=True)
    for mtag, mres in (("Proposed_s0", prop_s0), ("Baseline_s90", base_s90), ("Proposed_s90", prop_s90)):
        for lk, v in mres.items():
            pi = v["per_image"]
            print(
                f"  {mtag:13s} {lk:22s}: box={pi['in_box_energy_pct']['mean']:5.2f}% | "
                f"M_fg={pi['in_fg_mask_energy_pct']['mean']:5.2f}%±{pi['in_fg_mask_energy_pct']['sd']:5.2f}% "
                f"(enrich {pi['fg_enrichment_x']['mean']:.2f}x) | corner={pi['corner_bg_in_box_energy_pct']['mean']:5.2f}% | "
                f"hot50_fg={pi['in_fg_hot50_pct']['mean']:5.2f}% | cent_fg={pi['centroid_in_fg_pct']:5.1f}%",
                flush=True,
            )

    out = {
        "experiment": "P1-12_true_u2net_fg_mask_cam_audit",
        "protocol": {
            "mask_source": str(MASK_DIR),
            "m_fg_definition": "U2-Net alpha > 127; M_fill = binary_fill_holes(M_fg); corner_bg = GT_box & (~M_fg)",
            "part1_4leaf_resolution": "Exact 1200x900 arrays from data/p0_3_lsk_p4_cam_arrays.npz",
            "part2_n800_resolution": "Unpadded 640x480 letterbox grid (exact 4:3 aspect of 1200x900), GPU bilinear CAM interpolation",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "testA_n800_geometry": {
            "gt_box_area_mean_pct": round(float(np.mean(box_areas)), 2),
            "gt_box_area_sd_pct": round(float(np.std(box_areas, ddof=1)), 2),
            "m_fg_area_mean_pct": round(float(np.mean(fg_areas)), 2),
            "m_fg_area_sd_pct": round(float(np.std(fg_areas, ddof=1)), 2),
            "m_fill_area_mean_pct": round(float(np.mean(fill_areas)), 2),
            "corner_bg_in_box_area_mean_pct": round(float(np.mean(corner_areas)), 2),
            "corner_share_of_gt_box_pct": round(float(np.mean(corner_areas) / np.mean(box_areas) * 100.0), 2),
        },
        "part1_4leaf_npz_exact": res_4leaf,
        "part2_full_testA_n800": {
            "Proposed_seed0": prop_s0,
            "Baseline_YOLOv8n_seed90": base_s90,
            "Proposed_seed90": prop_s90,
        },
    }

    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {OUT_JSON} in {out['protocol']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
