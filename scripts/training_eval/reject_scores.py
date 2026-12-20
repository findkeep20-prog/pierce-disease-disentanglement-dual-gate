# -*- coding: utf-8 -*-
"""Extract post-hoc dual-gate OOD and selective-grading scores from a single forward pass.

Extracted signals (higher = more in-distribution):
  1. max_conf    : Maximum pre-NMS sigmoid score across all spatial anchors and classes.
  2. neg_entropy : Negative Shannon entropy of row-normalized probabilities at winning anchor.
  3. neg_energy  : LogSumExp of pre-sigmoid logits at winning anchor (-free energy).
  4. feat        : 256-D global-average-pooled SPPF-ECA (block 9) embedding for Mahalanobis scoring.

Usage:
  python reject_scores.py --dataset A_train --limit 800 --even
  python reject_scores.py --dataset A_valid
  python reject_scores.py --dataset A_test
  python reject_scores.py --dataset S_test
  python reject_scores.py --dataset field
"""
import argparse
from collections import Counter
import io
import os
import sys
import time
import types

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
import numpy as np
import torch
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CROSS = os.environ.get("CROSSBG_DATASETS_DIR", os.path.join(REPO_ROOT, "datasets"))
FIELD = os.environ.get("FIELD_IMAGES_DIR", os.path.join(REPO_ROOT, "raw_data", "field_images"))
CKPT = os.environ.get(
    "REJECT_CKPT",
    os.path.join(REPO_ROOT, "checkpoints", "yolov8n_ca_eca_lsk_singleA_seed0.pt"),
)
OUT = os.environ.get("REJECT_SCORES_DIR", os.path.join(REPO_ROOT, "work_reject", "scores"))
IMGSZ = 640
NAMES = ["Fresh", "Stage-1", "Stage-2", "Stage-3"]

DATASETS = {
    "A_train": os.path.join(CROSS, "bgA", "train", "images"),
    "A_valid": os.path.join(CROSS, "bgA", "valid", "images"),
    "A_test":  os.path.join(CROSS, "bgA", "test", "images"),
    "S_test":  os.path.join(CROSS, "bgS", "test", "images"),
    "field":   FIELD,
}


def sppf_eca_aware(self, x):
    """Ensure legacy SPPF modules with attached ``eca`` execute ECA during inference."""
    y = [self.cv1(x)]
    y.extend(self.m(y[-1]) for _ in range(getattr(self, "n", 3)))
    y = self.cv2(torch.cat(y, 1))
    if getattr(self, "eca", None) is not None:
        y = self.eca(y)
    return y + x if getattr(self, "add", False) else y


def letterbox(im, new=IMGSZ, color=114):
    """Resize preserving aspect ratio and pad onto a square gray canvas."""
    w, h = im.size
    r = min(new / w, new / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    im = im.resize((nw, nh), Image.BILINEAR)
    cv = Image.new("RGB", (new, new), (color, color, color))
    cv.paste(im, ((new - nw) // 2, (new - nh) // 2))
    return cv


def safe_logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def scores_from_pred(pred):
    """Compute pre-NMS confidence, negative entropy, and negative free energy from (4+nc, N)."""
    prob = pred[4:, :]
    per_box_max = prob.max(axis=0)
    n_star = int(per_box_max.argmax())
    p_star = prob[:, n_star]
    max_conf = float(p_star.max())
    pred_cls = int(p_star.argmax())

    q = p_star / max(float(p_star.sum()), 1e-12)
    q = np.clip(q, 1e-12, 1.0)
    neg_entropy = float(np.sum(q * np.log(q)))

    z = safe_logit(p_star)
    z_max = float(z.max())
    neg_energy = float(z_max + np.log(np.sum(np.exp(z - z_max))))

    return {
        "max_conf": max_conf,
        "neg_entropy": neg_entropy,
        "neg_energy": neg_energy,
        "pred_cls": pred_cls,
    }


def main():
    ap = argparse.ArgumentParser(description="Extract dual-gate OOD scores and SPPF embeddings.")
    ap.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    ap.add_argument("--ckpt", default=CKPT, help="Model checkpoint (.pt)")
    ap.add_argument("--limit", type=int, default=0, help="Optional sample cap")
    ap.add_argument("--even", action="store_true", help="Sample equidistantly across sorted filenames")
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    d = DATASETS[a.dataset]
    files = sorted(
        f for f in os.listdir(d)
        if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.startswith("_")
    )
    if a.limit:
        if a.even and len(files) > a.limit:
            idx = np.linspace(0, len(files) - 1, a.limit).astype(int)
            files = [files[i] for i in idx]
        else:
            files = files[:a.limit]
    print(f"[{a.dataset}] {len(files)} images <- {d}")

    from ultralytics import YOLO
    y = YOLO(a.ckpt)
    for m in y.model.model.modules():
        if type(m).__name__ == "SPPF":
            m.forward = types.MethodType(sppf_eca_aware, m)
    model = y.model.eval().cuda()

    feat = {}

    def hook(_mod, _inp, out):
        t = out if isinstance(out, torch.Tensor) else out[0]
        feat["pool"] = t.mean(dim=(2, 3)).detach().float().cpu().numpy().ravel()

    h = model.model[9].register_forward_hook(hook)
    rec = {k: [] for k in ("max_conf", "neg_entropy", "neg_energy", "feat", "pred_cls")}
    t0 = time.time()

    for i, f in enumerate(files, 1):
        x = np.asarray(letterbox(Image.open(os.path.join(d, f)).convert("RGB")), dtype=np.float32)
        x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).contiguous().cuda() / 255.0
        with torch.no_grad():
            out = model(x)
        pred = out[0] if isinstance(out, (list, tuple)) else out
        s = scores_from_pred(pred[0].float().cpu().numpy())
        for k in ("max_conf", "neg_entropy", "neg_energy", "pred_cls"):
            rec[k].append(s[k])
        rec["feat"].append(feat["pool"].copy())
        if i % 100 == 0 or i == len(files):
            print(f"  {i}/{len(files)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    h.remove()

    out_npz = os.path.join(OUT, f"{a.dataset}.npz")
    np.savez_compressed(
        out_npz,
        files=np.array(files),
        max_conf=np.array(rec["max_conf"], dtype=np.float32),
        neg_entropy=np.array(rec["neg_entropy"], dtype=np.float32),
        neg_energy=np.array(rec["neg_energy"], dtype=np.float32),
        feat=np.array(rec["feat"], dtype=np.float32),
        pred_cls=np.array(rec["pred_cls"], dtype=np.int16),
    )
    mc = np.array(rec["max_conf"])
    print(f"-> {out_npz}")
    print(f"   max_conf: mean={mc.mean():.3f} median={np.median(mc):.3f} min={mc.min():.3f} max={mc.max():.3f}")
    print(f"   pred_dist: {dict(Counter(NAMES[c] for c in rec['pred_cls']))}")


if __name__ == "__main__":
    main()
