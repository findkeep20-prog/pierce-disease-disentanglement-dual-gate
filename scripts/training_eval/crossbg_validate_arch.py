# -*- coding: utf-8 -*-
"""Verify parameter-level equivalence between YAML configs and saved checkpoints.

Criteria:
  1. Exact parameter count match (YOLOv8n: 3,011,628; Proposed: 3,089,399).
  2. Zero missing keys, zero unexpected keys, and exact tensor-shape alignment.

Usage:
  python crossbg_validate_arch.py
"""
import collections
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
import torch
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MODELS_DIR = os.path.join(REPO_ROOT, "models")
PAPER_RUNS = os.environ.get("PAPER_RUNS_DIR", os.path.join(REPO_ROOT, "runs", "detect"))

CKPT_BASE = os.environ.get(
    "BASE_CKPT",
    os.path.join(PAPER_RUNS, "640Grape_0YOLO8_SGD_A", "weights", "best.pt"),
)
CKPT_PROPOSED = os.environ.get(
    "PROPOSED_CKPT",
    os.path.join(REPO_ROOT, "checkpoints", "yolov8n_ca_eca_lsk_singleA_seed0.pt"),
)

CASES = [
    ("YOLOv8n Base", os.path.join(MODELS_DIR, "crossbg_yolov8n_base.yaml"), CKPT_BASE, 3011628),
    ("Proposed", os.path.join(MODELS_DIR, "crossbg_proposed.yaml"), CKPT_PROPOSED, 3089399),
]


def main():
    print("=" * 92)
    print(f"{'Model':14s} {'YAML Params':>14s} {'Expected':>14s} {'State Alignment':>24s} Status")
    print("-" * 92)
    ok_all = True
    for name, yaml_p, ckpt_p, expect in CASES:
        m = YOLO(yaml_p).model
        n = sum(p.numel() for p in m.parameters())
        if not os.path.isfile(ckpt_p):
            print(f"{name:14s} {n:>14,d} {expect:>14,d} {'(checkpoint missing)':>24s} "
                  f"{'PARAMS OK' if n == expect else 'MISMATCH'}")
            ok_all &= (n == expect)
            continue
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        sd_ck = ck["model"].state_dict()
        sd_new = m.state_dict()
        missing = [k for k in sd_new if k not in sd_ck]
        unexpected = [k for k in sd_ck if k not in sd_new]
        shape_bad = [k for k in sd_new if k in sd_ck and sd_new[k].shape != sd_ck[k].shape]
        aligned = not missing and not unexpected and not shape_bad
        ok = (n == expect) and aligned
        ok_all &= ok
        detail = "exact match" if aligned else f"miss={len(missing)}/extra={len(unexpected)}/shape={len(shape_bad)}"
        print(f"{name:14s} {n:>14,d} {expect:>14,d} {detail:>24s} {'PASS' if ok else 'FAIL'}")
        counts = collections.Counter(type(mm).__name__ for mm in m.modules())
        keys = {k: counts[k] for k in ("C2f", "C2fCA", "SPPF", "SPPF_ECA", "LSK", "ECA", "Detect") if counts[k]}
        print(f"    modules: {keys}")
    print("=" * 92)
    print("Result:", "PASS - architectures match." if ok_all else "FAIL - check YAML definitions.")


if __name__ == "__main__":
    main()
