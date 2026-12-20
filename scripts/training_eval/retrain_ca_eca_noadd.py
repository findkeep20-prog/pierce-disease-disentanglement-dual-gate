# -*- coding: utf-8 -*-
"""Train and evaluate +C2fCA+SPPF-ECA (shortcut=False) across seeds 90 and 200.

Ensures strict architectural parity with seed 0 (SPPF_ECA with shortcut=False,
3,037,105 parameters) and logs validation and Test A mAP under the unified
evaluation protocol (conf=0.001, iou=0.7, max_det=300).

Usage:
  python retrain_ca_eca_noadd.py
  python retrain_ca_eca_noadd.py --seeds 90 200
"""
import argparse
import gc
import json
import os
import time
import torch
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
YAML_PATH = os.environ.get(
    "CA_ECA_YAML",
    os.path.join(REPO_ROOT, "models", "crossbg_v8n_ca_eca.yaml"),
)
DATA_YAML = os.environ.get(
    "DOMAIN_A_DATA_YAML",
    os.path.join(REPO_ROOT, "datasets", "domain_a", "data.yaml"),
)
PROJECT_DIR = os.environ.get(
    "RUNS_DIR",
    os.path.join(REPO_ROOT, "runs", "detect"),
)
EXPECT_PARAMS = 3037105


def verify_model(model):
    """Assert exact parameter count and non-residual SPPF_ECA at block 9."""
    m = model.model
    n_params = sum(p.numel() for p in m.parameters())
    l9 = m.model[9]
    l9_name = type(l9).__name__
    l9_add = getattr(l9, "add", None)
    l9_eca = hasattr(l9, "eca")
    print(f"[verify] params={n_params:,} (expected {EXPECT_PARAMS:,}) | "
          f"L9={l9_name}, add={l9_add}, has_eca={l9_eca}", flush=True)
    assert n_params == EXPECT_PARAMS, f"Parameter mismatch: {n_params} != {EXPECT_PARAMS}"
    assert l9_name == "SPPF_ECA", f"Expected SPPF_ECA at block 9, got {l9_name}"
    assert l9_add is False, f"Block 9 residual must be disabled (add=False), got {l9_add}"
    assert l9_eca is True, "Block 9 missing ECA submodule"


def run_one(seed: int, epochs: int, batch: int, workers: int, device: str):
    run_name = f"640Grape_0YOLOv8n_CA_ECA_NoADD_seed{seed}"
    out_json = os.path.join(PROJECT_DIR, run_name, "retrain_eval_summary.json")
    if os.path.isfile(out_json):
        print(f"[skip] Existing summary found: {out_json}", flush=True)
        return

    print("=" * 88)
    print(f"Training {run_name} (seed={seed}, epochs={epochs}, batch={batch}, workers={workers})")
    print("=" * 88, flush=True)

    model = YOLO(YAML_PATH)
    verify_model(model)

    t0 = time.time()
    model.train(
        data=DATA_YAML,
        project=PROJECT_DIR,
        name=run_name,
        exist_ok=False,
        imgsz=640,
        batch=batch,
        epochs=epochs,
        patience=epochs,
        device=device,
        workers=workers,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        cos_lr=False,
        dropout=0.15,
        close_mosaic=10,
        pretrained=False,
        amp=True,
        deterministic=True,
        seed=seed,
        val=True,
        plots=True,
    )
    elapsed_min = (time.time() - t0) / 60.0

    best_pt = os.path.join(PROJECT_DIR, run_name, "weights", "best.pt")
    assert os.path.isfile(best_pt), f"Checkpoint missing: {best_pt}"

    best_model = YOLO(best_pt)
    verify_model(best_model)

    # Evaluate validation and Test A under unified paper protocol
    m_val = best_model.val(
        data=DATA_YAML, split="val", imgsz=640, batch=32,
        conf=0.001, iou=0.7, max_det=300, workers=0, device=device, plots=False,
    )
    m_test = best_model.val(
        data=DATA_YAML, split="test", imgsz=640, batch=32,
        conf=0.001, iou=0.7, max_det=300, workers=0, device=device, plots=False,
    )

    summary = {
        "run_name": run_name,
        "seed": seed,
        "yaml": YAML_PATH,
        "best_pt": best_pt,
        "elapsed_min": round(elapsed_min, 2),
        "val": {
            "mAP50": round(float(m_val.box.map50) * 100, 4),
            "mAP50_95": round(float(m_val.box.map) * 100, 4),
            "per_class_AP50": [round(float(x) * 100, 4) for x in m_val.box.ap50],
        },
        "test_A": {
            "mAP50": round(float(m_test.box.map50) * 100, 4),
            "mAP50_95": round(float(m_test.box.map) * 100, 4),
            "P": round(float(m_test.box.mp) * 100, 4),
            "R": round(float(m_test.box.mr) * 100, 4),
            "per_class_AP50": [round(float(x) * 100, 4) for x in m_test.box.ap50],
        },
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[done] {run_name} ({elapsed_min:.1f} min)")
    print(f"  Val    mAP@0.5={summary['val']['mAP50']:.2f}% | mAP@0.5:0.95={summary['val']['mAP50_95']:.2f}%")
    print(f"  Test A mAP@0.5={summary['test_A']['mAP50']:.2f}% | mAP@0.5:0.95={summary['test_A']['mAP50_95']:.2f}% "
          f"| Stage-2 AP={summary['test_A']['per_class_AP50'][2]:.2f}%")
    del model, best_model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description="Train +C2fCA+SPPF-ECA (shortcut=False) across seeds.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[90, 200])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers (0 recommended on Windows)")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    for s in args.seeds:
        run_one(s, args.epochs, args.batch, args.workers, args.device)


if __name__ == "__main__":
    main()
