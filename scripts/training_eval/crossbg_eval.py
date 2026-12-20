# -*- coding: utf-8 -*-
"""Evaluate a detector checkpoint across controlled test domains (A, B, C, S).

Includes ECA-faithful SPPF forward binding so legacy checkpoints with an
attached ``eca`` submodule on plain ``SPPF`` execute identically to ``SPPF_ECA``.

Usage:
  python crossbg_eval.py --weights checkpoints/yolov8n_ca_eca_lsk_singleA_seed0.pt --tag Proposed_paperA
  python crossbg_eval.py --run Proposed_trainABC_seed0 --tag Proposed_trainABC --test-bg A,B,C,S
"""
import argparse
import io
import json
import os
import sys
import time
import types

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crossbg_config as C

PAPER_RUNS = os.path.join(C.PAPER_DATASET, "runs", "detect")


def sppf_forward_eca_aware(self, x):
    """Run SPPF forward while honoring an attached legacy ``eca`` submodule if present."""
    y = [self.cv1(x)]
    y.extend(self.m(y[-1]) for _ in range(getattr(self, "n", 3)))
    y = self.cv2(torch.cat(y, 1))
    if getattr(self, "eca", None) is not None:
        y = self.eca(y)
    return y + x if getattr(self, "add", False) else y


def bind_sppf_faithfully(model):
    """Bind ECA-aware forward on legacy SPPF layers; return (n_eca, n_sppf, n_native_sppf_eca)."""
    n_eca = n_tot = n_native = 0
    for m in model.modules():
        t = type(m).__name__
        if t == "SPPF":
            n_tot += 1
            if getattr(m, "eca", None) is not None:
                n_eca += 1
            m.forward = types.MethodType(sppf_forward_eca_aware, m)
        elif t == "SPPF_ECA":
            n_native += 1
    return n_eca, n_tot, n_native


def resolve_weights(a):
    if a.weights:
        return a.weights, "custom"
    if a.paper_run:
        return os.path.join(PAPER_RUNS, a.paper_run, "weights", "best.pt"), "paper"
    if a.run:
        return os.path.join(C.RUNS_DIR, a.run, "weights", "best.pt"), "crossbg"
    raise SystemExit("Specify one of --weights, --run, or --paper-run.")


def main():
    ap = argparse.ArgumentParser(description="Cross-background test-set evaluator.")
    ap.add_argument("--weights", default=None, help="Direct path to checkpoint (.pt)")
    ap.add_argument("--run", default=None, help="Run name under EXP_ROOT/runs/")
    ap.add_argument("--paper-run", default=None, help="Run name under PAPER_DATASET/runs/detect/")
    ap.add_argument("--tag", default=None, help="Result tag (defaults to checkpoint parent folder)")
    ap.add_argument("--test-bg", default="A,B,C,S", help="Comma-separated test domains")
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=C.EVAL_PROTOCOL["batch"])
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()

    C.ensure_dirs()
    w, kind = resolve_weights(a)
    if not os.path.isfile(w):
        print("[error] Checkpoint not found:", w)
        return
    tag = a.tag or os.path.basename(os.path.dirname(os.path.dirname(w)))
    bgs = [s.strip() for s in a.test_bg.split(",") if s.strip()]

    from ultralytics import YOLO
    yolo = YOLO(w)
    n_eca, n_tot, n_native = bind_sppf_faithfully(yolo.model.model)
    n_par = sum(p.numel() for p in yolo.model.model.parameters())

    print("=" * 92)
    print(f" Tag     : {tag} (source={kind})")
    print(f" Weights : {w}")
    print(f" Params  : {n_par:,}")
    print(f" SPPF    : legacy_eca={n_eca}/{n_tot}, native_SPPF_ECA={n_native}")
    print(f" Domains : {bgs}")
    print("=" * 92, flush=True)

    rows = []
    for bg in bgs:
        dy = os.path.join(C.dataset_dir(bg), f"data_bg{bg}.yaml")
        if not os.path.isfile(dy):
            print(f"[skip] Missing dataset config for domain {bg}: {dy}")
            continue
        t0 = time.time()
        r = yolo.val(
            data=dy, split=C.EVAL_PROTOCOL["split"], imgsz=C.EVAL_PROTOCOL["imgsz"],
            batch=a.batch, device=a.device, workers=a.workers, plots=False, verbose=False,
            conf=C.EVAL_PROTOCOL["conf"], iou=C.EVAL_PROTOCOL["iou"],
            max_det=C.EVAL_PROTOCOL["max_det"],
            project=C.RESULT_DIR, name=f"val_{tag}_on_{bg}", exist_ok=True,
        )
        rec = {
            "tag": tag, "weights": w, "source": kind,
            "train_bg_hint": tag.split("train")[-1][:3] if "train" in tag else None,
            "test_bg": bg, "params": n_par, "sppf_eca": n_eca, "sppf_eca_native": n_native,
            "P": round(float(r.box.mp) * 100, 2),
            "R": round(float(r.box.mr) * 100, 2),
            "mAP50": round(float(r.box.map50) * 100, 2),
            "mAP50-95": round(float(r.box.map) * 100, 2),
            "per_class_AP50": {
                r.names[int(i)]: round(float(x) * 100, 2)
                for i, x in zip(r.box.ap_class_index, r.box.ap50)
            },
            "eval": dict(C.EVAL_PROTOCOL),
            "elapsed_s": round(time.time() - t0, 1),
        }
        op = C.guard_write(os.path.join(C.RESULT_DIR, f"eval_{tag}_on_{bg}.json"))
        with open(op, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
        rows.append(rec)
        print(f"  [{tag} -> Test {bg}] P={rec['P']:.2f} R={rec['R']:.2f} "
              f"mAP@0.5={rec['mAP50']:.2f} mAP@0.5:0.95={rec['mAP50-95']:.2f} ({rec['elapsed_s']}s)",
              flush=True)

    csv_p = os.path.join(C.RESULT_DIR, "crossbg_matrix.csv")
    if not os.path.isfile(csv_p):
        with open(csv_p, "w", encoding="utf-8") as f:
            f.write("tag,source,params,test_bg,P,R,mAP50,mAP50-95\n")
    with open(csv_p, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(f"{r['tag']},{r['source']},{r['params']},{r['test_bg']},"
                    f"{r['P']},{r['R']},{r['mAP50']},{r['mAP50-95']}\n")
    print(f"\n-> Updated summary CSV: {csv_p}")


if __name__ == "__main__":
    main()
