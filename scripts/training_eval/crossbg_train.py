# -*- coding: utf-8 -*-
"""Train YOLOv8n baseline or Proposed detector under the unified cross-background protocol.

Usage:
  python crossbg_train.py --arch base --train-bg A
  python crossbg_train.py --arch proposed --train-bg ABC
  python crossbg_train.py --arch proposed --train-bg A --epochs 2 --name smoke_test
"""
import argparse
import io
import json
import os
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crossbg_config as C


def main():
    ap = argparse.ArgumentParser(description="Train cross-background detector from scratch.")
    ap.add_argument("--arch", default="proposed", choices=list(C.ARCHS.keys()),
                    help="Model architecture: base (YOLOv8n) or proposed (YOLOv8n-CA-ECA-LSK)")
    ap.add_argument("--train-bg", default="A", choices=C.TRAIN_VARIANTS,
                    help="Training domain variant (ABC = pooled A+B+C)")
    ap.add_argument("--epochs", type=int, default=None, help="Override epochs (default: 300)")
    ap.add_argument("--batch", type=int, default=None, help="Override batch size (default: 32)")
    ap.add_argument("--workers", type=int, default=None, help="DataLoader workers (default: 0)")
    ap.add_argument("--name", default=None, help="Run name (default: <Arch>_train<BG>_seed0)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--smoke", type=int, default=0, help="Set 1 for 1-epoch pipeline check")
    a = ap.parse_args()

    C.ensure_dirs()
    ddir = C.dataset_dir(a.train_bg)
    data_yaml = os.path.join(ddir, f"data_bg{a.train_bg}.yaml")
    if not os.path.isfile(data_yaml):
        print(f"[error] Missing dataset config: {data_yaml}\n"
              f"        Run: python crossbg_make_datasets.py --step variants")
        return

    arch = C.ARCHS[a.arch]
    name = a.name or C.run_name(a.arch, a.train_bg)
    run_dir = C.guard_write(os.path.join(C.RUNS_DIR, name))

    # Merge explicit protocol defaults with CLI overrides
    kw = dict(C.PAPER_PROTOCOL)
    if a.epochs is not None:
        kw["epochs"] = a.epochs
    if a.batch is not None:
        kw["batch"] = a.batch
    if a.workers is not None:
        kw["workers"] = a.workers
    if a.smoke:
        kw.update(epochs=1, val=False, mosaic=0.0, close_mosaic=0)

    print("=" * 90)
    print(f" Model     : {arch['tag']} ({os.path.basename(arch['yaml'])})")
    print(f" Train BG  : {a.train_bg} - {C.VARIANTS.get(a.train_bg, {}).get('desc', 'Pooled A+B+C')}")
    print(f" Data YAML : {data_yaml}")
    print(f" Output    : {run_dir}")
    print(f" Protocol  : imgsz={kw['imgsz']} batch={kw['batch']} epochs={kw['epochs']} "
          f"opt={kw['optimizer']} lr0={kw['lr0']} lrf={kw['lrf']} seed={kw['seed']} pretrained=False")
    print("=" * 90, flush=True)

    from ultralytics import YOLO
    model = YOLO(arch["yaml"])
    n_par = sum(p.numel() for p in model.model.parameters())
    status = "OK" if n_par == arch["params_expect"] else "MISMATCH"
    print(f"[check] params={n_par:,} (expected {arch['params_expect']:,}) [{status}]", flush=True)
    if n_par != arch["params_expect"]:
        raise RuntimeError(f"Parameter mismatch: got {n_par}, expected {arch['params_expect']}")

    t0 = time.time()
    model.train(
        data=data_yaml,
        project=os.path.dirname(run_dir),
        name=os.path.basename(run_dir),
        exist_ok=True,
        device=a.device,
        **kw,
    )
    elapsed_min = round((time.time() - t0) / 60, 2)
    print(f"\n[done] Elapsed {elapsed_min:.1f} min -> {run_dir}")

    best = os.path.join(run_dir, "weights", "best.pt")
    if os.path.isfile(best):
        meta = {
            "arch": a.arch, "train_bg": a.train_bg, "name": name, "run_dir": run_dir,
            "data_yaml": data_yaml, "protocol": kw, "params": n_par, "elapsed_min": elapsed_min,
        }
        with open(os.path.join(run_dir, "crossbg_train_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        print("[next] Evaluate across A/B/C/S using crossbg_eval.py")


if __name__ == "__main__":
    main()
