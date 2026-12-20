# -*- coding: utf-8 -*-
"""Train and evaluate the Multi-ABC baseline YOLOv8n control (2x2 factorial anchor).

Steps:
  1. Preflight check: verify dataset splits and baseline YAML parameter count (3,011,628).
  2. Train baseline YOLOv8n on pooled Multi-ABC (8,400 train images, 300 epochs).
  3. Cross-evaluate on Test A, B, C, and S with ECA-faithful SPPF forward binding.
  4. Print the 2x2 factorial summary comparing Single-A vs. Multi-ABC for Base and Proposed.

Usage:
  python run_base_abc.py
  python run_base_abc.py --dry-run
  python run_base_abc.py --skip-train
"""
import argparse
import io
import json
import os
import subprocess
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import crossbg_config as C

PY = sys.executable
RUN_NAME = "Base_trainABC_seed0"
TAG = "Base_trainABC"
TEST_BGS = ["A", "B", "C", "S"]


def preflight(epochs, batch):
    print("=" * 88)
    print(" 1. Preflight Check")
    print("=" * 88)
    ok = True

    for bg, exp_train in (("ABC", 8400), ("A", 2800)):
        d = C.dataset_dir(bg)
        y = os.path.join(d, f"data_bg{bg}.yaml")
        tr_dir = os.path.join(d, "train", "images")
        te_dir = os.path.join(d, "test", "images")
        n_tr = len(os.listdir(tr_dir)) if os.path.isdir(tr_dir) else 0
        n_te = len(os.listdir(te_dir)) if os.path.isdir(te_dir) else 0
        good = os.path.isfile(y) and n_tr == exp_train and n_te == 800
        ok &= good
        print(f"  Domain {bg:3s}: train={n_tr}/{exp_train}, test={n_te}/800, "
              f"yaml={'ok' if os.path.isfile(y) else 'missing'}  [{'PASS' if good else 'FAIL'}]")
    if not ok:
        print("\n[abort] Incomplete datasets. Run: python crossbg_make_datasets.py --step all")

    try:
        from ultralytics import YOLO
        m = YOLO(C.YAML_BASE).model
        n = sum(p.numel() for p in m.parameters())
        good = n == C.ARCHS["base"]["params_expect"]
        ok &= good
        print(f"  Base YAML: params={n:,} (expected {C.ARCHS['base']['params_expect']:,})  "
              f"[{'PASS' if good else 'FAIL'}]")
    except Exception as e:
        ok = False
        print(f"  Base YAML check failed: {type(e).__name__}: {e}")

    best = os.path.join(C.RUNS_DIR, RUN_NAME, "weights", "best.pt")
    print(f"  Target run: {RUN_NAME} (best.pt={'exists' if os.path.isfile(best) else 'not yet created'})")
    print(f"  Protocol  : epochs={epochs} batch={batch} imgsz=640 opt=SGD lr0=0.01 lrf=0.01 seed=0")
    print("=" * 88)
    return ok


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=HERE)


def train(epochs, batch, device):
    cmd = [
        PY, os.path.join(HERE, "crossbg_train.py"),
        "--arch", "base", "--train-bg", "ABC", "--name", RUN_NAME, "--device", str(device),
    ]
    if epochs != 300 or batch != 32:
        cmd += ["--epochs", str(epochs), "--batch", str(batch)]
    return run(cmd)


def evaluate(device):
    return run([
        PY, os.path.join(HERE, "crossbg_eval.py"),
        "--run", RUN_NAME, "--tag", TAG, "--test-bg", ",".join(TEST_BGS), "--device", str(device),
    ])


def report():
    return run([PY, os.path.join(HERE, "crossbg_run_all.py"), "--report-only"])


def compare():
    print("\n" + "=" * 88)
    print(" 4. 2x2 Factorial Summary (Single-A vs. Multi-ABC)")
    print("=" * 88)

    def get(tag, bg):
        p = os.path.join(C.RESULT_DIR, f"eval_{tag}_on_{bg}.json")
        return json.load(open(p, encoding="utf-8"))["mAP50"] if os.path.isfile(p) else None

    rows = [
        ("YOLOv8n (Single-A)", "Base_paperA", "A"),
        ("YOLOv8n (Multi-ABC)", "Base_trainABC", "ABC"),
        ("Proposed (Single-A)", "Proposed_paperA", "A"),
        ("Proposed (Multi-ABC)", "Proposed_trainABC", "ABC"),
    ]
    table = []
    for label, tag, tb in rows:
        vals = {b: get(tag, b) for b in TEST_BGS}
        if any(v is None for v in vals.values()):
            print(f"  [skip] {label}: incomplete evaluations for {tag}")
            continue
        seen = [vals[b] for b in ("A", "B", "C")] if tb == "ABC" else [vals["A"]]
        same = sum(seen) / len(seen)
        table.append((label, vals, same, same - vals["S"]))

    if not table:
        print("  No complete evaluation rows found.")
        return

    print(f"\n{'Model (Regime)':24s} {'Test A':>8s} {'Test B':>8s} {'Test C':>8s} {'Test S':>8s} {'Gap':>7s}")
    print("-" * 70)
    for label, vals, _, delta in table:
        print(f"{label:24s} {vals['A']:8.2f} {vals['B']:8.2f} {vals['C']:8.2f} {vals['S']:8.2f} {delta:7.2f}")

    d = {label: vals for label, vals, _, _ in table}
    if "YOLOv8n (Single-A)" in d and "YOLOv8n (Multi-ABC)" in d:
        gb = d["YOLOv8n (Multi-ABC)"]["S"] - d["YOLOv8n (Single-A)"]["S"]
        print(f"\n  Baseline Test S gain : {d['YOLOv8n (Single-A)']['S']:.2f}% -> "
              f"{d['YOLOv8n (Multi-ABC)']['S']:.2f}% ({gb:+.2f} pp)")
    if "Proposed (Single-A)" in d and "Proposed (Multi-ABC)" in d:
        gp = d["Proposed (Multi-ABC)"]["S"] - d["Proposed (Single-A)"]["S"]
        print(f"  Proposed Test S gain : {d['Proposed (Single-A)']['S']:.2f}% -> "
              f"{d['Proposed (Multi-ABC)']['S']:.2f}% ({gp:+.2f} pp)")
    print(f"\n  Matrix report: {os.path.join(C.RESULT_DIR, 'crossbg_matrix.md')}")
    print("=" * 88)


def main():
    ap = argparse.ArgumentParser(description="Run Multi-ABC baseline YOLOv8n factorial control.")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--skip-train", action="store_true", help="Skip training; run evaluation and report only")
    ap.add_argument("--dry-run", action="store_true", help="Run preflight check and print commands only")
    a = ap.parse_args()

    C.ensure_dirs()
    global RUN_NAME, TAG
    if a.epochs != 300:
        RUN_NAME = f"Base_trainABC_ep{a.epochs}"
        TAG = RUN_NAME
        print(f"\n[info] Non-300 epoch smoke run; isolating run name as {RUN_NAME}")

    if not preflight(a.epochs, a.batch):
        sys.exit(1)

    best = os.path.join(C.RUNS_DIR, RUN_NAME, "weights", "best.pt")
    need_train = (not a.skip_train) and (not os.path.isfile(best))

    if a.dry_run:
        print("\n[dry-run] Commands to execute:")
        if need_train:
            print(f"  {PY} crossbg_train.py --arch base --train-bg ABC "
                  f"--name {RUN_NAME} --epochs {a.epochs} --batch {a.batch} --device {a.device}")
        print(f"  {PY} crossbg_eval.py --run {RUN_NAME} --tag {TAG} --test-bg A,B,C,S --device {a.device}")
        print(f"  {PY} crossbg_run_all.py --report-only")
        return

    t0 = time.time()
    if need_train:
        print("\n" + "=" * 88)
        print(" 2. Training YOLOv8n Baseline on Multi-ABC (8,400 images)")
        print("=" * 88, flush=True)
        if train(a.epochs, a.batch, a.device) != 0:
            print("\n[abort] Training failed.")
            sys.exit(2)
    else:
        print(f"\n 2. Skipping training ({RUN_NAME} checkpoint exists or --skip-train set)")

    print("\n" + "=" * 88)
    print(" 3. Cross-Background Evaluation (A / B / C / S)")
    print("=" * 88, flush=True)
    if evaluate(a.device) != 0:
        print("\n[abort] Evaluation failed.")
        sys.exit(3)

    report()
    compare()
    print(f"\nAll done in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
