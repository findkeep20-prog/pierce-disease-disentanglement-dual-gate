# -*- coding: utf-8 -*-
"""Inspect a saved YOLO checkpoint's embedded architecture, fingerprint, and training args.

Usage:
  python inspect_run.py checkpoints/yolov8n_ca_eca_lsk_singleA_seed0.pt --layers
  python inspect_run.py checkpoints/yolov8n_ca_eca_lsk_singleA_seed0.pt --compare checkpoints/yolov8n_ca_eca_lsk_multiABC_seed0.pt
  python inspect_run.py <run_name> --dump-yaml ./recovered.yaml
"""
import argparse
import hashlib
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RUNS = os.environ.get("RUNS_DIR", os.path.join(REPO_ROOT, "runs", "detect"))

# Arguments accepted by Ultralytics CLI that have no effect on YOLOv8 detection
NOOP_ARGS = {
    "label_smoothing": "Deprecated/removed in ultralytics 8.4.33 cfg/__init__.py",
    "dropout": "Applied to classification/RT-DETR heads only; inactive in YOLOv8 detection",
    "erasing": "Applied to classification augmentations only",
}
KEY_ARGS = [
    "model", "data", "epochs", "batch", "imgsz", "optimizer", "lr0", "lrf",
    "momentum", "weight_decay", "warmup_epochs", "cos_lr", "close_mosaic",
    "seed", "deterministic", "amp", "pretrained", "dropout", "label_smoothing",
    "mosaic", "mixup", "copy_paste", "erasing", "scale", "translate",
    "degrees", "shear", "perspective", "fliplr", "flipud",
    "hsv_h", "hsv_s", "hsv_v", "workers", "cache", "rect", "multi_scale", "fraction",
]


def resolve(p):
    """Resolve a run name or direct .pt path to (run_dir, ckpt_path)."""
    if p.lower().endswith(".pt"):
        return os.path.dirname(os.path.dirname(p)), p
    d = p if os.path.isdir(p) else os.path.join(RUNS, p)
    if not os.path.isdir(d):
        raise SystemExit(f"Run directory not found: {d}")
    best = os.path.join(d, "weights", "best.pt")
    last = os.path.join(d, "weights", "last.pt")
    return d, (best if os.path.isfile(best) else last)


def parse_args_yaml(d):
    p = os.path.join(d, "args.yaml")
    out = {}
    if os.path.isfile(p):
        with open(p, encoding="utf-8", errors="ignore") as f:
            for ln in f:
                k = ln.split(":", 1)
                if len(k) == 2:
                    out[k[0].strip()] = k[1].strip()
    return out


def fingerprint(state):
    """Compute SHA-1 fingerprint of sorted parameter name:shape pairs."""
    items = sorted(f"{k}:{tuple(v.shape)}" for k, v in state.items())
    return hashlib.sha1("\n".join(items).encode()).hexdigest()[:16], len(items)


def main():
    ap = argparse.ArgumentParser(description="Inspect a YOLO checkpoint's structure and hyperparameters.")
    ap.add_argument("run", help="Run folder name or path to .pt checkpoint")
    ap.add_argument("--compare", default=None, help="Second run or .pt checkpoint for comparison")
    ap.add_argument("--dump-yaml", default=None, help="Dump embedded model YAML to path")
    ap.add_argument("--layers", action="store_true", help="Print per-layer module and parameter table")
    a = ap.parse_args()

    import torch
    d, ckpt_path = resolve(a.run)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ck["model"]
    state = model.state_dict()
    fp, nkey = fingerprint(state)
    nparam = sum(p.numel() for p in model.parameters())
    y = model.yaml or {}
    names = ck.get("names") or getattr(model, "names", None)

    print("=" * 78)
    print(f"run          : {os.path.basename(d)}")
    print(f"checkpoint   : {ckpt_path}")
    print(f"fingerprint  : {fp} ({nkey} tensors)")
    print(f"parameters   : {nparam:,}")
    print(f"layers       : {len(model.model)}")
    print(f"nc / scale   : {y.get('nc')} / {y.get('scale')}")
    print(f"classes      : {names}")
    print("=" * 78)

    if a.layers:
        print(f"{'idx':>3} {'from':>10} {'n':>3} {'module':16s} {'params':>12}")
        print("-" * 60)
        yb = (y.get("backbone") or []) + (y.get("head") or [])
        for i, m in enumerate(model.model):
            src = yb[i] if i < len(yb) else [None] * 4
            cnt = sum(p.numel() for p in m.parameters())
            print(f"{i:>3} {str(src[0]):>10} {str(src[1]):>3} {type(m).__name__:16s} {cnt:>12,}")

    aa = parse_args_yaml(d)
    ta = ck.get("train_args", {}) or {}
    print("\nTraining arguments (args.yaml with fallback to ckpt['train_args']):")
    for k in KEY_ARGS:
        v = aa.get(k, ta.get(k, "-"))
        flag = "  [no-op in YOLOv8 detect]" if (
            k in NOOP_ARGS and str(v) not in ("-", "0", "0.0", "False", "false", "None")
        ) else ""
        print(f"  {k:18s} = {str(v)[:58]:58s}{flag}")

    mods = [str(l[2]) for l in (y.get("backbone") or []) + (y.get("head") or [])]
    print(f"\nEmbedded module sequence: {mods}")

    if a.dump_yaml:
        import yaml as _y
        with open(a.dump_yaml, "w", encoding="utf-8") as f:
            _y.safe_dump(y, f, allow_unicode=True, sort_keys=False)
        print(f"\nExported embedded YAML -> {a.dump_yaml}")

    if a.compare:
        d2, ck2p = resolve(a.compare)
        ck2 = torch.load(ck2p, map_location="cpu", weights_only=False)
        st2 = ck2["model"].state_dict()
        fp2, nk2 = fingerprint(st2)
        n2 = sum(p.numel() for p in ck2["model"].parameters())
        print("\n" + "=" * 78)
        print(f"Compare: {os.path.basename(d)} vs {os.path.basename(d2)}")
        print(f"  fingerprint : {fp} ({nkey}) vs {fp2} ({nk2}) -> {'MATCH' if fp == fp2 else 'DIFF'}")
        print(f"  parameters  : {nparam:,} vs {n2:,} ({nparam - n2:+,})")
        if fp != fp2:
            print("  only in A:", sorted(set(state) - set(st2))[:6])
            print("  only in B:", sorted(set(st2) - set(state))[:6])
            print("  shape diff:", [k for k in set(state) & set(st2) if state[k].shape != st2[k].shape][:6])


if __name__ == "__main__":
    main()
