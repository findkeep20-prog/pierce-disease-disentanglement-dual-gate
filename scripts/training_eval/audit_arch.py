# -*- coding: utf-8 -*-
"""Audit checkpoint architectures via state-dict tensor fingerprints.

Infers the true module configuration directly from ``ckpt['model'].yaml`` and
the SHA-1 fingerprint of sorted ``name:shape`` pairs in ``state_dict()``,
independent of run directory naming or overwritten YAML files on disk.

Usage:
  python audit_arch.py
  python audit_arch.py --roots runs/detect
  python audit_arch.py --compare RUN_A RUN_B
  python audit_arch.py --json arch_registry.json
"""
import argparse
from collections import defaultdict
import hashlib
import io
import json
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ROOTS = [
    p for p in os.environ.get("AUDIT_RUN_ROOTS", os.path.join(REPO_ROOT, "runs", "detect")).split(os.pathsep)
    if p.strip()
]

# Reference architecture signatures (name:shape SHA-1 fingerprints)
EXPECTED = {
    "base":       {"params": 3011628, "fp": "c7dc9e8221a4120f", "desc": "YOLOv8n baseline (nc=4)"},
    "CA":         {"params": 3037100, "fp": "83d61459a99cef53", "desc": "+C2fCA (all 8 stages)"},
    "CA+ECA":     {"params": 3037105, "fp": "9b8b67f21bcb4515", "desc": "+C2fCA + SPPF-ECA (+5 params)"},
    "CA+ECA+LSK": {"params": 3089399, "fp": "8a24885937e836a2", "desc": "Proposed (+LSKBlock@P4)"},
}
FP2CFG = {v["fp"]: k for k, v in EXPECTED.items()}


def read_args(d):
    p = os.path.join(d, "args.yaml")
    out = {}
    if os.path.isfile(p):
        with open(p, encoding="utf-8", errors="ignore") as f:
            for ln in f:
                kv = ln.split(":", 1)
                if len(kv) == 2:
                    out[kv[0].strip()] = kv[1].strip()
    return out


def infer_config(mods):
    """Infer architecture tag from serialized module list."""
    has_lsk = "LSK" in mods
    has_eca = ("SPPF_ECA" in mods) or ("ECA" in mods)
    has_ca = "C2fCA" in mods
    has_c2f = "C2f" in mods
    tag = []
    if has_ca and not has_c2f:
        tag.append("CA")
    elif has_ca:
        tag.append("CA(partial)")
    if has_eca:
        tag.append("ECA")
    if has_lsk:
        tag.append("LSK")
    return "+".join(tag) if tag else "base"


def name_hint(run):
    """Infer expected tag from run folder name for mismatch cross-checking."""
    r = run.upper()
    lsk = "LSK" in r
    eca = "ECA" in r
    ca = ("CA" in r) or ("C2FCA" in r)
    if "BASE" in r and not (ca or eca or lsk):
        return "base"
    t = [k for k, flag in (("CA", ca), ("ECA", eca), ("LSK", lsk)) if flag]
    return "+".join(t) if t else None


def read_args_note(a):
    return dict(
        seed=a.get("seed"),
        epochs=a.get("epochs"),
        cm=a.get("close_mosaic"),
        model_path=os.path.basename(str(a.get("model", ""))),
    )


def scan():
    recs = []
    for root in ROOTS:
        if not os.path.isdir(root):
            continue
        tree = os.path.basename(os.path.dirname(root)) or root
        for d in sorted(os.listdir(root)):
            rd = os.path.join(root, d)
            if not os.path.isdir(rd):
                continue
            bp = os.path.join(rd, "weights", "best.pt")
            size = os.path.getsize(bp) if os.path.isfile(bp) else -1
            rec = dict(tree=tree, run=d, size=size)
            if size <= 0:
                rec["status"] = "corrupt(0B)" if size == 0 else "missing"
                rec.update(read_args_note(read_args(rd)))
                recs.append(rec)
                continue
            try:
                import torch
                ck = torch.load(bp, map_location="cpu", weights_only=False)
                m = ck["model"]
                st = m.state_dict()
                fp = hashlib.sha1(
                    "\n".join(sorted(f"{k}:{tuple(v.shape)}" for k, v in st.items())).encode()
                ).hexdigest()[:16]
                mods = [str(l[2]) for l in m.yaml["backbone"] + m.yaml["head"]]
                a = read_args(rd)
                ta = ck.get("train_args", {}) or {}
                rec.update(
                    status="ok", fp=fp, nkey=len(st), layers=len(m.model),
                    params=sum(p.numel() for p in m.parameters()),
                    mods=mods, cfg=infer_config(mods), hint=name_hint(d),
                    fp_cfg=FP2CFG.get(fp),
                    seed=a.get("seed", ta.get("seed")),
                    epochs=a.get("epochs", ta.get("epochs")),
                    cm=a.get("close_mosaic", ta.get("close_mosaic")),
                    model_path=os.path.basename(str(a.get("model", ta.get("model", "")))),
                    nc=m.yaml.get("nc"),
                )
            except Exception as e:
                rec["status"] = f"load_error({type(e).__name__})"
            recs.append(rec)
    return recs


def fmt_mods(mods):
    special = [(i, m) for i, m in enumerate(mods)
               if m in ("C2fCA", "LSK", "SPPF_ECA", "ECA", "SPPF", "C2f", "Detect")]
    return " ".join(f"{i}:{m}" for i, m in special if m != "Detect")


def main():
    ap = argparse.ArgumentParser(description="Audit YOLO run checkpoints by state-dict fingerprint.")
    ap.add_argument("--group", action="store_true", help="Display grouped fingerprint summary")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="Compare two runs tensor-by-tensor")
    ap.add_argument("--json", default=None, help="Export scan registry to JSON")
    ap.add_argument("--roots", nargs="+", default=None, help="Override run root directories to scan")
    a = ap.parse_args()
    if a.roots:
        ROOTS[:] = a.roots

    if a.compare:
        import torch

        def find(n):
            for root in ROOTS:
                p = os.path.join(root, n, "weights", "best.pt")
                if os.path.isfile(p) and os.path.getsize(p) > 1e6:
                    return p
            raise SystemExit(f"Readable checkpoint not found: {n}")

        s1 = torch.load(find(a.compare[0]), map_location="cpu", weights_only=False)["model"].state_dict()
        s2 = torch.load(find(a.compare[1]), map_location="cpu", weights_only=False)["model"].state_dict()
        fp = lambda s: hashlib.sha1("\n".join(sorted(f"{k}:{tuple(v.shape)}" for k, v in s.items())).encode()).hexdigest()[:16]
        print(f"A {a.compare[0]}: {fp(s1)} ({len(s1)} tensors)")
        print(f"B {a.compare[1]}: {fp(s2)} ({len(s2)} tensors)")
        print(f"Match: {'YES' if fp(s1) == fp(s2) else 'NO'}")
        if fp(s1) != fp(s2):
            print("Only in A:", sorted(set(s1) - set(s2))[:6])
            print("Only in B:", sorted(set(s2) - set(s1))[:6])
            print("Shape mismatch:", [k for k in set(s1) & set(s2) if s1[k].shape != s2[k].shape][:6])
        return

    recs = scan()
    ok = [r for r in recs if r["status"] == "ok"]
    bad = [r for r in recs if r["status"] != "ok"]

    print("=" * 116)
    print(f"Readable checkpoints: {len(ok)} | Unreadable/missing: {len(bad)}")
    print("=" * 116)
    print(f"{'Tree':10s} {'Run':48s} {'Params':>10s} {'Fingerprint':>17s} {'Match':18s} {'Seed':>5s} {'Ep':>4s}")
    print("-" * 116)
    for r in sorted(ok, key=lambda x: (-x["params"], x["run"])):
        fp_cfg = r.get("fp_cfg")
        shown = fp_cfg if fp_cfg else f"unreg({r['cfg']})"
        flag = f" [name={r['hint']}]" if (fp_cfg and r.get("hint") and fp_cfg != r["hint"]) else ""
        print(f"{r['tree']:10s} {r['run'][:48]:48s} {r['params']:>10,} {r['fp']:>17s} "
              f"{shown:18s} {str(r['seed']):>5s} {str(r['epochs']):>4s}{flag}")

    g = defaultdict(list)
    for r in ok:
        g[r["fp"]].append(r)
    print("\nGrouped by fingerprint:")
    for fp_val, rs in sorted(g.items(), key=lambda kv: -len(kv[1])):
        exp = FP2CFG.get(fp_val)
        print(f"  [{fp_val}] {rs[0]['params']:,} params | cfg={rs[0]['cfg']} | ref={exp or 'n/a'} | count={len(rs)}")
        print(f"    modules: {fmt_mods(rs[0]['mods'])}")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(recs, f, ensure_ascii=False, indent=1)
        print(f"\nExported registry -> {a.json}")


if __name__ == "__main__":
    main()
