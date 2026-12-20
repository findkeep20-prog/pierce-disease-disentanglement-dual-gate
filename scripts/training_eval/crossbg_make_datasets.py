# -*- coding: utf-8 -*-
"""Build controlled cross-background dataset variants (A, B, C, S, and Multi-ABC).

Design guarantee:
  Background is the sole manipulated variable. All 4,000 leaves share identical
  train/valid/test splits, YOLO bounding-box labels, cached U2-Net alpha masks,
  and JPEG quality-95 compositing.

Usage:
  python crossbg_make_datasets.py --step all
  python crossbg_make_datasets.py --step backgrounds
  python crossbg_make_datasets.py --step masks
  python crossbg_make_datasets.py --step variants --variants A,B,C,S,ABC
"""
import argparse
import io
import json
import os
import shutil
import sys
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crossbg_config as C


def _log(msg):
    print(msg, flush=True)


def _rgb_preserve_hue_shift(img, deg, sat, bright, gamma):
    """Apply YIQ hue rotation, gamma correction, saturation, and brightness."""
    a = np.asarray(img, dtype=np.float32) / 255.0
    h = deg * np.pi / 180.0
    m = np.array([
        [0.299 + 0.701 * np.cos(h) + 0.168 * np.sin(h),
         0.587 - 0.587 * np.cos(h) + 0.330 * np.sin(h),
         0.114 - 0.114 * np.cos(h) - 0.497 * np.sin(h)],
        [0.299 - 0.299 * np.cos(h) - 0.328 * np.sin(h),
         0.587 + 0.413 * np.cos(h) + 0.035 * np.sin(h),
         0.114 - 0.114 * np.cos(h) + 0.292 * np.sin(h)],
        [0.299 - 0.300 * np.cos(h) + 1.250 * np.sin(h),
         0.587 - 0.588 * np.cos(h) - 1.050 * np.sin(h),
         0.114 + 0.886 * np.cos(h) - 0.203 * np.sin(h)],
    ], dtype=np.float32)
    out = np.power(np.clip(a @ m.T, 0, 1), gamma)
    img = Image.fromarray((out * 255).astype(np.uint8), "RGB")
    if sat != 1.0:
        img = ImageEnhance.Color(img).enhance(sat)
    if bright != 1.0:
        img = ImageEnhance.Brightness(img).enhance(bright)
    return img


def build_backgrounds(force=False):
    """Generate 900x1200 backdrop images for Domains A, B, and C with SHA-256 provenance."""
    C.ensure_dirs()
    meta = {}
    W, H = 900, 1200

    # Domain A: resized Unsplash foliage backdrop
    pA = C.bg_image_path("A")
    if force or not os.path.isfile(pA):
        src = os.path.join(C.SRC_MASK_DIR, "maddy-weiss-qqtOGC8RdAo-unsplash.jpg")
        C.guard_readonly(src)
        Image.open(src).convert("RGB").resize((W, H), Image.LANCZOS).save(pA, quality=95)
    meta["A"] = dict(
        kind="photo",
        source_file="maddy-weiss-qqtOGC8RdAo-unsplash.jpg",
        license="Unsplash License (M. Weiss, qqtOGC8RdAo)",
        transform="resize(900x1200, LANCZOS)",
        file_sha256=C.sha256_file(pA),
    )

    # Domain B: non-semantic geometric/photometric shift of Domain A
    pB = C.bg_image_path("B")
    if force or not os.path.isfile(pB):
        src = os.path.join(C.SRC_MASK_DIR, "maddy-weiss-qqtOGC8RdAo-unsplash.jpg")
        pa = C.VARIANTS["B"]["params"]
        img = Image.open(src).convert("RGB").rotate(pa["rotate"], expand=True)
        w, h = img.size
        small = (max(4, w // pa["downscale"]), max(4, h // pa["downscale"]))
        img = img.resize(small, Image.BILINEAR).resize((W, H), Image.BICUBIC)
        img = _rgb_preserve_hue_shift(img, pa["hue_shift"], pa["sat"], pa["bright"], pa["gamma"])
        if pa["blur"] > 0:
            img = img.filter(ImageFilter.GaussianBlur(pa["blur"]))
        rng = np.random.default_rng(pa["seed"])
        arr = np.asarray(img, dtype=np.float32) + rng.normal(0, pa["grain"], (H, W, 3))
        Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").save(pB, quality=95)
    meta["B"] = dict(
        kind="non_semantic_photo_texture",
        source_file="maddy-weiss-qqtOGC8RdAo-unsplash.jpg",
        license="Unsplash License (derived texture)",
        params=C.VARIANTS["B"]["params"],
        file_sha256=C.sha256_file(pB),
    )

    # Domain C: deterministic procedural dry-soil texture
    pC = C.bg_image_path("C")
    if force or not os.path.isfile(pC):
        pa = C.VARIANTS["C"]["params"]
        rng = np.random.default_rng(C.VARIANTS["C"]["seed"])
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        field = np.zeros((H, W), np.float32)
        for scale, amp in (
            (pa["coarse_scale"], pa["coarse_amp"]),
            (pa["mid_scale"], pa["mid_amp"]),
            (pa["fine_scale"], pa["fine_amp"]),
        ):
            gh, gw = max(2, int(H / scale)), max(2, int(W / scale))
            g = rng.random((gh, gw)).astype(np.float32)
            up = np.asarray(
                Image.fromarray((g * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC),
                dtype=np.float32,
            ) / 255.0
            field += amp * (up - 0.5)
        cx, cy = W / 2, H / 2
        rr = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
        field -= pa["vignette"] * np.clip(rr - 0.55, 0, 1.2)
        base = np.array(pa["base_rgb"], dtype=np.float32)
        arr = base[None, None, :] + field[:, :, None] + rng.normal(0, pa["grain"] / 255.0, (H, W, 3))
        Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), "RGB").save(pC, quality=95)
    meta["C"] = dict(
        kind="procedural_texture",
        recipe=C.VARIANTS["C"]["recipe"],
        params=C.VARIANTS["C"]["params"],
        note="Deterministic procedural texture; license-free.",
        file_sha256=C.sha256_file(pC),
    )

    meta["S"] = dict(kind="source_original", note="Original studio white-background photographs.")
    with open(os.path.join(C.BG_DIR, "backgrounds_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    _log("[backgrounds] Ready: " + ", ".join(f"{k}({v['kind']})" for k, v in meta.items()))
    return meta


def build_masks(limit=0, force=False, session_name="u2net"):
    """Compute and cache U2-Net leaf alpha masks once for reuse across all variants."""
    from rembg import new_session, remove
    from scipy.ndimage import binary_fill_holes

    os.makedirs(C.MASK_DIR, exist_ok=True)
    files = sorted(f for f in os.listdir(C.SRC_IMAGES) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if limit:
        files = files[:limit]
    todo = [
        f for f in files
        if force or not os.path.isfile(os.path.join(C.MASK_DIR, os.path.splitext(f)[0] + ".png"))
    ]
    _log(f"[masks] Total={len(files)}, pending={len(todo)}, cached={len(files) - len(todo)}")
    if not todo:
        return

    sess = new_session(session_name)
    qc, t0 = {}, time.time()
    for i, f in enumerate(todo, 1):
        stem = os.path.splitext(f)[0]
        src = np.array(Image.open(os.path.join(C.SRC_IMAGES, f)).convert("RGB"))
        al = np.array(Image.fromarray(remove(src, session=sess), "RGBA"))[:, :, 3]
        fg = al > 127
        holes = binary_fill_holes(fg) & ~fg
        leaf = max(1, int(fg.sum()))
        qc[stem] = dict(
            interior_hole_rate=round(float(holes.sum()) / leaf, 6),
            soft_edge_rate=round(float(((al > 0) & (al < 250)).mean()), 6),
            leaf_frac=round(leaf / al.size, 5),
        )
        Image.fromarray(al, "L").save(os.path.join(C.MASK_DIR, stem + ".png"), optimize=True)
        if i % 100 == 0 or i == len(todo):
            el = time.time() - t0
            eta = el / i * (len(todo) - i) / 60
            _log(f"  {i}/{len(todo)}  elapsed={el / 60:.1f} min  ETA={eta:.1f} min")

    qp = os.path.join(C.CACHE_DIR, "mask_qc.json")
    old = json.load(open(qp, encoding="utf-8")) if os.path.isfile(qp) else {}
    old.update(qc)
    with open(qp, "w", encoding="utf-8") as f:
        json.dump(old, f, ensure_ascii=False, indent=1)
    hr = np.array([v["interior_hole_rate"] for v in old.values()])
    _log(f"[masks] Done ({len(old)} total); hole_rate mean={hr.mean() * 100:.4f}%, max={hr.max() * 100:.4f}%")


def paper_split_lists():
    """Read canonical train/valid/test image lists from the reference Domain A split."""
    out = {}
    for sp in C.SPLITS:
        d = os.path.join(C.PAPER_DATASET, sp, "images")
        C.guard_readonly(d)
        out[sp] = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    return out


def _write_data_yaml(bg, ddir):
    p = C.guard_write(os.path.join(ddir, f"data_bg{bg}.yaml"))
    txt = (
        f"# Auto-generated dataset config for Domain {bg}\n"
        f"path: {ddir}\n"
        f"train: train/images\nval: valid/images\ntest: test/images\n"
        f"nc: {len(C.CLASS_NAMES)}\n"
        f"names: {C.CLASS_NAMES}\n"
    )
    with open(p, "w", encoding="utf-8") as f:
        f.write(txt)
    return p


def build_variant(bg, splits, force=False):
    """Assemble images, labels, and YAML config for a single background domain."""
    assert bg in C.VARIANTS, f"Unknown variant: {bg}"
    ddir = C.guard_write(C.dataset_dir(bg))
    kind = C.VARIANTS[bg]["kind"]
    bgimg = Image.open(C.bg_image_path(bg)).convert("RGB") if bg in ("B", "C") else None
    prov = {"variant": bg, "kind": kind, "desc": C.VARIANTS[bg]["desc"], "splits": {}}

    for sp in C.SPLITS:
        idir = C.guard_write(os.path.join(ddir, sp, "images"))
        ldir = C.guard_write(os.path.join(ddir, sp, "labels"))
        os.makedirs(idir, exist_ok=True)
        os.makedirs(ldir, exist_ok=True)
        n = 0
        for f in splits[sp]:
            stem = os.path.splitext(f)[0]
            dst = os.path.join(idir, f)
            lsrc = os.path.join(C.PAPER_DATASET, sp, "labels", stem + ".txt")
            ldst = os.path.join(ldir, stem + ".txt")
            if force or not os.path.isfile(dst):
                if kind == "paper_copy":
                    shutil.copy2(os.path.join(C.PAPER_DATASET, sp, "images", f), dst)
                elif kind == "source":
                    shutil.copy2(os.path.join(C.SRC_IMAGES, f), dst)
                else:
                    al = np.asarray(Image.open(os.path.join(C.MASK_DIR, stem + ".png")), dtype=np.uint8)
                    fg_src = np.array(Image.open(os.path.join(C.SRC_IMAGES, f)).convert("RGB"))
                    if al.shape != fg_src.shape[:2]:
                        al = np.asarray(
                            Image.fromarray(al).resize((fg_src.shape[1], fg_src.shape[0]), Image.LANCZOS),
                            dtype=np.uint8,
                        )
                    rgba = Image.fromarray(np.dstack([fg_src, al]), "RGBA")
                    canvas = bgimg.copy()
                    canvas.paste(rgba, (0, 0), rgba)
                    canvas.save(dst, quality=95)
            if not os.path.isfile(ldst):
                shutil.copy2(lsrc, ldst)
            n += 1
        prov["splits"][sp] = n
        _log(f"  [{bg}] {sp}: {n} images")

    prov["data_yaml"] = _write_data_yaml(bg, ddir)
    with open(os.path.join(ddir, "provenance.json"), "w", encoding="utf-8") as f:
        json.dump(prov, f, ensure_ascii=False, indent=1)
    return prov


def build_mixed(force=False):
    """Build pooled Multi-ABC training set (train=A+B+C via hardlinks; val/test=A)."""
    ddir = C.guard_write(C.dataset_dir("ABC"))
    for sp in C.SPLITS:
        idir = C.guard_write(os.path.join(ddir, sp, "images"))
        ldir = C.guard_write(os.path.join(ddir, sp, "labels"))
        os.makedirs(idir, exist_ok=True)
        os.makedirs(ldir, exist_ok=True)
        srcs = C.MIX_SOURCES if sp == "train" else ["A"]
        n = 0
        for s in srcs:
            sdir = C.dataset_dir(s)
            for f in sorted(os.listdir(os.path.join(sdir, sp, "images"))):
                stem = os.path.splitext(f)[0]
                dst = os.path.join(idir, f"{s}__{f}")
                lst = os.path.join(ldir, f"{s}__{stem}.txt")
                if force or not os.path.isfile(dst):
                    src = os.path.join(sdir, sp, "images", f)
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)
                if not os.path.isfile(lst):
                    shutil.copy2(os.path.join(sdir, sp, "labels", stem + ".txt"), lst)
                n += 1
        _log(f"  [ABC] {sp}: {n} images")

    y = _write_data_yaml("ABC", ddir)
    with open(os.path.join(ddir, "provenance.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "variant": "ABC",
                "kind": "mixed",
                "desc": f"Pooled training set ({C.MIX_SOURCES}); val/test from Domain A.",
                "train_sources": C.MIX_SOURCES,
                "data_yaml": y,
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
    return y


def main():
    ap = argparse.ArgumentParser(description="Build cross-background dataset variants.")
    ap.add_argument("--step", default="all", choices=["all", "backgrounds", "masks", "variants"])
    ap.add_argument("--variants", default="A,B,C,S")
    ap.add_argument("--limit", type=int, default=0, help="Process at most N images per split (debug)")
    ap.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    a = ap.parse_args()

    C.ensure_dirs()
    t0 = time.time()

    if a.step in ("all", "backgrounds"):
        build_backgrounds(force=a.force)
    if a.step in ("all", "masks"):
        build_masks(limit=a.limit, force=a.force)
    if a.step in ("all", "variants"):
        splits = paper_split_lists()
        if a.limit:
            splits = {k: v[:a.limit] for k, v in splits.items()}
        _log("[splits] " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
        want = [v.strip() for v in a.variants.split(",") if v.strip()]
        for v in want:
            if v == "ABC":
                continue
            if v not in C.VARIANTS:
                _log(f"  [skip] Unknown variant: {v}")
                continue
            _log(f"[build] Variant {v}: {C.VARIANTS[v]['desc']}")
            build_variant(v, splits, force=a.force)
        if "ABC" in want:
            _log("[build] Variant ABC: pooled A+B+C training set")
            build_mixed(force=a.force)

    _log(f"\nDone in {(time.time() - t0) / 60:.1f} min. Datasets root: {C.DATA_DIR}")


if __name__ == "__main__":
    main()
