# -*- coding: utf-8 -*-
"""Shared configuration, training protocol, and write-guard for cross-background experiments.

Domain variants (identical 4,000 leaves and labels; background is the sole variable):
  A   : Original Unsplash foliage backdrop (in-distribution baseline)
  B   : Non-semantic photometric/geometric transform of A (moderate shift)
  C   : Deterministic procedural dry-soil texture (strong shift, license-free)
  S   : Original studio white-background source images (extreme shift, real)
  ABC : Pooled A + B + C training set (8,400 train images)
"""
import hashlib
import os

# ------------------------------------------------------------------ Paths
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MODELS_DIR = os.path.join(REPO_ROOT, "models")

EXP_ROOT = os.environ.get("CROSSBG_EXP_ROOT", os.path.join(REPO_ROOT, "work_crossbg"))
SRC_ROOT = os.environ.get("CROSSBG_SRC_ROOT", os.path.join(REPO_ROOT, "raw_data", "domain_s"))
SRC_IMAGES = os.path.join(SRC_ROOT, "images")
SRC_LABELS = os.path.join(SRC_ROOT, "labels")
SRC_MASK_DIR = os.path.join(SRC_ROOT, "mask")
PAPER_DATASET = os.environ.get("CROSSBG_PAPER_DATASET", os.path.join(REPO_ROOT, "datasets", "domain_a"))

BG_DIR = os.path.join(EXP_ROOT, "backgrounds")
CACHE_DIR = os.path.join(EXP_ROOT, "cache")
MASK_DIR = os.path.join(CACHE_DIR, "masks")
DATA_DIR = os.path.join(EXP_ROOT, "datasets")
RUNS_DIR = os.path.join(EXP_ROOT, "runs")
RESULT_DIR = os.path.join(EXP_ROOT, "results")

YAML_BASE = os.path.join(MODELS_DIR, "crossbg_yolov8n_base.yaml")
YAML_PROPOSED = os.path.join(MODELS_DIR, "crossbg_proposed.yaml")

CLASS_NAMES = ["Fresh", "Stage-1", "Stage-2", "Stage-3"]
SPLITS = ["train", "valid", "test"]

# ------------------------------------------------------------------ Write guard
PROTECTED_ROOTS = [
    os.path.abspath(PAPER_DATASET),
    os.path.abspath(SRC_ROOT),
]
if os.environ.get("CROSSBG_PROTECTED_ROOTS"):
    PROTECTED_ROOTS.extend(
        os.path.abspath(p)
        for p in os.environ["CROSSBG_PROTECTED_ROOTS"].split(os.pathsep)
        if p.strip()
    )


def guard_write(path, what="output"):
    """Reject writes targeting read-only upstream directories."""
    p = os.path.abspath(path)
    for root in PROTECTED_ROOTS:
        if p == root or p.startswith(root + os.sep):
            raise RuntimeError(
                f"[write-guard] Refusing to write {what} under protected root:\n"
                f"  target: {p}\n  protected: {root}\n"
                f"All outputs must reside under EXP_ROOT: {EXP_ROOT}"
            )
    return p


def guard_readonly(path):
    """Verify that a required read-only input exists."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing required input: {path}")
    return path


def sha256_file(path, chunk=1 << 20):
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ensure_dirs():
    """Create experiment output directories after write-guard validation."""
    for d in (EXP_ROOT, BG_DIR, CACHE_DIR, MASK_DIR, DATA_DIR, RUNS_DIR, RESULT_DIR):
        guard_write(d)
        os.makedirs(d, exist_ok=True)


# ------------------------------------------------------------------ Domain variants
VARIANTS = {
    "A": dict(
        kind="paper_copy",
        desc="Domain A: Unsplash natural foliage backdrop (in-distribution baseline)",
    ),
    "B": dict(
        kind="photo_shift",
        src_photo="maddy-weiss-qqtOGC8RdAo-unsplash.jpg",
        params=dict(
            rotate=90, downscale=12, hue_shift=-28, sat=0.72, bright=1.18,
            gamma=0.92, blur=1.6, grain=6.0, seed=20261014,
        ),
        desc="Domain B: rotated, downsampled, and photometrically shifted foliage texture",
    ),
    "C": dict(
        kind="procedural",
        recipe="dry_soil",
        seed=20261015,
        params=dict(
            coarse_scale=48, mid_scale=13, fine_scale=3.5,
            base_rgb=(0.42, 0.30, 0.19), coarse_amp=0.42, mid_amp=0.22,
            fine_amp=0.10, grain=7.0, vignette=0.38,
        ),
        desc="Domain C: deterministic procedural dry-soil texture (strong domain shift)",
    ),
    "S": dict(
        kind="source",
        desc="Domain S: original studio white-background photographs (unseen real domain)",
    ),
}
TRAIN_VARIANTS = ["A", "B", "C", "ABC"]
MIX_SOURCES = ["A", "B", "C"]

# ------------------------------------------------------------------ Training & eval protocols
PAPER_PROTOCOL = dict(
    imgsz=640, batch=32, epochs=300,
    optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005,
    warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.1,
    cos_lr=False, patience=300, seed=0, deterministic=True,
    workers=0, amp=True, cache=False, rect=False, val=True, save_period=-1,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0,
    flipud=0.0, fliplr=0.5, bgr=0.0, mosaic=1.0, mixup=0.0,
    copy_paste=0.0, erasing=0.4, crop_fraction=1.0, close_mosaic=10,
    dropout=0.15, pretrained=False, overlap_mask=True, mask_ratio=4, nbs=64,
)

EVAL_PROTOCOL = dict(conf=0.001, iou=0.7, max_det=300, split="test", imgsz=640, batch=32)

ARCHS = {
    "base": dict(yaml=YAML_BASE, tag="YOLOv8n", params_expect=3011628),
    "proposed": dict(yaml=YAML_PROPOSED, tag="Proposed", params_expect=3089399),
}


def run_name(arch_key, train_bg):
    return f"{ARCHS[arch_key]['tag']}_train{train_bg}_seed0"


def dataset_dir(bg):
    return os.path.join(DATA_DIR, f"bg{bg}")


def bg_image_path(key):
    return os.path.join(BG_DIR, f"bg_{key}.jpg")
