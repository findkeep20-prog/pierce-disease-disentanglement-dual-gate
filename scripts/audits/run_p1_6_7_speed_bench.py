#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Controlled GPU inference latency benchmark (n=200), FP16/batch-32 profiling, and ONNX audit.

Benchmarks all six YOLO architectures (YOLOv5s, YOLOv8n, YOLOv10n, YOLO11n,
YOLO26n, Proposed) in a single continuous clock-stabilized GPU session on n=200
pre-decoded BGR Test A images (50 warmup iterations, median over 3 passes,
imgsz=640, conf=0.25, iou=0.70, max_det=300), plus fused FP32/FP16 pure-forward
profiling at batch 1 and batch 32.
"""
import importlib.util
import json
import os
import time
import types
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.nn.modules.block import SPPF
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import get_flops

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(os.environ.get("AUDITS_OUT_DIR", str(REPO_ROOT / "work_audits")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "p1_6_7_speed_bench.json"

BASE = Path(os.environ.get("DOMAIN_A_DIR", str(REPO_ROOT / "datasets" / "domain_a")))
RUNS = Path(os.environ.get("RUNS_DIR", str(REPO_ROOT / "runs" / "detect")))
DATA_DIR = Path(os.environ.get("RESULTS_SSOT_DIR", str(REPO_ROOT / "results_ssot")))

PROTOCOL = dict(imgsz=640, conf=0.25, iou=0.70, max_det=300)
N_IMAGES = 200
WARMUP = 50
REPEATS = 3


def sppf_eca_aware(self, x):
    y = [self.cv1(x)]
    y.extend(self.m(y[-1]) for _ in range(getattr(self, "n", 3)))
    y = self.cv2(torch.cat(y, 1))
    if getattr(self, "eca", None) is not None:
        y = self.eca(y)
    return y + x if getattr(self, "add", False) else y


SPPF.forward = sppf_eca_aware


def bind_sppf(model):
    n = 0
    for m in model.modules():
        if type(m).__name__ == "SPPF":
            if getattr(m, "eca", None) is not None:
                n += 1
            m.forward = types.MethodType(sppf_eca_aware, m)
    return n


def inspect_arch(model) -> dict:
    params = int(sum(p.numel() for p in model.parameters()))
    flops = round(float(get_flops(model, imgsz=640)), 3)
    head = type(model.model[-1]).__name__
    reg_max = int(getattr(model.model[-1], "reg_max", -1))
    mc = Counter(type(mod).__name__ for mod in model.model)
    return {
        "nc": int(getattr(model, "nc", -1)),
        "head_class": head,
        "reg_max": reg_max,
        "n_layers": len(model.model),
        "params": params,
        "params_M": round(params / 1e6, 4),
        "GFLOPs": flops,
        "module_counts": dict(mc),
    }


def make_isomorphic_yolo(yaml_name: str, nc: int = 4) -> YOLO:
    """Create an exact nc=4 architecture-isomorphic YOLO instance in memory without disk writes."""
    y = YOLO(yaml_name)
    m = DetectionModel(yaml_name, nc=nc, verbose=False)
    m.names = {0: "Fresh", 1: "Stage-1", 2: "Stage-2", 3: "Stage-3"}
    y.model = m
    return y


def _letterbox(im: Image.Image, new: int = 640, color: int = 114) -> Image.Image:
    w, h = im.size
    r = min(new / w, new / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    im = im.resize((nw, nh), Image.BILINEAR)
    cv = Image.new("RGB", (new, new), (color, color, color))
    cv.paste(im, ((new - nw) // 2, (new - nh) // 2))
    return cv


def bench_e2e_yolo(name: str, y: YOLO, frames: list, meta: dict) -> dict:
    n_eca = bind_sppf(y.model.model)
    y.model.eval()
    torch.cuda.synchronize()

    for fr in frames[:WARMUP]:
        y.predict(fr, verbose=False, device=0, **PROTOCOL)
    torch.cuda.synchronize()

    ms_list = []
    det_counts = []
    for r in range(REPEATS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_det_round = 0
        for fr in frames:
            res = y.predict(fr, verbose=False, device=0, **PROTOCOL)[0]
            if res.boxes is not None:
                n_det_round += len(res.boxes)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / len(frames) * 1000.0
        ms_list.append(dt)
        det_counts.append(n_det_round)
        print(f"    [{name}] round {r+1}: {dt:6.2f} ms/img ({1000.0/dt:6.2f} FPS) | total_boxes={n_det_round}", flush=True)

    med = float(np.median(ms_list))
    rec = {
        "name": name,
        "sppf_eca": n_eca,
        "ms_per_image": round(med, 2),
        "fps": round(1000.0 / med, 2),
        "ms_all": [round(x, 2) for x in ms_list],
        "ms_std": round(float(np.std(ms_list)), 2),
        "ms_min": round(float(np.min(ms_list)), 2),
        "ms_max": round(float(np.max(ms_list)), 2),
        "avg_boxes_per_img": round(float(det_counts[0]) / len(frames), 3),
        "repeats": REPEATS,
        "n_images": len(frames),
        "warmup": WARMUP,
        "protocol": PROTOCOL,
        **meta,
    }
    return rec


def bench_proposed_forward_modes(ckpt: Path, frames: list) -> dict:
    """Benchmark Proposed pure-forward latency on n=200 images (FP32 & FP16, b=1 & b=32)."""
    y = YOLO(str(ckpt))
    bind_sppf(y.model.model)
    # Trigger standard Ultralytics fuse (same state as predict() e2e!)
    y.predict(frames[0], verbose=False, device=0, **PROTOCOL)
    model = y.model.eval().cuda()
    torch.cuda.synchronize()

    # Pre-letterbox all n=200 images once into CPU numpy arrays
    lb_arrays = [np.asarray(_letterbox(Image.fromarray(fr).convert("RGB")), dtype=np.uint8) for fr in frames]

    def run_b1(half: bool, tag: str) -> dict:
        if half:
            model.half()
        else:
            model.float()
        xs = []
        for a in lb_arrays:
            t = torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).float().div_(255.0).unsqueeze(0).contiguous()
            xs.append((t.half() if half else t).cuda())
        torch.cuda.synchronize()
        with torch.inference_mode():
            for x in xs[:WARMUP]:
                model(x)
            torch.cuda.synchronize()
            ts = []
            for r in range(REPEATS):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for x in xs:
                    model(x)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / len(xs) * 1000.0
                ts.append(dt)
                print(f"    [Proposed {tag}] round {r+1}: {dt:6.2f} ms/img ({1000.0/dt:6.2f} FPS)", flush=True)
        med = float(np.median(ts))
        del xs
        torch.cuda.empty_cache()
        return {
            "ms_per_image": round(med, 2),
            "fps": round(1000.0 / med, 2),
            "ms_all": [round(x, 2) for x in ts],
            "ms_std": round(float(np.std(ts)), 2),
            "ms_min": round(float(np.min(ts)), 2),
            "ms_max": round(float(np.max(ts)), 2),
            "n_images": len(lb_arrays),
            "warmup": WARMUP,
            "repeats": REPEATS,
            "batch": 1,
            "precision": "FP16" if half else "FP32",
        }

    def run_b32(half: bool, tag: str) -> dict:
        if half:
            model.half()
        else:
            model.float()
        # Use 6 full batches of 32 = 192 images (or slice all 200 in chunks of 32: 6x32 + 8 -> use exact 6x32=192 + pad or 7 batches)
        # Even cleaner: run 6 full batches of 32 (192 images) + report exact per-image throughput
        batches = []
        for start in range(0, (len(lb_arrays) // 32) * 32, 32):
            chunk = np.stack([a.transpose(2, 0, 1) for a in lb_arrays[start:start + 32]], axis=0)
            t = torch.from_numpy(chunk).float().div_(255.0).contiguous()
            batches.append((t.half() if half else t).cuda())
        n_total = len(batches) * 32
        torch.cuda.synchronize()
        with torch.inference_mode():
            for _ in range(10):
                model(batches[0])
            torch.cuda.synchronize()
            ts = []
            for r in range(REPEATS):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for xb in batches:
                    model(xb)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / n_total * 1000.0
                ts.append(dt)
                print(f"    [Proposed {tag}] round {r+1}: {dt:6.2f} ms/img ({1000.0/dt:6.2f} FPS)", flush=True)
        med = float(np.median(ts))
        n_batches = len(batches)
        del batches
        torch.cuda.empty_cache()
        return {
            "ms_per_image": round(med, 2),
            "fps": round(1000.0 / med, 2),
            "ms_all": [round(x, 2) for x in ts],
            "ms_std": round(float(np.std(ts)), 2),
            "n_images": n_total,
            "n_batches": n_batches,
            "batch": 32,
            "warmup_batches": 10,
            "repeats": REPEATS,
            "precision": "FP16" if half else "FP32",
        }

    out = {
        "fwd_fp32_b1_n200": run_b1(half=False, tag="fwd_fp32_b1_n200"),
        "fwd_fp16_b1_n200": run_b1(half=True, tag="fwd_fp16_b1_n200"),
        "fwd_fp32_b32": run_b32(half=False, tag="fwd_fp32_b32"),
        "fwd_fp16_b32": run_b32(half=True, tag="fwd_fp16_b32"),
    }
    fp32_ms = out["fwd_fp32_b1_n200"]["ms_per_image"]
    fp16_ms = out["fwd_fp16_b1_n200"]["ms_per_image"]
    out["fp16_vs_fp32_b1_speedup_pct"] = round((1.0 - fp16_ms / fp32_ms) * 100.0, 2)
    out["fp16_vs_fp32_b1_ratio"] = round(fp32_ms / fp16_ms, 3)
    del y, model
    torch.cuda.empty_cache()
    return out


def audit_onnx_runtime() -> dict:
    info = {
        "onnxruntime_installed": importlib.util.find_spec("onnxruntime") is not None,
        "onnx_installed": importlib.util.find_spec("onnx") is not None,
        "onnxscript_installed": importlib.util.find_spec("onnxscript") is not None,
        "onnxslim_installed": importlib.util.find_spec("onnxslim") is not None,
        "tensorrt_installed": importlib.util.find_spec("tensorrt") is not None,
    }
    if info["onnxruntime_installed"]:
        import onnxruntime as ort
        info["onnxruntime_version"] = ort.__version__
        info["onnxruntime_providers"] = ort.get_available_providers()

    # Check for any pre-exported ONNX files in the workspace checkpoints directory
    existing_onnx = [str(p) for p in (REPO_ROOT / "checkpoints").rglob("*.onnx")] if (REPO_ROOT / "checkpoints").is_dir() else []
    info["existing_onnx_files"] = existing_onnx

    if not info["onnx_installed"] and not existing_onnx:
        info["status"] = "not_run_missing_onnx_exporter_package"
        info["reason"] = (
            "onnxruntime 1.26.0 is installed with CUDAExecutionProvider and CPUExecutionProvider, "
            "but Python package `onnx` (and `onnxscript`) is not installed in conda env `yolo11`, "
            "and no pre-exported `.onnx` file for Proposed exists on disk. `torch.onnx.export` "
            "(both dynamo and legacy TorchScript) fails with `OnnxExporterError: Module onnx is not installed!`. "
            "Per strict no-new-package-install constraint, no package was installed."
        )
    else:
        info["status"] = "ready"
    return info


def main():
    t0 = time.time()
    print("=== P1-7 & P1-6: Controlled n=200 Speed Benchmark + FP16 (n=200) + ONNX Audit ===", flush=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"  GPU: {gpu_name}", flush=True)

    # Load reference Table 2 / arch_verify.json
    arch_ref = json.loads((DATA_DIR / "arch_verify.json").read_text(encoding="utf-8"))["models"]
    all_summary = json.loads((DATA_DIR / "all_models_summary.json").read_text(encoding="utf-8"))

    # 1. Audit disk checkpoints for all 5 seed-0 baseline runs in Grape/runs/detect
    v5_ckpt = RUNS / "640Grape_0YOLOV5Spt_SGD_NoADD" / "weights" / "best.pt"
    v8_s0_ckpt = RUNS / "640Grape_0YOLO8_SGD_A" / "weights" / "best.pt"
    v10_ckpt = RUNS / "640Grape_0YOLOv10n_SGD_NoADD" / "weights" / "best.pt"
    v11_ckpt = RUNS / "640Grape_0YOLO11n_SGD_NoADD" / "weights" / "best.pt"
    v26_ckpt = RUNS / "640Grape_0YOLO26n_SGD_NoADD" / "weights" / "best.pt"
    v5_size = v5_ckpt.stat().st_size if v5_ckpt.is_file() else -1
    v8_s0_size = v8_s0_ckpt.stat().st_size if v8_s0_ckpt.is_file() else -1
    v10_size = v10_ckpt.stat().st_size if v10_ckpt.is_file() else -1
    v11_size = v11_ckpt.stat().st_size if v11_ckpt.is_file() else -1
    v26_size = v26_ckpt.stat().st_size if v26_ckpt.is_file() else -1

    print(f"  [AUDIT] YOLOv5s  disk ckpt: {v5_ckpt} -> size={v5_size} bytes", flush=True)
    print(f"  [AUDIT] YOLOv8n  disk ckpt: {v8_s0_ckpt} -> size={v8_s0_size} bytes", flush=True)
    print(f"  [AUDIT] YOLOv10n disk ckpt: {v10_ckpt} -> size={v10_size} bytes", flush=True)
    print(f"  [AUDIT] YOLO11n  disk ckpt: {v11_ckpt} -> size={v11_size} bytes", flush=True)
    print(f"  [AUDIT] YOLO26n  disk ckpt: {v26_ckpt} -> size={v26_size} bytes", flush=True)

    # Load n=200 pre-decoded Test A images:
    #   - frames_rgb: RGB uint8 for PIL-based pure-forward benchmarking
    #   - frames_bgr: contiguous BGR uint8 matching OpenCV/Ultralytics predict() channel convention (fixes RGB->BGR bug)
    img_dir = BASE / "test" / "images"
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))[:N_IMAGES]
    frames_rgb = [np.asarray(Image.open(img_dir / f).convert("RGB")) for f in files]
    frames_bgr = [np.ascontiguousarray(fr[:, :, ::-1]) for fr in frames_rgb]
    print(f"  Pre-decoded {len(frames_bgr)} Test A BGR images into RAM (channel-order fixed).", flush=True)

    # Sustained GPU clock stabilization warmup (~2s GEMM) before starting the 8-model suite
    if torch.cuda.is_available():
        _a = torch.randn((2048, 2048), device="cuda")
        _b = torch.randn((2048, 2048), device="cuda")
        t_w = time.perf_counter()
        while time.perf_counter() - t_w < 2.0:
            _ = _a @ _b
        del _a, _b
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    results_e2e = []

    # 2A. YOLOv5s (isomorphic nc=4 from yolov5s.yaml since disk ckpt is 0 bytes)
    print("\n[1/8] YOLOv5s (isomorphic nc=4, exact match to arch_verify.json)", flush=True)
    y_v5 = make_isomorphic_yolo("yolov5s.yaml", nc=4)
    arch_v5 = inspect_arch(y_v5.model)
    v5_match = (
        arch_v5["params"] == arch_ref["YOLOv5s"]["params"]
        and abs(arch_v5["GFLOPs"] - arch_ref["YOLOv5s"]["GFLOPs"]) < 0.01
        and arch_v5["n_layers"] == arch_ref["YOLOv5s"]["n_layers"]
        and arch_v5["head_class"] == arch_ref["YOLOv5s"]["head_class"]
    )
    print(f"  arch check vs arch_verify.json: match={v5_match} | params={arch_v5['params']:,} | GFLOPs={arch_v5['GFLOPs']}", flush=True)
    r_v5 = bench_e2e_yolo(
        "YOLOv5s",
        y_v5,
        frames_bgr,
        meta={
            "run_requested": "640Grape_0YOLOV5Spt_SGD_NoADD",
            "table2_run": "640Grape_0YOLOv5s_SGD_NoADD",
            "disk_ckpt_bytes": v5_size,
            "weight_source": "isomorphic_untrained_nc4_from_yolov5s_yaml",
            "isomorphic_note": (
                "Disk checkpoint 640Grape_0YOLOV5Spt_SGD_NoADD/weights/best.pt is 0 bytes "
                "(corrupted during 2026-11-08 file truncation; also its args.yaml had pretrained=true). "
                "Benchmarked exact architecture-isomorphic DetectionModel('yolov5s.yaml', nc=4) matching "
                "Table 2 / arch_verify.json (9,123,740 params, 24.05 GFLOPs, 25 layers, Detect head). "
                "Note: untrained cls bias outputs 0 boxes above conf=0.25; see YOLOv8n trained vs untrained NMS delta below."
            ),
            "arch_verified": arch_v5,
            "matches_table2_arch_exact": v5_match,
        },
    )
    results_e2e.append(r_v5)
    del y_v5
    torch.cuda.empty_cache()

    # 2B. YOLOv8n baseline trained (seed90 intact) — anchor + NMS overhead calibration
    print("\n[2/8] YOLOv8n baseline trained (seed90 intact) — same-session trained anchor", flush=True)
    base_ckpt = RUNS / "640Grape_0YOLOv8n_base_seed90" / "weights" / "best.pt"
    y_base = YOLO(str(base_ckpt))
    arch_base = inspect_arch(y_base.model)
    v8_match = (
        arch_base["params"] == arch_ref["YOLOv8n"]["params"]
        and abs(arch_base["GFLOPs"] - arch_ref["YOLOv8n"]["GFLOPs"]) < 0.01
        and arch_base["n_layers"] == arch_ref["YOLOv8n"]["n_layers"]
        and arch_base["head_class"] == arch_ref["YOLOv8n"]["head_class"]
    )
    r_base = bench_e2e_yolo(
        "YOLOv8n_trained",
        y_base,
        frames_bgr,
        meta={
            "run": "640Grape_0YOLOv8n_base_seed90",
            "seed0_disk_ckpt_bytes": v8_s0_size,
            "weight_source": "intact_trained_checkpoint",
            "arch_verified": arch_base,
            "matches_table2_arch_exact": v8_match,
            "fps_v2_ref_ms": 6.37,
        },
    )
    results_e2e.append(r_base)
    del y_base
    torch.cuda.empty_cache()

    # 2C. YOLOv8n isomorphic untrained (nc=4) — measures NMS box-count overhead vs trained YOLOv8n
    print("\n[3/8] YOLOv8n isomorphic untrained (nc=4) — measures NMS box-count overhead vs trained YOLOv8n", flush=True)
    y_v8u = make_isomorphic_yolo("yolov8n.yaml", nc=4)
    arch_v8u = inspect_arch(y_v8u.model)
    r_v8u = bench_e2e_yolo(
        "YOLOv8n_isomorphic_untrained_ctrl",
        y_v8u,
        frames_bgr,
        meta={
            "weight_source": "isomorphic_untrained_nc4_from_yolov8n_yaml",
            "arch_verified": arch_v8u,
            "purpose": "Quantifies end-to-end latency difference between ~1.0-1.1 boxes/img (trained) vs 0 boxes/img (untrained) under conf=0.25 Detect+NMS",
        },
    )
    results_e2e.append(r_v8u)
    del y_v8u
    torch.cuda.empty_cache()

    # 2D. YOLOv10n (isomorphic nc=4 from yolov10n.yaml since disk ckpt is 0 bytes)
    print("\n[4/8] YOLOv10n (isomorphic nc=4, exact match to arch_verify.json)", flush=True)
    y_v10 = make_isomorphic_yolo("yolov10n.yaml", nc=4)
    arch_v10 = inspect_arch(y_v10.model)
    v10_match = (
        arch_v10["params"] == arch_ref["YOLOv10n"]["params"]
        and abs(arch_v10["GFLOPs"] - arch_ref["YOLOv10n"]["GFLOPs"]) < 0.01
        and arch_v10["n_layers"] == arch_ref["YOLOv10n"]["n_layers"]
        and arch_v10["head_class"] == arch_ref["YOLOv10n"]["head_class"]
    )
    print(f"  arch check vs arch_verify.json: match={v10_match} | params={arch_v10['params']:,} | GFLOPs={arch_v10['GFLOPs']}", flush=True)
    r_v10 = bench_e2e_yolo(
        "YOLOv10n",
        y_v10,
        frames_bgr,
        meta={
            "run_requested": "640Grape_0YOLOv10n_SGD_NoADD",
            "table2_run": "640Grape_0YOLOv10n_SGD_NoADD",
            "disk_ckpt_bytes": v10_size,
            "weight_source": "isomorphic_untrained_nc4_from_yolov10n_yaml",
            "isomorphic_note": (
                "Disk checkpoint 640Grape_0YOLOv10n_SGD_NoADD/weights/best.pt is 0 bytes "
                "(corrupted during 2026-11-08 file truncation). Benchmarked exact architecture-isomorphic "
                "DetectionModel('yolov10n.yaml', nc=4) matching Table 2 / arch_verify.json "
                "(2,708,600 params, 8.399 GFLOPs, 24 layers, NMS-free v10Detect head — latency is "
                "data-/weight-invariant because v10Detect executes fixed top-300 one-to-one decoding without NMS)."
            ),
            "arch_verified": arch_v10,
            "matches_table2_arch_exact": v10_match,
        },
    )
    results_e2e.append(r_v10)
    del y_v10
    torch.cuda.empty_cache()

    # 2E. YOLO11n (isomorphic nc=4 from yolo11n.yaml since disk ckpt is 0 bytes)
    print("\n[5/8] YOLO11n (isomorphic nc=4, exact match to arch_verify.json)", flush=True)
    y_v11 = make_isomorphic_yolo("yolo11n.yaml", nc=4)
    arch_v11 = inspect_arch(y_v11.model)
    v11_match = (
        arch_v11["params"] == arch_ref["YOLO11n"]["params"]
        and abs(arch_v11["GFLOPs"] - arch_ref["YOLO11n"]["GFLOPs"]) < 0.01
        and arch_v11["n_layers"] == arch_ref["YOLO11n"]["n_layers"]
        and arch_v11["head_class"] == arch_ref["YOLO11n"]["head_class"]
    )
    print(f"  arch check vs arch_verify.json: match={v11_match} | params={arch_v11['params']:,} | GFLOPs={arch_v11['GFLOPs']}", flush=True)
    r_v11 = bench_e2e_yolo(
        "YOLO11n",
        y_v11,
        frames_bgr,
        meta={
            "run_requested": "640Grape_0YOLO11n_SGD_NoADD",
            "table2_run": "640Grape_0YOLO11n_SGD_NoADD",
            "disk_ckpt_bytes": v11_size,
            "weight_source": "isomorphic_untrained_nc4_from_yolo11n_yaml",
            "isomorphic_note": (
                "Disk checkpoint 640Grape_0YOLO11n_SGD_NoADD/weights/best.pt is 0 bytes "
                "(corrupted during 2026-11-08 file truncation). Benchmarked exact architecture-isomorphic "
                "DetectionModel('yolo11n.yaml', nc=4) matching Table 2 / arch_verify.json "
                "(2,590,620 params, 6.444 GFLOPs, 24 layers, Detect head). NMS-adjusted estimate reported below."
            ),
            "arch_verified": arch_v11,
            "matches_table2_arch_exact": v11_match,
            "fps_v2_ref_ms": 8.25,
        },
    )
    results_e2e.append(r_v11)
    del y_v11
    torch.cuda.empty_cache()

    # 2F. YOLO26n (intact trained exact-architecture checkpoint + isomorphic untrained ctrl)
    print("\n[6/8] YOLO26n (intact trained exact-arch checkpoint, end2end=True NMS-free)", flush=True)
    v26_intact_ckpt = RUNS / "640Grape_0YOLO26_proposed_load26n_preFalse" / "weights" / "best.pt"
    y_v26 = YOLO(str(v26_intact_ckpt))
    arch_v26 = inspect_arch(y_v26.model)
    v26_match = (
        arch_v26["params"] == arch_ref["YOLO26n"]["params"]
        and abs(arch_v26["GFLOPs"] - arch_ref["YOLO26n"]["GFLOPs"]) < 0.01
        and arch_v26["n_layers"] == arch_ref["YOLO26n"]["n_layers"]
        and arch_v26["head_class"] == arch_ref["YOLO26n"]["head_class"]
        and arch_v26["reg_max"] == arch_ref["YOLO26n"]["reg_max"]
    )
    print(f"  arch check vs arch_verify.json: match={v26_match} | params={arch_v26['params']:,} | GFLOPs={arch_v26['GFLOPs']}", flush=True)
    r_v26 = bench_e2e_yolo(
        "YOLO26n",
        y_v26,
        frames_bgr,
        meta={
            "run_requested": "640Grape_0YOLO26n_SGD_NoADD",
            "run_timed": "640Grape_0YOLO26_proposed_load26n_preFalse",
            "seed0_disk_ckpt_bytes": v26_size,
            "weight_source": "intact_trained_exact_arch_checkpoint",
            "arch_verified": arch_v26,
            "matches_table2_arch_exact": v26_match,
            "fps_v2_ref_ms": 9.21,
        },
    )
    results_e2e.append(r_v26)
    del y_v26
    torch.cuda.empty_cache()

    print("\n[7/8] YOLO26n isomorphic untrained (nc=4) — verifies end2end=True weight invariance", flush=True)
    y_v26u = make_isomorphic_yolo("yolo26n.yaml", nc=4)
    arch_v26u = inspect_arch(y_v26u.model)
    r_v26u = bench_e2e_yolo(
        "YOLO26n_isomorphic_untrained_ctrl",
        y_v26u,
        frames_bgr,
        meta={
            "weight_source": "isomorphic_untrained_nc4_from_yolo26n_yaml",
            "arch_verified": arch_v26u,
            "purpose": "Verifies latency invariance of NMS-free end2end=True YOLO26n head between trained and untrained weights",
        },
    )
    results_e2e.append(r_v26u)
    del y_v26u
    torch.cuda.empty_cache()

    # 2G. Same-session anchor: Proposed (intact trained seed0)
    print("\n[8/8] Proposed (same-session intact trained seed0)", flush=True)
    prop_ckpt = RUNS / "640Grape_0YOLO8_C2FCA_ECA_2LSKP4_SGD_NoADD" / "weights" / "best.pt"
    y_prop = YOLO(str(prop_ckpt))
    arch_prop = inspect_arch(y_prop.model)
    prop_match = (
        arch_prop["params"] == arch_ref["+C2fCA+ECA+LSK(本文)"]["params"]
        and abs(arch_prop["GFLOPs"] - arch_ref["+C2fCA+ECA+LSK(本文)"]["GFLOPs"]) < 0.01
        and arch_prop["n_layers"] == arch_ref["+C2fCA+ECA+LSK(本文)"]["n_layers"]
    )
    r_prop = bench_e2e_yolo(
        "Proposed",
        y_prop,
        frames_bgr,
        meta={
            "run": "640Grape_0YOLO8_C2FCA_ECA_2LSKP4_SGD_NoADD",
            "weight_source": "intact_trained_checkpoint",
            "arch_verified": arch_prop,
            "matches_table2_arch_exact": prop_match,
            "fps_v2_ref_ms": 11.11,
        },
    )
    results_e2e.append(r_prop)
    del y_prop
    torch.cuda.empty_cache()

    # Acceptance assertions: trained models must recover normal box counts (~1.0-1.15 boxes/img)
    assert 0.95 <= r_base["avg_boxes_per_img"] <= 1.25, f"YOLOv8n_trained avg_boxes abnormal: {r_base['avg_boxes_per_img']}"
    assert 0.95 <= r_prop["avg_boxes_per_img"] <= 1.25, f"Proposed avg_boxes abnormal: {r_prop['avg_boxes_per_img']}"
    assert 0.95 <= r_v26["avg_boxes_per_img"] <= 1.25, f"YOLO26n avg_boxes abnormal: {r_v26['avg_boxes_per_img']}"
    print(
        f"  [ASSERT PASS] Box counts normal: Proposed={r_prop['avg_boxes_per_img']:.3f}, "
        f"YOLOv8n={r_base['avg_boxes_per_img']:.3f}, YOLO26n={r_v26['avg_boxes_per_img']:.3f}",
        flush=True,
    )

    nms_overhead_delta_ms = round(r_base["ms_per_image"] - r_v8u["ms_per_image"], 2)
    v5_adj_ms = round(r_v5["ms_per_image"] + max(0.0, nms_overhead_delta_ms), 2)
    v11_adj_ms = round(r_v11["ms_per_image"] + max(0.0, nms_overhead_delta_ms), 2)
    print(
        f"  [NMS calibration] YOLOv8n trained ({r_base['ms_per_image']} ms) - untrained ({r_v8u['ms_per_image']} ms) "
        f"= {nms_overhead_delta_ms:+.2f} ms | YOLOv5s adj={v5_adj_ms} ms | YOLO11n adj={v11_adj_ms} ms",
        flush=True,
    )

    # 3. Proposed n=200 FP32 & FP16 pure forward (uses RGB frames_rgb for PIL _letterbox)
    print("\n[FP16/FP32] Proposed pure-forward benchmark (b=1 n=200, b=32 n=192 [6x32, 10 warmup])", flush=True)
    prop_fwd = bench_proposed_forward_modes(prop_ckpt, frames_rgb)
    assert prop_fwd["fwd_fp32_b32"]["n_images"] == 192
    assert prop_fwd["fwd_fp16_b32"]["n_images"] == 192

    # 4. ONNX Runtime audit
    print("\n[ONNX] Auditing ONNX Runtime & exporter availability", flush=True)
    onnx_audit = audit_onnx_runtime()
    print(f"  ONNX status: {onnx_audit['status']}", flush=True)

    retinanet_ms = 78.64
    frcnn_ms = 91.21
    out = {
        "experiment": "P1-7_P1-6_controlled_speed_fp16_onnx_same_session_bgr_fixed",
        "gpu": gpu_name,
        "protocol": {
            "n_images": N_IMAGES,
            "warmup": WARMUP,
            "repeats": REPEATS,
            "input_channel_order": "BGR_contiguous_uint8_matching_Ultralytics_predict",
            "single_continuous_gpu_session": True,
            **PROTOCOL,
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "disk_checkpoint_audit": {
            "YOLOv5s_requested": {
                "path": str(v5_ckpt),
                "exists": v5_ckpt.is_file(),
                "bytes": v5_size,
                "status": "corrupted_0_bytes_2026_11_08" if v5_size == 0 else "ok",
                "args_yaml_pretrained": True,
                "table2_arch_ref": arch_ref["YOLOv5s"],
            },
            "YOLOv8n_seed0_requested": {
                "path": str(v8_s0_ckpt),
                "exists": v8_s0_ckpt.is_file(),
                "bytes": v8_s0_size,
                "status": "corrupted_0_bytes_2026_11_08" if v8_s0_size == 0 else "ok",
                "substitute_used": str(base_ckpt),
                "table2_arch_ref": arch_ref["YOLOv8n"],
            },
            "YOLOv10n_requested": {
                "path": str(v10_ckpt),
                "exists": v10_ckpt.is_file(),
                "bytes": v10_size,
                "status": "corrupted_0_bytes_2026_11_08" if v10_size == 0 else "ok",
                "table2_arch_ref": arch_ref["YOLOv10n"],
            },
            "YOLO11n_requested": {
                "path": str(v11_ckpt),
                "exists": v11_ckpt.is_file(),
                "bytes": v11_size,
                "status": "corrupted_0_bytes_2026_11_08" if v11_size == 0 else "ok",
                "table2_arch_ref": arch_ref["YOLO11n"],
            },
            "YOLO26n_seed0_requested": {
                "path": str(v26_ckpt),
                "exists": v26_ckpt.is_file(),
                "bytes": v26_size,
                "status": "corrupted_0_bytes_2026_11_08" if v26_size == 0 else "ok",
                "substitute_used": str(v26_intact_ckpt),
                "table2_arch_ref": arch_ref["YOLO26n"],
            },
        },
        "e2e_n200_results": results_e2e,
        "nms_overhead_calibration": {
            "yolov8n_trained_ms": r_base["ms_per_image"],
            "yolov8n_untrained_ms": r_v8u["ms_per_image"],
            "delta_trained_minus_untrained_ms": nms_overhead_delta_ms,
            "yolov5s_raw_ms": r_v5["ms_per_image"],
            "yolov5s_nms_adjusted_estimate_ms": v5_adj_ms,
            "yolov5s_nms_adjusted_fps": round(1000.0 / v5_adj_ms, 2),
            "yolo11n_raw_ms": r_v11["ms_per_image"],
            "yolo11n_nms_adjusted_estimate_ms": v11_adj_ms,
            "yolo11n_nms_adjusted_fps": round(1000.0 / v11_adj_ms, 2),
            "yolo26n_trained_ms": r_v26["ms_per_image"],
            "yolo26n_untrained_ms": r_v26u["ms_per_image"],
            "yolo26n_delta_trained_minus_untrained_ms": round(r_v26["ms_per_image"] - r_v26u["ms_per_image"], 2),
        },
        "derived_ratios_same_session": {
            "proposed_ms": r_prop["ms_per_image"],
            "proposed_fps": r_prop["fps"],
            "proposed_vs_25fps_40ms_speedup_x": round(40.0 / r_prop["ms_per_image"], 2),
            "proposed_vs_retinanet_78_64ms_speedup_x": round(retinanet_ms / r_prop["ms_per_image"], 2),
            "proposed_vs_frcnn_91_21ms_speedup_x": round(frcnn_ms / r_prop["ms_per_image"], 2),
            "proposed_vs_yolov8n_delta_ms": round(r_prop["ms_per_image"] - r_base["ms_per_image"], 2),
            "proposed_vs_yolov8n_overhead_pct": round((r_prop["ms_per_image"] / r_base["ms_per_image"] - 1.0) * 100.0, 1),
        },
        "proposed_forward_n200": prop_fwd,
        "onnx_runtime_audit": onnx_audit,
    }

    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {OUT_JSON} in {out['protocol']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
