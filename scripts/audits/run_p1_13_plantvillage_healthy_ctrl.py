#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""PlantVillage Grape___healthy (n=423) acquisition-domain confounding control.

Evaluates disease-free PlantVillage grapevine leaves under the frozen Multi-ABC
seed-0 dual-gate thresholds (tau_0.05) and cached ID statistics from
``run_p1_2_9_plantvillage_ood.py``.
"""
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.block import SPPF

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
import run_p1_2_9_plantvillage_ood as pvmod

OUT_DIR = Path(os.environ.get("AUDITS_OUT_DIR", str(REPO_ROOT / "work_audits")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "p1_13_plantvillage_healthy_ctrl.json"
PV_HEALTHY_DIR = pvmod.PV_ROOT / "Grape___healthy"


def main():
    t0 = time.time()
    print("=== P1-13: PlantVillage Grape___healthy Background-Confounding Control ===", flush=True)
    if not PV_HEALTHY_DIR.is_dir():
        print(f"[SKIP] Missing {PV_HEALTHY_DIR}")
        sys.exit(1)

    z = np.load(pvmod.ID_CACHE_NPZ)
    D_id = {}
    for split_k in ("ABC_train", "ABC_valid", "ABC_test", "A_valid", "A_test"):
        D_id[split_k] = {
            field: z[f"{split_k}__{field}"]
            for field in ("gt", "max_conf", "neg_entropy", "neg_energy", "pred_cls", "feat")
        }

    mu_g, P_g = pvmod.fit_global_maha(D_id["ABC_train"]["feat"], lam=0.1)
    mus_c, P_c = pvmod.fit_class_maha(D_id["ABC_train"]["feat"], D_id["ABC_train"]["gt"], lam=0.1)
    for k in D_id:
        D_id[k]["neg_maha"] = pvmod.score_global_maha(D_id[k]["feat"], mu_g, P_g)
        D_id[k]["neg_maha_cls"] = pvmod.score_class_maha(D_id[k]["feat"], mus_c, P_c)

    thrs_abc = {sc: float(np.quantile(D_id["ABC_valid"][sc], 0.05)) for sc in pvmod.ALL_SCORES}
    thrs_a = {sc: float(np.quantile(D_id["A_valid"][sc], 0.05)) for sc in pvmod.ALL_SCORES}

    y = YOLO(str(pvmod.CKPT_ABC))
    for m in y.model.model.modules():
        if type(m).__name__ == "SPPF" and getattr(m, "eca", None) is not None:
            m.forward = types.MethodType(pvmod.sppf_eca_aware, m)
    model = y.model.eval().cuda()

    d_healthy = pvmod.extract_folder(model, PV_HEALTHY_DIR, "Grape___healthy", batch_size=16)
    d_healthy["neg_maha"] = pvmod.score_global_maha(d_healthy["feat"], mu_g, P_g)
    d_healthy["neg_maha_cls"] = pvmod.score_class_maha(d_healthy["feat"], mus_c, P_c)

    r_abc = pvmod.eval_ood_split(d_healthy, D_id["ABC_valid"], D_id["ABC_test"], thrs_abc)
    r_a = pvmod.eval_ood_split(d_healthy, D_id["A_valid"], D_id["A_test"], thrs_a)

    sm = r_abc["scores"]["neg_maha"]
    sc = r_abc["scores"]["max_conf"]
    print(
        f"\n  [Grape___healthy (n={r_abc['n_images']})] "
        f"S_maha: rej={sm['reject_rate_pct']:.2f}% {sm['reject_rate_ci95_pct']} AUC={sm['auroc_vs_id_test']:.4f} med={sm['score_median']:.1f} | "
        f"S_conf: rej={sc['reject_rate_pct']:.2f}% {sc['reject_rate_ci95_pct']} AUC={sc['auroc_vs_id_test']:.4f} med={sc['score_median']:.4f}",
        flush=True,
    )
    print(f"  Pred dist (all):    {r_abc['misclassified_stage_dist_all']}", flush=True)
    print(f"  Pred dist (leaked): {r_abc['misclassified_stage_dist_gate2_accepted_leaked']}", flush=True)

    out = {
        "experiment": "P1-13_plantvillage_grape_healthy_background_confounding_ctrl",
        "protocol": {
            "checkpoint": str(pvmod.CKPT_ABC),
            "folder": str(PV_HEALTHY_DIR),
            "id_cache": str(pvmod.ID_CACHE_NPZ),
            "thresholds_ABC_valid": {k: round(v, 4) for k, v in thrs_abc.items()},
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "multiabc_id_ABC_regime": r_abc,
        "multiabc_id_A_slice_regime": r_a,
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved {OUT_JSON} in {out['protocol']['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
