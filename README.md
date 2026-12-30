# Controlled Background Disentanglement and Dual-Gate Selective Grading of Grapevine Pierce's Disease

<p align="center">
  <a href="#english"><b>English</b></a> &nbsp;|&nbsp; <a href="#中文说明"><b>中文说明</b></a>
</p>

Repository: `https://github.com/findkeep20-prog/pierce-disease-disentanglement-dual-gate`  
Zenodo Archive (Concept DOI, always resolves to latest release): `https://doi.org/10.5281/zenodo.25715475`

---

<a id="english"></a>
## English

Official code, custom PyTorch attention modules (`CoordAttention`, `C2fCA`, `ECA`, `SPPF_ECA`, `LSKBlock`, `LSK`), 4,000 author-generated whole-leaf YOLO bounding-box annotations, fixed 7:1:2 split manifests, evaluation/audit scripts, pretrained checkpoints, and numerical SSOT evaluation artifacts for the *Scientific Reports* manuscript:

> **Controlled background disentanglement and dual-gate selective grading of grapevine Pierce's disease using a lightweight attention detector**

### 1. Repository Structure

| Path | Description |
|---|---|
| `models/` | Self-contained 4-class YAML architectures (`crossbg_yolov8n_base.yaml` [3,011,628 params], `crossbg_v8n_ca.yaml` [3,037,100], `crossbg_v8n_ca_eca.yaml` [3,037,105, `SPPF_ECA` with `shortcut=False`], `crossbg_proposed.yaml` [3,089,399]) and custom PyTorch module implementations (`custom_modules.py`). |
| `annotations/` | 4,000 author-created whole-leaf YOLO `.txt` bounding-box labels (`train/` 2,800, `valid/` 400, `test/` 800) and canonical 7:1:2 `split_manifest.csv`. No raw images are included. |
| `scripts/training_eval/` | Controlled 2 × 2 cross-background synthesis (`crossbg_make_datasets.py`), unified training/evaluation/orchestration (`crossbg_config.py`, `crossbg_train.py`, `crossbg_eval.py`, `crossbg_run_all.py`, `run_base_abc.py`), multi-seed `+C2fCA+SPPF-ECA` retraining (`retrain_ca_eca_noadd.py`), dual-gate score extraction & evaluation (`reject_scores.py`, `reject_experiment.py`), and architecture fingerprinting (`crossbg_validate_arch.py`, `audit_arch.py`, `inspect_run.py`). |
| `scripts/audits/` | Reproducible zero-retrain audit scripts for all supplementary analyses: PlantVillage cross-disease OOD (`run_p1_2_9_plantvillage_ood.py`) & healthy-leaf control (`run_p1_13_plantvillage_healthy_ctrl.py`), 12-px U²-Net matting rim audit (`run_p1_3_matting_rim_audit.py`), unified *n* = 200 GPU latency & FP16/ONNX profiling (`run_p1_6_7_speed_bench.py`), class-agnostic NMS (`run_p1_8_agnostic_nms.py`), 4-baseline ECE & Bayesian ordinal calibration (`run_p1_10a_calibration_audit.py`), full Test A (*N* = 800) Grad-CAM/LayerCAM (`run_p1_10b_full_cam_audit.py`), foreground leaf-mask CAM audit (`run_p1_12_cam_fg_mask_audit.py`), and end-to-end prospective selective grading (`run_p1_11_e2e_prospective.py`). |
| `scripts/figures/` | Publication figure generation script (`make_figures_sr_v11.py`) reproducing all 7 figures (600 DPI RGB PNG, PDF, SVG) directly from `results_ssot/`. |
| `results_ssot/` | Complete single-source-of-truth JSON evaluation manifests (headed by `ssot_v12_active.json`, the authoritative v1.2 SSOT summary) and CAM arrays (`p0_3_lsk_p4_cam_arrays.npz`), including `crossbg/` (16 factorial evaluations) and `tier1_v12/` (9 supplementary audit JSONs backing Supplementary Tables S1–S9 and Fig. 3d). |
| `field_probes/` | Complete provenance records, photographer credits, licenses, and verbatim Wikimedia Commons URLs for the exploratory open-set vineyard probes (`ATTRIBUTION.md`, `manifest.json`; predictions archived in `results_ssot/field_detections.json`). No CC BY-SA images are redistributed. |
| `checkpoints/` | Pretrained `YOLOv8n-CA-ECA-LSK` seed-0 weights: `yolov8n_ca_eca_lsk_singleA_seed0.pt` (Single-A, 300 epochs) and `yolov8n_ca_eca_lsk_multiABC_seed0.pt` (Multi-ABC, 300 epochs). |

### 2. External Third-Party Datasets (Not Redistributed Here)

To respect upstream licenses and repository size limits, third-party photographs are not stored in this repository:

1. **PierceDisease V1 Raw Leaves (Domain S, CC BY 4.0):** 4,000 raw 900 × 1200 images (`Fresh`, `Stage-1`, `Stage-2`, `Stage-3`) from Mendeley Data: https://doi.org/10.17632/p4rsrrmyg8.1
2. **Domain A Foliage Backdrop (Unsplash License):** M. Weiss natural foliage photograph: https://unsplash.com/photos/qqtOGC8RdAo
3. **PlantVillage Grapevine Leaf Imagery (OOD & Healthy Control):** 3,639 cross-disease leaves (`Grape___Black_rot`, `Grape___Esca_(Black_Measles)`, `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)`) and 423 healthy controls (`Grape___healthy`): https://github.com/spMohanty/PlantVillage-Dataset
4. **Exploratory Vineyard Field Probes (Wikimedia Commons, CC BY 4.0 / CC BY-SA 3.0–4.0):** Verbatim URLs and attribution metadata are listed in [`field_probes/ATTRIBUTION.md`](field_probes/ATTRIBUTION.md).

### 3. Quick Start

```bash
# 1. Install dependencies (Python 3.12, PyTorch 2.11.0, Ultralytics 8.4.33)
pip install -r requirements.txt

# 2. Register custom attention modules in Ultralytics
# Copy CoordAttention, C2fCA, ECA, SPPF_ECA, LSKBlock, LSK from models/custom_modules.py
# into ultralytics/nn/modules/block.py, re-export C2fCA, SPPF_ECA, LSK in
# ultralytics/nn/modules/__init__.py, and add them to base_modules (plus C2fCA to
# repeat_modules) in ultralytics/nn/tasks.py::parse_model.

# 3. Verify architecture parameter parity (YOLOv8n: 3,011,628; Proposed: 3,089,399)
python -B scripts/training_eval/crossbg_validate_arch.py

# 4. Synthesize controlled cross-background domains (A, B, C, S, Multi-ABC)
python -B scripts/training_eval/crossbg_make_datasets.py --step all --variants A,B,C,S,ABC

# 5. Train & evaluate cross-background models
python -B scripts/training_eval/crossbg_train.py --arch proposed --train-bg ABC
python -B scripts/training_eval/crossbg_eval.py --weights checkpoints/yolov8n_ca_eca_lsk_multiABC_seed0.pt --tag Proposed_trainABC

# 6. Reproduce publication figures from results_ssot/
python -B scripts/figures/make_figures_sr_v11.py
```

### 4. Environment Variable Overrides

All scripts default to relative paths under the repository root and accept environment variables without editing source code:

| Variable | Default (relative to repo root) | Purpose |
|---|---|---|
| `CROSSBG_SRC_ROOT` / `DOMAIN_S_IMAGES_DIR` | `raw_data/domain_s` (`.../images`) | Downloaded PierceDisease V1 Domain S images & Domain A backdrop (`mask/`) |
| `CROSSBG_PAPER_DATASET` / `DOMAIN_A_DIR` | `datasets/domain_a` | Domain A split directory (`train/`, `valid/`, `test/`) |
| `CROSSBG_EXP_ROOT` | `work_crossbg` | Output root for generated backgrounds, U²-Net masks, datasets, and runs |
| `PLANTVILLAGE_DIR` | `raw_data/PlantVillage-Dataset/raw/color` | PlantVillage RGB class folders for OOD & healthy-control audits |
| `FIELD_IMAGES_DIR` | `raw_data/field_images` | Locally downloaded Wikimedia Commons field probes |
| `RESULTS_SSOT_DIR` | `results_ssot` | Input SSOT JSON/NPZ directory for figure & audit scripts |
| `AUDITS_OUT_DIR` / `FIG_OUT_DIR` | `work_audits` / `figures_out` | Output directories for audit JSONs and generated figures |

### 5. Release Notes

- **`v1.0.1` (2026-12-30):** Removed the superseded development-stage snapshot `results_ssot/ssot_facts.json` and added the authoritative `results_ssot/ssot_v12_active.json` summary synchronized with all finalized atomic evaluation JSONs. Archived under the same permanent Zenodo Concept DOI (`https://doi.org/10.5281/zenodo.25715475`).
- **`v1.0.0` (2026-12-28):** Initial public submission snapshot containing custom attention modules, 4,000 YOLO bounding-box annotations, training/audit/figure scripts, pretrained seed-0 checkpoints, and SSOT evaluation artifacts.

### 6. Licensing & Citation

- **Source Code:** MIT License (see [`LICENSE`](LICENSE)).
- **Author-Generated Annotations & Evaluation Artifacts (`annotations/`, `results_ssot/`):** CC BY 4.0.
- **Citation:** See [`CITATION.cff`](CITATION.cff).

---

<a id="中文说明"></a>
## 中文说明

本仓库为 *Scientific Reports* 投稿论文的官方开源代码、自定义 PyTorch 注意力模块（`CoordAttention`、`C2fCA`、`ECA`、`SPPF_ECA`、`LSKBlock`、`LSK`）、4,000 个作者自标全叶 YOLO 检测框标注、固定 7:1:2 划分清单、全量评测与补充审计脚本、预训练权重及单源真值（SSOT）评估数据：

> **Controlled background disentanglement and dual-gate selective grading of grapevine Pierce's disease using a lightweight attention detector**  
> （基于轻量级注意力检测器的葡萄皮尔斯病受控背景解耦与双门控选择性分级研究）

### 1. 仓库目录结构

| 目录 / 文件 | 内容说明 |
|---|---|
| `models/` | 4 个自包含 4 分类 YAML 架构配置（`crossbg_yolov8n_base.yaml` [3,011,628 参数]、`crossbg_v8n_ca.yaml` [3,037,100]、`crossbg_v8n_ca_eca.yaml` [3,037,105，显式关闭残差 `shortcut=False`]、`crossbg_proposed.yaml` [3,089,399]）以及自定义 PyTorch 模块源码 `custom_modules.py`。 |
| `annotations/` | 作者自标 4,000 个全叶 YOLO `.txt` 坐标框（`train/` 2,800、`valid/` 400、`test/` 800）与固定 7:1:2 划分清单 `split_manifest.csv`（不含任何第三方原始图像）。 |
| `scripts/training_eval/` | 受控 2 × 2 跨背景合成（`crossbg_make_datasets.py`）、统一训练/交叉评估/编排脚本（`crossbg_config.py`、`crossbg_train.py`、`crossbg_eval.py`、`crossbg_run_all.py`、`run_base_abc.py`）、无残差 `+C2fCA+SPPF-ECA` 多种子复训脚本（`retrain_ca_eca_noadd.py`）、双门控分数提取与评估（`reject_scores.py`、`reject_experiment.py`）以及权重结构指纹审计（`crossbg_validate_arch.py`、`audit_arch.py`、`inspect_run.py`）。 |
| `scripts/audits/` | 全部零重训补充实验与审计脚本：PlantVillage 跨病害 OOD 评测（`run_p1_2_9_plantvillage_ood.py`）与健康叶域混杂对照（`run_p1_13_plantvillage_healthy_ctrl.py`）、U²-Net 12 px 叶缘抠图残影分解（`run_p1_3_matting_rim_audit.py`）、统一 *n* = 200 GPU 时延与 FP16/ONNX 审计（`run_p1_6_7_speed_bench.py`）、类别无关 NMS 对比（`run_p1_8_agnostic_nms.py`）、四基线 ECE 与贝叶斯非对称序数校准（`run_p1_10a_calibration_audit.py`）、全量 Test A (*N* = 800) Grad-CAM/LayerCAM 跨尺度归因（`run_p1_10b_full_cam_audit.py`）、真实叶片前景掩膜 CAM 能量审计（`run_p1_12_cam_fg_mask_audit.py`）以及端到端前瞻式选择性分级验证（`run_p1_11_e2e_prospective.py`）。 |
| `scripts/figures/` | 论文全部 7 组 600 DPI 出版级图件复现脚本（`make_figures_sr_v11.py`，输出 PNG/PDF/SVG）。 |
| `results_ssot/` | 论文全部评估汇总 JSON（以最新权威单源真值总表 `ssot_v12_active.json` 为准）与 CAM 数组（`p0_3_lsk_p4_cam_arrays.npz`），包含 `crossbg/`（16 份跨背景矩阵 JSON）与 `tier1_v12/`（9 份补充审计 JSON，完整支撑补充材料表 S1–S9 与正文 Fig. 3d）。 |
| `field_probes/` | 开放集田间探针图像的完整来源、作者署名、许可证及 Wikimedia Commons 原始链接（`ATTRIBUTION.md`、`manifest.json`；检测输出存于 `results_ssot/field_detections.json`）。本仓严格不二次分发任何 CC BY-SA 原图。 |
| `checkpoints/` | `YOLOv8n-CA-ECA-LSK` 预训练权重：`yolov8n_ca_eca_lsk_singleA_seed0.pt`（单背景 Domain A，300 轮）与 `yolov8n_ca_eca_lsk_multiABC_seed0.pt`（多背景 Multi-ABC，300 轮）。 |

### 2. 外部第三方数据集获取（本仓不二次分发）

为严格遵守上游版权许可并保持仓库轻量化，请从以下官方源自行下载第三方图像：

1. **PierceDisease V1 原始白底叶片图像（Domain S，CC BY 4.0）**：Mendeley Data（4,000 张 900 × 1200 图像，含 `Fresh`、`Stage-1`、`Stage-2`、`Stage-3`）：https://doi.org/10.17632/p4rsrrmyg8.1
2. **Domain A 自然叶片背景原图（Unsplash License）**：M. Weiss 摄影作品：https://unsplash.com/photos/qqtOGC8RdAo
3. **PlantVillage 葡萄病害与健康叶图像（跨病害 OOD 与健康叶域混杂对照）**：3,639 张三类真菌病害图 + 423 张 `Grape___healthy` 对照图：https://github.com/spMohanty/PlantVillage-Dataset
4. **田间开放集探针图像（Wikimedia Commons，CC BY 4.0 / CC BY-SA 3.0–4.0）**：完整原链、作者及许可清单见 [`field_probes/ATTRIBUTION.md`](field_probes/ATTRIBUTION.md)。

### 3. 快速复现步骤

```bash
# 1. 安装依赖（参考环境：Python 3.12、PyTorch 2.11.0、Ultralytics 8.4.33）
pip install -r requirements.txt

# 2. 注册自定义注意力模块至 Ultralytics
# 将 models/custom_modules.py 中的 CoordAttention、C2fCA、ECA、SPPF_ECA、LSKBlock、LSK
# 放入 ultralytics/nn/modules/block.py，在 ultralytics/nn/modules/__init__.py 导出
# C2fCA、SPPF_ECA、LSK，并在 ultralytics/nn/tasks.py::parse_model 中将其加入
# base_modules（同时将 C2fCA 加入 repeat_modules）。

# 3. 核验模型架构与参数量（基线 YOLOv8n: 3,011,628；本文 Proposed: 3,089,399）
python -B scripts/training_eval/crossbg_validate_arch.py

# 4. 构建受控跨背景数据集（A、B、C、S 及多背景混合 Multi-ABC）
python -B scripts/training_eval/crossbg_make_datasets.py --step all --variants A,B,C,S,ABC

# 5. 训练与跨背景评估
python -B scripts/training_eval/crossbg_train.py --arch proposed --train-bg ABC
python -B scripts/training_eval/crossbg_eval.py --weights checkpoints/yolov8n_ca_eca_lsk_multiABC_seed0.pt --tag Proposed_trainABC

# 6. 基于 results_ssot/ 一键复现论文全部 7 组出版级图件
python -B scripts/figures/make_figures_sr_v11.py
```

### 4. 常用环境变量配置

仓库内所有脚本均已去除本地硬编码路径，默认采用相对路径，并支持通过环境变量灵活重定向数据与输出目录（无需改动源码）：

| 环境变量 | 默认相对路径 | 作用说明 |
|---|---|---|
| `CROSSBG_SRC_ROOT` / `DOMAIN_S_IMAGES_DIR` | `raw_data/domain_s`（`.../images`） | 已下载的 PierceDisease V1 原始白底图与 Domain A 背景图（`mask/`） |
| `CROSSBG_PAPER_DATASET` / `DOMAIN_A_DIR` | `datasets/domain_a` | Domain A 标准划分目录（含 `train/`、`valid/`、`test/`） |
| `CROSSBG_EXP_ROOT` | `work_crossbg` | 跨背景合成背景、U²-Net 掩膜缓存、变体数据集与训练日志输出根目录 |
| `PLANTVILLAGE_DIR` | `raw_data/PlantVillage-Dataset/raw/color` | PlantVillage 葡萄叶片 RGB 目录（用于跨病害 OOD 与健康叶对照脚本） |
| `FIELD_IMAGES_DIR` | `raw_data/field_images` | 自行按清单下载的 Wikimedia Commons 田间探针图目录 |
| `RESULTS_SSOT_DIR` | `results_ssot` | 绘图与审计脚本读取的 SSOT JSON/NPZ 目录 |
| `AUDITS_OUT_DIR` / `FIG_OUT_DIR` | `work_audits` / `figures_out` | 补充审计 JSON 与复现图件的输出目录 |

### 5. 版本更新说明

- **`v1.0.1`（2026-12-30）**：移除开发期旧版 `results_ssot/ssot_facts.json` 快照，同步替换为最新权威单源真值汇总 `results_ssot/ssot_v12_active.json`（与终审原子 JSON 完全一致）；沿用同一永久 Zenodo Concept DOI（`https://doi.org/10.5281/zenodo.25715475`）自动指向最新版本。
- **`v1.0.0`（2026-12-28）**：*Scientific Reports* 投稿初版公开快照（含自定义注意力模块、4,000 个全叶 YOLO 框标注、训练/补充审计/出图脚本、预训练权重及 SSOT 评估数据）。

### 6. 开源与数据双许可声明

- **源代码**：采用 **MIT License** 开源（详见 [`LICENSE`](LICENSE)）。
- **作者自标标注与评估数据（`annotations/`、`results_ssot/`）**：采用 **CC BY 4.0** 协议开放共享。
- **引用方式**：详见 [`CITATION.cff`](CITATION.cff)。
