# Fabric Defect Detection

Computer Engineering Graduation Project

Detection and instance segmentation of defects on fabric images, and a controlled
comparison of YOLO segmentation architectures.

## Experiment questions

> **Main experiment (full dataset):** under identical dataset, training, and
> evaluation conditions, how do **YOLOv8s-seg**, **YOLO11s-seg** and **YOLO26s-seg**
> compare for single-class fabric defect segmentation?

> **Baseline (2,800-image subset):** the same question for **YOLO11n-seg** and
> **YOLO26n-seg**, trained locally on a small reproducible subset.

## Current status

| Step | State |
|---|---|
| Full dataset converted to YOLO-seg and validated | done: 63,171 images, 0 critical errors, no split overlap |
| Training code for the three models + overfitting stop | done, verified with a short smoke run of all three models |
| Full training runs on the GPU server | not run yet |
| Comparison report for three models | `compare_segmentation_models.py` still compares two models |

## Quick start: training on the GPU server (Linux)

```bash
# 1. Code (the full-dataset work lives on the full-dataset branch until it is merged)
git clone https://github.com/FahriGunduz/fabric-defect-detection.git
cd fabric-defect-detection
git checkout full-dataset

# 2. Environment: Python 3.11, PyTorch CUDA build FIRST (pick the index URL for the
#    server's CUDA driver at https://pytorch.org/get-started/locally/), then the rest
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt gdown

# 3. Ready-made full dataset (4.3 GB, converted + validated) from Google Drive
gdown --folder https://drive.google.com/drive/folders/1TGbskz10R4nn7pPU9gSxO43G0qEShfMB
unzip <downloaded-folder>/zju_seg_full.zip -d .

# 4. Train YOLOv8s-seg, YOLO11s-seg and YOLO26s-seg one after another
export ZJU_DATASET=full
python src/utils/check_environment.py          # GPU visible?
python src/training/train_all_models.py --batch 32 --workers 8
```

Use `tmux` or `nohup` so training survives a closed SSH session. If the GPU runs out
of memory, lower `--batch` (16, 8). Re-running the same command skips finished models
and resumes an interrupted one. Details: [Training](#training).

## Software versions

Versions the code was developed and tested with. `requirements.txt` pins Ultralytics
exactly and gives ranges for the rest.

| Component | Version | Notes |
|---|---|---|
| Python | 3.11 (tested 3.11.9) | `.python-version` |
| **Ultralytics** | **8.4.172** (pinned) | YOLOv8 / YOLO11 / YOLO26 models, training, validation |
| PyTorch / torchvision | not pinned; tested 2.14.1 / 0.29.1 | install the CUDA build that matches the GPU driver ([Installation](#3-install-pytorch-before-requirementstxt)) |
| OpenCV (`opencv-python`) | >=4.10,<5 (tested 4.14.0) | mask reading, polygon extraction |
| NumPy | >=1.26,<3 (tested 2.4.6) | |
| pandas | >=2.2,<3 (tested 2.3.3) | manifests, metrics tables |
| matplotlib | >=3.9,<4 (tested 3.11.2) | plots |
| scikit-learn | >=1.5,<2 (tested 1.9.1) | |
| albumentations | >=2.0,<3 (tested 2.0.8) | used by Ultralytics if installed |
| PyYAML | >=6.0,<7 (tested 6.0.3) | configs, dataset YAMLs |
| tqdm | >=4.66,<5 (tested 4.70.1) | progress bars |
| Pillow | via Ultralytics (tested 12.3.0) | image verification |
| gdown | latest | server only: download the dataset package |
| FastAPI / uvicorn | >=0.115 / >=0.30 | web platform only (`webapp/backend`) |

Pretrained weights (COCO-pretrained, downloaded automatically from the Ultralytics
GitHub release assets into `models/` on first use, Ultralytics 8.4.172):

| Model | Weights file | Parameters | File size |
|---|---|---|---|
| YOLOv8s-seg | `yolov8s-seg.pt` | 11.8 M | 22.8 MB |
| YOLO11s-seg | `yolo11s-seg.pt` | 10.1 M | 19.7 MB |
| YOLO26s-seg | `yolo26s-seg.pt` | 11.5 M | 22.4 MB |

Dataset: ZJU-Leaper (release of 1 Feb 2021), see [Dataset](#dataset).

## Segmentation Task

Single-class instance segmentation:

```text
Class:
0 = defect
```

The ZJU-Leaper dataset does not provide reliable semantic defect types (oil stain,
dye stain, tear, ...) for every image, so **no semantic defect classes are used**.
Every annotated defect region is class `0`. Normal (defect-free) images are
negative samples: they get an **empty label file** (Ultralytics treats an empty
`.txt` as a background image). There is no "normal" class.

## Dataset

[ZJU-Leaper](http://www.qaas.zju.edu.cn/zju-leaper/) (academic use only; cite the
paper *"ZJU-Leaper: A Benchmark Dataset for Fabric Defect Detection and a
Comparative Study"*, IEEE TAI). 94,833 images of 512x512 px in 5 fabric groups /
19 patterns; 23,706 defective images have a binary (0/255) pixel mask.

Place the raw dataset (unchanged) at `ZJU-Leaper/` or `data/raw/ZJU-Leaper/` in the
project root (or pass `--raw-dir`). It is git-ignored and never modified.

**Full dataset - main experiment** (seed 42, fully reproducible; every image passed
the checks, none rejected):

| split | source | images | defective | normal | defect instances |
|---|---|---|---|---|---|
| train | official ZJU *train* | 31,522 | 15,761 (all) | 15,761 (1:1 sample) | 23,783 |
| val   | official ZJU *test*, half | 15,816 | 3,967 | 11,849 | 6,161 |
| test  | official ZJU *test*, other half | 15,833 | 3,978 | 11,855 | 5,731 |

- Train uses every defective image of the official train partition; normal images
  are sampled per (group, pattern) to the same count, so the model sees enough
  background without being pushed towards "no defect".
- Val and test split the official test partition 50/50 inside every (group,
  pattern, defective) cell, so they keep the real defect/normal ratio and measure
  false alarms honestly.
- Manifest: `outputs/dataset_selection_full/selected_dataset.csv` (inside the
  Google Drive package; not committed because of its size).

**Baseline subset** (seed 42, fully reproducible):

| split | images | defective | normal | Group 1 | Group 2 | Group 3 | Group 4 | Group 5 |
|---|---|---|---|---|---|---|---|---|
| train | 2000 | 1800 | 200 | 400 | 400 | 500 | 500 | 200 |
| val   | 300  | 270  | 30  | 60  | 60  | 75  | 75  | 30  |
| test  | 500  | 450  | 50  | 100 | 100 | 125 | 125 | 50  |

- Group membership comes from the XML `group_id` (cross-checked with
  `ImageSets/Groups/*.json`), and each group's quota is spread evenly over its patterns.
- Train/val are drawn from ZJU's official *train* partition, test from the official
  *test* partition. No image (by ID or SHA-1 content hash) appears in two splits.
- The official manifest is `outputs/dataset_selection/selected_dataset.csv`; an
  identical copy is committed as `datasets/zju_seg_manifest.csv`.
- The **test split is never used** for training, early stopping, or any tuning.

## Dataset Preparation

Run from the project root (PowerShell, `.venv` activated):

```powershell
python src/data/analyze_zju_dataset.py            # inspect raw data -> candidate table
python src/data/select_zju_subset.py              # 2000/300/500 manifest (seed 42)
python src/data/convert_masks_to_yolo_seg.py      # copy images + masks -> YOLO polygons
python src/data/validate_segmentation_dataset.py  # all checks + dataset_report.md
python src/data/visualize_segmentation_labels.py  # ~30 QC overlays
```

Mask conversion: mask values are detected from the data (all ZJU masks are 0/255)
-> binary mask -> one polygon per connected region (separate defects stay separate
instances) -> `cv2.approxPolyDP` with a conservative 0.5 px tolerance
(`--epsilon-px`) -> normalised `0 x1 y1 ... xn yn`. Ring-shaped defects keep their
hole through a zero-width "keyhole" bridge. Rasterised labels reproduce the source
masks with a mean pixel IoU of 0.998 (see `outputs/dataset_validation/dataset_report.md`).

Dataset YAML: `datasets/zju_seg.yaml` (`path` is relative to the repository root;
the scripts always run Ultralytics from the root).

### Full dataset profile (`ZJU_DATASET=full`)

The full dataset is a second profile next to the baseline. The environment variable
`ZJU_DATASET=full` switches every script to its own folders
(`outputs/dataset_selection_full/`, `outputs/dataset_validation_full/`,
`data/processed/zju-seg-full/`, `datasets/zju_seg_full.yaml`), so the baseline stays
untouched. Without the variable everything refers to the baseline.

The ready-made package on Google Drive (see [Quick start](#quick-start-training-on-the-gpu-server-linux))
already contains the result of these steps. To rebuild it from the raw dataset:

```powershell
python src/data/analyze_zju_dataset.py            # once, shared by both profiles
python src/data/select_zju_full.py                # full manifest (seed 42)
$env:ZJU_DATASET = "full"                         # Linux: export ZJU_DATASET=full
python src/data/convert_masks_to_yolo_seg.py
python src/data/validate_segmentation_dataset.py --data datasets/zju_seg_full.yaml
```

On Windows these steps read ~95,000 small files; Windows Defender real-time scanning
can make them very slow. Excluding the `ZJU-Leaper` and `data/processed` folders
speeds them up considerably.

## Training

Shared configuration for every compared model: `configs/segmentation_training.yaml`.

| Setting | Value | Meaning |
|---|---|---|
| `epochs` | 100 | upper limit; early stopping usually ends sooner |
| `imgsz` | 640 | ZJU images are 512x512; Ultralytics resizes them to 640 |
| `batch` / `workers` | 8 / 2 | conservative local defaults; override on the server (`--batch`, `--workers`) |
| `optimizer`, `lr0`, `weight_decay` | AdamW, 0.001, 0.0005 | |
| `cos_lr` | true | cosine learning-rate schedule |
| `patience` | 20 | Ultralytics early stopping on val mask mAP |
| `overfit_patience` | 10 | overfitting stop (see below) |
| `seed`, `deterministic` | 42, true | reproducible runs |
| augmentation | Ultralytics default | identical for every model |

Training refuses to start unless the dataset validation passed **for the same
dataset YAML** (a missing `ZJU_DATASET=full` is caught here).

### Main experiment: YOLOv8s-seg, YOLO11s-seg, YOLO26s-seg (full dataset)

```bash
export ZJU_DATASET=full                       # PowerShell: $env:ZJU_DATASET = "full"
python src/training/train_all_models.py --batch 32 --workers 8
python src/training/train_all_models.py --models yolo26s_seg   # one model only
```

`src/training/train_all_models.py` runs `train_segmentation.py` once per model, each
in its own process, with the same dataset, config, seed and stopping rules:

- runs go to `runs/segment/yolov8s_seg_full/`, `yolo11s_seg_full/`, `yolo26s_seg_full/`
- a finished run is skipped, an interrupted run resumes from `weights/last.pt`
- if one model fails, the others still train; a summary is printed at the end
- extra arguments (`--batch`, `--workers`, `--device`) are passed to every model
  unchanged, so all three keep identical settings

### Early stopping and overfitting protection

Two independent rules can end a run before `epochs`:

1. **Ultralytics `patience: 20`**: stop when the validation mask mAP50-95 (the
   fitness) has not improved for 20 epochs, i.e. the model stopped getting better.
2. **Overfitting stop, `overfit_patience: 10`** (`OverfitStopper` callback in
   `src/training/train_segmentation.py`): stop when the validation loss (sum of all
   `val/*_loss` terms) has not reached a new minimum for 10 epochs **while the
   training loss is still falling**. Train loss going down while val loss goes up is
   the typical sign that the model memorises the training images instead of
   learning to generalise. `0` disables it.

`weights/best.pt` is always the epoch with the best validation fitness, so stopping
never loses the best weights. The stop reason is written to
`experiment_metadata.json` as `stop_reason`.

Limitation: in multi-GPU (DDP, e.g. `--device 0,1`) runs Ultralytics does not pass
custom callbacks to its worker processes, so only rule 1 applies there (the script
prints a warning). Single-GPU runs use both rules.

### What a run produces

| File in `runs/segment/<name>/` | Content |
|---|---|
| `weights/best.pt` | best epoch by validation fitness, used for evaluation |
| `weights/last.pt` | latest epoch, used to resume |
| `results.csv`, `results.png` | per-epoch losses and metrics (train + val) |
| `experiment_metadata.json` | versions, GPU, dataset counts, hyperparameters, duration, completed epochs, best epoch, `stop_reason` |

### Baseline: YOLO11n-seg vs YOLO26n-seg (subset)

```powershell
python src/training/train_segmentation.py `
  --model yolo11n-seg.pt `
  --data datasets/zju_seg.yaml `
  --name yolo11n_seg_baseline

python src/training/train_segmentation.py `
  --model yolo26n-seg.pt `
  --data datasets/zju_seg.yaml `
  --name yolo26n_seg_baseline
```

- Device: CUDA GPU if available, otherwise CPU (with a warning; settings are not
  changed). Use `--workers 0` if the DataLoader hangs on Windows.
- Runs go to `runs/segment/<name>/`. Existing runs are never overwritten; use
  `--resume` to continue an interrupted run. Each run contains
  `experiment_metadata.json` (versions, device, dataset counts, hyperparameters,
  timings, completed epochs, checkpoints).

## Evaluation

Always on the untouched test split, always with `best.pt`.

Main experiment (full dataset, after training; results go to
`outputs/evaluation/<run>_test_metrics.json/.csv`):

```bash
export ZJU_DATASET=full
for m in yolov8s_seg yolo11s_seg yolo26s_seg; do
  python src/evaluation/evaluate_segmentation.py \
    --weights runs/segment/${m}_full/weights/best.pt \
    --data datasets/zju_seg_full.yaml --split test
done
```

Train and evaluate all three models on the same GPU so that the speed numbers are
comparable.

Baseline:

```powershell
python src/evaluation/evaluate_segmentation.py `
  --weights runs/segment/yolo11n_seg_baseline/weights/best.pt `
  --data datasets/zju_seg.yaml `
  --split test

python src/evaluation/evaluate_segmentation.py `
  --weights runs/segment/yolo26n_seg_baseline/weights/best.pt `
  --data datasets/zju_seg.yaml `
  --split test
```

Collected: mask and box precision / recall / F1 / mAP50 / mAP50-95, model file size,
and speed. Speed is measured with a separate batch-1 benchmark on test images:
*pure inference FPS* = 1000 / inference ms, *pipeline FPS* = 1000 / (pre + inference
+ post ms). Results: `outputs/evaluation/<model>_test_metrics.json/.csv`.

Presentation examples (success, false positives, false negatives, difficult
patterned fabrics):

```powershell
python src/evaluation/visualize_test_predictions.py --weights runs/segment/yolo11n_seg_baseline/weights/best.pt
python src/evaluation/visualize_test_predictions.py --weights runs/segment/yolo26n_seg_baseline/weights/best.pt
```

## Model Comparison

```powershell
python src/evaluation/compare_segmentation_models.py
```

Writes `outputs/evaluation/model_comparison.csv`, `model_comparison.md` and
`final_experiment_report.md`, comparing accuracy, speed, model size and
real-time suitability (not mAP alone). No results are reported here until both
models have actually been trained and evaluated.

## Prediction

```powershell
python src/inference/predict_segmentation.py `
  --weights runs/segment/yolo26n_seg_baseline/weights/best.pt `
  --source samples/ `
  --conf 0.25
```

`--source` can be an image, an image folder or a video file. Output:
`outputs/predictions/`.

## FABRIC AI web platform

A full web interface for the two trained models (Turkish UI, dark/light theme).

```text
webapp/backend/    FastAPI: model manager, analysis API, SQLite history, measured test metrics
webapp/frontend/   React + TypeScript + Tailwind CSS + shadcn/ui-style components + Recharts
```

Start it by double-clicking `fabric_ai_baslat.bat` (builds the frontend on first run), or:

```powershell
cd webapp/frontend; npm install; npm run build; cd ../..
python webapp/backend/main.py --preload      # http://127.0.0.1:8770
```

- **Model switch:** YOLO11 / YOLO26 / Karşılaştırma. The selected model is the one that
  really runs on the backend; switching drops pending results of the previous model.
- **Canlı Kamera Analizi:** browser camera, real-time boxes + masks, measured FPS and
  inference time, screenshot, save result.
- **Karşılaştırma:** the same image / camera frame is sent to both models with identical
  resolution, confidence and IoU. Inference is sequential on one device and the order
  alternates every frame; the UI states this next to the FPS numbers.
- **Analiz Geçmişi / Genel Bakış:** stored in `outputs/app_data/fabric_ai.db` (SQLite).
- **İstatistikler:** precision / recall / F1 / mAP from the real test-set evaluation files
  in `outputs/evaluation/`; nothing is shown if they do not exist.
- Both models have one class (`defect` → "Hata"); no defect sub-types are invented.
- Device: CUDA if available, otherwise CPU (`--device cpu`). Intel GPU acceleration is
  not used because it has not been verified for these models.
- Listens on 127.0.0.1 only. Weights, training runs and datasets are read-only.

## Test UI (local)

A small local web interface to look at the experiment:

```powershell
python src/app/server.py      # open http://127.0.0.1:8765
```

- **Genel Bakış:** dataset summary, live training curves of both models, test
  metrics and the comparison table once evaluation has run.
- **Canlı Test:** pick a train/val/test image (filter by group, pattern,
  defective/normal) or upload your own image; YOLO11n-seg and YOLO26n-seg run side
  by side, with ground truth, confidences, mask IoU and inference time.
- **Galeri:** label QC overlays and test prediction examples.

It uses only the Python standard library web server (no extra packages) and
listens on 127.0.0.1 only. Pass `--device cpu` to keep the GPU free.

## Reproducing training on an NVIDIA GPU / Google Colab

The prepared dataset and manifest can be moved unchanged to another machine.

1. Package the prepared dataset locally (Windows `tar` keeps the folder paths):

   ```powershell
   tar -a -c -f zju-seg-package.zip data/processed/zju-seg outputs/dataset_selection outputs/dataset_validation
   ```

2. Upload `zju-seg-package.zip` to Google Drive and, in a Colab GPU runtime:

   ```python
   from google.colab import drive; drive.mount('/content/drive')
   !git clone <your-repo-url> fabric-defect-detection
   %cd fabric-defect-detection
   !pip install -q ultralytics==8.4.172
   !unzip -q /content/drive/MyDrive/zju-seg-package.zip -d .
   # Re-validates every image hash against the manifest + Ultralytics loading
   !python src/data/validate_segmentation_dataset.py
   !python src/training/train_segmentation.py --model yolo11n-seg.pt --data datasets/zju_seg.yaml --name yolo11n_seg_baseline
   !python src/training/train_segmentation.py --model yolo26n-seg.pt --data datasets/zju_seg.yaml --name yolo26n_seg_baseline
   !python src/evaluation/evaluate_segmentation.py --weights runs/segment/yolo11n_seg_baseline/weights/best.pt --data datasets/zju_seg.yaml --split test
   !python src/evaluation/evaluate_segmentation.py --weights runs/segment/yolo26n_seg_baseline/weights/best.pt --data datasets/zju_seg.yaml --split test
   !python src/evaluation/compare_segmentation_models.py
   !zip -qr /content/drive/MyDrive/zju-seg-results.zip runs outputs
   ```

   Train and evaluate **both** models on the same machine so that speed numbers are
   comparable. Alternatively, put the raw dataset on the GPU machine and run the
   Dataset Preparation steps; the selection is deterministic and must reproduce
   `datasets/zju_seg_manifest.csv` exactly (the validator checks this).

## Python

Python 3.11

> **Windows note:** if `import torch` fails with `WinError 4551` ("an Application
> Control policy has blocked this file"), Windows Smart App Control is blocking
> PyTorch's DLLs. Dataset preparation still works (it does not need PyTorch);
> training needs PyTorch to be allowed, or another machine (see Colab above).

## Installation (Windows)

### 1. Install Python 3.11

Check with `py -3.11 --version`. If it is missing, install it from
[python.org](https://www.python.org/downloads/) or with:

```powershell
winget install --id Python.Python.3.11 -e
```

### 2. Create and activate the virtual environment

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python --version          # must show Python 3.11.x
python -m pip install --upgrade pip
```

### 3. Install PyTorch (before requirements.txt)

`ultralytics` depends on `torch`, and installing it from plain PyPI on Windows
gives the **CPU-only** build. Check your hardware first:

```powershell
nvidia-smi
```

- **NVIDIA GPU present:** pick the CUDA build for your driver from
  <https://pytorch.org/get-started/locally/>. For example, for an RTX 50-series
  GPU (Blackwell) with a CUDA 13.x driver:

  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
  ```

- **No NVIDIA GPU:**

  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  ```

### 4. Install the project dependencies

```powershell
pip install -r requirements.txt
```

### 5. Verify the setup

```powershell
python src/utils/check_environment.py
python src/inference/yolo_smoke_test.py --download
```

The smoke test downloads the `yolo11n.pt` and `yolo26n.pt` pretrained weights
(a few MB each) into `models/`, which is ignored by Git.

## Project Structure

```text
configs/segmentation_training.yaml   shared training config (all models), early-stopping settings
datasets/zju_seg.yaml                baseline YOLO dataset definition (class 0 = defect)
datasets/zju_seg_full.yaml           full-dataset YOLO dataset definition
datasets/zju_seg_manifest.csv        committed copy of the baseline manifest
src/data/                            analyze -> select -> convert -> validate -> visualize
src/data/select_zju_full.py          full-dataset selection (ZJU_DATASET=full profile)
src/training/train_segmentation.py   training of one model + OverfitStopper
src/training/train_all_models.py     trains YOLOv8s/YOLO11s/YOLO26s-seg one after another
src/evaluation/                      test evaluation, comparison, prediction examples
src/inference/                       prediction on images / folders / videos
src/utils/                           environment check + runtime helpers
data/processed/zju-seg/              generated baseline YOLO dataset (not committed)
data/processed/zju-seg-full/         generated full YOLO dataset (not committed, on Google Drive)
outputs/                             reports, metrics, previews (not committed)
runs/segment/                        Ultralytics training runs (not committed)
models/                              pretrained weights cache (*.pt not committed)
```
