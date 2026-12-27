# Fabric Defect Detection

Computer Engineering Graduation Project

Detection and instance segmentation of defects on fabric images, and a controlled
comparison of two YOLO segmentation architectures.

## Experiment question

> Under identical dataset, training, and evaluation conditions, how do
> **YOLO11n-seg** and **YOLO26n-seg** compare for single-class fabric defect
> segmentation?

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

Experiment subset (seed 42, fully reproducible):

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

### Full dataset (for server training)

A second dataset profile uses every valid defective image instead of the subset:
train = official ZJU *train* (all defective + the same number of normal images per
pattern), val / test = official ZJU *test* split 50 / 50 (real defect/normal ratio).
It is selected with the environment variable `ZJU_DATASET=full` and writes to its own
folders (`outputs/dataset_selection_full/`, `outputs/dataset_validation_full/`,
`data/processed/zju-seg-full/`), so the baseline above is untouched.

```powershell
python src/data/analyze_zju_dataset.py            # once, shared by both profiles
python src/data/select_zju_full.py                # full manifest (seed 42)
$env:ZJU_DATASET = "full"                         # Linux: export ZJU_DATASET=full
python src/data/convert_masks_to_yolo_seg.py
python src/data/validate_segmentation_dataset.py --data datasets/zju_seg_full.yaml
python src/training/train_segmentation.py --model yolo11n-seg.pt --data datasets/zju_seg_full.yaml --name yolo11n_seg_full
```

Keep `ZJU_DATASET=full` set for training and evaluation too: the training gate reads
the full profile's validation result and manifest.

**Ready-made package (skip the steps above on the server).** The converted and
validated full dataset (`zju_seg_full.zip`, 4.3 GB: `data/processed/zju-seg-full/`
plus the selection/validation outputs the training gate needs) is on Google Drive:
https://drive.google.com/drive/folders/1TGbskz10R4nn7pPU9gSxO43G0qEShfMB

```bash
pip install gdown
gdown --folder https://drive.google.com/drive/folders/1TGbskz10R4nn7pPU9gSxO43G0qEShfMB
unzip <downloaded-folder>/zju_seg_full.zip -d .   # run in the repository root
export ZJU_DATASET=full
python src/training/train_all_models.py --batch 32 --workers 8   # see below
```

### Training the three compared models (full dataset)

`src/training/train_all_models.py` trains **YOLOv8s-seg, YOLO11s-seg and YOLO26s-seg**
one after another with identical settings (`configs/segmentation_training.yaml`,
same dataset, seed and stopping rules) into `runs/segment/<model>_full/`. Completed
runs are skipped, interrupted runs resume from `last.pt`, and a failing model does
not stop the others. Extra arguments (`--batch`, `--workers`, `--device`) go to every
model; pick `--batch` for the server GPU's memory. `--models yolo26s_seg` trains one.

Two early-stopping rules protect against overfitting:

- `patience: 20` (Ultralytics): stop when val mask mAP50-95 has not improved for 20 epochs.
- `overfit_patience: 10` (`OverfitStopper` in `train_segmentation.py`): stop when the
  validation loss has not reached a new minimum for 10 epochs **while the training
  loss keeps falling**, the classic overfitting signature. Single-GPU only:
  Ultralytics drops custom callbacks in multi-GPU (DDP) runs.

`best.pt` is always the epoch with the best val fitness, so stopping never loses the
best weights. The stop reason is written to `experiment_metadata.json` (`stop_reason`).

## Training

Shared baseline configuration: `configs/segmentation_training.yaml` (seed 42,
100 epochs, imgsz 640, batch 8, workers 2, AdamW, lr0 0.001, weight decay 0.0005,
cosine LR, patience 20, default Ultralytics augmentation, pretrained weights).
Both models use exactly the same settings. Training refuses to start unless the
dataset validation passed.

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

Always on the untouched test split, always with `best.pt`:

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
configs/segmentation_training.yaml   shared baseline training config
datasets/zju_seg.yaml                YOLO dataset definition (class 0 = defect)
datasets/zju_seg_manifest.csv        committed copy of the experiment manifest
src/data/                            analyze -> select -> convert -> validate -> visualize
src/training/train_segmentation.py   training (same script for both models)
src/evaluation/                      test evaluation, comparison, prediction examples
src/inference/                       prediction on images / folders / videos
src/utils/                           environment check + runtime helpers
data/processed/zju-seg/              generated YOLO dataset (not committed)
outputs/                             reports, metrics, previews (not committed)
runs/segment/                        Ultralytics training runs (not committed)
models/                              pretrained weights cache (*.pt not committed)
```
