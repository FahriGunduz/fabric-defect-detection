"""Steps 14-16: train a YOLO segmentation model with the shared baseline config.

Both YOLO11n-seg and YOLO26n-seg are trained with this script and the SAME
configs/segmentation_training.yaml, dataset YAML, seed and augmentation policy.
Only train + val are used; the test split is never touched here.

Examples (PowerShell, from the project root):
    python src/training/train_segmentation.py --model yolo11n-seg.pt `
        --data datasets/zju_seg.yaml --name yolo11n_seg_baseline
    python src/training/train_segmentation.py --model yolo26n-seg.pt `
        --data datasets/zju_seg.yaml --name yolo26n_seg_baseline

Outputs: runs/segment/<name>/ (Ultralytics artefacts + experiment_metadata.json)
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from runtime import (  # noqa: E402
    CONFIG_PATH,
    MANIFEST_CSV,
    PROJECT_ROOT,
    RUNS_DIR,
    VALIDATION_JSON,
    abs_path,
    device_info,
    enter_project_root,
    import_torch,
    load_config,
    resolve_weights,
    select_device,
    sha256_file,
)

TRAIN_KEYS = ("epochs", "imgsz", "batch", "workers", "patience", "optimizer", "lr0", "weight_decay",
              "cos_lr", "pretrained", "deterministic", "save", "save_period", "plots", "cache", "seed")


def dataset_gate() -> dict:
    """Refuse to train unless the dataset validation passed (fail-safe)."""
    if not VALIDATION_JSON.exists():
        sys.exit("Dataset has not been validated. Run src/data/validate_segmentation_dataset.py first.")
    val = json.loads(VALIDATION_JSON.read_text(encoding="utf-8"))
    if val["critical_errors"]:
        sys.exit("Dataset validation reported critical errors - training aborted:\n  "
                 + "\n  ".join(val["critical_errors"]))
    overlap = sum(v["by_id"] + v["by_hash"] for v in val["split_overlap"].values())
    if overlap:
        sys.exit(f"Split overlap detected ({overlap}) - training aborted.")
    return val


def write_metadata(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="pretrained checkpoint, e.g. yolo11n-seg.pt")
    parser.add_argument("--data", default="datasets/zju_seg.yaml")
    parser.add_argument("--name", required=True, help="run name under runs/segment/")
    parser.add_argument("--epochs", type=int, default=cfg["epochs"])
    parser.add_argument("--imgsz", type=int, default=cfg["imgsz"])
    parser.add_argument("--batch", type=int, default=cfg["batch"])
    parser.add_argument("--workers", type=int, default=cfg["workers"], help="use 0 if DataLoader hangs on Windows")
    parser.add_argument("--device", default=None, help="'0', 'cpu', ... (default: CUDA if available else CPU)")
    parser.add_argument("--seed", type=int, default=cfg["seed"])
    parser.add_argument("--resume", action="store_true", help="resume runs/segment/<name>/weights/last.pt")
    args = parser.parse_args()

    data_yaml = abs_path(args.data)
    val_results = dataset_gate()
    torch = import_torch()
    import ultralytics
    from ultralytics import YOLO

    enter_project_root()
    run_dir = RUNS_DIR / args.name
    meta_path = run_dir / "experiment_metadata.json"
    device = select_device(torch, args.device)

    if args.resume:
        last = run_dir / "weights" / "last.pt"
        if not last.exists():
            sys.exit(f"Cannot resume: {last} not found.")
        model = YOLO(str(last))
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        meta.setdefault("resumed_at", []).append(datetime.now(timezone.utc).isoformat())
    else:
        if run_dir.exists():
            sys.exit(f"{run_dir} already exists. Choose another --name or use --resume "
                     "(previous runs are never overwritten).")
        weights = resolve_weights(args.model)
        model = YOLO(str(weights))
        manifest = pd.read_csv(MANIFEST_CSV, dtype={"image_id": str})
        counts = {s: {"total": int((manifest.split == s).sum()),
                      "defective": int(((manifest.split == s) & (manifest.defective == 1)).sum()),
                      "normal": int(((manifest.split == s) & (manifest.defective == 0)).sum())}
                  for s in ("train", "val", "test")}
        meta = {
            "model": Path(args.model).name,
            "pretrained_weights": str(weights.relative_to(PROJECT_ROOT)) if weights.is_relative_to(PROJECT_ROOT)
            else str(weights),
            "pretrained_weights_sha256": sha256_file(weights),
            "ultralytics_version": ultralytics.__version__,
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            **device_info(torch, device),
            "dataset_yaml": str(data_yaml.relative_to(PROJECT_ROOT)) if data_yaml.is_relative_to(PROJECT_ROOT)
            else str(data_yaml),
            "manifest_sha256": sha256_file(MANIFEST_CSV),
            "train_count": counts["train"]["total"],
            "validation_count": counts["val"]["total"],
            "test_count": counts["test"]["total"],
            "split_counts": counts,
            "train_instances": val_results["splits"]["train"]["instances"],
            "val_instances": val_results["splits"]["val"]["instances"],
            "config_file": str(CONFIG_PATH.relative_to(PROJECT_ROOT)),
            "augmentation": "Ultralytics default training augmentation (no custom pipeline)",
        }

    train_args = {k: cfg[k] for k in TRAIN_KEYS}
    train_args.update({"epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch,
                       "workers": args.workers, "seed": args.seed})
    meta["hyperparameters"] = train_args
    meta.update({"epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch, "workers": args.workers,
                 "seed": args.seed, "optimizer": cfg["optimizer"], "lr0": cfg["lr0"],
                 "weight_decay": cfg["weight_decay"], "patience": cfg["patience"]})
    for key in ("epochs", "imgsz", "batch", "workers", "seed"):
        if getattr(args, key) != cfg[key]:
            print(f"NOTE: --{key}={getattr(args, key)} differs from the baseline config ({cfg[key]}). "
                  "Use identical values for both models.")

    start = time.time()
    meta["training_start"] = datetime.now(timezone.utc).isoformat()
    meta["status"] = "running"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_metadata(meta_path, meta)
    print(f"Training {meta['model']} on {device} -> {run_dir.relative_to(PROJECT_ROOT)}")

    try:
        if args.resume:
            model.train(resume=True)
        else:
            model.train(data=str(data_yaml), project=str(RUNS_DIR), name=args.name, exist_ok=True,
                        device=device, task="segment", **train_args)
        meta["status"] = "completed"
    except KeyboardInterrupt:
        meta["status"] = "interrupted"
        raise
    except Exception as exc:  # noqa: BLE001
        meta["status"] = f"failed: {type(exc).__name__}: {exc}"
        raise
    finally:
        end = time.time()
        meta["training_finish"] = datetime.now(timezone.utc).isoformat()
        meta["duration_seconds"] = round(end - start, 1) + meta.get("duration_seconds_previous", 0)
        meta["duration_seconds_previous"] = meta["duration_seconds"]
        meta["duration_hms"] = time.strftime("%H:%M:%S", time.gmtime(meta["duration_seconds"]))
        results_csv = run_dir / "results.csv"
        if results_csv.exists():
            res = pd.read_csv(results_csv)
            res.columns = [c.strip() for c in res.columns]
            meta["completed_epochs"] = int(len(res))
            fit_col = "metrics/mAP50-95(M)"
            if fit_col in res:
                best = res.loc[res[fit_col].idxmax()]
                meta["best_epoch_by_val_mask_map50_95"] = int(best["epoch"])
                meta["best_val_mask_map50_95"] = float(best[fit_col])
            meta["early_stopped"] = meta["completed_epochs"] < args.epochs
        for kind in ("best", "last"):
            ckpt = run_dir / "weights" / f"{kind}.pt"
            meta[f"{kind}_checkpoint"] = str(ckpt.relative_to(PROJECT_ROOT)) if ckpt.exists() else None
        write_metadata(meta_path, meta)
        print(f"Status: {meta['status']}  duration: {meta['duration_hms']}  "
              f"epochs: {meta.get('completed_epochs')}  best: {meta.get('best_checkpoint')}")


if __name__ == "__main__":
    main()
