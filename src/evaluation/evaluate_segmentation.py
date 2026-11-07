"""Steps 17-18: evaluate a trained model (best.pt) on the untouched TEST split.

Collects the actual Ultralytics metrics (mask + box precision / recall / mAP50 /
mAP50-95), derives F1, measures speed and model size, and saves JSON + CSV.

Speed is reported two ways and they are NOT mixed:
  * val_speed_ms: Ultralytics' per-image timing from model.val() (batched)
  * latency benchmark: batch=1 predict() on the first N test images after a
    warm-up, i.e. the per-frame latency relevant for real-time use.
    pure_inference_fps = 1000 / inference_ms
    pipeline_fps       = 1000 / (preprocess + inference + postprocess ms)

Example:
    python src/evaluation/evaluate_segmentation.py `
        --weights runs/segment/yolo11n_seg_baseline/weights/best.pt `
        --data datasets/zju_seg.yaml --split test

Outputs: outputs/evaluation/<tag>_<split>_metrics.json/.csv
         runs/segment/<run>_<split>_eval/  (Ultralytics plots)
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from runtime import (  # noqa: E402
    PROJECT_ROOT,
    RUNS_DIR,
    abs_path,
    device_info,
    enter_project_root,
    import_torch,
    load_config,
    select_device,
    sha256_file,
)

EVAL_DIR = PROJECT_ROOT / "outputs" / "evaluation"


def f1(p: float | None, r: float | None) -> float | None:
    if p is None or r is None:
        return None
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def get_metric(metrics, key: str, obj: str, attr: str) -> float | None:
    """Read a metric from results_dict, falling back to the metric object attribute."""
    rd = getattr(metrics, "results_dict", {}) or {}
    if key in rd and rd[key] is not None:
        return float(rd[key])
    sub = getattr(metrics, obj, None)
    val = getattr(sub, attr, None) if sub is not None else None
    try:
        return float(val) if val is not None else None
    except (TypeError, ValueError):
        return None


def latency_benchmark(model, images: list[Path], imgsz: int, device: str, warmup: int) -> dict:
    """batch=1 latency on real test images; returns mean ms per stage."""
    for img in images[:warmup]:
        model.predict(str(img), imgsz=imgsz, device=device, verbose=False, save=False)
    pre, inf, post, wall = [], [], [], []
    for img in images:
        t0 = time.perf_counter()
        res = model.predict(str(img), imgsz=imgsz, device=device, verbose=False, save=False)[0]
        wall.append((time.perf_counter() - t0) * 1000)
        pre.append(res.speed["preprocess"])
        inf.append(res.speed["inference"])
        post.append(res.speed["postprocess"])
    out = {"images": len(images), "warmup_images": warmup, "batch": 1, "imgsz": imgsz,
           "preprocess_ms": float(np.mean(pre)), "inference_ms": float(np.mean(inf)),
           "inference_ms_median": float(np.median(inf)), "postprocess_ms": float(np.mean(post)),
           "end_to_end_wall_ms": float(np.mean(wall))}
    out["pipeline_ms"] = out["preprocess_ms"] + out["inference_ms"] + out["postprocess_ms"]
    out["pure_inference_fps"] = 1000.0 / out["inference_ms"] if out["inference_ms"] > 0 else None
    out["pipeline_fps"] = 1000.0 / out["pipeline_ms"] if out["pipeline_ms"] > 0 else None
    return out


def main() -> None:
    cfg = load_config()
    ev = cfg["eval"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="path to best.pt")
    parser.add_argument("--data", default="datasets/zju_seg.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=cfg["imgsz"])
    parser.add_argument("--batch", type=int, default=ev["batch"])
    parser.add_argument("--conf", type=float, default=ev["conf"])
    parser.add_argument("--iou", type=float, default=ev["iou"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--speed-images", type=int, default=ev["speed_images"])
    parser.add_argument("--tag", default=None, help="output name prefix (default: from run name, e.g. yolo11n_seg)")
    args = parser.parse_args()

    weights = abs_path(args.weights)
    data_yaml = abs_path(args.data)
    if not weights.exists():
        sys.exit(f"Weights not found: {weights}")
    if weights.name != "best.pt":
        print(f"WARNING: primary comparison should use best.pt, got {weights.name}")
    run_dir = weights.parent.parent
    tag = args.tag or run_dir.name.replace("_baseline", "")

    torch = import_torch()
    import ultralytics
    from ultralytics import YOLO

    enter_project_root()
    device = select_device(torch, args.device)
    model = YOLO(str(weights))

    eval_name = f"{run_dir.name}_{args.split}_eval"
    if (RUNS_DIR / eval_name).exists():
        sys.exit(f"{RUNS_DIR / eval_name} already exists - remove it or pass a different --tag.")
    print(f"Evaluating {weights.relative_to(PROJECT_ROOT)} on '{args.split}' ({device})")
    metrics = model.val(data=str(data_yaml), split=args.split, imgsz=args.imgsz, batch=args.batch,
                        conf=args.conf, iou=args.iou, device=device, plots=True, project=str(RUNS_DIR),
                        name=eval_name, exist_ok=False, verbose=True)

    m = {
        "mask_precision": get_metric(metrics, "metrics/precision(M)", "seg", "mp"),
        "mask_recall": get_metric(metrics, "metrics/recall(M)", "seg", "mr"),
        "mask_map50": get_metric(metrics, "metrics/mAP50(M)", "seg", "map50"),
        "mask_map50_95": get_metric(metrics, "metrics/mAP50-95(M)", "seg", "map"),
        "box_precision": get_metric(metrics, "metrics/precision(B)", "box", "mp"),
        "box_recall": get_metric(metrics, "metrics/recall(B)", "box", "mr"),
        "box_map50": get_metric(metrics, "metrics/mAP50(B)", "box", "map50"),
        "box_map50_95": get_metric(metrics, "metrics/mAP50-95(B)", "box", "map"),
    }
    m["mask_f1"] = f1(m["mask_precision"], m["mask_recall"])
    m["box_f1"] = f1(m["box_precision"], m["box_recall"])

    speed = dict(getattr(metrics, "speed", {}) or {})
    cfg_ds = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    img_dir = PROJECT_ROOT / cfg_ds["path"] / cfg_ds[args.split]
    images = sorted(img_dir.glob("*.jpg"))[: args.speed_images]
    bench = latency_benchmark(model, images, args.imgsz, device, ev["speed_warmup"])

    train_meta_path = run_dir / "experiment_metadata.json"
    train_meta = json.loads(train_meta_path.read_text(encoding="utf-8")) if train_meta_path.exists() else {}
    result = {
        "model_tag": tag,
        "model": train_meta.get("model"),
        "weights": str(weights.relative_to(PROJECT_ROOT)),
        "weights_sha256": sha256_file(weights),
        "model_size_mb": round(weights.stat().st_size / 1024**2, 3),
        "split": args.split,
        "dataset_yaml": str(data_yaml.relative_to(PROJECT_ROOT)),
        "num_images": len(list(img_dir.glob("*.jpg"))),
        "eval_settings": {"imgsz": args.imgsz, "batch": args.batch, "conf": args.conf, "iou": args.iou},
        "metrics": m,
        "fitness": float(getattr(metrics, "fitness", float("nan"))),
        "val_speed_ms_per_image": speed,
        "latency_benchmark": bench,
        "environment": {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
                        "python": platform.python_version(), **device_info(torch, device)},
        "training": {k: train_meta.get(k) for k in ("status", "completed_epochs", "epochs", "duration_seconds",
                                                    "duration_hms", "best_epoch_by_val_mask_map50_95",
                                                    "early_stopped", "manifest_sha256")},
        "ultralytics_eval_dir": str((RUNS_DIR / eval_name).relative_to(PROJECT_ROOT)),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_json = EVAL_DIR / f"{tag}_{args.split}_metrics.json"
    out_json.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    flat = {"model_tag": tag, "split": args.split, **m, "model_size_mb": result["model_size_mb"],
            **{f"val_{k}_ms": v for k, v in speed.items()},
            **{f"bench_{k}": v for k, v in bench.items()},
            "completed_epochs": result["training"]["completed_epochs"],
            "training_duration_seconds": result["training"]["duration_seconds"]}
    pd.DataFrame([flat]).to_csv(EVAL_DIR / f"{tag}_{args.split}_metrics.csv", index=False)

    print(json.dumps(m, indent=2))
    print(f"Latency (batch 1): inference {bench['inference_ms']:.2f} ms -> {bench['pure_inference_fps']:.1f} FPS; "
          f"pipeline {bench['pipeline_ms']:.2f} ms -> {bench['pipeline_fps']:.1f} FPS")
    print(f"Saved {out_json.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
