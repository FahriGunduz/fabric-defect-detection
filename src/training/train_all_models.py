"""Train YOLOv8s-seg, YOLO11s-seg and YOLO26s-seg one after another, identically.

Each model runs train_segmentation.py in its own process with the same dataset,
configs/segmentation_training.yaml, seed and early-stopping rules, so the three
results are directly comparable. Run names: runs/segment/<model>_<suffix>.

  * a run that already completed is skipped
  * an interrupted run (weights/last.pt exists) is resumed
  * if one model fails, the next one still trains; the exit code is 1 at the end

Any extra arguments (e.g. --batch 32 --workers 8 --device 0) are passed to every
model unchanged.

Usage (from the project root; full dataset needs ZJU_DATASET=full):
    export ZJU_DATASET=full
    python src/training/train_all_models.py --batch 32 --workers 8
    python src/training/train_all_models.py --models yolo26s_seg   # only one model
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "runs" / "segment"
TRAIN_SCRIPT = Path(__file__).resolve().parent / "train_segmentation.py"

MODELS = {
    "yolov8s_seg": "yolov8s-seg.pt",
    "yolo11s_seg": "yolo11s-seg.pt",
    "yolo26s_seg": "yolo26s-seg.pt",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="datasets/zju_seg_full.yaml")
    parser.add_argument("--suffix", default="full", help="run name = <model>_<suffix>")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    args, passthrough = parser.parse_known_args()

    results = {}
    for key in args.models:
        name = f"{key}_{args.suffix}"
        run_dir = RUNS_DIR / name
        meta_path = run_dir / "experiment_metadata.json"
        status = json.loads(meta_path.read_text(encoding="utf-8")).get("status") if meta_path.exists() else None

        if status == "completed":
            print(f"\n=== {name}: already completed - skipped ===")
            results[name] = "skipped (completed)"
            continue
        cmd = [sys.executable, str(TRAIN_SCRIPT), "--model", MODELS[key], "--data", args.data, "--name", name]
        if (run_dir / "weights" / "last.pt").exists():
            cmd.append("--resume")
        cmd += passthrough

        print(f"\n=== {name}: {' '.join(cmd[1:])} ===", flush=True)
        code = subprocess.run(cmd, cwd=PROJECT_ROOT).returncode
        results[name] = "ok" if code == 0 else f"FAILED (exit code {code})"

    print("\n=== Summary ===")
    for name, result in results.items():
        print(f"  {name:20s} {result}")
    if any(r.startswith("FAILED") for r in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
