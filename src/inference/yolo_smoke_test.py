"""Smoke test: confirm Ultralytics can instantiate YOLO11n and YOLO26n.

Usage (from the project root, with .venv activated):

    python src/inference/yolo_smoke_test.py             # use existing weights only
    python src/inference/yolo_smoke_test.py --download  # allow downloading missing weights

Pretrained weights are stored in ``models/`` (``*.pt`` is git-ignored).
No training or inference is performed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_FILES = ("yolo11n.pt", "yolo26n.pt")


def check_model(weights: Path, allow_download: bool) -> tuple[bool, str]:
    """Try to instantiate one model; return (success, message)."""
    if not weights.is_file() and not allow_download:
        return False, f"weights not found at {weights} (re-run with --download)"

    from ultralytics import YOLO

    try:
        model = YOLO(str(weights))
    except Exception as exc:  # noqa: BLE001 - report any failure, don't crash
        return False, f"{type(exc).__name__}: {exc}"

    size_mb = weights.stat().st_size / 1e6
    n_params = sum(p.numel() for p in model.model.parameters())
    return True, f"task={model.task}, params={n_params:,}, file={size_mb:.1f} MB"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--download",
        action="store_true",
        help="download missing pretrained weights (~5-6 MB each) into models/",
    )
    args = parser.parse_args()

    try:
        import ultralytics
    except ImportError:
        print("ultralytics is not installed - run: pip install -r requirements.txt")
        return 1

    print(f"Ultralytics {ultralytics.__version__} - YOLO smoke test")
    print(f"Weights directory: {MODELS_DIR}\n")
    MODELS_DIR.mkdir(exist_ok=True)

    all_ok = True
    for name in MODEL_FILES:
        weights = MODELS_DIR / name
        if not weights.is_file() and args.download:
            print(f"[{name}] downloading pretrained weights to {weights} ...")
        ok, message = check_model(weights, args.download)
        all_ok &= ok
        print(f"[{name}] {'SUCCESS' if ok else 'FAILED'} - {message}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
