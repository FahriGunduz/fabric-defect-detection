"""Run a trained segmentation model on an image, an image folder or a video file.

Example:
    python src/inference/predict_segmentation.py `
        --weights runs/segment/yolo26n_seg_baseline/weights/best.pt `
        --source samples/ --conf 0.25

Annotated results are saved under outputs/predictions/<name>/.
(Live camera / industrial integration is intentionally not part of this sprint.)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from runtime import PROJECT_ROOT, abs_path, enter_project_root, import_torch, select_device  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True, help="image file, image directory or video file")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--name", default=None, help="output sub-folder (default: run name)")
    args = parser.parse_args()

    weights, source = abs_path(args.weights), abs_path(args.source)
    if not weights.exists():
        sys.exit(f"Weights not found: {weights}")
    if source.is_dir():
        kind = "directory"
        if not any(p.suffix.lower() in IMAGE_EXTS for p in source.iterdir()):
            sys.exit(f"No images found in {source}")
    elif source.suffix.lower() in IMAGE_EXTS:
        kind = "image"
    elif source.suffix.lower() in VIDEO_EXTS:
        kind = "video"
    else:
        sys.exit(f"Unsupported source: {source} (expected an image, image folder or video file)")
    if not source.exists():
        sys.exit(f"Source not found: {source}")

    torch = import_torch()
    from ultralytics import YOLO

    enter_project_root()
    device = select_device(torch, args.device)
    model = YOLO(str(weights))
    name = args.name or weights.parent.parent.name
    out_root = PROJECT_ROOT / "outputs" / "predictions"

    n_frames = n_det = 0
    save_dir = None
    for res in model.predict(str(source), conf=args.conf, iou=args.iou, imgsz=args.imgsz, device=device,
                             save=True, save_txt=True, save_conf=True, project=str(out_root), name=name,
                             exist_ok=False, stream=True, verbose=False):
        n_frames += 1
        n_det += len(res.boxes) if res.boxes is not None else 0
        save_dir = res.save_dir
    print(f"{kind}: {n_frames} {'frames' if kind == 'video' else 'images'}, {n_det} defect instances "
          f"(conf >= {args.conf})")
    print(f"Saved to {Path(save_dir).relative_to(PROJECT_ROOT) if save_dir else out_root}")


if __name__ == "__main__":
    main()
