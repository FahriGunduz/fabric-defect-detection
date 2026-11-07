"""Save presentation-ready TEST prediction examples for a final model.

Run only after the model has been evaluated (best.pt is final). Every test image
is predicted once (conf 0.25 by default), compared with its ground truth, and
put into one category:
  success         defective image, predicted-vs-GT mask IoU >= 0.5
  false_positive  normal image with at least one predicted defect
  false_negative  defective image with no predicted defect
  difficult       patterned/printed fabric (groups 3-5) with prediction IoU < 0.5
A small reproducible subset (seeded) of each category is drawn as
  original | ground truth (green) | prediction (red, with confidences)

Output: outputs/evaluation/sample_predictions/<tag>/<category>_<image_id>.jpg
        outputs/evaluation/sample_predictions/<tag>/per_image_results.csv

Usage:
    python src/evaluation/visualize_test_predictions.py `
        --weights runs/segment/yolo26n_seg_baseline/weights/best.pt
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from runtime import PROJECT_ROOT, abs_path, enter_project_root, import_torch, select_device  # noqa: E402
from zju_common import MANIFEST_CSV, PROCESSED_DIR, SEED, read_image, write_image  # noqa: E402

PATTERNED_GROUPS = {3, 4, 5}


def gt_polygons(label: Path, w: int, h: int) -> list[np.ndarray]:
    polys = []
    for line in label.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if len(v) >= 7:
            polys.append(np.round(np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32))
    return polys


def draw(img: np.ndarray, polys: list[np.ndarray], color, labels: list[str] | None = None) -> np.ndarray:
    out, fill = img.copy(), img.copy()
    for p in polys:
        if len(p) >= 3:
            cv2.fillPoly(fill, [p], color)
    out = cv2.addWeighted(fill, 0.4, out, 0.6, 0)
    for i, p in enumerate(polys):
        if len(p) >= 3:
            cv2.polylines(out, [p], True, color, 2, cv2.LINE_AA)
            if labels:
                x, y = p.min(axis=0)
                cv2.putText(out, labels[i], (int(x), max(15, int(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--per-category", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    weights = abs_path(args.weights)
    tag = args.tag or weights.parent.parent.name.replace("_baseline", "")
    torch = import_torch()
    from ultralytics import YOLO

    enter_project_root()
    device = select_device(torch, args.device)
    model = YOLO(str(weights))
    manifest = pd.read_csv(MANIFEST_CSV, dtype={"image_id": str})
    test = manifest[manifest.split == "test"].sort_values("image_id")

    rows, cache = [], {}
    for r in test.itertuples(index=False):
        img_path = PROCESSED_DIR / "images" / "test" / f"{r.image_id}.jpg"
        img = read_image(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        h, w = img.shape[:2]
        gt = gt_polygons(PROCESSED_DIR / "labels" / "test" / f"{r.image_id}.txt", w, h)
        res = model.predict(img, conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)[0]
        pred = [np.round(p).astype(np.int32) for p in (res.masks.xy if res.masks is not None else [])]
        confs = res.boxes.conf.tolist() if res.boxes is not None else []
        gt_m, pr_m = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
        cv2.fillPoly(gt_m, [p for p in gt if len(p) >= 3], 1)
        if pred:
            cv2.fillPoly(pr_m, [p for p in pred if len(p) >= 3], 1)
        union = np.logical_or(gt_m, pr_m).sum()
        iou = float(np.logical_and(gt_m, pr_m).sum() / union) if union else None
        if r.defective == 0:
            cat = "false_positive" if pred else "true_negative"
        elif not pred:
            cat = "false_negative"
        elif iou is not None and iou >= 0.5:
            cat = "success"
        else:
            cat = "low_iou"
        rows.append({"image_id": r.image_id, "group_id": r.group_id, "pattern_id": r.pattern_id,
                     "pattern_name": r.pattern_name, "defective": r.defective, "gt_instances": len(gt),
                     "pred_instances": len(pred), "max_conf": max(confs) if confs else None,
                     "image_mask_iou": iou, "category": cat})
        cache[r.image_id] = (img, gt, pred, confs)

    df = pd.DataFrame(rows)
    out_dir = PROJECT_ROOT / "outputs" / "evaluation" / "sample_predictions" / tag
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    df.to_csv(out_dir / "per_image_results.csv", index=False)

    rng = random.Random(args.seed)
    chosen: dict[str, list[str]] = {}
    for cat in ("success", "false_positive", "false_negative"):
        ids = sorted(df[df.category == cat].image_id)
        chosen[cat] = rng.sample(ids, min(args.per_category, len(ids)))
    hard = df[(df.defective == 1) & df.group_id.isin(PATTERNED_GROUPS) & (df.image_mask_iou.fillna(0) < 0.5)]
    chosen["difficult"] = sorted(rng.sample(sorted(hard.image_id), min(args.per_category, len(hard))))

    meta = df.set_index("image_id")
    for cat, ids in chosen.items():
        for iid in ids:
            img, gt, pred, confs = cache[iid]
            row = meta.loc[iid]
            panel = np.hstack([img, draw(img, gt, (0, 200, 0)),
                               draw(img, pred, (0, 0, 255), [f"{c:.2f}" for c in confs])])
            bar = np.full((40, panel.shape[1], 3), 30, np.uint8)
            iou_txt = f"{row.image_mask_iou:.2f}" if pd.notna(row.image_mask_iou) else "n/a"
            cv2.putText(bar, f"{tag} | {cat} | {iid} | G{row.group_id} {row.pattern_name} | "
                             f"GT {row.gt_instances} / pred {row.pred_instances} | IoU {iou_txt}",
                        (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            write_image(out_dir / f"{cat}_{iid}.jpg", np.vstack([bar, panel]))

    print(df.category.value_counts().to_string())
    print(f"Saved {sum(len(v) for v in chosen.values())} examples to {out_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
