"""Steps 5-7: copy selected images and convert their PNG masks to YOLO-seg labels.

For every row of outputs/dataset_selection/selected_dataset.csv:
  * the original JPG is copied byte-for-byte (no re-encoding, no resizing) to
    data/processed/zju-seg/images/<split>/<image_id>.jpg
  * defective images: the mask is binarised (value encoding detected from the
    data), split into connected regions, each region traced as one polygon,
    lightly simplified with cv2.approxPolyDP and written as
        0 x1 y1 x2 y2 ... xn yn      (normalised 0-1, class 0 = defect)
  * ring-shaped regions keep their interior hole via a zero-width "keyhole"
    bridge (same idea as Ultralytics' merge_multi_segment); --fill-holes disables it
  * normal images: an EMPTY .txt label file is written. Ultralytics treats an
    empty label file as a background (negative) image; writing it explicitly
    lets the validator tell "negative sample" apart from "label missing".

Outputs:
  data/processed/zju-seg/{images,labels}/{train,val,test}/
  outputs/dataset_selection/conversion_per_image.csv
  outputs/dataset_selection/conversion_summary.json

Usage:
    python src/data/convert_masks_to_yolo_seg.py [--epsilon-px 1.0] [--overwrite]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zju_common import (  # noqa: E402
    CONVERSION_CSV,
    CONVERSION_JSON,
    DEFAULT_EPSILON_PX,
    MANIFEST_CSV,
    PROCESSED_DIR,
    PROJECT_ROOT,
    SPLITS,
    binarize_mask,
    mask_to_polygons,
    polygons_to_yolo_lines,
    read_image,
    rel,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epsilon-px", type=float, default=DEFAULT_EPSILON_PX,
                        help="cv2.approxPolyDP tolerance in pixels (0 = no simplification)")
    parser.add_argument("--overwrite", action="store_true",
                        help="delete and rebuild an existing data/processed/zju-seg")
    parser.add_argument("--fill-holes", action="store_true",
                        help="fill interior holes instead of keeping them via keyhole bridges")
    args = parser.parse_args()

    if not MANIFEST_CSV.exists():
        sys.exit(f"{rel(MANIFEST_CSV)} not found - run src/data/select_zju_subset.py first.")
    manifest = pd.read_csv(MANIFEST_CSV, dtype={"image_id": str})
    manifest["source_mask"] = manifest["source_mask"].fillna("")

    if PROCESSED_DIR.exists() and any(PROCESSED_DIR.iterdir()):
        if not args.overwrite:
            sys.exit(f"{rel(PROCESSED_DIR)} already exists. Re-run with --overwrite to rebuild it.")
        # Safety: only ever delete the generated processed folder.
        assert PROCESSED_DIR.resolve().is_relative_to((PROJECT_ROOT / "data" / "processed").resolve())
        shutil.rmtree(PROCESSED_DIR)
    for split in SPLITS:
        (PROCESSED_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (PROCESSED_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    records = []
    for row in tqdm(manifest.itertuples(index=False), total=len(manifest), desc="Converting"):
        src_img = PROJECT_ROOT / row.source_image
        dst_img = PROCESSED_DIR / "images" / row.split / f"{row.image_id}.jpg"
        dst_lbl = PROCESSED_DIR / "labels" / row.split / f"{row.image_id}.txt"
        shutil.copyfile(src_img, dst_img)

        rec = {"image_id": row.image_id, "split": row.split, "group_id": row.group_id,
               "pattern_id": row.pattern_id, "defective": row.defective, "mask_values": "",
               "binarize_rule": "", "foreground_px": 0, "foreground_ratio": 0.0, "instances": 0,
               "raw_points": 0, "kept_points": 0, "holes_bridged": 0, "holes_filled": 0,
               "boxed_tiny_regions": 0,
               "polygon_px_iou": None, "label_file": rel(dst_lbl), "status": "ok"}

        if row.defective == 1:
            mask = read_image(PROJECT_ROOT / row.source_mask)
            fg, values, rule = binarize_mask(mask)
            h, w = fg.shape
            polygons, stats = mask_to_polygons(fg, args.epsilon_px, keep_holes=not args.fill_holes)
            lines = polygons_to_yolo_lines(polygons, w, h)
            # Shape-fidelity check: rasterise the polygons back and compare with the mask.
            raster = np.zeros((h, w), np.uint8)
            cv2.fillPoly(raster, [np.round(p).astype(np.int32) for p in polygons], 1)
            inter = np.logical_and(raster > 0, fg).sum()
            union = np.logical_or(raster > 0, fg).sum()
            rec.update({"mask_values": " ".join(map(str, values)), "binarize_rule": rule,
                        "foreground_px": int(fg.sum()), "foreground_ratio": float(fg.mean()),
                        "instances": len(polygons), "raw_points": stats["raw_points"],
                        "kept_points": stats["kept_points"], "holes_bridged": stats["holes_bridged"],
                        "holes_filled": stats["holes_filled"],
                        "boxed_tiny_regions": stats["boxed_tiny_regions"],
                        "polygon_px_iou": float(inter / union) if union else None})
            if not lines:
                rec["status"] = "ERROR: defective image produced no polygon"
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        else:
            dst_lbl.write_text("", encoding="utf-8")  # negative sample
        records.append(rec)

    df = pd.DataFrame(records)
    df.to_csv(CONVERSION_CSV, index=False)
    d = df[df.defective == 1]
    summary = {
        "epsilon_px": args.epsilon_px,
        "negative_label_convention": "empty .txt file",
        "images_copied": len(df),
        "label_files": len(df),
        "defective_labels": len(d),
        "empty_negative_labels": int((df.defective == 0).sum()),
        "errors": int((df.status != "ok").sum()),
        "total_instances": int(d.instances.sum()),
        "instances_by_split": {s: int(d[d.split == s].instances.sum()) for s in SPLITS},
        "instances_per_defective_image": d.instances.describe().to_dict(),
        "points_per_polygon_mean_after": float(d.kept_points.sum() / max(d.instances.sum(), 1)),
        "points_per_polygon_mean_before": float(d.raw_points.sum() / max(d.instances.sum(), 1)),
        "keep_holes": not args.fill_holes,
        "holes_bridged_total": int(d.holes_bridged.sum()),
        "holes_filled_total": int(d.holes_filled.sum()),
        "boxed_tiny_regions_total": int(d.boxed_tiny_regions.sum()),
        "polygon_vs_mask_pixel_iou": d.polygon_px_iou.describe().to_dict(),
        "mask_value_sets": d.mask_values.value_counts().to_dict(),
        "binarize_rules": d.binarize_rule.value_counts().to_dict(),
        "foreground_ratio": d.foreground_ratio.describe().to_dict(),
    }
    write_json(CONVERSION_JSON, summary)
    print(f"Copied {len(df)} images and wrote {len(df)} label files to {rel(PROCESSED_DIR)}")
    print(f"  instances: {summary['total_instances']} {summary['instances_by_split']}")
    print(f"  mean points/polygon: {summary['points_per_polygon_mean_before']:.1f} -> "
          f"{summary['points_per_polygon_mean_after']:.1f} (epsilon {args.epsilon_px}px)")
    print(f"  polygon/mask pixel IoU: mean {d.polygon_px_iou.mean():.4f}, min {d.polygon_px_iou.min():.4f}")
    print(f"  holes bridged: {summary['holes_bridged_total']}, holes filled: "
          f"{summary['holes_filled_total']}, tiny regions boxed: "
          f"{summary['boxed_tiny_regions_total']}, errors: {summary['errors']}")
    if summary["errors"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
