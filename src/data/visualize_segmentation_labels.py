"""Step 10: draw the generated YOLO polygons over a small QC sample of images.

Picks ~30 samples (seeded) spread over train/val/test, all five groups, as many
patterns as possible, and both normal and defective images. Each preview shows
    original image | YOLO polygons drawn on the image | original ZJU mask
so a human can confirm that the polygons match the source annotation.

Output: outputs/dataset_validation/overlays/<split>_<image_id>.jpg

Usage:
    python src/data/visualize_segmentation_labels.py [--num 30] [--seed 42]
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zju_common import (  # noqa: E402
    MANIFEST_CSV,
    PROCESSED_DIR,
    PROJECT_ROOT,
    SEED,
    VALIDATION_DIR,
    read_image,
    rel,
    write_image,
)

SPLIT_SHARE = {"train": 0.4, "val": 0.25, "test": 0.35}


def load_polygons(label_path: Path, w: int, h: int) -> list[np.ndarray]:
    polys = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        vals = line.split()
        if len(vals) < 7:
            continue
        xy = np.array(vals[1:], dtype=np.float64).reshape(-1, 2) * [w, h]
        polys.append(np.round(xy).astype(np.int32))
    return polys


def pick_samples(manifest: pd.DataFrame, num: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    picks = []
    for split, share in SPLIT_SHARE.items():
        part = manifest[manifest.split == split]
        n = max(1, round(num * share))
        n_normal = max(1, round(n * 0.15))
        normals = part[part.defective == 0]
        picks += rng.sample(list(normals.index), min(n_normal, len(normals)))
        # Defective: round-robin over (group, pattern) so the sample covers fabrics widely.
        cells = sorted(part[part.defective == 1].groupby(["group_id", "pattern_id"]).groups.items())
        rng.shuffle(cells)
        need = n - min(n_normal, len(normals))
        for _, idx in cells[:need]:
            picks.append(rng.choice(sorted(idx)))
    return manifest.loc[picks]


def to_bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num", type=int, default=30)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    manifest = pd.read_csv(MANIFEST_CSV, dtype={"image_id": str})
    manifest["source_mask"] = manifest["source_mask"].fillna("")
    out_dir = VALIDATION_DIR / "overlays"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    samples = pick_samples(manifest, args.num, args.seed)
    for row in samples.itertuples(index=False):
        img = to_bgr(read_image(PROCESSED_DIR / "images" / row.split / f"{row.image_id}.jpg"))
        h, w = img.shape[:2]
        polys = load_polygons(PROCESSED_DIR / "labels" / row.split / f"{row.image_id}.txt", w, h)

        overlay = img.copy()
        fill = img.copy()
        for i, p in enumerate(polys):
            color = [(0, 0, 255), (0, 200, 255), (255, 0, 255), (0, 255, 0)][i % 4]
            cv2.fillPoly(fill, [p], color)
            cv2.polylines(overlay, [p], True, color, 1, cv2.LINE_AA)
        overlay = cv2.addWeighted(fill, 0.35, overlay, 0.65, 0)
        for i, p in enumerate(polys):
            cv2.polylines(overlay, [p], True, [(0, 0, 255), (0, 200, 255), (255, 0, 255), (0, 255, 0)][i % 4],
                          1, cv2.LINE_AA)

        if row.source_mask:
            mask = to_bgr(read_image(PROJECT_ROOT / row.source_mask))
        else:
            mask = np.zeros_like(img)
            cv2.putText(mask, "no mask (normal)", (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (200, 200, 200), 2)

        panel = np.hstack([img, overlay, mask])
        bar = np.full((40, panel.shape[1], 3), 30, np.uint8)
        status = "defective" if row.defective else "normal"
        text = (f"{row.split} | {row.image_id} | G{row.group_id} | P{row.pattern_id} {row.pattern_name} | "
                f"{status} | instances: {len(polys)}")
        cv2.putText(bar, text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        write_image(out_dir / f"{row.split}_{row.image_id}.jpg", np.vstack([bar, panel]))

    summary = samples.groupby(["split", "defective"]).size().to_dict()
    print(f"Wrote {len(samples)} previews to {rel(out_dir)}")
    print(f"  per split/defective: {summary}")
    print(f"  groups: {sorted(samples.group_id.unique().tolist())}, "
          f"patterns: {samples.pattern_id.nunique()} distinct")


if __name__ == "__main__":
    main()
