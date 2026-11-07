"""Step 1-3: inspect the raw ZJU-Leaper dataset and build the candidate table.

Reads (never modifies) Images/, Annotations/ and ImageSets/ and writes:
  outputs/dataset_selection/zju_metadata.csv      one row per image (candidate table)
  outputs/dataset_selection/raw_dataset_analysis.json
  outputs/dataset_selection/raw_dataset_analysis.md

Usage (from the project root):
    python src/data/analyze_zju_dataset.py [--raw-dir PATH] [--workers 8]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zju_common import (  # noqa: E402
    METADATA_CSV,
    SELECTION_DIR,
    binarize_mask,
    find_raw_dir,
    load_split_json,
    parse_xml,
    read_image,
    rel,
    sha1_file,
    write_json,
)


def inspect_image(path: Path) -> dict:
    out = {"image_exists": path.exists(), "image_readable": False,
           "image_width": None, "image_height": None, "image_channels": None, "image_sha1": None}
    if not out["image_exists"]:
        return out
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            out["image_width"], out["image_height"] = im.size
            out["image_channels"] = len(im.getbands())
        out["image_sha1"] = sha1_file(path)
        out["image_readable"] = True
    except Exception:  # noqa: BLE001 - corrupt file is reported, not fatal
        pass
    return out


def inspect_mask(path: Path) -> dict:
    out = {"mask_exists": path.exists(), "mask_readable": False, "mask_width": None,
           "mask_height": None, "mask_channels": None, "mask_unique_values": None,
           "mask_foreground_ratio": None, "mask_components": None}
    if not out["mask_exists"]:
        return out
    mask = read_image(path)
    if mask is None:
        return out
    fg, values, _ = binarize_mask(mask)
    n_labels, _ = cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)
    out.update({
        "mask_readable": True,
        "mask_height": mask.shape[0],
        "mask_width": mask.shape[1],
        "mask_channels": 1 if mask.ndim == 2 else mask.shape[2],
        "mask_unique_values": " ".join(str(v) for v in values),
        "mask_foreground_ratio": float(fg.mean()),
        "mask_components": int(n_labels - 1),
    })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=None, help="ZJU-Leaper root (auto-detected if omitted)")
    parser.add_argument("--workers", type=int, default=8, help="I/O threads")
    args = parser.parse_args()

    raw = find_raw_dir(args.raw_dir)
    print(f"Raw dataset: {raw}")
    img_dir, xml_dir, mask_dir = raw / "Images", raw / "Annotations" / "xmls", raw / "Annotations" / "masks"

    image_files = {p.stem for p in img_dir.glob("*.jpg")}
    xml_files = sorted(xml_dir.glob("*.xml"))
    mask_files = {p.stem for p in mask_dir.glob("*.png")}
    print(f"Images: {len(image_files)}  XMLs: {len(xml_files)}  Masks: {len(mask_files)}")

    # Official ZJU ImageSets membership
    total_json = load_split_json(raw / "ImageSets" / "total.json")
    group_json: dict[str, int] = {}
    for gfile in sorted((raw / "ImageSets" / "Groups").glob("group*.json")):
        gid = int(gfile.stem.replace("group", ""))
        for image_id in load_split_json(gfile):
            group_json[image_id] = gid
    pattern_json: dict[str, int] = {}
    for pfile in sorted((raw / "ImageSets" / "Patterns").glob("pattern*.json")):
        pid = int(pfile.stem.replace("pattern", ""))
        for image_id in load_split_json(pfile):
            pattern_json[image_id] = pid

    rows = []
    for xml_path in tqdm(xml_files, desc="Parsing XML"):
        meta = parse_xml(xml_path)
        image_id = xml_path.stem
        status, official_split = total_json.get(image_id, (None, None))
        rows.append({
            "image_id": image_id,
            "source_image": rel(img_dir / f"{image_id}.jpg"),
            "source_xml": rel(xml_path),
            "source_mask": rel(mask_dir / f"{image_id}.png") if image_id in mask_files else "",
            **meta,
            "json_group_id": group_json.get(image_id),
            "json_pattern_id": pattern_json.get(image_id),
            "json_status": status,
            "official_split": official_split,
        })
    df = pd.DataFrame(rows)

    with ThreadPoolExecutor(args.workers) as pool:
        img_info = list(tqdm(pool.map(lambda i: inspect_image(img_dir / f"{i}.jpg"), df.image_id),
                             total=len(df), desc="Inspecting images"))
        mask_info = list(tqdm(pool.map(lambda i: inspect_mask(mask_dir / f"{i}.png"), df.image_id),
                              total=len(df), desc="Inspecting masks"))
    df = pd.concat([df, pd.DataFrame(img_info), pd.DataFrame(mask_info)], axis=1)

    # Consistency flags
    df["group_consistent"] = df.group_id == df.json_group_id
    df["pattern_consistent"] = df.pattern_id == df.json_pattern_id
    df["status_consistent"] = df.defective == (df.json_status == "defect").astype(int)
    df["mask_matches_image"] = (
        df.mask_exists & (df.mask_width == df.image_width) & (df.mask_height == df.image_height)
    )

    SELECTION_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(METADATA_CSV, index=False)

    defective = df.defective == 1
    dup_hashes = df[df.image_sha1.notna()].groupby("image_sha1").image_id.apply(list)
    dup_groups = [ids for ids in dup_hashes if len(ids) > 1]
    orphan_masks = sorted(mask_files - set(df.image_id))
    orphan_images = sorted(image_files - set(df.image_id))
    mask_ok = df[df.mask_readable]
    value_sets = Counter(mask_ok.mask_unique_values)

    summary = {
        "raw_dir": str(raw),
        "image_files": len(image_files),
        "xml_files": len(xml_files),
        "mask_files": len(mask_files),
        "images_without_xml": len(orphan_images),
        "masks_without_xml": len(orphan_masks),
        "xml_without_image": int((~df.image_exists).sum()),
        "unreadable_images": int((df.image_exists & ~df.image_readable).sum()),
        "defective_images": int(defective.sum()),
        "normal_images": int((~defective).sum()),
        "defective_with_mask": int((defective & df.mask_exists).sum()),
        "defective_without_mask": int((defective & ~df.mask_exists).sum()),
        "normal_with_mask": int((~defective & df.mask_exists).sum()),
        "normal_without_mask": int((~defective & ~df.mask_exists).sum()),
        "mask_image_size_mismatch": int((df.mask_exists & ~df.mask_matches_image).sum()),
        "defective_masks_empty": int((defective & (df.mask_foreground_ratio == 0)).sum()),
        "group_xml_vs_json_mismatch": int((~df.group_consistent).sum()),
        "pattern_xml_vs_json_mismatch": int((~df.pattern_consistent).sum()),
        "status_xml_vs_json_mismatch": int((~df.status_consistent).sum()),
        "image_sizes": {f"{int(w)}x{int(h)}": int(n) for (w, h), n in
                        df.groupby(["image_width", "image_height"]).size().items()},
        "image_channels": {str(int(k)): int(v) for k, v in df.image_channels.value_counts().items()},
        "mask_sizes": {f"{int(w)}x{int(h)}": int(n) for (w, h), n in
                       mask_ok.groupby(["mask_width", "mask_height"]).size().items()},
        "mask_channels": {str(int(k)): int(v) for k, v in mask_ok.mask_channels.value_counts().items()},
        "mask_unique_value_sets": dict(value_sets.most_common(20)),
        "mask_foreground_ratio": mask_ok.mask_foreground_ratio.describe().to_dict(),
        "mask_components": mask_ok.mask_components.describe().to_dict(),
        "duplicate_image_hash_groups": len(dup_groups),
        "duplicate_image_hash_examples": dup_groups[:20],
        "groups": (
            df.groupby(["group_id", "group_name", "defective"]).size().unstack(fill_value=0)
            .rename(columns={0: "normal", 1: "defective"}).reset_index().to_dict("records")
        ),
        "patterns": (
            df.groupby(["group_id", "pattern_id", "pattern_name", "defective"]).size()
            .unstack(fill_value=0).rename(columns={0: "normal", 1: "defective"})
            .reset_index().to_dict("records")
        ),
    }
    write_json(SELECTION_DIR / "raw_dataset_analysis.json", summary)

    lines = ["# ZJU-Leaper raw dataset analysis", "", f"Raw dataset: `{raw}`", "",
             "| Item | Value |", "|---|---|"]
    for key, val in summary.items():
        if isinstance(val, (int, str)):
            lines.append(f"| {key} | {val} |")
    lines += ["", f"Image sizes: {summary['image_sizes']}", f"Image channels: {summary['image_channels']}",
              f"Mask sizes: {summary['mask_sizes']}", f"Mask channels: {summary['mask_channels']}",
              f"Mask unique-value sets: {summary['mask_unique_value_sets']}", "",
              "## Groups", "", "| group_id | group_name | normal | defective |", "|---|---|---|---|"]
    lines += [f"| {g['group_id']} | {g['group_name']} | {g.get('normal', 0)} | {g.get('defective', 0)} |"
              for g in summary["groups"]]
    lines += ["", "## Patterns", "", "| group_id | pattern_id | pattern_name | normal | defective |",
              "|---|---|---|---|---|"]
    lines += [f"| {p['group_id']} | {p['pattern_id']} | {p['pattern_name']} | {p.get('normal', 0)} | "
              f"{p.get('defective', 0)} |" for p in summary["patterns"]]
    (SELECTION_DIR / "raw_dataset_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(f"  {k}: {v}" for k, v in summary.items() if isinstance(v, (int, str))))
    print(f"\nCandidate table: {rel(METADATA_CSV)}")


if __name__ == "__main__":
    main()
