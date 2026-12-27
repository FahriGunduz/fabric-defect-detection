"""Steps 8-9, 11, 13: validate the processed YOLO-seg dataset before any training.

Checks
  image / label / negative counts per split (expected = the manifest's split sizes)
  label format: class IDs, coordinate range, polygons with >= 3 points, parse errors
  missing images, missing labels, orphan labels, unreadable images
  duplicate filenames and duplicate image hashes (within and across splits)
  train/val, train/test, val/test overlap (by image ID and by SHA-1 content)
  consistency with the manifest (split, defective status, hash of the copied file)
  optional: Ultralytics dataset loading (skipped with a warning if PyTorch
  cannot be imported on this machine)

Writes
  outputs/dataset_validation/validation_results.json
  outputs/dataset_validation/dataset_report.md

Exit code 0 only if there are no critical errors. Prints the
"DATASET READY FOR TRAINING" checkpoint on success.

Usage:
    python src/data/validate_segmentation_dataset.py [--data datasets/zju_seg.yaml] [--skip-ultralytics]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zju_common import (  # noqa: E402
    COMMITTED_MANIFEST,
    CONVERSION_JSON,
    MANIFEST_CSV,
    PROJECT_ROOT,
    SELECTION_DIR,
    SPLITS,
    VALIDATION_DIR,
    md_table,
    read_image,
    rel,
    sha1_file,
    write_json,
)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_label(path: Path) -> tuple[list[list[float]], list[str]]:
    """Return (instances, problems) for one YOLO-seg label file."""
    instances, problems = [], []
    try:
        text = path.read_text(encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        return [], [f"unreadable label: {exc}"]
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        try:
            cls = int(parts[0])
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            problems.append(f"line {n}: not numeric")
            continue
        if cls != 0:
            problems.append(f"line {n}: bad class id {cls}")
        if len(coords) % 2:
            problems.append(f"line {n}: odd number of coordinates")
        if len(coords) < 6:
            problems.append(f"line {n}: polygon with < 3 points")
        if any(v < 0.0 or v > 1.0 for v in coords):
            problems.append(f"line {n}: coordinate outside 0-1")
        instances.append(coords)
    return instances, problems


def resolve_dataset(yaml_path: Path) -> tuple[dict, Path]:
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    return cfg, root


def ultralytics_load_check(yaml_path: Path) -> dict:
    """Try to build the Ultralytics dataset objects (requires PyTorch)."""
    try:
        import torch  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return {"status": "skipped", "reason": f"PyTorch cannot be imported: {exc}"}
    try:
        from ultralytics.cfg import get_cfg
        from ultralytics.data import build_yolo_dataset
        from ultralytics.data.utils import check_det_dataset

        os.chdir(PROJECT_ROOT)
        data = check_det_dataset(str(yaml_path))
        cfg = get_cfg(overrides={"task": "segment", "imgsz": 640})
        result = {"status": "ok", "nc": data["nc"], "names": data["names"]}
        for split in SPLITS:
            ds = build_yolo_dataset(cfg, data[split], batch=8, data=data, mode="val", stride=32)
            n_inst = sum(len(lb["cls"]) for lb in ds.labels)
            n_bg = sum(len(lb["cls"]) == 0 for lb in ds.labels)
            result[split] = {"images": len(ds.labels), "instances": int(n_inst), "backgrounds": int(n_bg)}
            sample = ds[0]
            result[split]["sample_masks_shape"] = list(sample["masks"].shape)
        return result
    except Exception as exc:  # noqa: BLE001
        return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="datasets/zju_seg.yaml")
    parser.add_argument("--skip-ultralytics", action="store_true", help="skip the Ultralytics loader check")
    args = parser.parse_args()

    yaml_path = Path(args.data)
    yaml_path = (yaml_path if yaml_path.is_absolute() else Path.cwd() / yaml_path).resolve()
    cfg, root = resolve_dataset(yaml_path)
    critical: list[str] = []
    warnings: list[str] = []

    if cfg.get("names") not in ({0: "defect"}, ["defect"]):
        critical.append(f"dataset YAML names must be {{0: defect}}, got {cfg.get('names')}")

    committed = COMMITTED_MANIFEST
    if not MANIFEST_CSV.exists():
        sys.exit(f"{rel(MANIFEST_CSV)} not found - run the selection step (or unpack the dataset package).")
    if committed is not None and committed.exists() and sha1_file(committed) != sha1_file(MANIFEST_CSV):
        critical.append(f"{rel(MANIFEST_CSV)} differs from the committed {rel(committed)}")
    manifest = pd.read_csv(MANIFEST_CSV, dtype={"image_id": str}).set_index("image_id")
    expected = {s: int((manifest.split == s).sum()) for s in SPLITS}
    per_split: dict[str, dict] = {}
    ids_by_split: dict[str, set[str]] = {}
    hash_by_split: dict[str, dict[str, str]] = {}
    label_problems: list[str] = []
    points_per_poly: list[int] = []

    for split in SPLITS:
        img_dir = root / cfg[split]
        lbl_dir = root / str(cfg[split]).replace("images", "labels", 1)
        images = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in IMG_EXTS) if img_dir.is_dir() else []
        labels = sorted(lbl_dir.glob("*.txt")) if lbl_dir.is_dir() else []
        if not images:
            critical.append(f"{split}: no images found in {rel(img_dir)}")
        img_stems = [p.stem for p in images]
        lbl_stems = {p.stem for p in labels}
        stats = {"images": len(images), "label_files": len(labels), "negative_images": 0,
                 "defective_images": 0, "instances": 0, "unreadable_images": 0,
                 "missing_labels": 0, "orphan_labels": len(lbl_stems - set(img_stems)),
                 "invalid_label_files": 0, "duplicate_filenames": len(img_stems) - len(set(img_stems))}
        hashes: dict[str, str] = {}
        for img in images:
            if read_image(img) is None:
                stats["unreadable_images"] += 1
                critical.append(f"{split}: unreadable image {img.name}")
            h = sha1_file(img)
            if h in hashes:
                critical.append(f"{split}: {img.name} has the same content as {hashes[h]}")
            hashes[h] = img.stem
            lbl = lbl_dir / f"{img.stem}.txt"
            m = manifest.loc[img.stem] if img.stem in manifest.index else None
            if m is None:
                critical.append(f"{split}: {img.name} is not in the manifest")
            elif m.split != split:
                critical.append(f"{split}: {img.name} belongs to split '{m.split}' in the manifest")
            elif m.image_sha1 != h:
                critical.append(f"{split}: {img.name} differs from its raw source file")
            if not lbl.exists():
                stats["missing_labels"] += 1
                if m is not None and m.defective == 1:
                    critical.append(f"{split}: defective image {img.name} has no label file")
                stats["negative_images"] += 1
                continue
            instances, problems = parse_label(lbl)
            if problems:
                stats["invalid_label_files"] += 1
                label_problems += [f"{split}/{lbl.name}: {p}" for p in problems]
            if instances:
                stats["defective_images"] += 1
                stats["instances"] += len(instances)
                points_per_poly += [len(c) // 2 for c in instances]
            else:
                stats["negative_images"] += 1
            if m is not None and bool(instances) != bool(m.defective):
                critical.append(f"{split}: {img.name} label/manifest defective status mismatch")
        if stats["orphan_labels"]:
            critical.append(f"{split}: {stats['orphan_labels']} label files without an image")
        if stats["duplicate_filenames"]:
            critical.append(f"{split}: duplicate filenames")
        if len(images) != expected[split]:
            critical.append(f"{split}: {len(images)} images, manifest lists {expected[split]}")
        per_split[split] = stats
        ids_by_split[split] = set(img_stems)
        hash_by_split[split] = hashes

    if label_problems:
        critical.append(f"{len(label_problems)} label problems (first: {label_problems[0]})")

    overlap = {}
    for a, b in combinations(SPLITS, 2):
        id_ov = len(ids_by_split[a] & ids_by_split[b])
        hash_ov = len(set(hash_by_split[a]) & set(hash_by_split[b]))
        overlap[f"{a}/{b}"] = {"by_id": id_ov, "by_hash": hash_ov}
        if id_ov or hash_ov:
            critical.append(f"LEAKAGE {a}/{b}: {id_ov} shared IDs, {hash_ov} shared image hashes")

    if args.skip_ultralytics:
        loader = {"status": "skipped", "reason": "--skip-ultralytics"}
    else:
        loader = ultralytics_load_check(yaml_path)
    if loader["status"] == "failed":
        critical.append(f"Ultralytics could not load the dataset: {loader['reason']}")
    elif loader["status"] == "skipped":
        warnings.append(f"Ultralytics loader check skipped: {loader['reason']}")

    results = {"dataset_yaml": rel(yaml_path), "dataset_root": rel(root), "expected": expected,
               "splits": per_split, "split_overlap": overlap, "label_problems": label_problems[:200],
               "ultralytics_loader_check": loader, "critical_errors": critical, "warnings": warnings}
    write_json(VALIDATION_DIR / "validation_results.json", results)
    write_report(results, manifest.reset_index(), points_per_poly)

    print(json.dumps({s: per_split[s] for s in SPLITS}, indent=1))
    print(f"Split overlap: {overlap}")
    print(f"Ultralytics loader check: {loader['status']} {loader.get('reason', '')}")
    for w in warnings:
        print(f"WARNING: {w}")
    for c in critical:
        print(f"CRITICAL: {c}")
    print(f"Report: {rel(VALIDATION_DIR / 'dataset_report.md')}")
    total_overlap = sum(v["by_id"] + v["by_hash"] for v in overlap.values())
    if critical:
        print("\nDATASET NOT READY - fix the critical errors above before training.")
        sys.exit(1)
    print("\n" + "=" * 40)
    print("DATASET READY FOR TRAINING\n")
    print(f"Train: {per_split['train']['images']}")
    print(f"Validation: {per_split['val']['images']}")
    print(f"Test: {per_split['test']['images']}\n")
    print("Class:\n0 = defect\n")
    print(f"Critical validation errors: {len(critical)}")
    print(f"Split overlap: {total_overlap}")
    print("=" * 40)


def write_report(results: dict, manifest: pd.DataFrame, points_per_poly: list[int]) -> None:
    """Assemble outputs/dataset_validation/dataset_report.md from measured values only."""
    conv = json.loads(CONVERSION_JSON.read_text(encoding="utf-8")) if CONVERSION_JSON.exists() else {}
    raw = SELECTION_DIR / "raw_dataset_analysis.json"
    raw = json.loads(raw.read_text(encoding="utf-8")) if raw.exists() else {}
    log_path = SELECTION_DIR / "selection_log.csv"
    log = pd.read_csv(log_path, dtype={"image_id": str}) if log_path.exists() else pd.DataFrame()
    sp = results["splits"]
    m = manifest.copy()
    m["status"] = m.defective.map({1: "defective", 0: "normal"})
    order = {"train": 0, "val": 1, "test": 2}

    def pivot(index, columns="split"):
        t = m.pivot_table(index=index, columns=columns, values="image_id", aggfunc="count", fill_value=0)
        t = t[[c for c in sorted(t.columns, key=lambda c: order.get(c, 9))]]
        t["total"] = t.sum(axis=1)
        return t.reset_index()

    L = ["# Dataset report - ZJU-Leaper fabric defect segmentation", "",
         "All numbers below are measured from the generated files.", "",
         "## Source dataset", ""]
    if raw:
        L += [f"- Raw images: {raw['image_files']}, XML annotations: {raw['xml_files']}, "
              f"masks: {raw['mask_files']}",
              f"- Defective: {raw['defective_images']} (with mask: {raw['defective_with_mask']}, "
              f"without mask: {raw['defective_without_mask']})",
              f"- Normal: {raw['normal_images']} (unexpected masks: {raw['normal_with_mask']})",
              f"- Image sizes: {raw['image_sizes']}; image channels: {raw['image_channels']}",
              f"- Mask sizes: {raw['mask_sizes']}; mask channels: {raw['mask_channels']}; "
              f"mask value sets: {raw['mask_unique_value_sets']}",
              f"- Mask/image size mismatches: {raw['mask_image_size_mismatch']}; "
              f"XML vs ImageSets group mismatches: {raw['group_xml_vs_json_mismatch']}",
              f"- Duplicate image contents in the raw dataset (SHA-1): "
              f"{raw['duplicate_image_hash_groups']} groups", ""]
    L += ["## Selected subset", "",
          "| split | images | defective | normal | instances | expected |", "|---|---|---|---|---|---|"]
    for s in SPLITS:
        L.append(f"| {s} | {sp[s]['images']} | {sp[s]['defective_images']} | {sp[s]['negative_images']} | "
                 f"{sp[s]['instances']} | {results['expected'][s]} |")
    total = sum(sp[s]["images"] for s in SPLITS)
    L += ["", f"Total selected images: {total}. Class: `0 = defect` (single class). "
          "Normal images are negatives with an empty label file.", "",
          "Train/val come from ZJU's official *train* partition, test from the official *test* partition.",
          "", "## Group distribution", "", md_table(pivot(["group_id", "group_name", "status"])), "",
          "## Pattern distribution", "", md_table(pivot(["group_id", "pattern_id", "pattern_name"])), ""]
    if conv:
        iou = conv["polygon_vs_mask_pixel_iou"]
        ipi = conv["instances_per_defective_image"]
        fr = conv["foreground_ratio"]
        L += ["## Mask statistics (selected defective images)", "",
              f"- Mask value sets: {conv['mask_value_sets']}",
              f"- Binarisation rule(s): {conv['binarize_rules']}",
              f"- Foreground ratio: mean {fr['mean']:.4f}, median {fr['50%']:.4f}, "
              f"min {fr['min']:.5f}, max {fr['max']:.4f}", "",
              "## Polygon statistics", "",
              f"- Segmentation instances: {conv['total_instances']} {conv['instances_by_split']}",
              f"- Instances per defective image: mean {ipi['mean']:.2f}, max {ipi['max']:.0f}",
              f"- Simplification: cv2.approxPolyDP, epsilon = {conv['epsilon_px']} px; mean points per "
              f"polygon {conv['points_per_polygon_mean_before']:.1f} -> {conv['points_per_polygon_mean_after']:.1f}",
              f"- Points per polygon in labels: min {min(points_per_poly)}, max {max(points_per_poly)}",
              f"- Interior holes kept via keyhole bridge: {conv['holes_bridged_total']}; "
              f"filled: {conv['holes_filled_total']}",
              f"- Tiny (1-px wide) regions represented by their pixel box: {conv['boxed_tiny_regions_total']}",
              f"- Rasterised polygon vs. original mask pixel IoU: mean {iou['mean']:.4f}, "
              f"min {iou['min']:.4f}", ""]
    rejected = log[log.event == "rejected"] if not log.empty else log
    replaced = log[log.event == "replacement"] if not log.empty else log
    L += ["## Missing masks, rejections and replacements", "",
          f"- Selected defective images with a mask: {int(m[m.defective == 1].mask_exists.sum())} / "
          f"{int((m.defective == 1).sum())}",
          f"- Selected normal images with an unexpected mask: {int(m[m.defective == 0].mask_exists.sum())}",
          f"- Rejected candidates: {len(rejected)}", f"- Replacement samples: {len(replaced)}"]
    if len(rejected):
        L += ["", md_table(rejected[["split", "image_id", "reason", "replaced_by"]])]
    L += ["", "## Duplicate and leakage checks", "",
          "| check | train/val | train/test | val/test |", "|---|---|---|---|",
          "| shared image IDs | " + " | ".join(str(results["split_overlap"][k]["by_id"])
                                           for k in ("train/val", "train/test", "val/test")) + " |",
          "| shared image hashes | " + " | ".join(str(results["split_overlap"][k]["by_hash"])
                                              for k in ("train/val", "train/test", "val/test")) + " |", "",
          "- Duplicate filenames within splits: " +
          ", ".join(f"{s}={sp[s]['duplicate_filenames']}" for s in SPLITS),
          "- Unreadable images: " + ", ".join(f"{s}={sp[s]['unreadable_images']}" for s in SPLITS),
          "- Invalid label files: " + ", ".join(f"{s}={sp[s]['invalid_label_files']}" for s in SPLITS),
          "- Orphan labels: " + ", ".join(f"{s}={sp[s]['orphan_labels']}" for s in SPLITS),
          f"- Ultralytics loader check: {results['ultralytics_loader_check']['status']}"
          + (f" ({results['ultralytics_loader_check'].get('reason')})"
             if results["ultralytics_loader_check"].get("reason") else ""), "",
          "## Validation result", "",
          f"- Critical errors: {len(results['critical_errors'])}",
          *[f"  - {c}" for c in results["critical_errors"]],
          f"- Warnings: {len(results['warnings'])}", *[f"  - {w}" for w in results["warnings"]], ""]
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    (VALIDATION_DIR / "dataset_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
