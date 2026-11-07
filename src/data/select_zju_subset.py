"""Step 4: reproducibly select the 2000 / 300 / 500 experiment subset.

Selection rules
  * split sizes: train 2000, val 300, test 500
  * per split ~90 % defective / 10 % normal
  * group shares: G1 20 %, G2 20 %, G3 25 %, G4 25 %, G5 10 %
    (group membership from XML group_id, cross-checked with ImageSets/Groups)
  * inside every (split, group, status) cell the quota is spread as evenly as
    possible over that group's patterns (XML pattern_id)
  * train/val are drawn from ZJU's official "train" partition and test from the
    official "test" partition, so the test set is also unseen by the benchmark split
  * each candidate is verified before use; invalid candidates are rejected and the
    next candidate from the same (group, pattern, status) bucket replaces it
  * no image (by ID or by SHA-1 content hash) can appear twice
  * fully deterministic for a given dataset + seed

Inputs : outputs/dataset_selection/zju_metadata.csv (from analyze_zju_dataset.py)
Outputs: outputs/dataset_selection/selected_dataset.csv   <- official manifest
         datasets/zju_seg_manifest.csv                     <- identical copy, committed to Git
         outputs/dataset_selection/selection_log.csv      <- rejections/replacements
         outputs/dataset_selection/selection_summary.json/.md

Usage:
    python src/data/select_zju_subset.py [--seed 42]
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zju_common import (  # noqa: E402
    DEFAULT_EPSILON_PX,
    MANIFEST_CSV,
    METADATA_CSV,
    PROJECT_ROOT,
    SEED,
    SELECTION_DIR,
    binarize_mask,
    mask_to_polygons,
    md_table,
    read_image,
    rel,
    write_json,
)

SPLIT_SIZES = {"train": 2000, "val": 300, "test": 500}
DEFECTIVE_FRACTION = 0.90
GROUP_SHARES = {1: 0.20, 2: 0.20, 3: 0.25, 4: 0.25, 5: 0.10}
# Official ZJU partition each experiment split is drawn from.
SPLIT_POOL = {"train": "train", "val": "train", "test": "test"}
# val is filled before train so its quota is never starved by the larger split.
FILL_ORDER = ("test", "val", "train")


def largest_remainder(total: int, weights: dict) -> dict:
    """Integer allocation of `total` proportional to `weights` (ties -> key order)."""
    wsum = sum(weights.values())
    exact = {k: total * w / wsum for k, w in weights.items()}
    alloc = {k: int(v) for k, v in exact.items()}
    left = total - sum(alloc.values())
    order = sorted(weights, key=lambda k: (-(exact[k] - alloc[k]), k))
    for k in order[:left]:
        alloc[k] += 1
    return alloc


def build_targets() -> dict:
    """targets[split][group][status] -> count, status in {'defective', 'normal'}."""
    targets = {}
    for split, size in SPLIT_SIZES.items():
        group_sizes = largest_remainder(size, GROUP_SHARES)
        n_def = round(size * DEFECTIVE_FRACTION)
        def_by_group = largest_remainder(n_def, group_sizes)
        targets[split] = {
            g: {"defective": def_by_group[g], "normal": group_sizes[g] - def_by_group[g]}
            for g in GROUP_SHARES
        }
    return targets


def check_candidate(row: pd.Series, epsilon_px: float) -> str | None:
    """Return a rejection reason, or None if the image is a valid sample."""
    if not row.image_exists:
        return "image missing"
    if not row.image_readable:
        return "image unreadable"
    if row.defective == 1:
        if not row.mask_exists:
            return "defective image without mask"
        mask = read_image(PROJECT_ROOT / row.source_mask)
        if mask is None:
            return "mask unreadable"
        if mask.shape[:2] != (row.image_height, row.image_width):
            return f"mask size {mask.shape[1]}x{mask.shape[0]} != image size"
        fg, _, _ = binarize_mask(mask)
        if not fg.any():
            return "mask has no foreground"
        polygons, _ = mask_to_polygons(fg, epsilon_px)
        if not polygons:
            return "no valid polygon from mask"
    elif row.mask_exists:
        return "normal image with unexpected mask"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epsilon-px", type=float, default=DEFAULT_EPSILON_PX,
                        help="polygon tolerance used to verify defective candidates")
    args = parser.parse_args()

    if not METADATA_CSV.exists():
        sys.exit(f"{rel(METADATA_CSV)} not found - run src/data/analyze_zju_dataset.py first.")
    meta = pd.read_csv(METADATA_CSV, dtype={"image_id": str})
    for col in ("image_exists", "image_readable", "mask_exists"):
        meta[col] = meta[col].astype(str).str.lower() == "true"
    meta["source_mask"] = meta["source_mask"].fillna("")
    meta = meta.sort_values("image_id").reset_index(drop=True)

    # Metadata consistency gate: XML and ImageSets JSON must agree on group/status.
    consistent = (meta.group_id == meta.json_group_id) & \
                 (meta.defective == (meta.json_status == "defect").astype(int))
    if (~consistent).any():
        print(f"Excluding {int((~consistent).sum())} images whose XML and ImageSets metadata disagree.")
    meta = meta[consistent]

    targets = build_targets()
    used_ids: set[str] = set()
    used_hashes: set[str] = set()
    selected, log = [], []

    # Shuffle every (pool, group, status, pattern) bucket once with a stable seed.
    buckets: dict[tuple, list[int]] = {}
    for key, idx in meta.groupby(["official_split", "group_id", "defective", "pattern_id"]).groups.items():
        order = sorted(idx, key=lambda i: meta.at[i, "image_id"])
        random.Random(f"{args.seed}|{key[0]}|{key[1]}|{key[2]}|{key[3]}").shuffle(order)
        buckets[key] = order
    cursors = {k: 0 for k in buckets}

    for split in FILL_ORDER:
        pool = SPLIT_POOL[split]
        for gid in sorted(GROUP_SHARES):
            for status, dval in (("defective", 1), ("normal", 0)):
                quota = targets[split][gid][status]
                patterns = sorted(p for (pl, g, d, p) in buckets if pl == pool and g == gid and d == dval)
                per_pattern = largest_remainder(quota, {p: 1 for p in patterns})
                shortfall = 0
                for pid in patterns:
                    key = (pool, gid, dval, pid)
                    need = per_pattern[pid] + shortfall
                    taken, pending_rejects = 0, []
                    order = buckets[key]
                    while taken < need and cursors[key] < len(order):
                        row = meta.loc[order[cursors[key]]]
                        cursors[key] += 1
                        if row.image_id in used_ids:
                            continue
                        reason = check_candidate(row, args.epsilon_px)
                        if reason is None and row.image_sha1 in used_hashes:
                            reason = "duplicate image content (SHA-1) of an already selected image"
                        if reason:
                            pending_rejects.append(row.image_id)
                            log.append({"event": "rejected", "split": split, "image_id": row.image_id,
                                        "group_id": gid, "pattern_id": pid, "defective": dval,
                                        "reason": reason, "replaced_by": ""})
                            used_ids.add(row.image_id)
                            continue
                        replaces = pending_rejects.pop(0) if pending_rejects else ""
                        if replaces:
                            for entry in log:
                                if entry["image_id"] == replaces and entry["event"] == "rejected":
                                    entry["replaced_by"] = row.image_id
                            log.append({"event": "replacement", "split": split, "image_id": row.image_id,
                                        "group_id": gid, "pattern_id": pid, "defective": dval,
                                        "reason": f"replaces {replaces}", "replaced_by": ""})
                        used_ids.add(row.image_id)
                        used_hashes.add(row.image_sha1)
                        selected.append({**row.to_dict(), "split": split, "replaces_image_id": replaces})
                        taken += 1
                    # A pattern that runs out passes its remaining quota to the next pattern.
                    shortfall = need - taken
                if shortfall:
                    log.append({"event": "shortfall", "split": split, "image_id": "", "group_id": gid,
                                "pattern_id": "", "defective": dval,
                                "reason": f"{shortfall} images could not be filled", "replaced_by": ""})

    sel = pd.DataFrame(selected)
    sel["split"] = pd.Categorical(sel.split, categories=["train", "val", "test"], ordered=True)
    sel = sel.sort_values(["split", "image_id"]).reset_index(drop=True)
    sel["split"] = sel.split.astype(str)
    manifest_cols = ["image_id", "source_image", "source_xml", "source_mask", "split", "group_id",
                     "group_name", "pattern_id", "pattern_name", "defective", "mask_exists",
                     "official_split", "image_sha1", "image_width", "image_height", "replaces_image_id"]
    sel = sel[manifest_cols].rename(columns={"official_split": "zju_official_split"})
    sel["mask_exists"] = sel.mask_exists.astype(bool)
    sel[["image_width", "image_height"]] = sel[["image_width", "image_height"]].astype(int)
    SELECTION_DIR.mkdir(parents=True, exist_ok=True)
    sel.to_csv(MANIFEST_CSV, index=False)
    # Small committed copy: outputs/ is git-ignored but the manifest defines the experiment.
    sel.to_csv(PROJECT_ROOT / "datasets" / "zju_seg_manifest.csv", index=False)
    log_df = pd.DataFrame(log, columns=["event", "split", "image_id", "group_id", "pattern_id",
                                        "defective", "reason", "replaced_by"])
    log_df.to_csv(SELECTION_DIR / "selection_log.csv", index=False)

    # Hard leakage assertions.
    assert sel.image_id.is_unique, "duplicate image_id in selection"
    assert sel.image_sha1.is_unique, "duplicate image content in selection"

    actual = sel.groupby(["split", "group_id", "defective"]).size()
    summary = {"seed": args.seed, "split_sizes_target": SPLIT_SIZES,
               "defective_fraction_target": DEFECTIVE_FRACTION, "group_shares_target": GROUP_SHARES,
               "split_pool": SPLIT_POOL, "targets": targets, "cells": [],
               "rejected": int((log_df.event == "rejected").sum()),
               "replacements": int((log_df.event == "replacement").sum()),
               "shortfalls": int((log_df.event == "shortfall").sum())}
    for split in ("train", "val", "test"):
        for gid in sorted(GROUP_SHARES):
            for status, dval in (("defective", 1), ("normal", 0)):
                summary["cells"].append({"split": split, "group_id": gid, "status": status,
                                         "target": targets[split][gid][status],
                                         "actual": int(actual.get((split, gid, dval), 0))})
    summary["split_actual"] = {s: int((sel.split == s).sum()) for s in ("train", "val", "test")}
    write_json(SELECTION_DIR / "selection_summary.json", summary)

    lines = ["# Subset selection summary", "", f"Seed: {args.seed}", "",
             "| split | group | status | target | actual |", "|---|---|---|---|---|"]
    lines += [f"| {c['split']} | {c['group_id']} | {c['status']} | {c['target']} | {c['actual']} |"
              for c in summary["cells"]]
    lines += ["", f"Totals: {summary['split_actual']}",
              f"Rejected candidates: {summary['rejected']}, replacements: {summary['replacements']}, "
              f"shortfalls: {summary['shortfalls']}", "",
              "## Pattern distribution", "",
              md_table(sel.groupby(["split", "group_id", "pattern_id", "pattern_name", "defective"]).size()
              .unstack(fill_value=0).rename(columns={0: "normal", 1: "defective"})
              .reset_index())]
    (SELECTION_DIR / "selection_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Selected {len(sel)} images -> {rel(MANIFEST_CSV)}")
    for split in ("train", "val", "test"):
        part = sel[sel.split == split]
        print(f"  {split:5s}: {len(part):4d}  defective={int(part.defective.sum()):4d} "
              f"normal={int((part.defective == 0).sum()):3d}  groups={part.group_id.value_counts().sort_index().to_dict()}")
    print(f"Rejected: {summary['rejected']}  Replacements: {summary['replacements']}  "
          f"Shortfalls: {summary['shortfalls']}")


if __name__ == "__main__":
    main()
