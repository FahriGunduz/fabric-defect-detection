"""Full-dataset manifest: use every valid defective ZJU-Leaper image.

Split rules
  * train = ZJU's official "train" partition: ALL valid defective images, plus the
    same number of normal (defect-free) images per (group, pattern) cell (1:1)
  * val / test = ZJU's official "test" partition, split 50 / 50 inside every
    (group, pattern, defective) cell, so both keep the real defect/normal ratio
  * every candidate is checked with the same rules as the baseline selection
    (select_zju_subset.check_candidate); invalid images are skipped and logged
  * no image (by ID or SHA-1 content hash) can appear twice; the test pool is
    processed first so a duplicate is always removed from the training side
  * fully deterministic for a given dataset + seed

Inputs : outputs/dataset_selection/zju_metadata.csv (from analyze_zju_dataset.py)
Outputs: outputs/dataset_selection_full/selected_dataset.csv   <- manifest
         outputs/dataset_selection_full/selection_log.csv
         outputs/dataset_selection_full/selection_summary.json/.md

Usage (the ZJU_DATASET=full profile is set automatically for this script):
    python src/data/select_zju_full.py [--seed 42]
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

os.environ["ZJU_DATASET"] = "full"

import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_zju_subset import check_candidate  # noqa: E402
from zju_common import (  # noqa: E402
    DEFAULT_EPSILON_PX,
    MANIFEST_CSV,
    METADATA_CSV,
    SEED,
    SELECTION_DIR,
    md_table,
    rel,
    write_json,
)

MANIFEST_COLS = ["image_id", "source_image", "source_xml", "source_mask", "split", "group_id",
                 "group_name", "pattern_id", "pattern_name", "defective", "mask_exists",
                 "official_split", "image_sha1", "image_width", "image_height", "replaces_image_id"]


def shuffled(rows: pd.DataFrame, seed: int, key: tuple) -> list[int]:
    order = sorted(rows.index, key=lambda i: rows.at[i, "image_id"])
    random.Random(f"{seed}|" + "|".join(map(str, key))).shuffle(order)
    return order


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

    consistent = (meta.group_id == meta.json_group_id) & \
                 (meta.defective == (meta.json_status == "defect").astype(int))
    if (~consistent).any():
        print(f"Excluding {int((~consistent).sum())} images whose XML and ImageSets metadata disagree.")
    meta = meta[consistent]

    used_hashes: set[str] = set()
    log: list[dict] = []

    def accept(row: pd.Series, pool: str) -> bool:
        reason = check_candidate(row, args.epsilon_px)
        if reason is None and row.image_sha1 in used_hashes:
            reason = "duplicate image content (SHA-1) of an already selected image"
        if reason:
            log.append({"event": "rejected", "pool": pool, "image_id": row.image_id,
                        "group_id": row.group_id, "pattern_id": row.pattern_id,
                        "defective": row.defective, "reason": reason})
            return False
        used_hashes.add(row.image_sha1)
        return True

    selected: list[dict] = []

    # 1) official test -> val / test, 50/50 per (group, pattern, defective) cell.
    test_pool = meta[meta.official_split == "test"]
    for key, cell in tqdm(test_pool.groupby(["group_id", "pattern_id", "defective"]), desc="test pool"):
        valid = [i for i in shuffled(cell, args.seed, ("test",) + key) if accept(cell.loc[i], "test")]
        half = len(valid) // 2
        for n, i in enumerate(valid):
            selected.append({**cell.loc[i].to_dict(), "split": "val" if n < half else "test"})

    # 2) official train -> all defective + the same number of normal images per cell.
    train_pool = meta[meta.official_split == "train"]
    for key, cell in tqdm(train_pool.groupby(["group_id", "pattern_id"]), desc="train pool"):
        n_def = 0
        for i in shuffled(cell[cell.defective == 1], args.seed, ("train", 1) + key):
            if accept(cell.loc[i], "train"):
                selected.append({**cell.loc[i].to_dict(), "split": "train"})
                n_def += 1
        n_norm = 0
        for i in shuffled(cell[cell.defective == 0], args.seed, ("train", 0) + key):
            if n_norm == n_def:
                break
            if accept(cell.loc[i], "train"):
                selected.append({**cell.loc[i].to_dict(), "split": "train"})
                n_norm += 1
        if n_norm < n_def:
            log.append({"event": "shortfall", "pool": "train", "image_id": "", "group_id": key[0],
                        "pattern_id": key[1], "defective": 0,
                        "reason": f"only {n_norm} normal images for {n_def} defective"})

    sel = pd.DataFrame(selected)
    sel["replaces_image_id"] = ""
    sel["split"] = pd.Categorical(sel.split, categories=["train", "val", "test"], ordered=True)
    sel = sel.sort_values(["split", "image_id"]).reset_index(drop=True)
    sel["split"] = sel.split.astype(str)
    sel = sel[MANIFEST_COLS].rename(columns={"official_split": "zju_official_split"})
    sel["mask_exists"] = sel.mask_exists.astype(bool)
    sel[["image_width", "image_height"]] = sel[["image_width", "image_height"]].astype(int)

    assert sel.image_id.is_unique, "duplicate image_id in selection"
    assert sel.image_sha1.is_unique, "duplicate image content in selection"

    SELECTION_DIR.mkdir(parents=True, exist_ok=True)
    sel.to_csv(MANIFEST_CSV, index=False)
    log_df = pd.DataFrame(log, columns=["event", "pool", "image_id", "group_id", "pattern_id",
                                        "defective", "reason"])
    log_df.to_csv(SELECTION_DIR / "selection_log.csv", index=False)

    counts = (sel.groupby(["split", "defective"]).size().unstack(fill_value=0)
              .rename(columns={0: "normal", 1: "defective"}).reindex(["train", "val", "test"]))
    counts["total"] = counts.sum(axis=1)
    summary = {"seed": args.seed, "rules": "train = official train (all defective + 1:1 normal); "
                                           "val/test = official test split 50/50 per cell",
               "splits": {s: {k: int(v) for k, v in counts.loc[s].items()} for s in counts.index},
               "rejected": int((log_df.event == "rejected").sum()),
               "rejection_reasons": log_df[log_df.event == "rejected"].reason.value_counts().to_dict(),
               "shortfalls": int((log_df.event == "shortfall").sum())}
    write_json(SELECTION_DIR / "selection_summary.json", summary)
    lines = ["# Full-dataset selection summary", "", f"Seed: {args.seed}", "", summary["rules"], "",
             md_table(counts.reset_index()), "",
             f"Rejected candidates: {summary['rejected']} {summary['rejection_reasons']}",
             f"Shortfalls: {summary['shortfalls']}", "", "## Pattern distribution", "",
             md_table(sel.groupby(["split", "group_id", "pattern_id", "pattern_name", "defective"]).size()
                      .unstack(fill_value=0).rename(columns={0: "normal", 1: "defective"}).reset_index())]
    (SELECTION_DIR / "selection_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Selected {len(sel)} images -> {rel(MANIFEST_CSV)}")
    print(counts.to_string())
    print(f"Rejected: {summary['rejected']} {summary['rejection_reasons']}  Shortfalls: {summary['shortfalls']}")


if __name__ == "__main__":
    main()
