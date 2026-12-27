"""Shared paths, constants and helpers for the ZJU-Leaper data pipeline.

The raw dataset is read-only for every script in this project: files under
``Images/``, ``Annotations/`` and ``ImageSets/`` are only ever opened for reading.
"""

from __future__ import annotations

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Raw dataset locations that are searched, in order, when --raw-dir is not given.
RAW_DIR_CANDIDATES = [
    PROJECT_ROOT / "data" / "raw" / "ZJU-Leaper",
    PROJECT_ROOT / "ZJU-Leaper",
    PROJECT_ROOT / "Dataset",
]

# Dataset profile: unset = the 2000/300/500 baseline subset, ZJU_DATASET=full = the
# full-dataset build (src/data/select_zju_full.py) with its own output folders.
FULL_DATASET = os.environ.get("ZJU_DATASET", "").lower() == "full"
_SUFFIX = "_full" if FULL_DATASET else ""

# The raw-data analysis is profile-independent and always lives in the baseline folder.
METADATA_CSV = PROJECT_ROOT / "outputs" / "dataset_selection" / "zju_metadata.csv"
SELECTION_DIR = PROJECT_ROOT / "outputs" / f"dataset_selection{_SUFFIX}"
VALIDATION_DIR = PROJECT_ROOT / "outputs" / f"dataset_validation{_SUFFIX}"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / ("zju-seg-full" if FULL_DATASET else "zju-seg")
# Small committed copy of the baseline manifest; the full manifest is not committed.
COMMITTED_MANIFEST = None if FULL_DATASET else PROJECT_ROOT / "datasets" / "zju_seg_manifest.csv"
MANIFEST_CSV = SELECTION_DIR / "selected_dataset.csv"
CONVERSION_CSV = SELECTION_DIR / "conversion_per_image.csv"
CONVERSION_JSON = SELECTION_DIR / "conversion_summary.json"

SPLITS = ("train", "val", "test")
CLASS_NAMES = {0: "defect"}
SEED = 42
# approxPolyDP tolerance in pixels (512x512 images). 0.5 px keeps even thin/small
# defects near pixel-exact (1.0 px dropped some thin defects to ~0.87 IoU).
DEFAULT_EPSILON_PX = 0.5


def find_raw_dir(raw_dir: str | Path | None = None) -> Path:
    """Return the raw ZJU-Leaper root (the folder that contains Images/)."""
    candidates = [Path(raw_dir)] if raw_dir else RAW_DIR_CANDIDATES
    for cand in candidates:
        cand = cand if cand.is_absolute() else (Path.cwd() / cand)
        if (cand / "Images").is_dir() and (cand / "Annotations" / "xmls").is_dir():
            return cand.resolve()
    tried = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"ZJU-Leaper dataset not found. Tried:\n  {tried}")


def parse_xml(xml_path: Path) -> dict:
    """Parse one ZJU-Leaper annotation XML into a flat dict."""
    root = ET.parse(xml_path).getroot()

    def text(tag: str) -> str | None:
        node = root.find(tag)
        return node.text.strip() if node is not None and node.text else None

    return {
        "filename": text("filename"),
        "pattern_id": int(text("pattern_id")),
        "pattern_name": text("pattern_name"),
        "group_id": int(text("group_id")),
        "group_name": text("group_name"),
        "defective": int(text("defective")),
        "mask_filename": text("mask_filename"),
        "xml_bbox_count": len(root.findall("bbox")),
    }


def load_split_json(path: Path) -> dict[str, tuple[str, str]]:
    """Map image_id -> (status, official_split) from a ZJU ImageSets JSON file.

    status is 'normal' or 'defect'; official_split is 'train' or 'test'.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, tuple[str, str]] = {}
    for status, parts in data.items():
        for official_split, ids in parts.items():
            for image_id in ids:
                out[str(image_id)] = (status, official_split)
    return out


def sha1_file(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def read_image(path: Path) -> np.ndarray | None:
    """Read an image without any conversion (handles non-ASCII Windows paths)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, image)
    if not ok:
        raise IOError(f"Could not encode {path}")
    buf.tofile(str(path))


def binarize_mask(mask: np.ndarray) -> tuple[np.ndarray, list[int], str]:
    """Convert a raw ZJU mask into a boolean foreground map.

    The value encoding is detected from the data instead of being assumed:
      * 1 unique value   -> empty mask (no foreground)
      * 2 unique values  -> background = smaller value, foreground = larger value
      * more values      -> anti-aliased/grey mask, foreground = value > midpoint
    Multi-channel masks are reduced with max() over channels.
    Returns (foreground, unique_values, rule_description).
    """
    if mask.ndim == 3:
        mask = mask.max(axis=2)
    values = [int(v) for v in np.unique(mask)]
    if len(values) == 1:
        return np.zeros(mask.shape, dtype=bool), values, "single-value (empty)"
    if len(values) == 2:
        return mask == values[1], values, f"binary: foreground == {values[1]}"
    mid = (values[0] + values[-1]) / 2.0
    return mask > mid, values, f"multi-value: foreground > {mid:g}"


def _simplify(contour: np.ndarray, epsilon_px: float) -> np.ndarray:
    pts = contour.reshape(-1, 2)
    if epsilon_px <= 0:
        return pts
    simplified = cv2.approxPolyDP(contour, epsilon_px, closed=True).reshape(-1, 2)
    return simplified if len(simplified) >= 3 else pts


def _bridge_hole(outer: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Splice a hole into its outer ring with a zero-width "keyhole" cut.

    The resulting single ring is outer[..i] -> hole[j..] -> hole[..j] -> outer[i..].
    Filled with cv2.fillPoly (which Ultralytics uses to rasterise labels) the hole
    stays empty. This is the same idea as Ultralytics' merge_multi_segment().
    """
    d = ((outer[:, None, :] - hole[None, :, :]) ** 2).sum(-1)
    i, j = np.unravel_index(np.argmin(d), d.shape)
    hole_ring = np.concatenate([hole[j:], hole[: j + 1]])
    return np.concatenate([outer[: i + 1], hole_ring, outer[i:]])


def mask_to_polygons(
    foreground: np.ndarray, epsilon_px: float = 1.0, keep_holes: bool = True
) -> tuple[list[np.ndarray], dict]:
    """Turn a boolean mask into one polygon per connected defect region.

    * Each external contour (8-connected region) becomes a separate instance;
      spatially separate defects are never merged.
    * Contours are simplified with cv2.approxPolyDP using a small absolute
      tolerance (epsilon_px pixels) so the outline stays faithful to the mask.
    * Interior holes (ring-shaped annotations) are kept by bridging them into
      the outer ring (keep_holes=True); otherwise they are filled and counted.
    * Regions too thin/small to give a 3-point polygon (single pixels or 1-px
      lines) are represented by their pixel-edge bounding rectangle so that no
      annotated defect pixel is silently dropped.
    Returns (list of Nx2 float pixel-coordinate arrays, stats).
    """
    fg = foreground.astype(np.uint8)
    contours, hierarchy = cv2.findContours(fg, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    stats = {"raw_points": 0, "kept_points": 0, "holes_bridged": 0, "holes_filled": 0,
             "boxed_tiny_regions": 0}
    polygons: list[np.ndarray] = []
    if hierarchy is None:
        return polygons, stats
    hierarchy = hierarchy[0]
    for idx, (contour, h) in enumerate(zip(contours, hierarchy)):
        if h[3] != -1:  # has a parent -> hole, handled with its outer contour
            continue
        stats["raw_points"] += len(contour)
        poly = _simplify(contour, epsilon_px)
        if len(poly) < 3 or cv2.contourArea(poly.astype(np.float32)) == 0:
            # 1-px wide/tall region: use the outer pixel edges of its bounding box.
            x, y, w, h_ = cv2.boundingRect(contour)
            poly = np.array([[x, y], [x + w, y], [x + w, y + h_], [x, y + h_]])
            stats["boxed_tiny_regions"] += 1
        child = h[2]
        while child != -1:
            hole = _simplify(contours[child], epsilon_px)
            if keep_holes and len(hole) >= 3:
                poly = _bridge_hole(poly, hole)
                stats["holes_bridged"] += 1
            else:
                stats["holes_filled"] += 1
            child = hierarchy[child][0]
        polygons.append(poly.astype(np.float64))
        stats["kept_points"] += len(poly)
    return polygons, stats


def polygons_to_yolo_lines(polygons: list[np.ndarray], width: int, height: int) -> list[str]:
    lines = []
    for poly in polygons:
        xy = poly.copy()
        xy[:, 0] = np.clip(xy[:, 0] / width, 0.0, 1.0)
        xy[:, 1] = np.clip(xy[:, 1] / height, 0.0, 1.0)
        coords = " ".join(f"{v:.6f}" for v in xy.reshape(-1))
        lines.append(f"0 {coords}")
    return lines


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def md_table(df) -> str:
    """Render a pandas DataFrame as a GitHub Markdown table (no extra dependency)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def rel(path: Path | str) -> str:
    """Repository-relative POSIX path (for reports and manifests)."""
    p = Path(path)
    try:
        return p.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()
