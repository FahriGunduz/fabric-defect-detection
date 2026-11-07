"""Local test UI for the fabric defect segmentation experiment.

Shows the dataset summary, live training curves, test metrics / model
comparison, and lets you run YOLO11n-seg and YOLO26n-seg side by side on a
test image or on your own uploaded image.

Uses only the Python standard library web server (no extra packages) and
listens on 127.0.0.1 only.

Usage (from the project root):
    python src/app/server.py            # then open http://127.0.0.1:8765
    python src/app/server.py --port 8800 --device cpu
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from runtime import PROJECT_ROOT, import_torch, select_device  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
RUNS_DIR = PROJECT_ROOT / "runs" / "segment"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "zju-seg"
MANIFEST_CSV = PROJECT_ROOT / "outputs" / "dataset_selection" / "selected_dataset.csv"
VALIDATION_JSON = PROJECT_ROOT / "outputs" / "dataset_validation" / "validation_results.json"
EVAL_DIR = PROJECT_ROOT / "outputs" / "evaluation"
# Only files below these folders can be served through /files/
GALLERY_DIRS = {
    "overlays": PROJECT_ROOT / "outputs" / "dataset_validation" / "overlays",
    "samples": EVAL_DIR / "sample_predictions",
}
MODELS = {
    "yolo11n_seg": {"label": "YOLO11n-seg", "run": "yolo11n_seg_baseline", "color": (255, 140, 30)},
    "yolo26n_seg": {"label": "YOLO26n-seg", "run": "yolo26n_seg_baseline", "color": (60, 60, 240)},
}
GT_COLOR = (60, 200, 60)
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

_model_cache: dict[str, tuple[float, object]] = {}
_model_lock = threading.Lock()
_predict_lock = threading.Lock()
STATE: dict = {}


# ----------------------------------------------------------------------------- helpers
def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def manifest() -> pd.DataFrame:
    if "manifest" not in STATE:
        df = pd.read_csv(MANIFEST_CSV, dtype={"image_id": str})
        STATE["manifest"] = df
    return STATE["manifest"]


def weights_for(key: str) -> Path | None:
    run = RUNS_DIR / MODELS[key]["run"] / "weights"
    for name in ("best.pt", "last.pt"):
        if (run / name).exists():
            return run / name
    return None


def load_model(key: str):
    """Load (and cache) a model; reload automatically when best.pt changes."""
    from ultralytics import YOLO

    path = weights_for(key)
    if path is None:
        return None, None
    mtime = path.stat().st_mtime
    with _model_lock:
        cached = _model_cache.get(key)
        if cached and cached[0] == mtime:
            return cached[1], path
        for attempt in range(3):  # the file may be mid-write while training saves it
            try:
                model = YOLO(str(path))
                break
            except Exception:  # noqa: BLE001
                if attempt == 2:
                    raise
                time.sleep(1.5)
        _model_cache[key] = (mtime, model)
        return model, path


def run_status(key: str) -> dict:
    run_dir = RUNS_DIR / MODELS[key]["run"]
    meta = read_json(run_dir / "experiment_metadata.json") or {}
    out = {"key": key, "label": MODELS[key]["label"], "exists": run_dir.exists(),
           "status": meta.get("status"), "epochs_target": meta.get("epochs"),
           "duration_hms": meta.get("duration_hms"), "completed_epochs": meta.get("completed_epochs"),
           "weights": str(weights_for(key).relative_to(PROJECT_ROOT)) if weights_for(key) else None,
           "curves": None, "best": None}
    csv = run_dir / "results.csv"
    if csv.exists():
        try:
            d = pd.read_csv(csv)
            d.columns = [c.strip() for c in d.columns]
            cols = {"epoch": "epoch", "mask_map50": "metrics/mAP50(M)", "mask_map50_95": "metrics/mAP50-95(M)",
                    "box_map50": "metrics/mAP50(B)", "box_map50_95": "metrics/mAP50-95(B)",
                    "train_seg_loss": "train/seg_loss", "val_seg_loss": "val/seg_loss",
                    "train_box_loss": "train/box_loss", "val_box_loss": "val/box_loss", "time": "time"}
            out["curves"] = {k: d[v].round(5).tolist() for k, v in cols.items() if v in d}
            if "metrics/mAP50-95(M)" in d and len(d):
                b = d["metrics/mAP50-95(M)"].idxmax()
                out["best"] = {"epoch": int(d.epoch[b]), "mask_map50": float(d["metrics/mAP50(M)"][b]),
                               "mask_map50_95": float(d["metrics/mAP50-95(M)"][b])}
            out["epochs_done"] = int(len(d))
            if len(d) > 1:
                dt = d["time"].diff().dropna()
                out["median_epoch_s"] = float(dt.median())
        except Exception:  # noqa: BLE001 - file may be mid-write
            pass
    return out


def gt_polygons(split: str, image_id: str, w: int, h: int) -> list[np.ndarray]:
    lbl = PROCESSED_DIR / "labels" / split / f"{image_id}.txt"
    polys = []
    if lbl.exists():
        for line in lbl.read_text(encoding="utf-8").splitlines():
            v = line.split()
            if len(v) >= 7:
                polys.append(np.round(np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32))
    return polys


def draw_overlay(img: np.ndarray, polys: list[np.ndarray], color, labels: list[str] | None = None) -> np.ndarray:
    out, fill = img.copy(), img.copy()
    valid = [p for p in polys if len(p) >= 3]
    if valid:
        cv2.fillPoly(fill, valid, color)
        out = cv2.addWeighted(fill, 0.38, out, 0.62, 0)
    for i, p in enumerate(polys):
        if len(p) < 3:
            continue
        cv2.polylines(out, [p], True, color, 2, cv2.LINE_AA)
        if labels:
            x, y = p.min(axis=0)
            org = (int(x), max(14, int(y) - 5))
            cv2.putText(out, labels[i], org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, labels[i], org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def to_b64_jpg(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def union_mask(polys: list[np.ndarray], h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    valid = [p for p in polys if len(p) >= 3]
    if valid:
        cv2.fillPoly(m, valid, 1)
    return m.astype(bool)


# ----------------------------------------------------------------------------- API
def api_overview() -> dict:
    val = read_json(VALIDATION_JSON) or {}
    df = manifest()
    groups = (df.groupby(["split", "group_id"]).size().unstack(fill_value=0).to_dict("index")
              if len(df) else {})
    patterns = (df.groupby(["group_id", "pattern_id", "pattern_name"]).size().reset_index(name="n")
                .to_dict("records"))
    evals = {}
    for key in MODELS:
        m = read_json(EVAL_DIR / f"{key}_test_metrics.json")
        if m:
            evals[key] = {"metrics": m.get("metrics"), "model_size_mb": m.get("model_size_mb"),
                          "latency": m.get("latency_benchmark"), "training": m.get("training"),
                          "weights": m.get("weights")}
    comparison = None
    cmp_md = EVAL_DIR / "model_comparison.md"
    if cmp_md.exists():
        comparison = cmp_md.read_text(encoding="utf-8")
    return {"splits": val.get("splits"), "overlap": val.get("split_overlap"),
            "critical_errors": len(val.get("critical_errors", [])) if val else None,
            "groups": {s: {str(k): int(v) for k, v in g.items()} for s, g in groups.items()},
            "patterns": patterns, "runs": [run_status(k) for k in MODELS],
            "evaluations": evals, "comparison_md": comparison, "device": STATE.get("device_label")}


def api_images(q: dict) -> dict:
    df = manifest()
    split = q.get("split", ["test"])[0]
    part = df[df.split == split]
    if q.get("group", [""])[0]:
        part = part[part.group_id == int(q["group"][0])]
    status = q.get("status", [""])[0]
    if status in ("defective", "normal"):
        part = part[part.defective == (1 if status == "defective" else 0)]
    if q.get("pattern", [""])[0]:
        part = part[part.pattern_id == int(q["pattern"][0])]
    cols = ["image_id", "group_id", "pattern_id", "pattern_name", "defective"]
    return {"split": split, "count": int(len(part)), "items": part[cols].to_dict("records")}


def api_predict(body: dict) -> dict:
    conf = float(body.get("conf", 0.25))
    conf = min(max(conf, 0.01), 0.99)
    meta, split, image_id = None, None, None
    if body.get("image_id"):
        split = body.get("split", "test")
        if split not in ("train", "val", "test"):
            raise ValueError("invalid split")
        image_id = str(body["image_id"])
        if not image_id.isdigit():
            raise ValueError("invalid image id")
        path = PROCESSED_DIR / "images" / split / f"{image_id}.jpg"
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        row = manifest()[(manifest().image_id == image_id) & (manifest().split == split)]
        if len(row):
            r = row.iloc[0]
            meta = {"image_id": image_id, "split": split, "group_id": int(r.group_id),
                    "pattern_name": r.pattern_name, "defective": int(r.defective)}
    elif body.get("upload"):
        data = body["upload"].split(",", 1)[-1]
        raw = base64.b64decode(data)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise ValueError("image too large (max 20 MB)")
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    else:
        raise ValueError("no image given")
    if img is None:
        raise ValueError("image could not be read")
    h, w = img.shape[:2]

    gt = gt_polygons(split, image_id, w, h) if image_id else None
    gt_mask = union_mask(gt, h, w) if gt is not None else None
    result = {"meta": meta, "width": w, "height": h, "conf": conf,
              "original": to_b64_jpg(img),
              "ground_truth": to_b64_jpg(draw_overlay(img, gt, GT_COLOR)) if gt is not None else None,
              "gt_instances": len(gt) if gt is not None else None, "models": []}

    with _predict_lock:
        for key, spec in MODELS.items():
            entry = {"key": key, "label": spec["label"], "available": False}
            model, path = load_model(key)
            if model is None:
                entry["message"] = "Henüz ağırlık dosyası yok (eğitim başlamadı)."
                result["models"].append(entry)
                continue
            status = run_status(key)
            t0 = time.perf_counter()
            res = model.predict(img, conf=conf, imgsz=640, device=STATE["device"], verbose=False)[0]
            wall = (time.perf_counter() - t0) * 1000
            polys = [np.round(p).astype(np.int32) for p in (res.masks.xy if res.masks is not None else [])]
            confs = res.boxes.conf.tolist() if res.boxes is not None else []
            entry.update({
                "available": True, "weights": str(path.relative_to(PROJECT_ROOT)),
                "training_status": status.get("status"), "epochs_done": status.get("epochs_done"),
                "image": to_b64_jpg(draw_overlay(img, polys, spec["color"], [f"{c:.2f}" for c in confs])),
                "instances": len(polys), "confidences": [round(c, 3) for c in confs],
                "speed_ms": {k: round(v, 2) for k, v in res.speed.items()}, "wall_ms": round(wall, 1),
            })
            if gt_mask is not None:
                pm = union_mask(polys, h, w)
                union = np.logical_or(pm, gt_mask).sum()
                entry["mask_iou"] = float(np.logical_and(pm, gt_mask).sum() / union) if union else None
                entry["verdict"] = verdict(bool(gt), bool(polys), entry["mask_iou"])
            result["models"].append(entry)
    return result


def verdict(has_gt: bool, has_pred: bool, iou: float | None) -> str:
    if not has_gt:
        return "Doğru: hata yok dedi" if not has_pred else "Yanlış alarm (normal kumaşta hata buldu)"
    if not has_pred:
        return "Kaçırdı (hatayı bulamadı)"
    if iou is not None and iou >= 0.5:
        return "Başarılı (IoU ≥ 0.5)"
    return "Kısmen buldu (IoU < 0.5)"


def api_gallery() -> dict:
    out = {}
    for name, base in GALLERY_DIRS.items():
        files = sorted(base.rglob("*.jpg")) if base.exists() else []
        out[name] = [str(f.relative_to(base)).replace("\\", "/") for f in files]
    return out


# ----------------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "FabricDefectUI/1.0"

    def log_message(self, fmt, *args):  # quieter console
        if "/api/predict" in str(args[0] if args else "") or str(args[0] if args else "").isdigit():
            sys.stderr.write("%s\n" % (fmt % args))

    def send_json(self, data, code=200):
        body = json.dumps(data, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path):
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        try:
            if url.path in ("/", "/index.html"):
                return self.send_file(STATIC_DIR / "index.html")
            if url.path == "/api/overview":
                return self.send_json(api_overview())
            if url.path == "/api/images":
                return self.send_json(api_images(parse_qs(url.query)))
            if url.path == "/api/gallery":
                return self.send_json(api_gallery())
            if url.path.startswith("/thumb/"):
                _, _, split, name = url.path.split("/", 3)
                if split in ("train", "val", "test") and name[:-4].isdigit() and name.endswith(".jpg"):
                    return self.send_file(PROCESSED_DIR / "images" / split / name)
                return self.send_error(404)
            if url.path.startswith("/files/"):
                _, _, group, rel = url.path.split("/", 3)
                base = GALLERY_DIRS.get(group)
                if base is None:
                    return self.send_error(404)
                target = (base / rel).resolve()
                if not target.is_relative_to(base.resolve()):  # no path traversal
                    return self.send_error(403)
                return self.send_file(target)
            self.send_error(404)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.send_json({"error": str(exc)}, 500)

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_UPLOAD_BYTES * 1.4:
                return self.send_json({"error": "Dosya çok büyük (en fazla 20 MB)."}, 413)
            body = json.loads(self.rfile.read(length) or b"{}")
            self.send_json(api_predict(body))
        except ValueError as exc:
            self.send_json({"error": str(exc)}, 400)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default=None, help="'0' or 'cpu' (default: CUDA if available)")
    args = parser.parse_args()

    torch = import_torch()
    STATE["device"] = select_device(torch, args.device)
    STATE["device_label"] = (torch.cuda.get_device_name(0) if STATE["device"] != "cpu" and torch.cuda.is_available()
                             else "CPU")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Arayüz hazır: http://127.0.0.1:{args.port}  (cihaz: {STATE['device_label']})  - durdurmak için Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
