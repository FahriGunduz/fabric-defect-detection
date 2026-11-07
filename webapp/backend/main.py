"""FABRIC AI - FastAPI backend.

Serves the two trained models (YOLO11n-seg / YOLO26n-seg) behind one API,
stores the analysis history in SQLite and exposes the measured test metrics.
The built React frontend (webapp/frontend/dist) is served from the same port.

Usage (from the project root):
    python webapp/backend/main.py                 # http://127.0.0.1:8770
    python webapp/backend/main.py --device cpu --port 8770

Listens on 127.0.0.1 only. Never writes to runs/, data/ or the raw dataset.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent))
from db import Database  # noqa: E402
from inference import CLASS_LABELS_TR, MODEL_SPECS, PROJECT_ROOT, RUNS_DIR, ModelManager  # noqa: E402

APP_DATA = PROJECT_ROOT / "outputs" / "app_data"
IMAGE_DIR = APP_DATA / "images"
FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
EVAL_DIR = PROJECT_ROOT / "outputs" / "evaluation"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "zju-seg"
MANIFEST_CSV = PROJECT_ROOT / "datasets" / "zju_seg_manifest.csv"
VALIDATION_JSON = PROJECT_ROOT / "outputs" / "dataset_validation" / "validation_results.json"
MAX_UPLOAD = 25 * 1024 * 1024
MODES = ("yolo11", "yolo26", "compare")

app = FastAPI(title="FABRIC AI", docs_url="/api/docs", openapi_url="/api/openapi.json")
STATE: dict = {}
_frame_cache: "OrderedDict[str, dict]" = OrderedDict()  # last analysed frames, for "save result"
_cache_lock = threading.Lock()
FRAME_CACHE_SIZE = 8


def manager() -> ModelManager:
    return STATE["manager"]


def database() -> Database:
    return STATE["db"]


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def manifest() -> pd.DataFrame | None:
    if "manifest" not in STATE:
        STATE["manifest"] = (pd.read_csv(MANIFEST_CSV, dtype={"image_id": str})
                             if MANIFEST_CSV.exists() else None)
    return STATE["manifest"]


def decode_image(raw: bytes) -> np.ndarray:
    if not raw:
        raise HTTPException(400, "Boş dosya gönderildi.")
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "Dosya çok büyük (en fazla 25 MB).")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Görsel okunamadı. JPG, PNG, BMP veya WEBP yükleyin.")
    return img


def store_image(img: np.ndarray) -> str:
    """Save a (downscaled) JPEG copy of an analysed image for the history."""
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    h, w = img.shape[:2]
    scale = 1600 / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    name = f"{uuid.uuid4().hex}.jpg"
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise HTTPException(500, "Görsel kaydedilemedi.")
    (IMAGE_DIR / name).write_bytes(buf.tobytes())
    return name


def save_analysis(entry: dict) -> int:
    image_file = store_image(entry["image"])
    out = entry["output"]
    first = next(iter(out["results"].values()))
    return database().insert_analysis(
        source=entry["source"], mode=out["mode"], filename=entry.get("filename"),
        width=first["width"], height=first["height"], params=out["params"], device=out["device"],
        image_file=image_file, results=out["results"])


# ----------------------------------------------------------------------------- system / models
@app.get("/api/system")
def system() -> dict:
    m = manager()
    import ultralytics

    return {
        "device": m.device, "device_label": m.device_label, "cuda": m.cuda,
        "cuda_version": m.torch.version.cuda, "torch": m.torch.__version__,
        "ultralytics": ultralytics.__version__, "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}", "cpu": platform.processor(),
        "acceleration_note": (
            "NVIDIA CUDA ile çalışıyor." if m.cuda else
            "CPU üzerinde çalışıyor. Intel GPU (OpenVINO) hızlandırması bu kurulumda doğrulanmadığı için "
            "kullanılmıyor."),
        "class_labels": CLASS_LABELS_TR,
    }


@app.get("/api/models")
def models() -> dict:
    m = manager()
    items = []
    for key, spec in MODEL_SPECS.items():
        st = m.state(key)
        meta = read_json(RUNS_DIR / spec["run"] / "experiment_metadata.json") or {}
        st["training"] = {k: meta.get(k) for k in (
            "model", "status", "epochs", "completed_epochs", "imgsz", "batch", "optimizer", "lr0",
            "weight_decay", "patience", "seed", "train_count", "validation_count", "test_count",
            "best_epoch_by_val_mask_map50_95", "best_val_mask_map50_95", "gpu_name", "augmentation",
            "ultralytics_version", "torch_version")}
        ev = read_json(EVAL_DIR / f"{spec['eval_tag']}_test_metrics.json")
        st["test_metrics"] = ev.get("metrics") if ev else None
        items.append(st)
    names = [tuple(sorted((i.get("classes") or {}).items())) for i in items if i.get("classes")]
    return {"models": items,
            "classes_identical": len(set(names)) <= 1 if names else None,
            "single_class": all(len(n) == 1 for n in names) if names else None}


@app.post("/api/models/{key}/load")
def load_model(key: str) -> dict:
    if key not in MODEL_SPECS:
        raise HTTPException(404, "Bilinmeyen model.")
    return manager().load(key)


# ----------------------------------------------------------------------------- analysis
@app.post("/api/analyze")
def analyze(
    file: UploadFile | None = File(None),
    mode: str = Form("yolo11"),
    conf: float = Form(0.25),
    iou: float = Form(0.7),
    imgsz: int = Form(640),
    source: str = Form("image"),
    save: bool = Form(False),
    filename: str | None = Form(None),
    sample_id: str | None = Form(None),
) -> dict:
    if mode not in MODES:
        raise HTTPException(400, "Geçersiz model seçimi.")
    if source not in ("image", "camera", "sample"):
        raise HTTPException(400, "Geçersiz kaynak.")
    conf = float(min(max(conf, 0.01), 0.99))
    iou = float(min(max(iou, 0.1), 0.95))
    imgsz = int(min(max(imgsz, 320), 1280) // 32 * 32)

    ground_truth = None
    if sample_id:
        if not sample_id.isdigit():
            raise HTTPException(400, "Geçersiz örnek.")
        path = PROCESSED_DIR / "images" / "test" / f"{sample_id}.jpg"
        if not path.exists():
            raise HTTPException(404, "Örnek görsel bulunamadı.")
        img = decode_image(path.read_bytes())
        source, filename = "sample", f"test/{sample_id}.jpg"
        ground_truth = sample_ground_truth(sample_id, img.shape[1], img.shape[0])
    elif file is not None:
        img = decode_image(file.file.read())
        filename = filename or file.filename
    else:
        raise HTTPException(400, "Görsel gönderilmedi.")

    out = manager().analyze(mode, img, conf, iou, imgsz)
    if not out["results"]:
        raise HTTPException(503, "Model çalıştırılamadı: " + "; ".join(out["errors"].values()))

    token = uuid.uuid4().hex
    entry = {"image": img, "output": out, "source": source, "filename": filename}
    analysis_id = None
    if save:
        analysis_id = save_analysis(entry)
    else:
        with _cache_lock:
            _frame_cache[token] = entry
            while len(_frame_cache) > FRAME_CACHE_SIZE:
                _frame_cache.popitem(last=False)
    return {**out, "width": img.shape[1], "height": img.shape[0], "source": source, "filename": filename,
            "token": token, "analysis_id": analysis_id, "ground_truth": ground_truth}


@app.post("/api/analyze/{token}/save")
def save_cached(token: str) -> dict:
    """Persist an already analysed frame (camera "Sonucu Kaydet") without re-running the model."""
    with _cache_lock:
        entry = _frame_cache.pop(token, None)
    if entry is None:
        raise HTTPException(404, "Bu sonuç artık bellekte değil. Yeni bir analiz yapıp tekrar kaydedin.")
    return {"analysis_id": save_analysis(entry)}


# ----------------------------------------------------------------------------- dataset samples
def sample_ground_truth(image_id: str, w: int, h: int) -> dict:
    lbl = PROCESSED_DIR / "labels" / "test" / f"{image_id}.txt"
    polys = []
    if lbl.exists():
        for line in lbl.read_text(encoding="utf-8").splitlines():
            v = line.split()
            if len(v) >= 7:
                pts = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).round(1)
                polys.append(pts.tolist())
    return {"polygons": polys, "count": len(polys)}


@app.get("/api/samples")
def samples(count: int = Query(12, ge=1, le=48), status: str = "", group: int = 0, seed: int | None = None) -> dict:
    df = manifest()
    if df is None or not (PROCESSED_DIR / "images" / "test").exists():
        return {"available": False, "items": []}
    part = df[df.split == "test"]
    if status == "defective":
        part = part[part.defective == 1]
    elif status == "normal":
        part = part[part.defective == 0]
    if group:
        part = part[part.group_id == group]
    rows = part.to_dict("records")
    random.Random(seed).shuffle(rows)
    return {"available": True, "total": len(rows), "items": [
        {"image_id": r["image_id"], "group_id": int(r["group_id"]), "pattern_name": r["pattern_name"],
         "defective": int(r["defective"])} for r in rows[:count]]}


@app.get("/api/samples/{image_id}/image")
def sample_image(image_id: str):
    if not image_id.isdigit():
        raise HTTPException(400, "Geçersiz örnek.")
    path = PROCESSED_DIR / "images" / "test" / f"{image_id}.jpg"
    if not path.exists():
        raise HTTPException(404, "Bulunamadı.")
    return FileResponse(path, media_type="image/jpeg")


# ----------------------------------------------------------------------------- history / stats
@app.get("/api/history")
def history(model: str = "", source: str = "", mode: str = "", defect: str = "", q: str = "",
            date_from: str = "", date_to: str = "", page: int = 1, page_size: int = 20) -> dict:
    return database().list(model=model, source=source, mode=mode, defect=defect, q=q.strip(),
                           date_from=date_from, date_to=date_to, page=page, page_size=page_size)


@app.get("/api/history/{analysis_id}")
def history_item(analysis_id: int) -> dict:
    item = database().get(analysis_id)
    if item is None:
        raise HTTPException(404, "Kayıt bulunamadı.")
    return item


@app.get("/api/history/{analysis_id}/image")
def history_image(analysis_id: int):
    item = database().get(analysis_id)
    if item is None or not item.get("image_file"):
        raise HTTPException(404, "Görsel bulunamadı.")
    path = (IMAGE_DIR / item["image_file"]).resolve()
    if not path.is_relative_to(IMAGE_DIR.resolve()) or not path.exists():
        raise HTTPException(404, "Görsel bulunamadı.")
    return FileResponse(path, media_type="image/jpeg")


@app.delete("/api/history/{analysis_id}")
def history_delete(analysis_id: int) -> dict:
    image_file = database().delete(analysis_id)
    if image_file:
        (IMAGE_DIR / image_file).unlink(missing_ok=True)
    return {"deleted": analysis_id}


@app.delete("/api/history")
def history_clear() -> dict:
    files = database().clear()
    for f in files:
        (IMAGE_DIR / f).unlink(missing_ok=True)
    return {"deleted": len(files)}


@app.get("/api/stats")
def stats(days: int = Query(14, ge=1, le=90)) -> dict:
    return database().stats(days)


# ----------------------------------------------------------------------------- measured evaluation
@app.get("/api/evaluation")
def evaluation() -> dict:
    """Real test-set results produced by src/evaluation/*. Nothing is estimated here."""
    out = {"available": False, "models": {}, "dataset": None, "notes": []}
    val = read_json(VALIDATION_JSON)
    if val:
        out["dataset"] = {"splits": val.get("splits"), "overlap": val.get("split_overlap")}
    for key, spec in MODEL_SPECS.items():
        ev = read_json(EVAL_DIR / f"{spec['eval_tag']}_test_metrics.json")
        entry: dict = {"label": spec["label"], "full_name": spec["full_name"], "evaluated": bool(ev)}
        if ev:
            out["available"] = True
            entry.update({
                "metrics": ev.get("metrics"), "num_images": ev.get("num_images"),
                "model_size_mb": ev.get("model_size_mb"), "latency": ev.get("latency_benchmark"),
                "val_speed": ev.get("val_speed_ms_per_image"), "eval_settings": ev.get("eval_settings"),
                "environment": ev.get("environment"), "training": ev.get("training"),
                "evaluated_at": ev.get("evaluated_at")})
        csv = RUNS_DIR / spec["run"] / "results.csv"
        if csv.exists():
            try:
                d = pd.read_csv(csv)
                d.columns = [c.strip() for c in d.columns]
                cols = {"epoch": "epoch", "mask_map50": "metrics/mAP50(M)",
                        "mask_map50_95": "metrics/mAP50-95(M)", "box_map50": "metrics/mAP50(B)",
                        "train_seg_loss": "train/seg_loss", "val_seg_loss": "val/seg_loss"}
                entry["curves"] = {k: d[v].round(5).tolist() for k, v in cols.items() if v in d}
                dt = d["time"].diff().dropna()
                entry["median_epoch_s"] = round(float(dt.median()), 2) if len(dt) else None
            except Exception:  # noqa: BLE001
                pass
        per_image = EVAL_DIR / "sample_predictions" / spec["eval_tag"] / "per_image_results.csv"
        if per_image.exists():
            try:
                p = pd.read_csv(per_image)
                entry["image_level"] = {str(k): int(v) for k, v in p.category.value_counts().items()}
            except Exception:  # noqa: BLE001
                pass
        out["models"][key] = entry
    if not out["available"]:
        out["notes"].append("Test değerlendirmesi bulunamadı. src/evaluation/evaluate_segmentation.py çalıştırın.")
    return out


# ----------------------------------------------------------------------------- frontend
@app.exception_handler(404)
async def spa_fallback(request, exc):
    """Unknown non-API paths return the SPA so client-side routes work on refresh."""
    if request.url.path.startswith("/api/") or not (FRONTEND_DIST / "index.html").exists():
        return JSONResponse({"detail": getattr(exc, "detail", "Bulunamadı.")}, status_code=404)
    return FileResponse(FRONTEND_DIST / "index.html")


def create_app(device: str | None = None) -> FastAPI:
    STATE["manager"] = ModelManager(device)
    STATE["db"] = Database(APP_DATA / "fabric_ai.db")
    if FRONTEND_DIST.exists():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--device", default=None, help="'0' or 'cpu' (default: CUDA if available, else CPU)")
    parser.add_argument("--preload", action="store_true", help="load both models at start-up")
    args = parser.parse_args()

    application = create_app(args.device)
    m = manager()
    if args.preload:
        for key in MODEL_SPECS:
            threading.Thread(target=m.load, args=(key,), daemon=True).start()
    if not FRONTEND_DIST.exists():
        print("UYARI: Arayüz derlenmemiş (webapp/frontend/dist yok). 'npm run build' çalıştırın.")
    print(f"FABRIC AI hazır: http://127.0.0.1:{args.port}   cihaz: {m.device_label}")
    uvicorn.run(application, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
