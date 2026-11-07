"""Model manager for the FABRIC AI platform.

Loads the two trained segmentation checkpoints independently and returns
results in one common format, so the UI can switch between them or compare
them on exactly the same frame. Nothing here modifies weights or training runs.
"""

from __future__ import annotations

import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "utils"))
from runtime import PROJECT_ROOT, import_torch, select_device  # noqa: E402

RUNS_DIR = PROJECT_ROOT / "runs" / "segment"

# key -> static description. `run` is the training run whose best.pt is served.
MODEL_SPECS: dict[str, dict] = {
    "yolo11": {"label": "YOLO11", "full_name": "YOLO11n-seg", "run": "yolo11n_seg_baseline",
               "eval_tag": "yolo11n_seg"},
    "yolo26": {"label": "YOLO26", "full_name": "YOLO26n-seg", "run": "yolo26n_seg_baseline",
               "eval_tag": "yolo26n_seg"},
}
# Turkish display names for model classes. The models were trained with ONE class.
CLASS_LABELS_TR = {"defect": "Hata"}


def weights_path(key: str) -> Path:
    return RUNS_DIR / MODEL_SPECS[key]["run"] / "weights" / "best.pt"


class ModelManager:
    def __init__(self, device: str | None = None) -> None:
        self.torch = import_torch()
        self.device = select_device(self.torch, device)
        self.cuda = self.device != "cpu" and self.torch.cuda.is_available()
        self.device_label = self.torch.cuda.get_device_name(0) if self.cuda else "CPU"
        self._models: dict[str, object] = {}
        self._state: dict[str, dict] = {
            k: {"status": "not_loaded", "error": None, "load_ms": None, "warmup_ms": None,
                "loaded_at": None, "info": None}
            for k in MODEL_SPECS
        }
        self._load_locks = {k: threading.Lock() for k in MODEL_SPECS}
        self._infer_lock = threading.Lock()  # one inference at a time on the device
        self._flip = False  # alternates model order in comparison mode

    # ------------------------------------------------------------------ status
    def state(self, key: str) -> dict:
        w = weights_path(key)
        s = dict(self._state[key])
        s.update({"key": key, **{k: MODEL_SPECS[key][k] for k in ("label", "full_name")},
                  "weights_exists": w.exists(),
                  "weights": str(w.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                  "weights_size_mb": round(w.stat().st_size / 1024**2, 2) if w.exists() else None})
        return s

    def class_names(self, key: str) -> dict[int, str]:
        model = self._models.get(key)
        return {int(k): str(v) for k, v in model.names.items()} if model is not None else {}

    # ------------------------------------------------------------------ loading
    def load(self, key: str) -> dict:
        """Load + warm up a model (idempotent, thread-safe)."""
        if key not in MODEL_SPECS:
            raise KeyError(key)
        with self._load_locks[key]:
            st = self._state[key]
            if st["status"] == "ready":
                return self.state(key)
            path = weights_path(key)
            if not path.exists():
                st.update(status="error", error=f"Ağırlık dosyası bulunamadı: {path.name}")
                return self.state(key)
            st.update(status="loading", error=None)
            try:
                from ultralytics import YOLO

                t0 = time.perf_counter()
                model = YOLO(str(path))
                load_ms = (time.perf_counter() - t0) * 1000
                # Warm-up so the first real frame is not penalised by CUDA/cuDNN initialisation.
                dummy = np.zeros((640, 640, 3), np.uint8)
                t1 = time.perf_counter()
                with self._infer_lock:
                    for _ in range(3):
                        model.predict(dummy, imgsz=640, device=self.device, verbose=False)
                warm_ms = (time.perf_counter() - t1) * 1000
                info = None
                try:
                    from ultralytics.utils.torch_utils import get_flops, get_num_params

                    info = {"parameters": int(get_num_params(model.model)),
                            "gflops": round(float(get_flops(model.model, 640)), 2)}
                except Exception:  # noqa: BLE001 - informational only
                    pass
                self._models[key] = model
                st.update(status="ready", load_ms=round(load_ms, 1), warmup_ms=round(warm_ms, 1),
                          loaded_at=datetime.now().isoformat(timespec="seconds"), info=info,
                          classes={int(k): str(v) for k, v in model.names.items()},
                          task=str(getattr(model, "task", "")))
            except Exception as exc:  # noqa: BLE001
                st.update(status="error", error=f"{type(exc).__name__}: {exc}")
            return self.state(key)

    # ------------------------------------------------------------------ inference
    def predict(self, key: str, image: np.ndarray, conf: float, iou: float, imgsz: int) -> dict:
        """Run one model on one BGR image and return the common result format."""
        st = self.load(key)
        if st["status"] != "ready":
            raise RuntimeError(st.get("error") or "Model hazır değil")
        model = self._models[key]
        h, w = image.shape[:2]
        with self._infer_lock:
            t0 = time.perf_counter()
            res = model.predict(image, conf=conf, iou=iou, imgsz=imgsz, device=self.device, verbose=False)[0]
            if self.cuda:
                self.torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000

        detections = []
        boxes = res.boxes
        polys = res.masks.xy if res.masks is not None else []
        n = len(boxes) if boxes is not None else 0
        for i in range(n):
            cls_id = int(boxes.cls[i])
            name = str(model.names.get(cls_id, cls_id))
            x1, y1, x2, y2 = (float(v) for v in boxes.xyxy[i])
            poly, area = [], None
            if i < len(polys) and len(polys[i]) >= 3:
                pts = polys[i].astype(np.float32)
                area = float(cv2.contourArea(pts))
                simp = cv2.approxPolyDP(pts.reshape(-1, 1, 2), 1.0, True).reshape(-1, 2)
                poly = [[round(float(x), 1), round(float(y), 1)] for x, y in (simp if len(simp) >= 3 else pts)]
            detections.append({
                "id": i, "class_id": cls_id, "class_name": name,
                "label": CLASS_LABELS_TR.get(name, name),
                "confidence": round(float(boxes.conf[i]), 4),
                "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "polygon": poly,
                "area_px": round(area, 1) if area is not None else round((x2 - x1) * (y2 - y1), 1),
            })
        confs = [d["confidence"] for d in detections]
        classes: dict[str, int] = {}
        for d in detections:
            classes[d["label"]] = classes.get(d["label"], 0) + 1
        speed = {k: round(float(v), 2) for k, v in res.speed.items()}
        return {
            "model": key, "label": MODEL_SPECS[key]["label"], "full_name": MODEL_SPECS[key]["full_name"],
            "detections": detections, "det_count": len(detections), "classes": classes,
            "avg_conf": round(float(np.mean(confs)), 4) if confs else None,
            "max_conf": round(float(np.max(confs)), 4) if confs else None,
            "preprocess_ms": speed.get("preprocess"), "inference_ms": speed.get("inference"),
            "postprocess_ms": speed.get("postprocess"), "total_ms": round(wall_ms, 2),
            "width": w, "height": h,
        }

    def analyze(self, mode: str, image: np.ndarray, conf: float, iou: float, imgsz: int) -> dict:
        """mode: 'yolo11' | 'yolo26' | 'compare'. In compare mode the SAME image goes to both models.

        The device runs one inference at a time, so comparison is sequential; the
        order alternates between calls so neither model is systematically favoured
        by cache/clock effects.
        """
        if mode == "compare":
            order = ["yolo26", "yolo11"] if self._flip else ["yolo11", "yolo26"]
            self._flip = not self._flip
        elif mode in MODEL_SPECS:
            order = [mode]
        else:
            raise ValueError(f"Geçersiz mod: {mode}")
        results, errors = {}, {}
        for key in order:
            try:
                results[key] = self.predict(key, image, conf, iou, imgsz)
            except Exception as exc:  # noqa: BLE001
                errors[key] = str(exc)
        return {"mode": mode, "order": order, "results": results, "errors": errors,
                "processing_mode": "sequential" if mode == "compare" else "single",
                "params": {"conf": conf, "iou": iou, "imgsz": imgsz}, "device": self.device_label}
