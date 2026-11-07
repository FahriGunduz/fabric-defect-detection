"""SQLite storage for the analysis history (stdlib sqlite3, no ORM).

analyses : one row per analysed image / saved camera frame
results  : one row per model that analysed it (two rows for a comparison)
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    source      TEXT NOT NULL,            -- 'image' | 'camera' | 'sample'
    mode        TEXT NOT NULL,            -- 'yolo11' | 'yolo26' | 'compare'
    filename    TEXT,
    width       INTEGER,
    height      INTEGER,
    conf        REAL,
    iou         REAL,
    imgsz       INTEGER,
    device      TEXT,
    image_file  TEXT,
    max_det     INTEGER NOT NULL DEFAULT 0   -- highest detection count among the models
);
CREATE TABLE IF NOT EXISTS results (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id   INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    model         TEXT NOT NULL,
    det_count     INTEGER NOT NULL,
    avg_conf      REAL,
    max_conf      REAL,
    classes       TEXT,
    preprocess_ms REAL,
    inference_ms  REAL,
    postprocess_ms REAL,
    total_ms      REAL,
    detections    TEXT
);
CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(created_at);
CREATE INDEX IF NOT EXISTS idx_results_analysis ON results(analysis_id);
"""


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self.connect() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        con = sqlite3.connect(self.path, timeout=10)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        try:
            yield con
            con.commit()
        finally:
            con.close()

    # ------------------------------------------------------------------ write
    def insert_analysis(self, *, source: str, mode: str, filename: str | None, width: int, height: int,
                        params: dict, device: str, image_file: str | None, results: dict) -> int:
        with self._lock, self.connect() as con:
            cur = con.execute(
                "INSERT INTO analyses (created_at, source, mode, filename, width, height, conf, iou, imgsz,"
                " device, image_file, max_det) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (datetime.now().isoformat(timespec="seconds"), source, mode, filename, width, height,
                 params.get("conf"), params.get("iou"), params.get("imgsz"), device, image_file,
                 max((r["det_count"] for r in results.values()), default=0)))
            aid = cur.lastrowid
            for key, r in results.items():
                con.execute(
                    "INSERT INTO results (analysis_id, model, det_count, avg_conf, max_conf, classes,"
                    " preprocess_ms, inference_ms, postprocess_ms, total_ms, detections)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (aid, key, r["det_count"], r["avg_conf"], r["max_conf"],
                     json.dumps(r["classes"], ensure_ascii=False), r["preprocess_ms"], r["inference_ms"],
                     r["postprocess_ms"], r["total_ms"], json.dumps(r["detections"])))
            return aid

    def delete(self, analysis_id: int) -> str | None:
        with self._lock, self.connect() as con:
            row = con.execute("SELECT image_file FROM analyses WHERE id=?", (analysis_id,)).fetchone()
            con.execute("DELETE FROM analyses WHERE id=?", (analysis_id,))
            return row["image_file"] if row else None

    def clear(self) -> list[str]:
        with self._lock, self.connect() as con:
            files = [r["image_file"] for r in con.execute("SELECT image_file FROM analyses") if r["image_file"]]
            con.execute("DELETE FROM results")
            con.execute("DELETE FROM analyses")
            return files

    # ------------------------------------------------------------------ read
    @staticmethod
    def _result_row(r: sqlite3.Row, with_detections: bool) -> dict:
        d = {k: r[k] for k in ("model", "det_count", "avg_conf", "max_conf", "preprocess_ms", "inference_ms",
                               "postprocess_ms", "total_ms")}
        d["classes"] = json.loads(r["classes"] or "{}")
        if with_detections:
            d["detections"] = json.loads(r["detections"] or "[]")
        return d

    def list(self, *, model: str = "", source: str = "", mode: str = "", defect: str = "", q: str = "",
             date_from: str = "", date_to: str = "", page: int = 1, page_size: int = 20) -> dict:
        where, args = [], []
        if source:
            where.append("a.source = ?"); args.append(source)
        if mode:
            where.append("a.mode = ?"); args.append(mode)
        if model:
            where.append("EXISTS (SELECT 1 FROM results r WHERE r.analysis_id = a.id AND r.model = ?)")
            args.append(model)
        if defect == "yes":
            where.append("a.max_det > 0")
        elif defect == "no":
            where.append("a.max_det = 0")
        if q:
            where.append("(a.filename LIKE ? OR CAST(a.id AS TEXT) = ?)"); args += [f"%{q}%", q]
        if date_from:
            where.append("a.created_at >= ?"); args.append(date_from)
        if date_to:
            where.append("a.created_at <= ?"); args.append(date_to + "T23:59:59")
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        page, page_size = max(1, page), min(max(1, page_size), 100)
        with self.connect() as con:
            total = con.execute(f"SELECT COUNT(*) FROM analyses a {clause}", args).fetchone()[0]
            rows = con.execute(f"SELECT a.* FROM analyses a {clause} ORDER BY a.id DESC LIMIT ? OFFSET ?",
                               [*args, page_size, (page - 1) * page_size]).fetchall()
            items = []
            for a in rows:
                item = dict(a)
                item["results"] = [self._result_row(r, False) for r in con.execute(
                    "SELECT * FROM results WHERE analysis_id=? ORDER BY model", (a["id"],))]
                items.append(item)
        return {"total": total, "page": page, "page_size": page_size, "items": items}

    def get(self, analysis_id: int) -> dict | None:
        with self.connect() as con:
            a = con.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
            if a is None:
                return None
            item = dict(a)
            item["results"] = {r["model"]: self._result_row(r, True) for r in con.execute(
                "SELECT * FROM results WHERE analysis_id=?", (analysis_id,))}
            return item

    def stats(self, days: int = 14) -> dict:
        with self.connect() as con:
            tot = con.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(max_det),0) AS defects,"
                " COALESCE(SUM(CASE WHEN max_det > 0 THEN 1 ELSE 0 END),0) AS with_defect,"
                " COALESCE(SUM(CASE WHEN max_det = 0 THEN 1 ELSE 0 END),0) AS clean FROM analyses").fetchone()
            daily = [dict(r) for r in con.execute(
                "SELECT substr(created_at,1,10) AS day, COUNT(*) AS analyses, SUM(max_det) AS defects,"
                " SUM(CASE WHEN max_det > 0 THEN 1 ELSE 0 END) AS with_defect FROM analyses"
                " WHERE created_at >= date('now','localtime',?) GROUP BY day ORDER BY day",
                (f"-{days - 1} days",))]
            per_model = [dict(r) for r in con.execute(
                "SELECT model, COUNT(*) AS analyses, SUM(det_count) AS detections,"
                " AVG(inference_ms) AS avg_inference_ms, AVG(total_ms) AS avg_total_ms,"
                " AVG(avg_conf) AS avg_conf FROM results GROUP BY model ORDER BY model")]
            by_source = [dict(r) for r in con.execute(
                "SELECT source, COUNT(*) AS n FROM analyses GROUP BY source")]
            by_mode = [dict(r) for r in con.execute("SELECT mode, COUNT(*) AS n FROM analyses GROUP BY mode")]
            classes: dict[str, int] = {}
            # One class count per analysis: the model with the most detections (avoids double
            # counting the same frame in comparison records).
            for r in con.execute(
                    "SELECT r.classes FROM results r JOIN analyses a ON a.id = r.analysis_id"
                    " WHERE r.det_count = a.max_det AND a.max_det > 0 GROUP BY r.analysis_id"):
                for name, n in json.loads(r["classes"] or "{}").items():
                    classes[name] = classes.get(name, 0) + n
            last = con.execute("SELECT created_at FROM analyses ORDER BY id DESC LIMIT 1").fetchone()
        return {"total_analyses": tot["n"], "total_defects": tot["defects"],
                "analyses_with_defect": tot["with_defect"], "analyses_clean": tot["clean"],
                "daily": daily, "per_model": per_model, "by_source": by_source, "by_mode": by_mode,
                "classes": classes, "last_analysis_at": last["created_at"] if last else None}
