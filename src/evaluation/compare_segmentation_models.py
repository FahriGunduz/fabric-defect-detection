"""Steps 19-20: compare YOLO11n-seg and YOLO26n-seg test results.

Reads the metric JSON files written by evaluate_segmentation.py and produces
  outputs/evaluation/model_comparison.csv
  outputs/evaluation/model_comparison.md       (table + accuracy/speed/size discussion)
  outputs/evaluation/final_experiment_report.md (dataset + training + test results)

Every number comes from the measured JSON files; nothing is estimated.

Usage:
    python src/evaluation/compare_segmentation_models.py
    python src/evaluation/compare_segmentation_models.py --a yolo11n_seg --b yolo26n_seg --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "outputs" / "evaluation"
VALIDATION_JSON = ROOT / "outputs" / "dataset_validation" / "validation_results.json"
DISPLAY = {"yolo11n_seg": "YOLO11n-seg", "yolo26n_seg": "YOLO26n-seg"}

# (row label, getter, higher_is_better, format)
ROWS = [
    ("Mask Precision", lambda r: r["metrics"]["mask_precision"], True, "{:.4f}"),
    ("Mask Recall", lambda r: r["metrics"]["mask_recall"], True, "{:.4f}"),
    ("Mask F1", lambda r: r["metrics"]["mask_f1"], True, "{:.4f}"),
    ("Mask mAP50", lambda r: r["metrics"]["mask_map50"], True, "{:.4f}"),
    ("Mask mAP50-95", lambda r: r["metrics"]["mask_map50_95"], True, "{:.4f}"),
    ("Box Precision", lambda r: r["metrics"]["box_precision"], True, "{:.4f}"),
    ("Box Recall", lambda r: r["metrics"]["box_recall"], True, "{:.4f}"),
    ("Box F1", lambda r: r["metrics"]["box_f1"], True, "{:.4f}"),
    ("Box mAP50", lambda r: r["metrics"]["box_map50"], True, "{:.4f}"),
    ("Box mAP50-95", lambda r: r["metrics"]["box_map50_95"], True, "{:.4f}"),
    ("Inference ms/image (batch 1)", lambda r: r["latency_benchmark"]["inference_ms"], False, "{:.2f}"),
    ("Pure inference FPS", lambda r: r["latency_benchmark"]["pure_inference_fps"], True, "{:.1f}"),
    ("Pipeline ms/image (pre+inf+post)", lambda r: r["latency_benchmark"]["pipeline_ms"], False, "{:.2f}"),
    ("Pipeline FPS", lambda r: r["latency_benchmark"]["pipeline_fps"], True, "{:.1f}"),
    ("Val-loop inference ms/image (batched)", lambda r: r["val_speed_ms_per_image"].get("inference"), False,
     "{:.2f}"),
    ("Model size MB (best.pt)", lambda r: r["model_size_mb"], False, "{:.2f}"),
    ("Training wall-clock duration", lambda r: r["training"]["duration_seconds"], False, "dur"),
    ("Median epoch time s (train + val)", lambda r: r.get("epoch_time", {}).get("median_s"), False, "{:.1f}"),
    ("Pauses (epochs > 5x median)", lambda r: r.get("epoch_time", {}).get("pauses"), None, "{}"),
    ("Completed epochs", lambda r: r["training"]["completed_epochs"], None, "{}"),
]


def fmt(val, spec: str) -> str:
    if val is None:
        return "n/a"
    if spec == "dur":
        h, rem = divmod(int(val), 3600)
        return f"{h}h {rem // 60:02d}m {rem % 60:02d}s"
    return spec.format(val)


def epoch_times(weights: Path) -> dict:
    """Per-epoch time from results.csv; wall-clock totals can contain pauses (sleep/lid closed)."""
    csv = weights.parent.parent / "results.csv"
    if not csv.exists():
        return {}
    d = pd.read_csv(csv)
    d.columns = [c.strip() for c in d.columns]
    dt = d["time"].diff().fillna(d["time"].iloc[0])
    med = float(dt.median())
    pauses = dt[dt > 5 * med]
    return {"median_s": med, "pauses": int(len(pauses)),
            "pause_epochs": [int(e) for e in d.loc[pauses.index, "epoch"]],
            "pause_seconds": float((pauses - med).sum())}


def rel_diff(a: float, b: float) -> str:
    return f"{(b - a) / a * 100:+.1f} %" if a else "n/a"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", default="yolo11n_seg")
    parser.add_argument("--b", default="yolo26n_seg")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    res = {}
    for tag in (args.a, args.b):
        path = EVAL_DIR / f"{tag}_{args.split}_metrics.json"
        if not path.exists():
            sys.exit(f"Missing {path.relative_to(ROOT)} - run evaluate_segmentation.py for {tag} first.")
        res[tag] = json.loads(path.read_text(encoding="utf-8"))
    for r in res.values():
        r["epoch_time"] = epoch_times(ROOT / r["weights"])
    A, B = res[args.a], res[args.b]
    na, nb = DISPLAY.get(args.a, args.a), DISPLAY.get(args.b, args.b)

    # Fairness checks: same data, same evaluation settings, same device
    issues = []
    if A["training"].get("manifest_sha256") != B["training"].get("manifest_sha256"):
        issues.append("Models were trained on different dataset manifests.")
    if A["eval_settings"] != B["eval_settings"]:
        issues.append(f"Evaluation settings differ: {A['eval_settings']} vs {B['eval_settings']}.")
    if A["environment"].get("gpu_name") != B["environment"].get("gpu_name") or \
            A["environment"]["device"] != B["environment"]["device"]:
        issues.append("Speed was measured on different devices - speed numbers are not comparable.")

    rows, md = [], [f"| Metric | {na} | {nb} | Better |", "|---|---|---|---|"]
    for label, get, higher, spec in ROWS:
        va, vb = get(A), get(B)
        better = ""
        if higher is not None and va is not None and vb is not None and va != vb:
            better = na if (va > vb) == higher else nb
        rows.append({"metric": label, na: va, nb: vb, "better": better})
        md.append(f"| {label} | {fmt(va, spec)} | {fmt(vb, spec)} | {better} |")
    pd.DataFrame(rows).to_csv(EVAL_DIR / "model_comparison.csv", index=False)

    ma, mb = A["metrics"], B["metrics"]
    la, lb = A["latency_benchmark"], B["latency_benchmark"]
    env = A["environment"]
    device_txt = env.get("gpu_name") or env.get("cpu") or env["device"]

    def winner(key_a, key_b, higher=True):
        if key_a == key_b:
            return None
        return na if (key_a > key_b) == higher else nb

    acc_w = winner(ma["mask_map50_95"], mb["mask_map50_95"])
    spd_w = winner(la["inference_ms"], lb["inference_ms"], higher=False)
    size_w = winner(A["model_size_mb"], B["model_size_mb"], higher=False)
    discussion = [
        "## Discussion", "",
        f"**Accuracy.** Mask mAP50-95: {na} {ma['mask_map50_95']:.4f} vs {nb} {mb['mask_map50_95']:.4f} "
        f"({rel_diff(ma['mask_map50_95'], mb['mask_map50_95'])} for {nb}). "
        f"Mask mAP50: {ma['mask_map50']:.4f} vs {mb['mask_map50']:.4f}. "
        f"Mask F1: {ma['mask_f1']:.4f} vs {mb['mask_f1']:.4f} "
        f"(precision {ma['mask_precision']:.4f}/{mb['mask_precision']:.4f}, "
        f"recall {ma['mask_recall']:.4f}/{mb['mask_recall']:.4f}).", "",
        f"**Speed** (batch 1, {la['images']} test images, imgsz {la['imgsz']}, {device_txt}). "
        f"Pure inference: {la['inference_ms']:.2f} ms ({la['pure_inference_fps']:.1f} FPS) vs "
        f"{lb['inference_ms']:.2f} ms ({lb['pure_inference_fps']:.1f} FPS). Full pipeline "
        f"(pre + inference + post): {la['pipeline_ms']:.2f} ms ({la['pipeline_fps']:.1f} FPS) vs "
        f"{lb['pipeline_ms']:.2f} ms ({lb['pipeline_fps']:.1f} FPS).", "",
        f"**Model size.** best.pt: {A['model_size_mb']:.2f} MB vs {B['model_size_mb']:.2f} MB.", "",
        "**Real-time suitability.** " + "; ".join(
            f"{n}: {l['pipeline_fps']:.1f} FPS end-to-end ({'>= 30 FPS' if l['pipeline_fps'] >= 30 else '< 30 FPS'})"
            for n, l in ((na, la), (nb, lb))) + f" on {device_txt}. Speed depends on hardware; these numbers "
        "only hold for the measured device.", "",
        "**Summary.** " + ", ".join(
            f"{k}: {v or 'tie'}" for k, v in (("higher mask mAP50-95", acc_w), ("lower latency", spd_w),
                                               ("smaller file", size_w))) + ".",
        "",
        "Training time: compare the median epoch time, not the wall-clock total. "
        + " ".join(f"{n} wall-clock time includes {r['epoch_time']['pause_seconds'] / 60:.0f} min of pause "
                   f"(epoch {', '.join(map(str, r['epoch_time']['pause_epochs']))}, computer asleep/idle)."
                   for n, r in ((na, A), (nb, B)) if r.get("epoch_time", {}).get("pauses")),
        "",
        "The winner is not decided by mAP alone: a small accuracy difference may matter less than a "
        "latency or size advantage on the target inspection hardware. Differences of a few thousandths "
        "in mAP on a 500-image test set may be within run-to-run variance (single seed).",
    ]
    if issues:
        discussion += ["", "**Fairness warnings:** " + " ".join(issues)]

    header = [f"# Model comparison - {na} vs {nb} ({args.split.upper()} split)", "",
              f"Test images: {A['num_images']}. Weights: `{A['weights']}`, `{B['weights']}`. "
              f"Evaluation: imgsz {A['eval_settings']['imgsz']}, conf {A['eval_settings']['conf']}, "
              f"NMS IoU {A['eval_settings']['iou']}.", ""]
    (EVAL_DIR / "model_comparison.md").write_text("\n".join(header + md + [""] + discussion) + "\n",
                                                  encoding="utf-8")

    # Final experiment report
    val = json.loads(VALIDATION_JSON.read_text(encoding="utf-8")) if VALIDATION_JSON.exists() else None
    rep = ["# Final experiment report - YOLO11n-seg vs YOLO26n-seg", "",
           "> Under identical dataset, training, and evaluation conditions, how do YOLO11n-seg and "
           "YOLO26n-seg compare for single-class fabric defect segmentation?", "",
           "## Dataset", "", "ZJU-Leaper, single class `0 = defect`; normal images are negatives (empty labels).", ""]
    if val:
        rep += ["| split | images | defective | normal | instances |", "|---|---|---|---|---|"]
        rep += [f"| {s} | {v['images']} | {v['defective_images']} | {v['negative_images']} | {v['instances']} |"
                for s, v in val["splits"].items()]
        rep += ["", f"Split overlap: {val['split_overlap']}. Full report: "
                "`outputs/dataset_validation/dataset_report.md`.", ""]
    rep += ["## Training", "", "| | " + na + " | " + nb + " |", "|---|---|---|"]
    for label, key in (("Status", "status"), ("Completed epochs", "completed_epochs"),
                       ("Max epochs", "epochs"), ("Early stopped", "early_stopped"),
                       ("Best epoch (val mask mAP50-95)", "best_epoch_by_val_mask_map50_95"),
                       ("Duration", "duration_hms")):
        rep.append(f"| {label} | {A['training'].get(key)} | {B['training'].get(key)} |")
    rep += [f"| best.pt | `{A['weights']}` | `{B['weights']}` |", "",
            "Identical config: `configs/segmentation_training.yaml` (seed 42, 100 epochs, imgsz 640, batch 8, "
            "AdamW lr0 0.001, weight decay 0.0005, cosine LR, patience 20, default Ultralytics augmentation).",
            "", f"Environment: Ultralytics {env['ultralytics']}, PyTorch {env['torch']}, Python {env['python']}, "
            f"device {device_txt}.", "", "## Test results", ""] + md + [""] + discussion
    (EVAL_DIR / "final_experiment_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")

    print("\n".join(md))
    for i in issues:
        print(f"WARNING: {i}")
    print(f"\nWrote {', '.join(p for p in ('model_comparison.csv', 'model_comparison.md', 'final_experiment_report.md'))}"
          f" to outputs/evaluation/")


if __name__ == "__main__":
    main()
