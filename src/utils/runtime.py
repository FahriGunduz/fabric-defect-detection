"""Small runtime helpers shared by the training / evaluation / inference scripts."""

from __future__ import annotations

import hashlib
import os
import platform
import sys
from pathlib import Path

import yaml

# Use the operating system's certificate store for HTTPS downloads (pretrained
# weights, fonts). Needed when antivirus software (e.g. Norton) inspects HTTPS
# with its own root certificate, which certifi's bundle does not contain.
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "segmentation_training.yaml"
RUNS_DIR = PROJECT_ROOT / "runs" / "segment"
MODELS_DIR = PROJECT_ROOT / "models"
# Same dataset profile switch as src/data/zju_common.py (ZJU_DATASET=full).
_SUFFIX = "_full" if os.environ.get("ZJU_DATASET", "").lower() == "full" else ""
MANIFEST_CSV = PROJECT_ROOT / "outputs" / f"dataset_selection{_SUFFIX}" / "selected_dataset.csv"
VALIDATION_JSON = PROJECT_ROOT / "outputs" / f"dataset_validation{_SUFFIX}" / "validation_results.json"


def abs_path(path: str | Path) -> Path:
    """Resolve a CLI path against the caller's working directory."""
    p = Path(path)
    return p if p.is_absolute() else (Path.cwd() / p).resolve()


def enter_project_root() -> None:
    """Run Ultralytics from the repo root so repo-relative dataset paths resolve."""
    os.chdir(PROJECT_ROOT)


def load_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def import_torch():
    """Import torch or exit with an actionable message (e.g. Windows Smart App Control)."""
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: PyTorch cannot be imported: {exc}")
        if "4551" in str(exc):
            print("Windows Application Control / Smart App Control is blocking PyTorch's DLLs.\n"
                  "Either allow PyTorch on this machine or run the same commands on Google Colab\n"
                  "(see README -> 'Reproducing training on an NVIDIA GPU / Colab').")
        sys.exit(2)
    return torch


def select_device(torch, requested: str | None = None) -> str:
    """CUDA if available, otherwise CPU. Intel XPU is never selected automatically."""
    if requested not in (None, "", "auto"):
        return requested
    if torch.cuda.is_available():
        return "0"
    print("WARNING:\nCUDA is not available.\nTraining will use CPU and may be significantly slower.")
    return "cpu"


def device_info(torch, device: str) -> dict:
    info = {"device": device, "cpu": platform.processor() or platform.machine(),
            "cuda_available": torch.cuda.is_available(), "cuda_version": torch.version.cuda}
    if device != "cpu" and torch.cuda.is_available():
        idx = int(str(device).split(",")[0])
        props = torch.cuda.get_device_properties(idx)
        info.update({"gpu_name": props.name, "gpu_memory_gb": round(props.total_memory / 1024**3, 2),
                     "cudnn_version": torch.backends.cudnn.version()})
    return info


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_weights(name_or_path: str) -> Path:
    """Local checkpoint path; official names (yolo11n-seg.pt) are cached in models/."""
    p = abs_path(name_or_path)
    if p.exists():
        return p
    local = MODELS_DIR / Path(name_or_path).name
    if not local.exists():
        from ultralytics.utils.downloads import attempt_download_asset

        MODELS_DIR.mkdir(exist_ok=True)
        attempt_download_asset(local)
    if not local.exists():
        sys.exit(f"Could not find or download weights '{name_or_path}'.")
    return local
