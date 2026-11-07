"""Report the Python / PyTorch / CUDA / Ultralytics setup of this machine.

Usage (from the project root, with .venv activated):

    python src/utils/check_environment.py

The script never crashes because an optional package (PyTorch, CUDA,
Ultralytics, ...) is missing; it reports the problem instead.
"""

from __future__ import annotations

import importlib
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

REQUIRED_PYTHON = (3, 11)


IMPORT_ERRORS: dict[str, str] = {}


def try_import(name: str) -> ModuleType | None:
    """Import a module by name, returning None if it is unavailable."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError:
        IMPORT_ERRORS[name] = "not installed"
    except Exception as exc:  # noqa: BLE001 - installed but broken
        IMPORT_ERRORS[name] = f"import failed ({type(exc).__name__}: {exc})"
    return None


def module_version(name: str) -> str:
    module = try_import(name)
    if module is None:
        return IMPORT_ERRORS[name]
    return str(getattr(module, "__version__", "unknown"))


def python_info() -> list[str]:
    version = platform.python_version()
    lines = [f"Python: {version}"]
    if sys.version_info[:2] != REQUIRED_PYTHON:
        required = ".".join(map(str, REQUIRED_PYTHON))
        lines.append(f"  WARNING: project targets Python {required}.x")
    lines.append(f"Python executable: {sys.executable}")
    in_venv = sys.prefix != sys.base_prefix
    lines.append(f"Virtual environment active: {'Yes' if in_venv else 'No'}")
    return lines


def nvidia_smi_info() -> list[str]:
    """Query the NVIDIA driver directly (works even without PyTorch)."""
    if shutil.which("nvidia-smi") is None:
        return ["nvidia-smi: not found (no NVIDIA driver detected)"]
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return [f"nvidia-smi: failed to run ({exc})"]

    gpus = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not gpus:
        return ["nvidia-smi: no GPU reported"]
    return [f"NVIDIA GPU (driver): {gpu}" for gpu in gpus]


def torch_info() -> list[str]:
    torch = try_import("torch")
    if torch is None:
        return ["PyTorch installed: No"]

    lines = [
        "PyTorch installed: Yes",
        f"PyTorch version: {torch.__version__}",
        f"torchvision version: {module_version('torchvision')}",
    ]
    cuda_available = bool(torch.cuda.is_available())
    lines.append(f"CUDA available: {cuda_available}")
    lines.append(f"CUDA version (PyTorch build): {torch.version.cuda or 'none (CPU build)'}")
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(index)
            major, minor = torch.cuda.get_device_capability(index)
            lines.append(f"GPU {index}: {name} (compute capability {major}.{minor})")
    else:
        lines.append("GPU: none usable by PyTorch")
    return lines


def yolo_family_info() -> list[str]:
    """Check whether the installed Ultralytics knows YOLO11 and YOLO26.

    This only inspects the bundled model configs; it does not download weights.
    """
    ultralytics = try_import("ultralytics")
    if ultralytics is None:
        return ["YOLO11 available: No (ultralytics not installed)",
                "YOLO26 available: No (ultralytics not installed)"]

    cfg_dir = Path(ultralytics.__file__).parent / "cfg" / "models"
    families = {"YOLO11": cfg_dir / "11" / "yolo11.yaml",
                "YOLO26": cfg_dir / "26" / "yolo26.yaml"}
    return [f"{family} available: {'Yes' if cfg.is_file() else 'No'}"
            for family, cfg in families.items()]


def main() -> None:
    sections = [
        ["Fabric Defect Detection - Environment Check"],
        python_info() + [f"Operating System: {platform.system()} {platform.release()} "
                         f"({platform.version()})"],
        [
            f"Ultralytics: {module_version('ultralytics')}",
            f"OpenCV: {module_version('cv2')}",
            f"NumPy: {module_version('numpy')}",
        ],
        nvidia_smi_info(),
        torch_info(),
        yolo_family_info(),
    ]
    print("\n\n".join("\n".join(section) for section in sections))


if __name__ == "__main__":
    main()
