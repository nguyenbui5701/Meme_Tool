from __future__ import annotations

import argparse
import importlib.metadata
import os
import platform
import sys
from pathlib import Path


REQUIRED_GPU_DLLS = (
    "cudnn64_8.dll",
    "cudnn_ops_infer64_8.dll",
    "zlibwapi.dll",
)


def distribution_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def find_on_path(filename: str) -> Path | None:
    for raw_directory in os.environ.get("PATH", "").split(os.pathsep):
        directory = raw_directory.strip('" ')
        if not directory:
            continue
        candidate = Path(directory) / filename
        if candidate.is_file():
            return candidate
    return None


def bundled_model_options(root: Path) -> dict[str, str]:
    paths = {
        "det_model_dir": root / "models" / "det" / "ch" / "ch_PP-OCRv4_det_infer",
        "rec_model_dir": root / "models" / "rec" / "ch" / "ch_PP-OCRv4_rec_infer",
        "cls_model_dir": root / "models" / "cls" / "ch_ppocr_mobile_v2.0_cls_infer",
    }
    return {
        key: str(path)
        for key, path in paths.items()
        if (path / "inference.pdmodel").is_file()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prepare-models",
        action="store_true",
        help="Initialize PaddleOCR and download missing Chinese models.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(f"Python: {platform.python_version()} ({platform.architecture()[0]})")
    print(f"PaddleOCR: {distribution_version('paddleocr')}")
    print(f"PaddlePaddle CPU: {distribution_version('paddlepaddle')}")
    print(f"PaddlePaddle GPU: {distribution_version('paddlepaddle-gpu')}")
    print(f"NumPy: {distribution_version('numpy')}")
    print(f"OpenCV headless: {distribution_version('opencv-python-headless')}")

    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
        import paddle
        import paddleocr  # noqa: F401
    except Exception as error:
        print(f"[ERROR] Python dependency import failed: {error}", file=sys.stderr)
        return 2

    gpu_build = bool(paddle.device.is_compiled_with_cuda())
    print(f"CUDA build: {gpu_build}")
    if gpu_build:
        missing_dlls = [name for name in REQUIRED_GPU_DLLS if find_on_path(name) is None]
        if missing_dlls:
            print(
                "[ERROR] Missing GPU DLL(s) on PATH: " + ", ".join(missing_dlls),
                file=sys.stderr,
            )
            return 2
        try:
            device_count = paddle.device.cuda.device_count()
        except Exception as error:
            print(f"[ERROR] Cannot query the NVIDIA GPU: {error}", file=sys.stderr)
            return 2
        print(f"CUDA devices: {device_count}")
        if device_count < 1:
            print("[ERROR] No CUDA device is available.", file=sys.stderr)
            return 2

    try:
        paddle.utils.run_check()
    except Exception as error:
        print(f"[ERROR] PaddlePaddle verification failed: {error}", file=sys.stderr)
        return 2

    model_options = bundled_model_options(Path(__file__).resolve().parent)
    print(f"Bundled Chinese model directories: {len(model_options)}/3")
    if args.prepare_models:
        from paddleocr import PaddleOCR

        print("Preparing PaddleOCR Chinese detection/recognition/classifier models...")
        PaddleOCR(
            use_angle_cls=True,
            lang="ch",
            show_log=True,
            **model_options,
        )
        print("PaddleOCR models are ready.")

    print("Environment verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
