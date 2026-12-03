from __future__ import annotations

import argparse
import importlib.metadata
import os
import platform
import shutil
import sys
from pathlib import Path


def version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("ocr", "propainter"), required=True)
    parser.add_argument("--propainter-root", type=Path)
    parser.add_argument("--prepare-models", action="store_true")
    return parser.parse_args()


def verify_ocr(prepare_models: bool) -> int:
    import cv2
    import numpy
    import paddle

    print(f"Python: {platform.python_version()} ({platform.architecture()[0]})")
    print(f"PaddlePaddle GPU: {version('paddlepaddle-gpu')}")
    print(f"PaddlePaddle CPU: {version('paddlepaddle')}")
    print(f"PaddleOCR: {version('paddleocr')}")
    print(f"NumPy: {numpy.__version__}")
    print(f"OpenCV: {cv2.__version__}")
    compiled = bool(paddle.device.is_compiled_with_cuda())
    count = paddle.device.cuda.device_count() if compiled else 0
    print(f"CUDA build: {compiled}")
    print(f"CUDA devices: {count}")
    paddle.utils.run_check()
    if prepare_models:
        from paddleocr import PaddleOCR
        print("Downloading/preparing Chinese PP-OCRv4 models...")
        PaddleOCR(use_angle_cls=True, lang="ch", show_log=True)
    print("OCR environment verification passed.")
    return 0


def verify_propainter(root: Path | None) -> int:
    import cv2
    import numpy
    import torch
    import torchvision

    if root is None or not (root / "inference_propainter.py").is_file():
        raise RuntimeError("ProPainter source root is missing or invalid")
    print(f"Python: {platform.python_version()} ({platform.architecture()[0]})")
    print(f"PyTorch: {torch.__version__}")
    print(f"Torchvision: {torchvision.__version__}")
    print(f"NumPy: {numpy.__version__}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA runtime: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        raise RuntimeError("CUDA is not available to PyTorch")
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise RuntimeError("FFmpeg/ffprobe is missing from PATH")
    print("ProPainter environment verification passed.")
    return 0


def main() -> int:
    args = parse_args()
    try:
        return verify_ocr(args.prepare_models) if args.mode == "ocr" else verify_propainter(args.propainter_root)
    except Exception as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
