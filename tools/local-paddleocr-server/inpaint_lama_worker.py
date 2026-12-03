#!/usr/bin/env python3
"""Small isolated worker for the optional simple-lama-inpainting fallback."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("frames", type=Path)
    parser.add_argument("masks", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.device.lower() == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    try:
        from PIL import Image
        from simple_lama_inpainting import SimpleLama
    except ImportError as error:
        print(
            "simple-lama-inpainting is not installed in the LaMa environment. "
            "Install it with: python -m pip install simple-lama-inpainting",
            file=sys.stderr,
        )
        print(error, file=sys.stderr)
        return 2

    frame_paths = sorted(args.frames.glob("*.png"))
    mask_paths = sorted(args.masks.glob("*.png"))
    if not frame_paths or len(frame_paths) != len(mask_paths):
        print("Frame and mask directories must contain the same non-zero number of PNG files", file=sys.stderr)
        return 2
    args.output.mkdir(parents=True, exist_ok=True)
    model = SimpleLama()
    for index, (frame_path, mask_path) in enumerate(zip(frame_paths, mask_paths), start=1):
        image = Image.open(frame_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        original_size = image.size
        process_size = (max(8, args.width), max(8, args.height))
        process_image = image.resize(process_size, Image.Resampling.LANCZOS)
        process_mask = mask.resize(process_size, Image.Resampling.NEAREST)
        result = model(process_image, process_mask)
        if result.size != original_size:
            result = result.resize(original_size, Image.Resampling.LANCZOS)
        result.save(args.output / frame_path.name)
        if index == 1 or index % 10 == 0 or index == len(frame_paths):
            print(f"[lama] {index}/{len(frame_paths)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
