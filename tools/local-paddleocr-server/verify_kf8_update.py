from __future__ import annotations

import importlib.metadata
import sys


def version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def main() -> int:
    try:
        import video_ocr_timeline_v4_smooth_fix3_no_flicker as pipeline
    except Exception as error:
        print(f"[KF8 VERIFY] Import failed: {error}", file=sys.stderr)
        return 2

    required = (
        "reread_suspect_rotated_labels",
        "reread_symbol_heavy_captions",
        "project_fragment_onto_canonical_track",
        "short_label_has_nearby_evidence",
    )
    missing = [name for name in required if not hasattr(pipeline, name)]
    detected = getattr(pipeline, "CAPTION_PIPELINE_VERSION", "unknown")
    print(f"Pipeline: {detected}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"PaddleOCR: {version('paddleocr')}")
    print(f"PaddlePaddle GPU: {version('paddlepaddle-gpu')}")
    print(f"PaddlePaddle CPU: {version('paddlepaddle')}")
    if detected != "KF8" or missing:
        print("[KF8 VERIFY] Wrong or incomplete OCR script.", file=sys.stderr)
        if missing:
            print("[KF8 VERIFY] Missing: " + ", ".join(missing), file=sys.stderr)
        return 2
    print("KF8 update verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
