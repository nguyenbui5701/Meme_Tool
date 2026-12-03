"""Compare decoded pixels and read time without running PaddleOCR."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2


def read_window(video: Path, start: int, count: int, mode: str) -> dict:
    capture = cv2.VideoCapture(str(video))
    hashes, elapsed = [], 0.0
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        for index in range(start, start + count):
            begin = perf_counter()
            if mode == 'seek' or index == start:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            elapsed += perf_counter() - begin
            if not ok:
                raise ValueError(f"Cannot decode frame {index}")
            hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
    finally:
        capture.release()
    return {'read_seconds': elapsed, 'frame_hashes': hashes}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames-per-window', type=int, default=90)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new report path.')
    if args.frames_per_window <= 0:
        parser.error('--frames-per-window must be positive.')
    video = args.video.resolve()
    capture = cv2.VideoCapture(str(video))
    metadata = {name: capture.get(prop) for name, prop in (
        ('frame_count', cv2.CAP_PROP_FRAME_COUNT), ('fps', cv2.CAP_PROP_FPS),
        ('width', cv2.CAP_PROP_FRAME_WIDTH), ('height', cv2.CAP_PROP_FRAME_HEIGHT),
    )}
    capture.release()
    count = min(args.frames_per_window, int(metadata['frame_count']))
    if count <= 0:
        parser.error('Video contains no readable frames.')
    starts = sorted(set([0, (int(metadata['frame_count']) - count) // 2,
                         int(metadata['frame_count']) - count]))
    windows = []
    for number, start in enumerate(starts):
        print(f'[decode-bench] frames {start}-{start + count - 1}', flush=True)
        # Alternate order to reduce the benefit of a warm filesystem cache.
        modes = ('seek', 'sequential') if number % 2 == 0 else ('sequential', 'seek')
        results = {mode: read_window(video, start, count, mode) for mode in modes}
        mismatches = [start + i for i, (a, b) in enumerate(zip(
            results['seek']['frame_hashes'], results['sequential']['frame_hashes'],
        )) if a != b]
        windows.append({'start_frame': start, 'frames': count, **results,
                        'mismatched_frames': mismatches})
        print(f"[decode-bench] seek={results['seek']['read_seconds']:.3f}s "
              f"sequential={results['sequential']['read_seconds']:.3f}s "
              f"mismatches={len(mismatches)}", flush=True)
    report = {'video': str(video), 'metadata': metadata, 'windows': windows,
              'all_tested_pixels_identical': not any(w['mismatched_frames'] for w in windows),
              'timing_scope': 'VideoCapture.set + read only; excludes hashing and OCR'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    print(f'[decode-bench] report: {args.output}')
    return 0 if report['all_tested_pixels_identical'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
