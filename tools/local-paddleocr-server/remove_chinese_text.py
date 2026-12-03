#!/usr/bin/env python3
"""Remove OCR-localized text from video with scene-aware ROI inpainting.

The main process deliberately has no Torch dependency. AI backends run in
their own Python environments so PaddleOCR and video inpainting can keep
independent CUDA/package stacks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


EXIT_OK = 0
EXIT_INPUT_ERROR = 2
EXIT_FALLBACK_USED = 3


class CleanVideoError(RuntimeError):
    """A user-facing pipeline error."""


class BackendError(CleanVideoError):
    def __init__(self, message: str, *, out_of_memory: bool = False) -> None:
        super().__init__(message)
        self.out_of_memory = out_of_memory


@dataclass(frozen=True)
class BBox:
    x: float
    y: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.width / 2.0, self.y + self.height / 2.0

    def clipped(self, width: int, height: int) -> "BBox | None":
        left = max(0.0, self.x)
        top = max(0.0, self.y)
        right = min(float(width), self.right)
        bottom = min(float(height), self.bottom)
        if right <= left or bottom <= top:
            return None
        return BBox(left, top, right - left, bottom - top)

    def expanded(self, padding: float) -> "BBox":
        return BBox(
            self.x - padding,
            self.y - padding,
            self.width + padding * 2.0,
            self.height + padding * 2.0,
        )


@dataclass(frozen=True)
class BBoxKeyframe:
    frame: int
    bbox: BBox


@dataclass(frozen=True)
class OCRSegment:
    segment_id: str
    text: str
    first_frame: int
    last_frame: int
    cover_bbox: BBox
    keyframes: tuple[BBoxKeyframe, ...] = ()

    def bbox_at(self, frame: int) -> BBox | None:
        if frame < self.first_frame or frame > self.last_frame:
            return None
        if not self.keyframes:
            return self.cover_bbox
        if frame <= self.keyframes[0].frame:
            return self.keyframes[0].bbox
        if frame >= self.keyframes[-1].frame:
            return self.keyframes[-1].bbox
        for start, end in zip(self.keyframes, self.keyframes[1:]):
            if start.frame <= frame <= end.frame:
                span = max(1, end.frame - start.frame)
                amount = (frame - start.frame) / span
                return interpolate_bbox(start.bbox, end.bbox, amount)
        return self.cover_bbox


@dataclass(frozen=True)
class VideoSpec:
    width: int
    height: int
    fps: float
    total_frames: int
    shot_boundaries: tuple[int, ...]


@dataclass(frozen=True)
class InpaintAssetsSpec:
    path: Path
    width: int
    height: int
    fps: float
    total_frames: int
    source_start_frame: int
    source_end_frame: int
    archive_frame_count: int
    mask_pattern: str


@dataclass
class RegionTask:
    task_id: int
    first_frame: int
    last_frame: int
    shot_start: int
    shot_end: int
    segments: list[OCRSegment] = field(default_factory=list)
    x_fraction_start: float = 0.0
    x_fraction_end: float = 1.0
    tile_index: int = 0
    tile_count: int = 1
    context_pixels: int | None = None


@dataclass(frozen=True)
class PatchOperation:
    frame: int
    image_path: Path
    mask_path: Path
    origin_x: int
    origin_y: int
    crop_width: int
    crop_height: int


@dataclass
class RunStats:
    task_count: int = 0
    chunk_count: int = 0
    propainter_chunks: int = 0
    lama_chunks: int = 0
    opencv_chunks: int = 0
    oom_retries: int = 0
    fallback_chunks: int = 0
    output_frames: int = 0
    propainter_worker_starts: int = 0
    propainter_worker_jobs: int = 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Remove text represented by an OpenReel PaddleOCR timeline JSON. "
            "The OCR stage is not run again."
        )
    )
    parser.add_argument("video", type=Path, help="Source video")
    parser.add_argument("timeline", type=Path, help="*.gpu.timeline.json from the OCR step")
    parser.add_argument("--output", type=Path, required=True, help="New cleaned video")
    parser.add_argument(
        "--inpaint-assets-zip",
        type=Path,
        default=None,
        help="Optional openreel-inpaint-assets-v1 ZIP; its per-frame masks replace adaptive masks",
    )
    parser.add_argument(
        "--engine",
        choices=("propainter", "lama", "opencv"),
        default="propainter",
        help="Primary inpainting backend (default: propainter)",
    )
    parser.add_argument(
        "--fallback-engine",
        choices=("lama", "opencv", "none"),
        default="lama",
        help="Backend after reduced ProPainter retry (default: lama)",
    )
    parser.add_argument(
        "--propainter-root",
        type=Path,
        default=Path(os.environ["PROPAINTER_ROOT"]) if os.environ.get("PROPAINTER_ROOT") else None,
        help="Official ProPainter checkout; may also be set with PROPAINTER_ROOT",
    )
    parser.add_argument(
        "--propainter-python",
        type=Path,
        default=Path(os.environ.get("PROPAINTER_PYTHON", sys.executable)),
        help="Python executable in the ProPainter environment",
    )
    parser.add_argument(
        "--persistent-propainter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep ProPainter models loaded across all chunks (default: true)",
    )
    parser.add_argument(
        "--performance-profile",
        choices=("quality", "balanced", "fast"),
        default="balanced",
        help="Processing defaults; explicit chunk/model/RAFT flags take precedence (default: balanced)",
    )
    parser.add_argument(
        "--coalesce-rois",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Combine nearby sequential captions into shared spatial lanes",
    )
    parser.add_argument("--coalesce-gap-frames", type=int, default=12)
    parser.add_argument("--min-model-text-height", type=float, default=None)
    parser.add_argument(
        "--lama-python",
        type=Path,
        default=Path(os.environ.get("LAMA_PYTHON", sys.executable)),
        help="Python executable containing simple-lama-inpainting",
    )
    parser.add_argument("--device", default="cuda:0", help="cuda:0 or cpu")
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use FP16 with ProPainter (default: true)",
    )
    parser.add_argument("--chunk-frames", type=int, default=None)
    parser.add_argument("--overlap-frames", type=int, default=6)
    parser.add_argument("--neighbor-length", type=int, default=5)
    parser.add_argument("--ref-stride", type=int, default=15)
    parser.add_argument("--propainter-subvideo-length", type=int, default=20)
    parser.add_argument("--raft-iterations", type=int, default=None)
    parser.add_argument("--max-model-pixels", type=int, default=None)
    parser.add_argument("--retry-model-pixels", type=int, default=57_600)
    parser.add_argument("--retry-chunk-frames", type=int, default=12)
    parser.add_argument(
        "--mask-mode",
        choices=("hybrid", "adaptive", "bbox"),
        default="adaptive",
        help="Mask used when no inpaint ZIP is supplied (default: adaptive)",
    )
    parser.add_argument(
        "--archive-mask-mode",
        choices=("bbox", "hybrid", "adaptive"),
        default="bbox",
        help="Mask used with --inpaint-assets-zip (default: bbox)",
    )
    parser.add_argument(
        "--archive-mask-dilation-px",
        type=int,
        default=8,
        help="Expand ZIP masks before inpainting/compositing to cover glow and outline (default: 8)",
    )
    parser.add_argument(
        "--motion-mask-lookahead-frames",
        type=int,
        default=3,
        help="Union moving masks with their future tracked position to cover OCR lag (default: 3)",
    )
    parser.add_argument(
        "--motion-mask-lookbehind-frames",
        type=int,
        default=2,
        help="Union moving masks with recent tracked positions to cover a lagging trailing edge (default: 2)",
    )
    parser.add_argument(
        "--motion-mask-width-padding-ratio",
        type=float,
        default=0.16,
        help="Horizontal safety padding per side for moving masks (default: 0.16)",
    )
    parser.add_argument(
        "--static-mask-width-padding-ratio",
        type=float,
        default=0.16,
        help="Horizontal safety padding per side for static masks (default: 0.16)",
    )
    parser.add_argument(
        "--mask-timing-padding-frames",
        type=int,
        default=2,
        help="Extend CLEAN mask timing around OCR segment boundaries (default: 2)",
    )
    parser.add_argument(
        "--mask-dilation-ratio",
        type=float,
        default=0.07,
        help="Dilation radius relative to OCR bbox height",
    )
    parser.add_argument(
        "--roi-context-ratio",
        type=float,
        default=1.0,
        help="ROI context on each side relative to text height",
    )
    parser.add_argument(
        "--isolate-segment-rois",
        "--isolate-motion-rois",
        dest="isolate_segment_rois",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Process every OCR segment in an independent ROI (default: true; "
            "--isolate-motion-rois is kept as a compatibility alias)"
        ),
    )
    parser.add_argument(
        "--max-roi-width",
        type=int,
        default=720,
        help="Split long single-track masks into moving horizontal ROI tiles (default: 720)",
    )
    parser.add_argument(
        "--tile-static-rois",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also split wide static captions into tiles (default: false)",
    )
    parser.add_argument("--start-time", type=float, default=None, help="Optional benchmark range start")
    parser.add_argument("--end-time", type=float, default=None, help="Optional benchmark range end")
    parser.add_argument("--keep-masks", action="store_true", help="Keep temporary frames/masks/patches")
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--plan-only", action="store_true", help="Validate and print tasks without inpainting")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--video-codec", default="libx264")
    parser.add_argument(
        "--preset",
        default=None,
        help="FFmpeg encoder preset; defaults depend on --performance-profile",
    )
    parser.add_argument("--crf", type=int, default=18)
    args = parser.parse_args(argv)
    profile_defaults = {
        "quality": {
            "chunk_frames": 20,
            "max_model_pixels": 76_800,
            "raft_iterations": 20,
            "coalesce_rois": False,
            "min_model_text_height": 24.0,
            "preset": "medium",
        },
        "balanced": {
            "chunk_frames": 48,
            "max_model_pixels": 76_800,
            "raft_iterations": 20,
            "coalesce_rois": True,
            "min_model_text_height": 20.0,
            "preset": "veryfast",
        },
        "fast": {
            "chunk_frames": 64,
            "max_model_pixels": 51_200,
            "raft_iterations": 12,
            "coalesce_rois": True,
            "min_model_text_height": 18.0,
            "preset": "ultrafast",
        },
    }[args.performance_profile]
    for name, value in profile_defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    return args


def bbox_from_json(value: object, *, field_name: str) -> BBox:
    if not isinstance(value, dict):
        raise CleanVideoError(f"{field_name} must be an object")
    try:
        bbox = BBox(
            float(value["x"]),
            float(value["y"]),
            float(value["width"]),
            float(value["height"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise CleanVideoError(f"Invalid {field_name}: {value!r}") from error
    if bbox.width <= 0 or bbox.height <= 0:
        raise CleanVideoError(f"{field_name} width and height must be positive")
    return bbox


def load_timeline(path: Path) -> tuple[VideoSpec, list[OCRSegment]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CleanVideoError(f"Cannot read timeline JSON: {path}: {error}") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("video"), dict):
        raise CleanVideoError("Timeline JSON is missing the video object")
    video = payload["video"]
    try:
        spec = VideoSpec(
            width=int(video["width"]),
            height=int(video["height"]),
            fps=float(video["frame_rate"]),
            total_frames=int(video["total_frames"]),
            shot_boundaries=tuple(
                sorted(
                    {
                        int(value)
                        for value in payload.get("analysis", {}).get("shot_boundaries", [])
                        if 0 < int(value) < int(video["total_frames"])
                    }
                )
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise CleanVideoError("Timeline JSON has invalid video metadata") from error
    if spec.width <= 0 or spec.height <= 0 or spec.fps <= 0 or spec.total_frames <= 0:
        raise CleanVideoError("Timeline video metadata must be positive")

    raw_segments = payload.get("segments")
    if not isinstance(raw_segments, list):
        raise CleanVideoError("Timeline JSON is missing segments[]")
    segments: list[OCRSegment] = []
    for index, value in enumerate(raw_segments):
        if not isinstance(value, dict):
            raise CleanVideoError(f"segments[{index}] must be an object")
        segment_id = str(value.get("id") or f"segment_{index + 1}")
        try:
            first_frame = int(value["first_visible_frame"])
            last_frame = int(value["last_visible_frame"])
        except (KeyError, TypeError, ValueError) as error:
            raise CleanVideoError(f"Invalid timing for segment {segment_id}") from error
        first_frame = max(0, first_frame)
        last_frame = min(spec.total_frames - 1, last_frame)
        if last_frame < first_frame:
            continue
        cover_bbox = bbox_from_json(value.get("cover_bbox"), field_name=f"{segment_id}.cover_bbox")
        keyframes: list[BBoxKeyframe] = []
        raw_keyframes = value.get("bbox_keyframes", [])
        if not isinstance(raw_keyframes, list):
            raise CleanVideoError(f"{segment_id}.bbox_keyframes must be an array")
        for keyframe_index, raw_keyframe in enumerate(raw_keyframes):
            if not isinstance(raw_keyframe, dict):
                raise CleanVideoError(f"Invalid keyframe {keyframe_index} for {segment_id}")
            bbox_value = raw_keyframe.get("motion_cover_bbox") or raw_keyframe.get("cover_bbox")
            keyframes.append(
                BBoxKeyframe(
                    int(raw_keyframe["frame"]),
                    bbox_from_json(
                        bbox_value,
                        field_name=f"{segment_id}.bbox_keyframes[{keyframe_index}]",
                    ),
                )
            )
        keyframes.sort(key=lambda item: item.frame)
        segments.append(
            OCRSegment(
                segment_id=segment_id,
                text=str(value.get("text") or ""),
                first_frame=first_frame,
                last_frame=last_frame,
                cover_bbox=cover_bbox,
                keyframes=tuple(keyframes),
            )
        )
    return spec, segments


def load_inpaint_assets(path: Path, video_spec: VideoSpec) -> InpaintAssetsSpec:
    if not path.is_file():
        raise CleanVideoError(f"Inpaint assets ZIP does not exist: {path}")
    try:
        with zipfile.ZipFile(path, "r") as archive:
            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
    except (OSError, KeyError, UnicodeDecodeError, json.JSONDecodeError, zipfile.BadZipFile) as error:
        raise CleanVideoError(f"Cannot read inpaint assets ZIP: {path}: {error}") from error
    if manifest.get("type") != "openreel-inpaint-assets-v1":
        raise CleanVideoError(f"Unsupported inpaint assets schema in {path}")
    try:
        video = manifest["video"]
        archive_range = manifest["range"]
        layout = manifest["layout"]
        result = InpaintAssetsSpec(
            path=path,
            width=int(video["width"]),
            height=int(video["height"]),
            fps=float(video["frame_rate"]),
            total_frames=int(video["total_frames"]),
            source_start_frame=int(archive_range["source_start_frame"]),
            source_end_frame=int(archive_range["source_end_frame_exclusive"]),
            archive_frame_count=int(archive_range["archive_frame_count"]),
            mask_pattern=str(layout["mask_pattern"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise CleanVideoError(f"Invalid inpaint assets manifest in {path}") from error
    if (result.width, result.height) != (video_spec.width, video_spec.height):
        raise CleanVideoError(
            f"Inpaint assets are {result.width}x{result.height}, but timeline is "
            f"{video_spec.width}x{video_spec.height}"
        )
    if result.total_frames != video_spec.total_frames or not math.isclose(
        result.fps,
        video_spec.fps,
        rel_tol=0.0,
        abs_tol=0.01,
    ):
        raise CleanVideoError(
            "Inpaint assets do not match the timeline frame count/FPS: "
            f"ZIP={result.total_frames}@{result.fps:.6g}, "
            f"timeline={video_spec.total_frames}@{video_spec.fps:.6g}"
        )
    if result.source_end_frame - result.source_start_frame != result.archive_frame_count:
        raise CleanVideoError("Inpaint assets frame range/count is inconsistent")
    return result


def read_archived_crop_masks(
    assets: InpaintAssetsSpec,
    global_frames: Sequence[int],
    origins: Sequence[tuple[int, int]],
    crop_width: int,
    crop_height: int,
) -> tuple[list[np.ndarray], list[bool]]:
    masks: list[np.ndarray] = []
    active: list[bool] = []
    try:
        archive = zipfile.ZipFile(assets.path, "r")
    except (OSError, zipfile.BadZipFile) as error:
        raise CleanVideoError(f"Cannot open inpaint assets ZIP: {assets.path}: {error}") from error
    with archive:
        for source_frame, (origin_x, origin_y) in zip(global_frames, origins):
            if not assets.source_start_frame <= source_frame < assets.source_end_frame:
                crop_mask = np.zeros((crop_height, crop_width), dtype=np.uint8)
            else:
                archive_index = source_frame - assets.source_start_frame
                try:
                    member = assets.mask_pattern % archive_index
                    encoded = np.frombuffer(archive.read(member), dtype=np.uint8)
                except (KeyError, TypeError, ValueError) as error:
                    raise CleanVideoError(
                        f"Missing mask for source frame {source_frame} in {assets.path}"
                    ) from error
                full_mask = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
                if full_mask is None or full_mask.shape != (assets.height, assets.width):
                    raise CleanVideoError(
                        f"Invalid mask dimensions for source frame {source_frame} in {assets.path}"
                    )
                crop_mask = full_mask[
                    origin_y : origin_y + crop_height,
                    origin_x : origin_x + crop_width,
                ].copy()
            masks.append(crop_mask)
            active.append(bool(np.any(crop_mask)))
    return masks, active


def interpolate_bbox(start: BBox, end: BBox, amount: float) -> BBox:
    amount = min(1.0, max(0.0, amount))
    return BBox(
        start.x + (end.x - start.x) * amount,
        start.y + (end.y - start.y) * amount,
        start.width + (end.width - start.width) * amount,
        start.height + (end.height - start.height) * amount,
    )


def union_bboxes(values: Iterable[BBox]) -> BBox | None:
    boxes = list(values)
    if not boxes:
        return None
    left = min(item.x for item in boxes)
    top = min(item.y for item in boxes)
    right = max(item.right for item in boxes)
    bottom = max(item.bottom for item in boxes)
    return BBox(left, top, right - left, bottom - top)


def bboxes_near(left: BBox, right: BBox) -> bool:
    # cover_bbox already contains OCR padding. Only merge regions that really
    # touch, otherwise transitive proximity can turn a whole shot into one ROI.
    padding = min(4.0, max(left.height, right.height) * 0.08)
    a = left.expanded(padding)
    b = right.expanded(padding)
    return a.x < b.right and a.right > b.x and a.y < b.bottom and a.bottom > b.y


def shot_ranges(spec: VideoSpec) -> list[tuple[int, int]]:
    starts = [0, *spec.shot_boundaries]
    ends = [boundary - 1 for boundary in spec.shot_boundaries] + [spec.total_frames - 1]
    return [(start, end) for start, end in zip(starts, ends) if start <= end]


def segments_are_neighbors(
    left: OCRSegment,
    right: OCRSegment,
    first_frame: int,
    last_frame: int,
) -> bool:
    overlap_start = max(left.first_frame, right.first_frame, first_frame)
    overlap_end = min(left.last_frame, right.last_frame, last_frame)
    if overlap_start > overlap_end:
        return False
    frames = {overlap_start, overlap_end, (overlap_start + overlap_end) // 2}
    for frame in frames:
        left_bbox = left.bbox_at(frame)
        right_bbox = right.bbox_at(frame)
        if left_bbox is not None and right_bbox is not None and bboxes_near(left_bbox, right_bbox):
            return True
    return False


def build_region_tasks(
    spec: VideoSpec,
    segments: Sequence[OCRSegment],
    *,
    range_start: int = 0,
    range_end: int | None = None,
    isolate_segment_rois: bool = True,
) -> list[RegionTask]:
    range_end = spec.total_frames - 1 if range_end is None else range_end
    tasks: list[RegionTask] = []
    next_id = 1
    for source_shot_start, source_shot_end in shot_ranges(spec):
        task_range_start = max(source_shot_start, range_start)
        task_range_end = min(source_shot_end, range_end)
        if task_range_start > task_range_end:
            continue
        candidates = [
            segment
            for segment in segments
            if segment.first_frame <= task_range_end and segment.last_frame >= task_range_start
        ]
        if not candidates:
            continue
        parent = list(range(len(candidates)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(left_index: int, right_index: int) -> None:
            left_root = find(left_index)
            right_root = find(right_index)
            if left_root != right_root:
                parent[right_root] = left_root

        for left_index, left in enumerate(candidates):
            for right_index in range(left_index + 1, len(candidates)):
                if isolate_segment_rois:
                    continue
                if segments_are_neighbors(
                    left,
                    candidates[right_index],
                    task_range_start,
                    task_range_end,
                ):
                    union(left_index, right_index)
        groups: dict[int, list[OCRSegment]] = {}
        for index, segment in enumerate(candidates):
            groups.setdefault(find(index), []).append(segment)
        for group in groups.values():
            first_frame = max(task_range_start, min(item.first_frame for item in group))
            last_frame = min(task_range_end, max(item.last_frame for item in group))
            tasks.append(
                RegionTask(
                    task_id=next_id,
                    first_frame=first_frame,
                    last_frame=last_frame,
                    shot_start=source_shot_start,
                    shot_end=source_shot_end,
                    segments=sorted(group, key=lambda item: item.segment_id),
                )
            )
            next_id += 1
    return sorted(tasks, key=lambda item: (item.first_frame, item.task_id))


def task_vertical_signature(task: RegionTask) -> tuple[float, float]:
    boxes: list[BBox] = []
    for segment in task.segments:
        boxes.append(segment.cover_bbox)
        boxes.extend(keyframe.bbox for keyframe in segment.keyframes)
    centers = [box.center[1] for box in boxes]
    heights = [box.height for box in boxes]
    return float(np.median(centers)), float(np.median(heights))


def task_range_gap(left: RegionTask, right: RegionTask) -> int:
    if left.last_frame < right.first_frame:
        return right.first_frame - left.last_frame - 1
    if right.last_frame < left.first_frame:
        return left.first_frame - right.last_frame - 1
    return 0


def lane_preserves_model_text_height(
    tasks: Sequence[RegionTask],
    *,
    spec: VideoSpec,
    max_model_pixels: int,
    min_model_text_height: float,
    context_ratio: float,
    motion_width_padding_ratio: float,
    static_width_padding_ratio: float,
) -> bool:
    first_frame = min(task.first_frame for task in tasks)
    last_frame = max(task.last_frame for task in tasks)
    segments = [segment for task in tasks for segment in task.segments]
    for frame in range(first_frame, last_frame + 1):
        active = [
            (segment, bbox)
            for segment in segments
            if (bbox := segment.bbox_at(frame)) is not None
        ]
        if len(active) < 2:
            continue
        padded: list[BBox] = []
        for segment, bbox in active:
            ratio = motion_width_padding_ratio if segment.keyframes else static_width_padding_ratio
            horizontal_padding = bbox.width * max(0.0, ratio)
            padded.append(
                BBox(
                    bbox.x - horizontal_padding,
                    bbox.y,
                    bbox.width + horizontal_padding * 2.0,
                    bbox.height,
                )
            )
        combined = union_bboxes(padded)
        if combined is None:
            continue
        context = max(16.0, combined.height * max(0.0, context_ratio))
        crop_width = min(float(spec.width), combined.width + context * 2.0)
        crop_height = min(float(spec.height), combined.height + context * 2.0)
        scale = min(1.0, math.sqrt(max_model_pixels / max(1.0, crop_width * crop_height)))
        if min(bbox.height for _, bbox in active) * scale < min_model_text_height:
            return False
    return True


def coalesce_region_tasks(
    tasks: Sequence[RegionTask],
    *,
    spec: VideoSpec,
    enabled: bool,
    max_gap_frames: int,
    max_model_pixels: int,
    min_model_text_height: float,
    context_ratio: float,
    motion_width_padding_ratio: float,
    static_width_padding_ratio: float,
) -> list[RegionTask]:
    """Group captions in the same visual row while preserving model detail."""
    if not enabled:
        return list(tasks)
    lanes: list[list[RegionTask]] = []
    for task in sorted(tasks, key=lambda item: (item.shot_start, item.first_frame, item.task_id)):
        center_y, height = task_vertical_signature(task)
        candidates: list[tuple[float, int]] = []
        for lane_index, lane in enumerate(lanes):
            if lane[0].shot_start != task.shot_start or lane[0].shot_end != task.shot_end:
                continue
            lane_first = min(item.first_frame for item in lane)
            lane_last = max(item.last_frame for item in lane)
            lane_range = RegionTask(0, lane_first, lane_last, task.shot_start, task.shot_end)
            if task_range_gap(lane_range, task) > max_gap_frames:
                continue
            lane_center, lane_height = task_vertical_signature(
                RegionTask(
                    0,
                    lane_first,
                    lane_last,
                    task.shot_start,
                    task.shot_end,
                    [segment for item in lane for segment in item.segments],
                )
            )
            distance = abs(center_y - lane_center)
            vertical_match = distance <= max(12.0, 0.75 * max(height, lane_height))
            overlap = max(
                0,
                min(lane_last, task.last_frame) - max(lane_first, task.first_frame) + 1,
            )
            shorter_duration = min(
                lane_last - lane_first + 1,
                task.last_frame - task.first_frame + 1,
            )
            persistent_overlap = overlap / max(1, shorter_duration) >= 0.8
            if not vertical_match and not persistent_overlap:
                continue
            if not lane_preserves_model_text_height(
                [*lane, task],
                spec=spec,
                max_model_pixels=max_model_pixels,
                min_model_text_height=min_model_text_height,
                context_ratio=context_ratio,
                motion_width_padding_ratio=motion_width_padding_ratio,
                static_width_padding_ratio=static_width_padding_ratio,
            ):
                continue
            candidates.append((distance, lane_index))
        if candidates:
            lanes[min(candidates)[1]].append(task)
        else:
            lanes.append([task])

    output: list[RegionTask] = []
    for task_id, lane in enumerate(lanes, start=1):
        output.append(
            RegionTask(
                task_id=task_id,
                first_frame=min(item.first_frame for item in lane),
                last_frame=max(item.last_frame for item in lane),
                shot_start=lane[0].shot_start,
                shot_end=lane[0].shot_end,
                segments=sorted(
                    [segment for item in lane for segment in item.segments],
                    key=lambda item: (item.first_frame, item.segment_id),
                ),
            )
        )
    return sorted(output, key=lambda item: (item.first_frame, item.task_id))


def pad_region_task_timing(
    tasks: Sequence[RegionTask],
    *,
    padding_frames: int,
    range_start: int,
    range_end: int,
) -> list[RegionTask]:
    if padding_frames <= 0:
        return list(tasks)
    for task in tasks:
        task.first_frame = max(
            task.shot_start,
            range_start,
            task.first_frame - padding_frames,
        )
        task.last_frame = min(
            task.shot_end,
            range_end,
            task.last_frame + padding_frames,
        )
    return sorted(tasks, key=lambda item: (item.first_frame, item.task_id))


def task_bbox_dimensions(task: RegionTask) -> tuple[float, float]:
    boxes: list[BBox] = []
    for segment in task.segments:
        boxes.append(segment.cover_bbox)
        boxes.extend(keyframe.bbox for keyframe in segment.keyframes)
    if not boxes:
        return 0.0, 0.0
    return max(item.width for item in boxes), max(item.height for item in boxes)


def split_wide_region_tasks(
    tasks: Sequence[RegionTask],
    *,
    spec: VideoSpec,
    max_roi_width: int,
    context_ratio: float,
    tile_static_rois: bool = False,
) -> list[RegionTask]:
    """Split a long single caption into moving tiles without changing its timing."""
    output: list[RegionTask] = []
    for task in tasks:
        max_bbox_width, max_bbox_height = task_bbox_dimensions(task)
        if (
            len(task.segments) != 1
            or max_roi_width <= 0
            or (not tile_static_rois and not task.segments[0].keyframes)
        ):
            output.append(task)
            continue
        base_context = max(16, int(round(max_bbox_height * max(0.0, context_ratio))))
        tile_context = min(base_context, max(16, max_roi_width // 4))
        content_capacity = max(64, max_roi_width - tile_context * 2)
        tile_count = max(1, int(math.ceil(max_bbox_width / content_capacity)))
        if tile_count == 1:
            output.append(task)
            continue
        for tile_index in range(tile_count):
            candidate = RegionTask(
                task_id=0,
                first_frame=task.first_frame,
                last_frame=task.last_frame,
                shot_start=task.shot_start,
                shot_end=task.shot_end,
                segments=task.segments,
                x_fraction_start=tile_index / tile_count,
                x_fraction_end=(tile_index + 1) / tile_count,
                tile_index=tile_index,
                tile_count=tile_count,
                context_pixels=tile_context,
            )
            if any(
                active_bboxes(candidate, frame, spec.width, spec.height)
                for frame in range(candidate.first_frame, candidate.last_frame + 1)
            ):
                output.append(candidate)
    for task_id, task in enumerate(output, start=1):
        task.task_id = task_id
    return sorted(output, key=lambda item: (item.first_frame, item.task_id))


def task_segment_bbox(
    task: RegionTask,
    segment: OCRSegment,
    frame: int,
    width: int,
    height: int,
) -> BBox | None:
    bbox = segment.bbox_at(frame)
    if bbox is None:
        return None
    if task.tile_count > 1:
        left = bbox.x + bbox.width * task.x_fraction_start
        right = bbox.x + bbox.width * task.x_fraction_end
        bbox = BBox(left, bbox.y, right - left, bbox.height)
    return bbox.clipped(width, height)


def active_bboxes(task: RegionTask, frame: int, width: int, height: int) -> list[BBox]:
    return [
        bbox
        for segment in task.segments
        if (bbox := task_segment_bbox(task, segment, frame, width, height)) is not None
    ]


def nearest_bbox_union(task: RegionTask, frame: int, width: int, height: int) -> BBox:
    direct = union_bboxes(active_bboxes(task, frame, width, height))
    if direct is not None:
        return direct
    max_distance = max(frame - task.first_frame, task.last_frame - frame)
    for distance in range(1, max_distance + 1):
        for candidate in (frame - distance, frame + distance):
            if candidate < task.first_frame or candidate > task.last_frame:
                continue
            fallback = union_bboxes(active_bboxes(task, candidate, width, height))
            if fallback is not None:
                return fallback
    raise CleanVideoError(f"Task {task.task_id} bbox is outside the video for its full duration")


def compute_crop_geometry(
    task: RegionTask,
    frames: Sequence[int],
    spec: VideoSpec,
    context_ratio: float,
    *,
    motion_lookahead_frames: int = 0,
    motion_lookbehind_frames: int = 0,
    motion_width_padding_ratio: float = 0.0,
    static_width_padding_ratio: float = 0.0,
    safety_timing_padding_frames: int = 0,
) -> tuple[int, int, list[tuple[int, int]]]:
    unions: list[BBox] = []
    for frame in frames:
        base = nearest_bbox_union(task, frame, spec.width, spec.height)
        safety_boxes = [
            safety_bbox
            for segment in task.segments
            if (
                segment.first_frame - safety_timing_padding_frames
                <= frame
                <= segment.last_frame + safety_timing_padding_frames
            )
            if (
                safety_bbox := tracking_safety_bbox(
                    task,
                    segment,
                    frame,
                    video_width=spec.width,
                    video_height=spec.height,
                    lookahead_frames=motion_lookahead_frames,
                    lookbehind_frames=motion_lookbehind_frames,
                    motion_width_padding_ratio=motion_width_padding_ratio,
                    static_width_padding_ratio=static_width_padding_ratio,
                )
            )
            is not None
            if (safety_bbox := safety_bbox.clipped(spec.width, spec.height)) is not None
        ]
        unions.append(union_bboxes([base, *safety_boxes]) or base)
    max_height = max(item.height for item in unions)
    context = (
        task.context_pixels
        if task.context_pixels is not None
        else max(16, int(round(max_height * max(0.0, context_ratio))))
    )
    crop_width = min(spec.width, int(math.ceil(max(item.width for item in unions) + context * 2)))
    crop_height = min(spec.height, int(math.ceil(max(item.height for item in unions) + context * 2)))
    crop_width = max(8, crop_width)
    crop_height = max(8, crop_height)
    origins: list[tuple[int, int]] = []
    for bbox in unions:
        center_x, center_y = bbox.center
        origin_x = int(round(center_x - crop_width / 2.0))
        origin_y = int(round(center_y - crop_height / 2.0))
        origin_x = min(max(0, origin_x), spec.width - crop_width)
        origin_y = min(max(0, origin_y), spec.height - crop_height)
        origins.append((origin_x, origin_y))
    return crop_width, crop_height, smooth_origins(origins)


def smooth_origins(origins: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    if len(origins) < 3:
        return list(origins)
    output: list[tuple[int, int]] = []
    for index in range(len(origins)):
        start = max(0, index - 1)
        end = min(len(origins), index + 2)
        output.append(
            (
                int(round(float(np.median([value[0] for value in origins[start:end]])))),
                int(round(float(np.median([value[1] for value in origins[start:end]])))),
            )
        )
    return output


def model_size_for_crop(width: int, height: int, max_pixels: int) -> tuple[int, int]:
    if max_pixels <= 0:
        raise CleanVideoError("--max-model-pixels must be positive")
    scale = min(1.0, math.sqrt(max_pixels / max(1.0, width * height)))
    model_width = max(8, int(math.floor(width * scale / 8.0)) * 8)
    model_height = max(8, int(math.floor(height * scale / 8.0)) * 8)
    while model_width * model_height > max_pixels and (model_width > 8 or model_height > 8):
        if model_width >= model_height and model_width > 8:
            model_width -= 8
        elif model_height > 8:
            model_height -= 8
    return model_width, model_height


def adaptive_text_mask(
    frame: np.ndarray,
    bbox: BBox,
    *,
    dilation_ratio: float,
    force_bbox: bool = False,
) -> tuple[np.ndarray, bool]:
    height, width = frame.shape[:2]
    clipped = bbox.clipped(width, height)
    mask = np.zeros((height, width), dtype=np.uint8)
    if clipped is None:
        return mask, False
    x1 = max(0, int(math.floor(clipped.x)))
    y1 = max(0, int(math.floor(clipped.y)))
    x2 = min(width, int(math.ceil(clipped.right)))
    y2 = min(height, int(math.ceil(clipped.bottom)))
    if x2 <= x1 or y2 <= y1:
        return mask, False
    if force_bbox:
        mask[y1:y2, x1:x2] = 255
        return mask, True

    roi = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur_size = max(3, int(round(min(roi.shape[:2]) * 0.25)) | 1)
    blur_size = min(blur_size, 31)
    background = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
    contrast = cv2.absdiff(gray, background)
    contrast_threshold = max(10.0, float(np.percentile(contrast, 68)))
    contrast_mask = (contrast >= contrast_threshold).astype(np.uint8) * 255
    low = max(20, int(np.percentile(gray, 20)))
    high = max(low + 20, int(np.percentile(gray, 80)))
    edges = cv2.Canny(gray, low, min(255, high))
    candidate = cv2.bitwise_or(contrast_mask, cv2.dilate(edges, np.ones((3, 3), np.uint8)))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    refined = np.zeros_like(candidate)
    roi_area = max(1, candidate.shape[0] * candidate.shape[1])
    for component in range(1, component_count):
        area = int(stats[component, cv2.CC_STAT_AREA])
        component_width = int(stats[component, cv2.CC_STAT_WIDTH])
        component_height = int(stats[component, cv2.CC_STAT_HEIGHT])
        if area < 2 or area > roi_area * 0.45:
            continue
        if component_width < 2 and component_height < 3:
            continue
        refined[labels == component] = 255

    coverage = float(np.count_nonzero(refined)) / roi_area
    fallback = coverage < 0.025 or coverage > 0.72
    if fallback:
        refined[:, :] = 255
    dilation = min(10, max(3, int(round(clipped.height * max(0.0, dilation_ratio)))))
    kernel_size = dilation * 2 + 1
    refined = cv2.dilate(refined, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)))
    mask[y1:y2, x1:x2] = refined
    return mask, fallback


def hybrid_text_mask(
    frame: np.ndarray,
    bbox: BBox,
    *,
    dilation_ratio: float,
) -> tuple[np.ndarray, bool]:
    """Prefer a generously expanded glyph mask and retain bbox fallback safety."""
    mask, fallback = adaptive_text_mask(
        frame,
        bbox,
        dilation_ratio=dilation_ratio,
    )
    if fallback or not np.any(mask):
        return mask, fallback
    extra = min(8, max(2, int(round(bbox.height * 0.035))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (extra * 2 + 1, extra * 2 + 1))
    return cv2.dilate(mask, kernel), False


def shift_mask(mask: np.ndarray, delta_x: int, delta_y: int) -> np.ndarray:
    return cv2.warpAffine(
        mask,
        np.array([[1.0, 0.0, float(delta_x)], [0.0, 1.0, float(delta_y)]], dtype=np.float32),
        (mask.shape[1], mask.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def stabilize_masks(
    masks: Sequence[np.ndarray],
    origins: Sequence[tuple[int, int]],
    active: Sequence[bool],
) -> list[np.ndarray]:
    output: list[np.ndarray] = []
    for index, mask in enumerate(masks):
        combined = mask.copy()
        if active[index]:
            for neighbor in (index - 1, index + 1):
                if neighbor < 0 or neighbor >= len(masks) or not active[neighbor]:
                    continue
                delta_x = origins[neighbor][0] - origins[index][0]
                delta_y = origins[neighbor][1] - origins[index][1]
                combined = cv2.bitwise_or(combined, shift_mask(masks[neighbor], delta_x, delta_y))
        output.append(combined)
    return output


def read_video_frames(video_path: Path, frames: Sequence[int]) -> list[np.ndarray]:
    if not frames:
        return []
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise CleanVideoError(f"Cannot open video: {video_path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    result: list[np.ndarray] = []
    try:
        expected = frames[0]
        for frame_index in frames:
            while expected <= frame_index:
                ok, image = capture.read()
                if not ok or image is None:
                    raise CleanVideoError(f"Cannot decode frame {expected} from {video_path}")
                if expected == frame_index:
                    result.append(image)
                expected += 1
    finally:
        capture.release()
    return result


def write_chunk_inputs(
    root: Path,
    frames: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
) -> tuple[Path, Path]:
    frame_dir = root / "input"
    mask_dir = root / "masks"
    frame_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    for index, (frame, mask) in enumerate(zip(frames, masks)):
        name = f"{index:08d}.png"
        if not cv2.imwrite(str(frame_dir / name), frame):
            raise CleanVideoError(f"Cannot write temporary frame {frame_dir / name}")
        if not cv2.imwrite(str(mask_dir / name), mask):
            raise CleanVideoError(f"Cannot write temporary mask {mask_dir / name}")
    return frame_dir, mask_dir


def stream_subprocess(command: Sequence[str], *, cwd: Path | None, env: dict[str, str] | None = None) -> str:
    print("[video-clean] exec:", subprocess.list2cmdline(list(command)), flush=True)
    try:
        process = subprocess.Popen(
            list(command),
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as error:
        raise BackendError(f"Cannot start inpainting backend: {error}") from error
    lines: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        line = line.rstrip()
        lines.append(line)
        print(f"[inpaint] {line}", flush=True)
    return_code = process.wait()
    output = "\n".join(lines)
    if return_code != 0:
        lowered = output.lower()
        raise BackendError(
            f"Inpainting backend exited with code {return_code}",
            out_of_memory=(
                "out of memory" in lowered
                or "cuda error: memory" in lowered
                or "cudnn_status_alloc_failed" in lowered
            ),
        )
    return output


def cuda_environment(device: str) -> dict[str, str]:
    env = os.environ.copy()
    if device.lower() == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    elif device.lower().startswith("cuda:"):
        env["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
    return env


class ProPainterSession:
    PROTOCOL_PREFIX = "@@OPENREEL_PROPAINTER@@"

    def __init__(
        self,
        *,
        root: Path,
        python: Path,
        device: str,
        fp16: bool,
    ) -> None:
        self.root = root.resolve()
        self.python = python.resolve()
        self.device = device
        self.fp16 = fp16
        self.process: subprocess.Popen[str] | None = None
        self.job_count = 0
        self.start_count = 0
        self.startup_seconds = 0.0

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        worker = Path(__file__).with_name("propainter_worker.py")
        if not worker.is_file():
            raise BackendError(f"ProPainter worker not found: {worker}")
        command = [
            str(self.python),
            str(worker),
            "--root",
            str(self.root),
            "--device",
            self.device,
        ]
        if self.fp16:
            command.append("--fp16")
        print("[video-clean] starting persistent ProPainter worker", flush=True)
        started = time.perf_counter()
        try:
            self.process = subprocess.Popen(
                command,
                cwd=str(self.root),
                env=cuda_environment(self.device),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as error:
            raise BackendError(f"Cannot start persistent ProPainter worker: {error}") from error
        self.start_count += 1
        while True:
            event = self._read_event()
            if event.get("event") == "ready":
                self.startup_seconds += time.perf_counter() - started
                print(
                    f"[video-clean] ProPainter worker ready: device={event.get('device')} "
                    f"fp16={event.get('fp16')} startup={self.startup_seconds:.1f}s",
                    flush=True,
                )
                return
            if event.get("event") == "fatal":
                raise BackendError(f"ProPainter worker startup failed: {event.get('error')}")

    def _read_event(self) -> dict:
        process = self.process
        if process is None or process.stdout is None:
            raise BackendError("ProPainter worker is not running")
        while True:
            line = process.stdout.readline()
            if line == "":
                code = process.poll()
                raise BackendError(f"ProPainter worker exited unexpectedly with code {code}")
            line = line.rstrip()
            if not line.startswith(self.PROTOCOL_PREFIX):
                if line:
                    print(f"[inpaint] {line}", flush=True)
                continue
            try:
                return json.loads(line[len(self.PROTOCOL_PREFIX) :])
            except json.JSONDecodeError as error:
                raise BackendError(f"Invalid ProPainter worker response: {error}") from error

    def run_job(
        self,
        *,
        frame_dir: Path,
        mask_dir: Path,
        result_dir: Path,
        width: int,
        height: int,
        neighbor_length: int,
        ref_stride: int,
        subvideo_length: int,
        raft_iterations: int,
    ) -> Path:
        self.start()
        process = self.process
        if process is None or process.stdin is None:
            raise BackendError("ProPainter worker stdin is unavailable")
        self.job_count += 1
        job_id = self.job_count
        request = {
            "command": "process",
            "job_id": job_id,
            "frame_dir": str(frame_dir),
            "mask_dir": str(mask_dir),
            "result_dir": str(result_dir),
            "width": width,
            "height": height,
            "neighbor_length": neighbor_length,
            "ref_stride": ref_stride,
            "subvideo_length": subvideo_length,
            "raft_iter": raft_iterations,
        }
        try:
            process.stdin.write(json.dumps(request, ensure_ascii=True) + "\n")
            process.stdin.flush()
        except (OSError, BrokenPipeError) as error:
            raise BackendError(f"Cannot send job to ProPainter worker: {error}") from error
        last_stage = ""
        while True:
            event = self._read_event()
            if event.get("job_id") not in {None, job_id}:
                continue
            event_name = event.get("event")
            if event_name == "stage":
                stage = str(event.get("stage", "working"))
                current = int(event.get("current", 0))
                total = int(event.get("total", 0))
                label = f"{stage} {current}/{total}" if total else stage
                if label != last_stage:
                    print(f"[inpaint] worker job={job_id} stage={label}", flush=True)
                    last_stage = label
                continue
            if event_name == "complete":
                if not result_dir.is_dir():
                    raise BackendError(f"ProPainter worker did not create output: {result_dir}")
                return result_dir
            if event_name in {"error", "fatal"}:
                raise BackendError(
                    f"ProPainter worker failed: {event.get('error')}",
                    out_of_memory=bool(event.get("out_of_memory")),
                )

    def close(self) -> None:
        process = self.process
        self.process = None
        if process is None:
            return
        if process.poll() is None and process.stdin is not None:
            try:
                process.stdin.write(json.dumps({"command": "shutdown"}) + "\n")
                process.stdin.flush()
            except (OSError, BrokenPipeError):
                pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run_propainter(
    frame_dir: Path,
    mask_dir: Path,
    output_root: Path,
    *,
    root: Path | None,
    python: Path,
    device: str,
    fp16: bool,
    model_width: int,
    model_height: int,
    neighbor_length: int,
    ref_stride: int,
    subvideo_length: int,
    raft_iterations: int,
    fps: float,
    session: ProPainterSession | None = None,
) -> Path:
    if root is None:
        raise BackendError(
            "ProPainter root is not configured. Pass --propainter-root or set PROPAINTER_ROOT."
        )
    inference = root / "inference_propainter.py"
    if not inference.is_file():
        raise BackendError(f"ProPainter entrypoint not found: {inference}")
    if session is not None:
        return session.run_job(
            frame_dir=frame_dir,
            mask_dir=mask_dir,
            result_dir=output_root / frame_dir.name / "frames",
            width=model_width,
            height=model_height,
            neighbor_length=neighbor_length,
            ref_stride=ref_stride,
            subvideo_length=subvideo_length,
            raft_iterations=raft_iterations,
        )
    command = [
        str(python),
        str(inference),
        "--video",
        str(frame_dir),
        "--mask",
        str(mask_dir),
        "--output",
        str(output_root),
        "--width",
        str(model_width),
        "--height",
        str(model_height),
        "--neighbor_length",
        str(max(2, neighbor_length)),
        "--ref_stride",
        str(max(1, ref_stride)),
        "--subvideo_length",
        str(max(1, subvideo_length)),
        "--raft_iter",
        str(max(1, raft_iterations)),
        "--mask_dilation",
        "0",
        "--save_fps",
        str(max(1, int(round(fps)))),
        "--save_frames",
    ]
    if fp16:
        command.append("--fp16")
    stream_subprocess(command, cwd=root, env=cuda_environment(device))
    result = output_root / frame_dir.name / "frames"
    if not result.is_dir():
        raise BackendError(f"ProPainter did not create expected output frames: {result}")
    return result


def run_lama(
    frame_dir: Path,
    mask_dir: Path,
    output_root: Path,
    *,
    python: Path,
    device: str,
    model_width: int,
    model_height: int,
) -> Path:
    worker = Path(__file__).with_name("inpaint_lama_worker.py")
    command = [
        str(python),
        str(worker),
        str(frame_dir),
        str(mask_dir),
        "--output",
        str(output_root),
        "--device",
        device,
        "--width",
        str(model_width),
        "--height",
        str(model_height),
    ]
    try:
        stream_subprocess(command, cwd=worker.parent, env=cuda_environment(device))
    except BackendError as error:
        raise BackendError(f"LaMa fallback failed: {error}", out_of_memory=error.out_of_memory) from error
    if not output_root.is_dir():
        raise BackendError(f"LaMa did not create expected output frames: {output_root}")
    return output_root


def run_opencv_inpaint(
    frames: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    output_root: Path,
) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    try:
        for index, (frame, mask) in enumerate(zip(frames, masks)):
            result = cv2.inpaint(frame, mask, 3.0, cv2.INPAINT_TELEA)
            if not cv2.imwrite(str(output_root / f"{index:08d}.png"), result):
                raise BackendError(f"Cannot write OpenCV result frame {index}")
    except cv2.error as error:
        raise BackendError(f"OpenCV inpainting failed: {error}") from error
    return output_root


def list_backend_frames(result_dir: Path, expected_count: int) -> list[Path]:
    """Return backend PNGs by numeric index, independent of zero padding."""
    indexed: list[tuple[int, Path]] = []
    for path in result_dir.glob("*.png"):
        try:
            indexed.append((int(path.stem), path))
        except ValueError:
            continue
    indexed.sort(key=lambda item: item[0])
    if len(indexed) != expected_count:
        raise BackendError(
            f"Backend produced {len(indexed)} frame(s), expected {expected_count}: {result_dir}"
        )
    expected_indexes = list(range(expected_count))
    actual_indexes = [index for index, _ in indexed]
    if actual_indexes != expected_indexes:
        raise BackendError(
            f"Backend frame indexes are incomplete: expected 0-{expected_count - 1}, "
            f"received {actual_indexes[:5]}... in {result_dir}"
        )
    return [path for _, path in indexed]


def load_backend_frame(path: Path, crop_width: int, crop_height: int) -> np.ndarray:
    """Restore model-sized backend output to the source ROI dimensions."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise BackendError(f"Cannot read backend output frame: {path}")
    if image.shape[1] != crop_width or image.shape[0] != crop_height:
        image = cv2.resize(
            image,
            (crop_width, crop_height),
            interpolation=cv2.INTER_CUBIC,
        )
    return image


def create_frame_masks(
    task: RegionTask,
    global_frames: Sequence[int],
    crops: Sequence[np.ndarray],
    origins: Sequence[tuple[int, int]],
    *,
    mask_mode: str,
    dilation_ratio: float,
    video_width: int,
    video_height: int,
) -> tuple[list[np.ndarray], list[bool], int]:
    masks: list[np.ndarray] = []
    active_flags: list[bool] = []
    fallback_count = 0
    for global_frame, crop, (origin_x, origin_y) in zip(global_frames, crops, origins):
        combined = np.zeros(crop.shape[:2], dtype=np.uint8)
        frame_active = False
        for bbox in active_bboxes(task, global_frame, video_width, video_height):
            local = BBox(bbox.x - origin_x, bbox.y - origin_y, bbox.width, bbox.height)
            if mask_mode == "hybrid":
                item_mask, fallback = hybrid_text_mask(
                    crop,
                    local,
                    dilation_ratio=dilation_ratio,
                )
            else:
                item_mask, fallback = adaptive_text_mask(
                    crop,
                    local,
                    dilation_ratio=dilation_ratio,
                    force_bbox=mask_mode == "bbox",
                )
            combined = cv2.bitwise_or(combined, item_mask)
            frame_active = frame_active or bool(np.any(item_mask))
            fallback_count += int(fallback and mask_mode in {"adaptive", "hybrid"})
        masks.append(combined)
        active_flags.append(frame_active)
    return stabilize_masks(masks, origins, active_flags), active_flags, fallback_count


def gate_archived_masks_to_task(
    task: RegionTask,
    global_frames: Sequence[int],
    masks: Sequence[np.ndarray],
    origins: Sequence[tuple[int, int]],
    *,
    video_width: int,
    video_height: int,
    padding: int = 4,
) -> list[np.ndarray]:
    """Prevent a ZIP mask for another nearby segment from leaking into this ROI."""
    output: list[np.ndarray] = []
    for global_frame, archived, (origin_x, origin_y) in zip(global_frames, masks, origins):
        gate = np.zeros_like(archived)
        crop_height, crop_width = archived.shape[:2]
        for bbox in active_bboxes(task, global_frame, video_width, video_height):
            left = max(0, int(math.floor(bbox.x - origin_x)) - padding)
            top = max(0, int(math.floor(bbox.y - origin_y)) - padding)
            right = min(crop_width, int(math.ceil(bbox.right - origin_x)) + padding)
            bottom = min(crop_height, int(math.ceil(bbox.bottom - origin_y)) + padding)
            if right > left and bottom > top:
                gate[top:bottom, left:right] = 255
        output.append(cv2.bitwise_and(archived, gate))
    return output


def dilate_archived_masks(masks: Sequence[np.ndarray], radius: int) -> list[np.ndarray]:
    if radius <= 0:
        return [mask.copy() for mask in masks]
    size = radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return [cv2.dilate(mask, kernel) for mask in masks]


def tracking_safety_masks(
    task: RegionTask,
    global_frames: Sequence[int],
    origins: Sequence[tuple[int, int]],
    *,
    crop_width: int,
    crop_height: int,
    video_width: int,
    video_height: int,
    lookahead_frames: int,
    lookbehind_frames: int = 0,
    motion_width_padding_ratio: float = 0.0,
    static_width_padding_ratio: float = 0.0,
    extend_timing: bool = False,
    timing_padding_frames: int = 0,
) -> list[np.ndarray]:
    """Cover bbox width errors and near-future positions when OCR geometry lags text."""
    output: list[np.ndarray] = []
    for frame, (origin_x, origin_y) in zip(global_frames, origins):
        mask = np.zeros((crop_height, crop_width), dtype=np.uint8)
        for segment in task.segments:
            effective_timing_padding = timing_padding_frames
            if extend_timing:
                effective_timing_padding = max(
                    effective_timing_padding,
                    lookahead_frames,
                    lookbehind_frames,
                )
            if not (
                segment.first_frame - effective_timing_padding
                <= frame
                <= segment.last_frame + effective_timing_padding
            ):
                continue
            bbox = tracking_safety_bbox(
                task,
                segment,
                frame,
                video_width=video_width,
                video_height=video_height,
                lookahead_frames=lookahead_frames,
                lookbehind_frames=lookbehind_frames,
                motion_width_padding_ratio=motion_width_padding_ratio,
                static_width_padding_ratio=static_width_padding_ratio,
            )
            if bbox is None:
                continue
            left = max(0, int(math.floor(bbox.x - origin_x)))
            top = max(0, int(math.floor(bbox.y - origin_y)))
            right = min(crop_width, int(math.ceil(bbox.right - origin_x)))
            bottom = min(crop_height, int(math.ceil(bbox.bottom - origin_y)))
            if right > left and bottom > top:
                mask[top:bottom, left:right] = 255
        output.append(mask)
    return output


def tracking_safety_bbox(
    task: RegionTask,
    segment: OCRSegment,
    frame: int,
    *,
    video_width: int,
    video_height: int,
    lookahead_frames: int,
    lookbehind_frames: int,
    motion_width_padding_ratio: float,
    static_width_padding_ratio: float,
) -> BBox | None:
    geometry_frame = min(max(frame, segment.first_frame), segment.last_frame)
    current_bbox = segment.bbox_at(geometry_frame)
    if current_bbox is None:
        return None
    is_motion = bool(segment.keyframes)
    width_padding_ratio = (
        motion_width_padding_ratio if is_motion else static_width_padding_ratio
    )
    if width_padding_ratio <= 0 and (
        not is_motion or (lookahead_frames <= 0 and lookbehind_frames <= 0)
    ):
        return None
    past_frame = (
        max(segment.first_frame, geometry_frame - max(0, lookbehind_frames))
        if is_motion
        else geometry_frame
    )
    future_frame = (
        min(segment.last_frame, geometry_frame + max(0, lookahead_frames))
        if is_motion
        else geometry_frame
    )
    candidate_frames = {past_frame, geometry_frame, future_frame}
    reference_width = max(
        bbox.width
        for candidate_frame in candidate_frames
        if (bbox := segment.bbox_at(candidate_frame)) is not None
    )
    candidates = [
        bbox
        for candidate_frame in candidate_frames
        if (
            bbox := task_segment_bbox(
                task,
                segment,
                candidate_frame,
                video_width,
                video_height,
            )
        )
        is not None
    ]
    bbox = union_bboxes(candidates)
    if bbox is None:
        return None
    horizontal_padding = reference_width * max(0.0, width_padding_ratio)
    return BBox(
        bbox.x - horizontal_padding,
        bbox.y,
        bbox.width + horizontal_padding * 2.0,
        bbox.height,
    )


def feather_mask(mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return mask
    blurred = cv2.GaussianBlur(mask, (0, 0), sigmaX=2.0, sigmaY=2.0)
    return np.maximum(mask, blurred)


def process_chunk_once(
    *,
    args: argparse.Namespace,
    task: RegionTask,
    core_start: int,
    core_end: int,
    spec: VideoSpec,
    workspace: Path,
    patch_root: Path,
    max_model_pixels: int,
    backend: str,
    stats: RunStats,
) -> list[PatchOperation]:
    expanded_start = max(task.shot_start, core_start - args.overlap_frames)
    expanded_end = min(task.shot_end, core_end + args.overlap_frames)
    global_frames = list(range(expanded_start, expanded_end + 1))
    source_frames = read_video_frames(args.video, global_frames)
    crop_width, crop_height, origins = compute_crop_geometry(
        task,
        global_frames,
        spec,
        args.roi_context_ratio,
        motion_lookahead_frames=args.motion_mask_lookahead_frames,
        motion_lookbehind_frames=args.motion_mask_lookbehind_frames,
        motion_width_padding_ratio=args.motion_mask_width_padding_ratio,
        static_width_padding_ratio=args.static_mask_width_padding_ratio,
        safety_timing_padding_frames=args.overlap_frames,
    )
    crops = [
        frame[y : y + crop_height, x : x + crop_width].copy()
        for frame, (x, y) in zip(source_frames, origins)
    ]
    if args.inpaint_assets is not None:
        backend_masks, _ = read_archived_crop_masks(
            args.inpaint_assets,
            global_frames,
            origins,
            crop_width,
            crop_height,
        )
        backend_masks = dilate_archived_masks(
            backend_masks,
            args.archive_mask_dilation_px,
        )
        gated_masks = gate_archived_masks_to_task(
            task,
            global_frames,
            backend_masks,
            origins,
            video_width=spec.width,
            video_height=spec.height,
            padding=max(4, args.archive_mask_dilation_px),
        )
        full_task = RegionTask(
            task_id=task.task_id,
            first_frame=task.first_frame,
            last_frame=task.last_frame,
            shot_start=task.shot_start,
            shot_end=task.shot_end,
            segments=task.segments,
        )
        backend_motion_masks = tracking_safety_masks(
            full_task,
            global_frames,
            origins,
            crop_width=crop_width,
            crop_height=crop_height,
            video_width=spec.width,
            video_height=spec.height,
            lookahead_frames=args.motion_mask_lookahead_frames,
            lookbehind_frames=args.motion_mask_lookbehind_frames,
            motion_width_padding_ratio=args.motion_mask_width_padding_ratio,
            static_width_padding_ratio=args.static_mask_width_padding_ratio,
            extend_timing=True,
            timing_padding_frames=args.overlap_frames,
        )
        alpha_motion_masks = tracking_safety_masks(
            task,
            global_frames,
            origins,
            crop_width=crop_width,
            crop_height=crop_height,
            video_width=spec.width,
            video_height=spec.height,
            lookahead_frames=args.motion_mask_lookahead_frames,
            lookbehind_frames=args.motion_mask_lookbehind_frames,
            motion_width_padding_ratio=args.motion_mask_width_padding_ratio,
            static_width_padding_ratio=args.static_mask_width_padding_ratio,
            timing_padding_frames=args.mask_timing_padding_frames,
        )
        backend_motion_masks = dilate_archived_masks(
            backend_motion_masks,
            args.archive_mask_dilation_px,
        )
        alpha_motion_masks = dilate_archived_masks(
            alpha_motion_masks,
            args.archive_mask_dilation_px,
        )
        backend_masks = [
            cv2.bitwise_or(archived, motion)
            for archived, motion in zip(backend_masks, backend_motion_masks)
        ]
        gated_masks = [
            cv2.bitwise_or(archived, motion)
            for archived, motion in zip(gated_masks, alpha_motion_masks)
        ]
        if args.archive_mask_mode == "bbox":
            alpha_masks = gated_masks
            fallback_count = 0
        else:
            refined_masks, _, fallback_count = create_frame_masks(
                task,
                global_frames,
                crops,
                origins,
                mask_mode=args.archive_mask_mode,
                dilation_ratio=args.mask_dilation_ratio,
                video_width=spec.width,
                video_height=spec.height,
            )
            support_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            alpha_masks = [
                cv2.bitwise_and(refined, cv2.dilate(gated, support_kernel))
                for refined, gated in zip(refined_masks, gated_masks)
            ]
    else:
        alpha_masks, _, fallback_count = create_frame_masks(
            task,
            global_frames,
            crops,
            origins,
            mask_mode=args.mask_mode,
            dilation_ratio=args.mask_dilation_ratio,
            video_width=spec.width,
            video_height=spec.height,
        )
        backend_masks = alpha_masks
        if task.tile_count > 1:
            full_task = RegionTask(
                task_id=task.task_id,
                first_frame=task.first_frame,
                last_frame=task.last_frame,
                shot_start=task.shot_start,
                shot_end=task.shot_end,
                segments=task.segments,
            )
            backend_masks, _, _ = create_frame_masks(
                full_task,
                global_frames,
                crops,
                origins,
                mask_mode=args.mask_mode,
                dilation_ratio=args.mask_dilation_ratio,
                video_width=spec.width,
                video_height=spec.height,
            )
    model_width, model_height = model_size_for_crop(crop_width, crop_height, max_model_pixels)
    chunk_root = workspace / f"task_{task.task_id:04d}_{core_start:08d}_{core_end:08d}_{backend}"
    if chunk_root.exists():
        shutil.rmtree(chunk_root)
    frame_dir, mask_dir = write_chunk_inputs(chunk_root, crops, backend_masks)
    output_root = chunk_root / "result"
    print(
        f"[video-clean] task={task.task_id} frames={core_start}-{core_end} "
        f"backend={backend} crop={crop_width}x{crop_height} "
        f"model={model_width}x{model_height} adaptive_fallbacks={fallback_count}",
        flush=True,
    )
    if backend == "propainter":
        result_dir = run_propainter(
            frame_dir,
            mask_dir,
            output_root,
            root=args.propainter_root,
            python=args.propainter_python,
            device=args.device,
            fp16=args.fp16,
            model_width=model_width,
            model_height=model_height,
            neighbor_length=args.neighbor_length,
            ref_stride=args.ref_stride,
            subvideo_length=min(args.propainter_subvideo_length, len(global_frames)),
            raft_iterations=args.raft_iterations,
            fps=spec.fps,
            session=getattr(args, "_propainter_session", None),
        )
        stats.propainter_chunks += 1
    elif backend == "lama":
        result_dir = run_lama(
            frame_dir,
            mask_dir,
            output_root,
            python=args.lama_python,
            device=args.device,
            model_width=model_width,
            model_height=model_height,
        )
        stats.lama_chunks += 1
    elif backend == "opencv":
        result_dir = run_opencv_inpaint(crops, backend_masks, output_root)
        stats.opencv_chunks += 1
    else:
        raise CleanVideoError(f"Unsupported backend: {backend}")

    result_frames = list_backend_frames(result_dir, len(global_frames))
    operations: list[PatchOperation] = []
    for global_frame in range(core_start, core_end + 1):
        relative = global_frame - expanded_start
        result_path = result_frames[relative]
        operation_dir = patch_root / f"frame_{global_frame:08d}"
        operation_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"task_{task.task_id:04d}"
        alpha_path = operation_dir / f"{suffix}.mask.png"
        alpha = feather_mask(alpha_masks[relative])
        if not cv2.imwrite(str(alpha_path), alpha):
            raise CleanVideoError(f"Cannot write patch alpha: {alpha_path}")
        origin_x, origin_y = origins[relative]
        operations.append(
            PatchOperation(
                global_frame,
                result_path,
                alpha_path,
                origin_x,
                origin_y,
                crop_width,
                crop_height,
            )
        )
    if not args.keep_masks:
        shutil.rmtree(frame_dir, ignore_errors=True)
        shutil.rmtree(mask_dir, ignore_errors=True)
    stats.chunk_count += 1
    return operations


def fallback_backends(args: argparse.Namespace) -> list[str]:
    result = [args.engine]
    if args.fallback_engine == "none":
        return result
    if args.engine == "propainter" and args.fallback_engine != "none":
        if args.fallback_engine not in result:
            result.append(args.fallback_engine)
    if "opencv" not in result:
        result.append("opencv")
    return result


def process_chunk_with_retry(
    *,
    args: argparse.Namespace,
    task: RegionTask,
    core_start: int,
    core_end: int,
    spec: VideoSpec,
    workspace: Path,
    patch_root: Path,
    stats: RunStats,
    reduced: bool = False,
) -> list[PatchOperation]:
    model_pixels = args.retry_model_pixels if reduced else args.max_model_pixels
    backends = fallback_backends(args)
    primary = backends[0]
    try:
        return process_chunk_once(
            args=args,
            task=task,
            core_start=core_start,
            core_end=core_end,
            spec=spec,
            workspace=workspace,
            patch_root=patch_root,
            max_model_pixels=model_pixels,
            backend=primary,
            stats=stats,
        )
    except BackendError as error:
        frame_count = core_end - core_start + 1
        if primary == "propainter" and error.out_of_memory:
            stats.oom_retries += 1
            print(f"[video-clean] CUDA OOM; reducing chunk/model size: {error}", flush=True)
            if frame_count > args.retry_chunk_frames:
                operations: list[PatchOperation] = []
                split = core_start + frame_count // 2 - 1
                operations.extend(
                    process_chunk_with_retry(
                        args=args,
                        task=task,
                        core_start=core_start,
                        core_end=split,
                        spec=spec,
                        workspace=workspace,
                        patch_root=patch_root,
                        stats=stats,
                        reduced=True,
                    )
                )
                operations.extend(
                    process_chunk_with_retry(
                        args=args,
                        task=task,
                        core_start=split + 1,
                        core_end=core_end,
                        spec=spec,
                        workspace=workspace,
                        patch_root=patch_root,
                        stats=stats,
                        reduced=True,
                    )
                )
                return operations
            return process_chunk_with_fallback(
                args=args,
                task=task,
                core_start=core_start,
                core_end=core_end,
                spec=spec,
                workspace=workspace,
                patch_root=patch_root,
                stats=stats,
                backends=backends[1:],
                model_pixels=args.retry_model_pixels,
            )
        print(f"[video-clean] {primary} failed; using automatic fallback: {error}", flush=True)
        return process_chunk_with_fallback(
            args=args,
            task=task,
            core_start=core_start,
            core_end=core_end,
            spec=spec,
            workspace=workspace,
            patch_root=patch_root,
            stats=stats,
            backends=backends[1:],
            model_pixels=args.retry_model_pixels,
        )


def process_chunk_with_fallback(
    *,
    args: argparse.Namespace,
    task: RegionTask,
    core_start: int,
    core_end: int,
    spec: VideoSpec,
    workspace: Path,
    patch_root: Path,
    stats: RunStats,
    backends: Sequence[str],
    model_pixels: int,
) -> list[PatchOperation]:
    last_error: Exception | None = None
    for backend in backends:
        try:
            result = process_chunk_once(
                args=args,
                task=task,
                core_start=core_start,
                core_end=core_end,
                spec=spec,
                workspace=workspace,
                patch_root=patch_root,
                max_model_pixels=model_pixels,
                backend=backend,
                stats=stats,
            )
            stats.fallback_chunks += 1
            return result
        except BackendError as error:
            last_error = error
            print(f"[video-clean] fallback {backend} failed: {error}", flush=True)
    raise CleanVideoError(f"Every inpainting backend failed: {last_error}")


def process_tasks(
    args: argparse.Namespace,
    spec: VideoSpec,
    tasks: Sequence[RegionTask],
    workspace: Path,
    stats: RunStats,
) -> dict[int, list[PatchOperation]]:
    patch_root = workspace / "patches"
    operations: dict[int, list[PatchOperation]] = {}
    for task_index, task in enumerate(tasks, start=1):
        print(
            f"[video-clean] task {task_index}/{len(tasks)}: frames={task.first_frame}-{task.last_frame} "
            f"segments={','.join(item.segment_id for item in task.segments)} "
            f"tile={task.tile_index + 1}/{task.tile_count}",
            flush=True,
        )
        core_start = task.first_frame
        while core_start <= task.last_frame:
            core_end = min(task.last_frame, core_start + args.chunk_frames - 1)
            for operation in process_chunk_with_retry(
                args=args,
                task=task,
                core_start=core_start,
                core_end=core_end,
                spec=spec,
                workspace=workspace,
                patch_root=patch_root,
                stats=stats,
            ):
                operations.setdefault(operation.frame, []).append(operation)
            core_start = core_end + 1
    return operations


def ffprobe_stream_metadata(ffprobe: str, video: Path) -> dict[str, str]:
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=color_range,color_space,color_transfer,color_primaries",
        "-of",
        "json",
        str(video),
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8")
        payload = json.loads(result.stdout)
        streams = payload.get("streams", [])
        return streams[0] if streams else {}
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
        return {}


def apply_patch(frame: np.ndarray, operation: PatchOperation) -> None:
    alpha_raw = cv2.imread(str(operation.mask_path), cv2.IMREAD_GRAYSCALE)
    if alpha_raw is None:
        raise CleanVideoError(f"Cannot read generated patch for frame {operation.frame}")
    nonzero = cv2.findNonZero(alpha_raw)
    if nonzero is None:
        return
    mask_x, mask_y, mask_width, mask_height = cv2.boundingRect(nonzero)
    patch = load_backend_frame(
        operation.image_path,
        operation.crop_width,
        operation.crop_height,
    )
    x1 = operation.origin_x + mask_x
    y1 = operation.origin_y + mask_y
    x2 = min(frame.shape[1], x1 + mask_width)
    y2 = min(frame.shape[0], y1 + mask_height)
    if x2 <= x1 or y2 <= y1:
        return
    patch = patch[mask_y : mask_y + y2 - y1, mask_x : mask_x + x2 - x1]
    alpha = alpha_raw[mask_y : mask_y + y2 - y1, mask_x : mask_x + x2 - x1]
    alpha = alpha.astype(np.float32)[:, :, None] / 255.0
    target = frame[y1:y2, x1:x2].astype(np.float32)
    frame[y1:y2, x1:x2] = np.clip(patch.astype(np.float32) * alpha + target * (1.0 - alpha), 0, 255).astype(
        np.uint8
    )


def encode_video(
    args: argparse.Namespace,
    spec: VideoSpec,
    operations: dict[int, list[PatchOperation]],
    workspace: Path,
    stats: RunStats,
    *,
    range_start: int,
    range_end: int,
) -> Path:
    silent_video = workspace / "cleaned-video-only.mp4"
    metadata = ffprobe_stream_metadata(args.ffprobe, args.video)
    command = [
        args.ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-video_size",
        f"{spec.width}x{spec.height}",
        "-framerate",
        f"{spec.fps:.12g}",
        "-i",
        "-",
        "-an",
        "-c:v",
        args.video_codec,
        "-preset",
        args.preset,
        "-crf",
        str(args.crf),
        "-pix_fmt",
        "yuv420p",
    ]
    metadata_flags = {
        "color_range": "-color_range",
        "color_space": "-colorspace",
        "color_transfer": "-color_trc",
        "color_primaries": "-color_primaries",
    }
    for key, flag in metadata_flags.items():
        value = metadata.get(key)
        if value and value != "unknown":
            command.extend([flag, str(value)])
    command.append(str(silent_video))
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    if process.stdin is None:
        raise CleanVideoError("Cannot open FFmpeg input pipe")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        process.kill()
        raise CleanVideoError(f"Cannot open source video: {args.video}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, range_start)
    try:
        for frame_index in range(range_start, range_end + 1):
            ok, frame = capture.read()
            if not ok or frame is None:
                raise CleanVideoError(f"Cannot decode source frame {frame_index}")
            if frame.shape[1] != spec.width or frame.shape[0] != spec.height:
                raise CleanVideoError(
                    f"Decoded video is {frame.shape[1]}x{frame.shape[0]}, but timeline is "
                    f"{spec.width}x{spec.height}"
                )
            for operation in operations.get(frame_index, []):
                apply_patch(frame, operation)
            process.stdin.write(frame.tobytes())
            stats.output_frames += 1
            if stats.output_frames % 100 == 0:
                total = range_end - range_start + 1
                print(f"[video-clean] encode {stats.output_frames}/{total}", flush=True)
    except BaseException:
        process.stdin.close()
        process.kill()
        raise
    finally:
        capture.release()
    process.stdin.close()
    return_code = process.wait()
    if return_code != 0:
        raise CleanVideoError(f"FFmpeg video encode failed with code {return_code}")
    return silent_video


def remux_audio(
    args: argparse.Namespace,
    silent_video: Path,
    output: Path,
    *,
    range_start: int,
    full_range: bool,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.resolve() in {args.video.resolve(), args.timeline.resolve()}:
        raise CleanVideoError("--output must not overwrite an input file")
    command = [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(silent_video)]
    if not full_range:
        command.extend(["-ss", f"{range_start:.9f}"])
    command.extend(
        [
            "-i",
            str(args.video),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-shortest",
            "-map_metadata",
            "1",
            "-movflags",
            "+faststart",
            str(output),
        ]
    )
    try:
        subprocess.run(command, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise CleanVideoError(f"FFmpeg audio remux failed: {error}") from error


def validate_runtime_video(video: Path, spec: VideoSpec) -> None:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise CleanVideoError(f"Cannot open source video: {video}")
    try:
        width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()
    if (width, height) != (spec.width, spec.height):
        raise CleanVideoError(
            f"Video dimensions {width}x{height} do not match timeline {spec.width}x{spec.height}"
        )
    if fps > 0 and abs(fps - spec.fps) > max(0.05, spec.fps * 0.002):
        raise CleanVideoError(f"Video FPS {fps:.6f} does not match timeline FPS {spec.fps:.6f}")


def validate_args(args: argparse.Namespace) -> None:
    if not args.video.is_file():
        raise CleanVideoError(f"Video does not exist: {args.video}")
    if not args.timeline.is_file():
        raise CleanVideoError(f"Timeline does not exist: {args.timeline}")
    if args.chunk_frames < 1 or args.retry_chunk_frames < 1:
        raise CleanVideoError("Chunk frame counts must be positive")
    if args.propainter_subvideo_length < 1 or args.raft_iterations < 1:
        raise CleanVideoError("ProPainter subvideo length and RAFT iterations must be positive")
    if args.coalesce_gap_frames < 0 or args.min_model_text_height <= 0:
        raise CleanVideoError("ROI coalescing gap must be non-negative and model text height positive")
    if args.overlap_frames < 0:
        raise CleanVideoError("--overlap-frames cannot be negative")
    if args.roi_context_ratio < 0 or args.mask_dilation_ratio < 0:
        raise CleanVideoError("ROI context and mask dilation ratios cannot be negative")
    if args.archive_mask_dilation_px < 0:
        raise CleanVideoError("--archive-mask-dilation-px cannot be negative")
    if args.motion_mask_lookahead_frames < 0:
        raise CleanVideoError("--motion-mask-lookahead-frames cannot be negative")
    if args.motion_mask_lookbehind_frames < 0:
        raise CleanVideoError("--motion-mask-lookbehind-frames cannot be negative")
    if args.motion_mask_width_padding_ratio < 0:
        raise CleanVideoError("--motion-mask-width-padding-ratio cannot be negative")
    if args.static_mask_width_padding_ratio < 0:
        raise CleanVideoError("--static-mask-width-padding-ratio cannot be negative")
    if args.mask_timing_padding_frames < 0:
        raise CleanVideoError("--mask-timing-padding-frames cannot be negative")
    if args.max_roi_width != 0 and args.max_roi_width < 256:
        raise CleanVideoError("--max-roi-width must be 0 (disabled) or at least 256")
    if args.end_time is not None and args.start_time is not None and args.end_time <= args.start_time:
        raise CleanVideoError("--end-time must be greater than --start-time")
    if args.output.resolve() in {args.video.resolve(), args.timeline.resolve()}:
        raise CleanVideoError("--output must not overwrite an input file")
    if args.engine == "propainter" and not args.plan_only:
        if args.propainter_root is None:
            raise CleanVideoError(
                "ProPainter is not configured. Pass --propainter-root or set PROPAINTER_ROOT."
            )
        inference = args.propainter_root / "inference_propainter.py"
        if not inference.is_file():
            raise CleanVideoError(f"ProPainter entrypoint not found: {inference}")


def print_plan(
    args: argparse.Namespace,
    spec: VideoSpec,
    segments: Sequence[OCRSegment],
    tasks: Sequence[RegionTask],
) -> None:
    moving = sum(bool(item.keyframes) for item in segments)
    total_task_frames = sum(item.last_frame - item.first_frame + 1 for item in tasks)
    chunk_count = sum(
        int(math.ceil((item.last_frame - item.first_frame + 1) / args.chunk_frames))
        for item in tasks
    )
    print(
        "[video-clean] plan: "
        f"video={spec.width}x{spec.height}@{spec.fps:.6g} frames={spec.total_frames} "
        f"segments={len(segments)} moving={moving} shots={len(shot_ranges(spec))} "
        f"roi_tasks={len(tasks)} roi_task_frames={total_task_frames} chunks={chunk_count} "
        f"profile={args.performance_profile} persistent={args.persistent_propainter}",
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    try:
        validate_args(args)
        spec, segments = load_timeline(args.timeline)
        validate_runtime_video(args.video, spec)
        args.inpaint_assets = (
            load_inpaint_assets(args.inpaint_assets_zip.resolve(), spec)
            if args.inpaint_assets_zip is not None
            else None
        )
        range_start = 0 if args.start_time is None else max(0, int(math.floor(args.start_time * spec.fps)))
        range_end = (
            spec.total_frames - 1
            if args.end_time is None
            else min(spec.total_frames - 1, int(math.ceil(args.end_time * spec.fps)) - 1)
        )
        if range_start > range_end:
            raise CleanVideoError("Selected time range contains no video frames")
        tasks = build_region_tasks(
            spec,
            segments,
            range_start=range_start,
            range_end=range_end,
            isolate_segment_rois=args.isolate_segment_rois,
        )
        tasks = coalesce_region_tasks(
            tasks,
            spec=spec,
            enabled=args.coalesce_rois,
            max_gap_frames=args.coalesce_gap_frames,
            max_model_pixels=args.max_model_pixels,
            min_model_text_height=args.min_model_text_height,
            context_ratio=args.roi_context_ratio,
            motion_width_padding_ratio=args.motion_mask_width_padding_ratio,
            static_width_padding_ratio=args.static_mask_width_padding_ratio,
        )
        tasks = pad_region_task_timing(
            tasks,
            padding_frames=args.mask_timing_padding_frames,
            range_start=range_start,
            range_end=range_end,
        )
        tasks = split_wide_region_tasks(
            tasks,
            spec=spec,
            max_roi_width=args.max_roi_width,
            context_ratio=args.roi_context_ratio,
            tile_static_rois=args.tile_static_rois,
        )
        if args.inpaint_assets is not None:
            uncovered = [
                task.task_id
                for task in tasks
                if task.first_frame < args.inpaint_assets.source_start_frame
                or task.last_frame >= args.inpaint_assets.source_end_frame
            ]
            if uncovered:
                raise CleanVideoError(
                    "Inpaint assets ZIP does not cover all selected OCR task frames. "
                    f"Uncovered task IDs: {uncovered[:10]}"
                )
        print_plan(args, spec, segments, tasks)
        if args.plan_only:
            for task in tasks:
                print(
                    f"[video-clean] task={task.task_id} frames={task.first_frame}-{task.last_frame} "
                    f"segments={','.join(item.segment_id for item in task.segments)} "
                    f"tile={task.tile_index + 1}/{task.tile_count}"
                )
            return EXIT_OK

        if args.work_dir:
            work_parent = args.work_dir.resolve()
            work_parent.mkdir(parents=True, exist_ok=True)
            workspace = Path(tempfile.mkdtemp(prefix="openreel-video-clean-", dir=work_parent))
            cleanup_workspace = not args.keep_masks
        elif args.keep_masks:
            workspace = Path(tempfile.mkdtemp(prefix="openreel-video-clean-"))
            cleanup_workspace = False
        else:
            workspace = Path(tempfile.mkdtemp(prefix="openreel-video-clean-"))
            cleanup_workspace = True
        stats = RunStats(task_count=len(tasks))
        propainter_session: ProPainterSession | None = None
        try:
            if tasks and args.engine == "propainter" and args.persistent_propainter:
                if args.propainter_root is None:
                    raise CleanVideoError("ProPainter root is required for the persistent worker")
                propainter_session = ProPainterSession(
                    root=args.propainter_root,
                    python=args.propainter_python,
                    device=args.device,
                    fp16=args.fp16,
                )
                propainter_session.start()
                args._propainter_session = propainter_session
            operations = process_tasks(args, spec, tasks, workspace, stats) if tasks else {}
            silent_video = encode_video(
                args,
                spec,
                operations,
                workspace,
                stats,
                range_start=range_start,
                range_end=range_end,
            )
            full_range = range_start == 0 and range_end == spec.total_frames - 1
            remux_audio(
                args,
                silent_video,
                args.output,
                range_start=range_start / spec.fps,
                full_range=full_range,
            )
            if not cleanup_workspace:
                print(f"[video-clean] work files kept at: {workspace}", flush=True)
        finally:
            if propainter_session is not None:
                propainter_session.close()
                stats.propainter_worker_starts = propainter_session.start_count
                stats.propainter_worker_jobs = propainter_session.job_count
            if cleanup_workspace:
                shutil.rmtree(workspace, ignore_errors=True)
        elapsed = time.perf_counter() - started
        print(
            "[video-clean] complete: "
            f"output={args.output} elapsed={elapsed:.1f}s tasks={stats.task_count} "
            f"chunks={stats.chunk_count} propainter={stats.propainter_chunks} "
            f"worker_starts={stats.propainter_worker_starts} worker_jobs={stats.propainter_worker_jobs} "
            f"lama={stats.lama_chunks} opencv={stats.opencv_chunks} "
            f"oom_retries={stats.oom_retries} fallbacks={stats.fallback_chunks}",
            flush=True,
        )
        return EXIT_FALLBACK_USED if stats.fallback_chunks else EXIT_OK
    except (CleanVideoError, OSError, ValueError) as error:
        print(f"[video-clean] ERROR: {error}", file=sys.stderr, flush=True)
        return EXIT_INPUT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
