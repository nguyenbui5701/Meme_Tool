from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import zipfile
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from task001_row_visibility import RowVisibility


CAPTION_PIPELINE_VERSION = "KF8"


CJK_RE = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")


@dataclass(frozen=True)
class PixelBBox:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class Detection:
    text: str
    bbox: PixelBBox
    confidence: float
    frame: int
    shot_index: int
    source: str = "ocr"
    polygon: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class BBoxObservation:
    frame: int
    bbox: PixelBBox
    confidence: float
    source: str = "ocr"


@dataclass(frozen=True)
class BBoxKeyframe:
    frame: int
    text_bbox: PixelBBox
    cover_bbox: PixelBBox
    confidence: float
    motion_cover_bbox: PixelBBox | None = None


@dataclass
class SegmentDraft:
    id: str
    text: str
    shot_index: int
    first_frame: int
    last_frame: int
    anchor_bbox: PixelBBox
    cover_bbox: PixelBBox
    confidence_sum: float
    detection_count: int
    source: str = "ocr"
    observed_bboxes: list[PixelBBox] = field(default_factory=list)
    observations: list[BBoxObservation] = field(default_factory=list)
    tracking: str = "static"
    bbox_keyframes: list[BBoxKeyframe] = field(default_factory=list)

    @property
    def average_confidence(self) -> float:
        return self.confidence_sum / max(1, self.detection_count)


@dataclass(frozen=True)
class VideoMetadata:
    filename: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    source_path: str = ""
    source_file_size_bytes: int = 0


class Uint8DetectorNormalization:
    """Instance-local, bit-exact lookup for Paddle's HWC NormalizeImage."""

    def __init__(self, original: Any):
        self.original = original
        # Evaluate the installed operator itself, preserving its FP32 rounding.
        ramp = np.repeat(np.arange(256, dtype=np.uint8)[:, None, None], 3, axis=2)
        self.table = original({"image": ramp.copy()})["image"]
        if (self.table.shape != (256, 1, 3) or self.table.dtype != np.float32
                or not np.isfinite(self.table).all()):
            raise ValueError("Unsupported detector normalization output")
        self.table = np.ascontiguousarray(self.table)
        probe = np.concatenate([np.roll(ramp, i, axis=0) for i in range(7)], axis=1)
        probe[:, :, 1] = np.roll(probe[:, :, 1], 31, axis=0)
        expected = original({"image": probe.copy()})["image"]
        actual = cv2.LUT(probe, self.table)
        if not np.array_equal(actual.view(np.uint32), expected.view(np.uint32)):
            raise ValueError("Detector normalization lookup failed bit-exact verification")

    def __call__(self, data: dict) -> dict:
        image = data.get("image")
        if (isinstance(image, np.ndarray) and image.dtype == np.uint8
                and image.ndim == 3 and image.shape[2] == 3 and image.size):
            return self.normalize_uint8_cpu(data)
        return self.original(data)

    def normalize_uint8_cpu(self, data: dict) -> dict:
        data["image"] = cv2.LUT(data["image"], self.table)
        return data


def install_detector_normalization_lookup(ocr: Any) -> int:
    detector = getattr(ocr, "text_detector", None)
    operators = getattr(detector, "preprocess_op", None)
    if not isinstance(operators, list):
        return 0
    replacements = {}
    for index, operator in enumerate(operators):
        cls = type(operator)
        if (cls.__name__ == "NormalizeImage"
                and cls.__module__ in {"ppocr.data.imaug.operators", "paddleocr.ppocr.data.imaug.operators"}
                and getattr(operator, "mean", np.empty(0)).shape == (1, 1, 3)
                and getattr(operator, "std", np.empty(0)).shape == (1, 1, 3)):
            replacements[index] = Uint8DetectorNormalization(operator)
    for index, replacement in replacements.items():
        operators[index] = replacement
    return len(replacements)


@dataclass(frozen=True)
class PartialVideoOcrResult(Exception):
    detections: list[Detection]
    shot_boundaries: list[int]
    last_frame: int


def main() -> int:
    args = parse_args()
    canonical_captions = args.tracking_mode == "keyframes" and args.motion_profile == "smooth"
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.exists():
        print(f"Video not found: {video_path}", file=sys.stderr)
        return 2

    output_path = Path(args.output).expanduser().resolve()
    metadata = read_video_metadata(video_path)
    analysis_start_frame = seconds_to_frame(args.start_time, metadata.fps)
    analysis_end_frame = seconds_to_frame(
        args.end_time,
        metadata.fps,
        metadata.frame_count,
    )
    print(
        f"[video-ocr] {metadata.filename}: {metadata.width}x{metadata.height}, "
        f"{metadata.frame_count} frames, {metadata.fps:.3f} fps",
    )
    if canonical_captions:
        print(f"[video-ocr] caption pipeline: {CAPTION_PIPELINE_VERSION} (caption grouping, visible-edge anchors, rotated ROI recovery={args.rotated_label_recovery})")
    print(f"[video-ocr] frame reader: {args.frame_read_mode}", flush=True)

    from paddleocr import PaddleOCR

    ocr_options: dict[str, Any] = {
        "use_angle_cls": True,
        "lang": map_language(args.language),
        "show_log": False,
        "det_limit_side_len": args.det_limit_side_len,
        "det_db_thresh": args.det_db_thresh,
        "det_db_box_thresh": args.det_db_box_thresh,
        "det_db_unclip_ratio": args.det_db_unclip_ratio,
    }
    if args.det_model_dir:
        ocr_options["det_model_dir"] = str(Path(args.det_model_dir).expanduser().resolve())
    if args.rec_model_dir:
        ocr_options["rec_model_dir"] = str(Path(args.rec_model_dir).expanduser().resolve())
    if args.cls_model_dir:
        ocr_options["cls_model_dir"] = str(Path(args.cls_model_dir).expanduser().resolve())
    ocr = PaddleOCR(**ocr_options)
    if args.det_normalization == "lut":
        try:
            installed = install_detector_normalization_lookup(ocr)
            if not installed:
                raise ValueError("No supported HWC Paddle NormalizeImage operator found")
        except (ValueError, cv2.error) as exc:
            print(f"[video-ocr] Cannot enable detector LUT: {exc}", file=sys.stderr)
            return 2
        print(f"[video-ocr] detector normalization: lut ({installed} verified operator(s))", flush=True)
    row_visibility = RowVisibility(
        metadata=metadata, sample_step=args.sample_step_frames, max_gap=args.max_gap_frames,
        text_key=normalize_text, iou=bbox_iou, min_iou=args.iou_threshold,
    ) if canonical_captions else None
    try:
        detections, shot_boundaries = collect_video_detections(
            video_path=video_path,
            metadata=metadata,
            ocr=ocr,
            start_frame=analysis_start_frame,
            end_frame=analysis_end_frame,
            sample_step_frames=args.sample_step_frames,
            ocr_scale=args.ocr_scale,
            include_non_cjk=args.include_non_cjk,
            min_confidence=args.min_confidence,
            line_gap_factor=args.line_gap_factor,
            max_line_gap_height_ratio=args.max_line_gap_height_ratio,
            max_line_width_ratio=args.max_line_width_ratio,
            block_vertical_gap_factor=args.block_vertical_gap_factor,
            min_block_horizontal_overlap=args.min_block_horizontal_overlap,
            max_block_width_ratio=args.max_block_width_ratio,
            min_region_contrast=args.min_region_contrast,
            keep_watermark_handles=args.keep_watermark_handles,
            keep_small_title_watermarks=args.keep_small_title_watermarks,
            suppress_composite_label_detections=args.suppress_composite_label_detections,
            composite_label_y_ratio=args.composite_label_y_ratio,
            max_composite_label_width_ratio=args.max_composite_label_width_ratio,
            small_text_roi_pass=args.small_text_roi_pass,
            small_text_roi_scale=args.small_text_roi_scale,
            small_text_roi_every_frames=args.small_text_roi_every_frames,
            suppress_tiny_ui_text=args.suppress_tiny_ui_text,
            tiny_ui_max_height_ratio=args.tiny_ui_max_height_ratio,
            scene_threshold=args.scene_threshold,
            reuse_unchanged_frames=args.reuse_unchanged_frames,
            unchanged_frame_threshold=args.unchanged_frame_threshold,
            unchanged_local_threshold=args.unchanged_local_threshold,
            unchanged_text_roi_threshold=args.unchanged_text_roi_threshold,
            progress_every_frames=args.progress_every_frames,
            rotated_label_recovery=args.rotated_label_recovery,
            frame_read_mode=args.frame_read_mode,
            row_visibility=row_visibility,
            edge_change_veto=(
                args.tracking_mode == "keyframes" and args.motion_profile == "smooth"
            ),
        )
        interrupted = False
        packaged_end_frame = analysis_end_frame
    except PartialVideoOcrResult as partial:
        detections = partial.detections
        shot_boundaries = partial.shot_boundaries
        interrupted = True
        packaged_end_frame = max(
            analysis_start_frame,
            min(analysis_end_frame, partial.last_frame),
        )
        print(
            f"[video-ocr] interrupted at frame {partial.last_frame}; "
            f"writing partial JSON with {len(detections)} detection(s)",
            file=sys.stderr,
        )
    print(
        f"[video-ocr] sampled detections: {len(detections)}; "
        f"shot boundaries: {shot_boundaries or 'none'}",
    )

    if canonical_captions:
        detections = repair_contextual_name_role_rows(
            detections, max_witness_gap_frames=max(1, round_int(metadata.fps * 2)),
        )
    segments = merge_detections(
        detections,
        metadata=metadata,
        tracking_mode=args.tracking_mode,
        canonical_captions=canonical_captions,
        sample_step_frames=args.sample_step_frames,
        max_gap_frames=args.max_gap_frames,
        text_similarity_threshold=args.text_similarity_threshold,
        iou_threshold=args.iou_threshold,
        exposure_threshold=args.exposure_threshold,
        slow_motion_split_px=args.slow_motion_split_px,
        slow_motion_min_detections=args.slow_motion_min_detections,
        slow_motion_window=args.slow_motion_window,
        cover_padding_px=args.cover_padding_px,
    )
    stabilize_segment_geometry(
        segments,
        metadata=metadata,
        cover_padding_px=args.cover_padding_px,
    )
    stabilize_contained_text_fragments(
        segments,
        preserve_membership=canonical_captions,
        max_gap_frames=max(args.sample_step_frames, args.max_gap_frames),
        metadata=metadata,
        cover_padding_px=args.cover_padding_px,
    )
    apply_temporal_text_voting(
        segments,
        protect_short_labels=canonical_captions,
        max_gap_frames=args.max_temporal_vote_gap_frames,
        metadata=metadata,
        cover_padding_px=args.cover_padding_px,
    )
    if args.bridge_missing_text_gaps:
        segments = bridge_missing_text_gaps(
            video_path=video_path,
            segments=segments,
            metadata=metadata,
            min_gap_frames=args.min_bridge_gap_frames,
            max_gap_frames=args.max_bridge_gap_frames,
            chunk_frames=args.bridge_chunk_frames,
            match_threshold=args.bridge_match_threshold,
            max_bridge_bbox_width_ratio=args.max_bridge_bbox_width_ratio,
            max_bridge_bbox_height_ratio=args.max_bridge_bbox_height_ratio,
            cover_padding_px=args.cover_padding_px,
        )
        apply_temporal_text_voting(
            segments,
            protect_short_labels=canonical_captions,
            max_gap_frames=args.max_temporal_vote_gap_frames,
            metadata=metadata,
            cover_padding_px=args.cover_padding_px,
        )
        stabilize_contained_text_fragments(
            segments,
            preserve_membership=canonical_captions,
            max_gap_frames=max(args.sample_step_frames, args.max_gap_frames),
            metadata=metadata,
            cover_padding_px=args.cover_padding_px,
        )
    if args.tracking_mode == "keyframes" and args.motion_profile == "smooth":
        before_reveal_count = len(segments)
        reveal_protection = _reveal_protection(segments)
        segments = coalesce_pixel_verified_reveals(
            segments, detections=detections, video_path=video_path,
            metadata=metadata, cover_padding_px=args.cover_padding_px,
            _protection=reveal_protection,
        )
        if len(segments) < before_reveal_count:
            print(f"[video-ocr] pixel-verified reveals: joined {before_reveal_count-len(segments)} fragment(s)")
        segments = coalesce_revealed_caption_fragments(
            segments, metadata=metadata, cover_padding_px=args.cover_padding_px,
            _protection=reveal_protection,
        )
        segments = coalesce_canonical_caption_layouts(
            segments,
            preserve_membership=True,
            metadata=metadata,
            cover_padding_px=args.cover_padding_px,
        )
    segments = resolve_temporal_segment_conflicts(
        segments,
        preserve_membership=canonical_captions,
        max_gap_frames=max(args.sample_step_frames, args.max_gap_frames),
    )
    segments = coalesce_stationary_label_segments(
        segments,
        metadata=metadata,
        max_gap_frames=args.stationary_label_max_gap_frames,
        max_center_shift_px=args.stationary_label_max_center_shift_px,
        min_bbox_coverage=args.stationary_label_min_bbox_coverage,
        cover_padding_px=args.cover_padding_px,
    )
    if args.tracking_mode == "keyframes":
        segments = coalesce_stationary_overlay_segments(
            segments,
            metadata=metadata,
            max_gap_frames=args.stationary_label_max_gap_frames,
            max_center_shift_px=args.stationary_label_max_center_shift_px,
            min_bbox_coverage=args.stationary_label_min_bbox_coverage,
            cover_padding_px=args.cover_padding_px,
            row_visibility=row_visibility,
        )
        segments = coalesce_motion_track_segments(
            segments,
            metadata=metadata,
            sample_step_frames=args.sample_step_frames,
            max_gap_frames=max(args.sample_step_frames, args.max_gap_frames),
            cover_padding_px=args.cover_padding_px,
        )
        segments = absorb_overlapping_motion_fragments(
            segments,
            metadata=metadata,
            cover_padding_px=args.cover_padding_px,
        )
        segments = coalesce_edge_clipped_motion_fragments(
            segments,
            metadata=metadata,
            sample_step_frames=args.sample_step_frames,
            cover_padding_px=args.cover_padding_px,
            max_gap_frames=(
                12
                if args.motion_profile == "smooth"
                else max(0, args.sample_step_frames - 1)
            ),
            canonical_motion=args.motion_profile == "smooth",
        )
        if args.motion_profile == "smooth":
            segments = coalesce_continuous_static_overlays_across_shots(
                segments,
                metadata=metadata,
                cover_padding_px=args.cover_padding_px,
            )
        segments = filter_keyframe_artifacts(
            segments,
            metadata=metadata,
            sample_step_frames=args.sample_step_frames,
            single_char_min_evidence_ratio=args.single_char_min_evidence_ratio,
            single_char_min_duration_frames=(
                args.single_char_min_duration_frames
                if args.motion_profile == "smooth"
                else 0
            ),
            keep_low_evidence_single_char=args.keep_low_evidence_single_char,
            short_label_min_duration_frames=args.short_label_min_duration_frames,
            short_label_min_evidence_ratio=args.short_label_min_evidence_ratio,
            keep_low_evidence_short_label=args.keep_low_evidence_short_label,
            corroborate_short_labels=canonical_captions,
        )
    segments = filter_segments_by_evidence(
        segments,
        min_segment_detections=args.min_segment_detections,
        min_bridge_confidence=args.bridge_match_threshold,
    )
    segments = suppress_duplicate_segments(segments, preserve_membership=canonical_captions)
    if args.tracking_mode == "keyframes":
        if args.bridge_missing_text_gaps:
            segments = bridge_verified_stationary_dropouts(
                segments,
                video_path=video_path,
                metadata=metadata,
                max_gap_frames=min(round_int(metadata.fps * .8) if canonical_captions else 12,
                                   args.max_bridge_gap_frames),
                cover_padding_px=args.cover_padding_px,
            )
        segments = coalesce_persistent_static_overlays(
            segments,
            metadata=metadata,
            cover_padding_px=args.cover_padding_px,
        )
        if canonical_captions:
            segments = trim_multiline_child_duplicates(segments, include_repeated_runs=True)
        stabilize_transition_observation_prefixes(
            segments,
            shot_boundaries=shot_boundaries,
            settle_frames=args.transition_settle_frames,
            metadata=metadata,
        )
        if args.motion_template_tracking:
            refine_motion_observations_with_template_tracking(
                video_path=video_path,
                segments=segments,
                metadata=metadata,
                match_threshold=args.motion_template_match_threshold,
                smooth_profile=args.motion_profile == "smooth",
                row_visibility=row_visibility,
            )
        finalize_motion_tracking(
            segments,
            metadata=metadata,
            cover_padding_px=args.cover_padding_px,
            motion_profile=args.motion_profile,
            keyframe_density=args.motion_keyframe_density,
        )
    if row_visibility is not None:
        try:
            row_visibility.validate(segments, segment_cover_bbox_at_frame)
        except ValueError as exc:
            print(f"[video-ocr] row visibility HOLD: {exc}; no timeline written", file=sys.stderr)
            return 2
        if row_visibility.families:
            print(f"[video-ocr] protected {len(row_visibility.families)} row layout family/families")
    segments = renumber_segments(segments)
    payload = build_ocr_timeline_payload(
        metadata,
        segments,
        sample_step_frames=args.sample_step_frames,
        shot_boundaries=shot_boundaries,
        tracking_mode=args.tracking_mode,
        motion_profile=args.motion_profile,
        motion_keyframe_density=args.motion_keyframe_density,
        partial=interrupted,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    keyframed_count = sum(segment.tracking == "keyframed" for segment in segments)
    print(
        f"[video-ocr] wrote {len(segments)} segment(s) "
        f"({keyframed_count} keyframed): {output_path}",
    )

    if args.openreel_output:
        openreel_path = Path(args.openreel_output).expanduser().resolve()
        openreel_path.parent.mkdir(parents=True, exist_ok=True)
        openreel_path.write_text(
            json.dumps(
                build_openreel_complete_ai_payload(metadata, segments),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[video-ocr] wrote OpenReel import JSON: {openreel_path}")

    if args.inpaint_assets_zip:
        assets_path = Path(args.inpaint_assets_zip).expanduser().resolve()
        if assets_path in {video_path, output_path}:
            raise ValueError("inpaint-assets-zip must not overwrite the video or OCR JSON")
        export_inpaint_assets_zip(
            video_path=video_path,
            output_path=assets_path,
            metadata=metadata,
            segments=segments,
            start_frame=analysis_start_frame,
            end_frame=packaged_end_frame,
            frame_format=args.inpaint_frame_format,
            jpeg_quality=args.inpaint_jpeg_quality,
            extra_padding_px=args.inpaint_mask_extra_padding_px,
            progress_every_frames=args.progress_every_frames,
        )

    return 130 if interrupted else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run local PaddleOCR over a video and export a Chinese OCR "
            "localization timeline JSON."
        ),
    )
    parser.add_argument("video", help="Path to the source video.")
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output path for chinese-ocr-localization-timeline-v1 JSON.",
    )
    parser.add_argument(
        "--openreel-output",
        help="Optional output path for OpenReel complete-ai localization JSON.",
    )
    parser.add_argument(
        "--inpaint-assets-zip",
        help=(
            "Optional ZIP containing every analyzed source frame, matching black/white "
            "bbox masks, and a manifest. This does not change the OCR JSON."
        ),
    )
    parser.add_argument(
        "--inpaint-frame-format",
        choices=("jpg", "png"),
        default="jpg",
        help="Image format stored under frames/ in the inpaint ZIP (default: jpg).",
    )
    parser.add_argument(
        "--inpaint-jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality from 1 to 100 for inpaint frame assets (default: 95).",
    )
    parser.add_argument(
        "--inpaint-mask-extra-padding-px",
        type=int,
        default=2,
        help=(
            "Extra padding outside the already padded cover_bbox when creating white "
            "inpaint rectangles (default: 2)."
        ),
    )
    parser.add_argument(
        "--tracking-mode",
        choices=("static", "keyframes"),
        default="static",
        help=(
            "Keep the current static-segment output, or combine continuous moving "
            "text into segments with position bbox_keyframes."
        ),
    )
    parser.add_argument(
        "--motion-profile",
        choices=("smooth", "sensitive"),
        default="smooth",
        help=(
            "Motion classification used by keyframe tracking. Smooth rejects "
            "small directionless OCR jitter; sensitive preserves the previous "
            "10-pixel span behavior."
        ),
    )
    parser.add_argument(
        "--motion-keyframe-density",
        choices=("adaptive", "every-frame"),
        default="adaptive",
        help=(
            "Use error-bounded adaptive Position keyframes (default), or emit "
            "one smoothed Position keyframe for every visible source frame."
        ),
    )
    parser.add_argument(
        "--no-motion-template-tracking",
        dest="motion_template_tracking",
        action="store_false",
        help="Disable per-frame template refinement for moving OCR tracks.",
    )
    parser.set_defaults(motion_template_tracking=True)
    parser.add_argument(
        "--no-rotated-label-recovery", dest="rotated_label_recovery", action="store_false",
        help="Disable extra rotated/upscaled ROI OCR for recently lost small labels (smooth keyframes only).",
    )
    parser.add_argument(
        "--motion-template-match-threshold",
        type=float,
        default=0.60,
        help="Minimum template-match confidence used to refine a motion observation.",
    )
    parser.add_argument(
        "--transition-settle-frames",
        type=int,
        default=3,
        help=(
            "Stabilize up to this many unreliable observations at the start of "
            "a track created during a multi-frame scene transition."
        ),
    )
    parser.add_argument(
        "--language",
        default="ch",
        help="PaddleOCR language. Use ch, chinese_cht, japan, korean, or en.",
    )
    parser.add_argument(
        "--det-model-dir",
        help="Optional explicit PaddleOCR detection-model directory.",
    )
    parser.add_argument(
        "--rec-model-dir",
        help="Optional explicit PaddleOCR recognition-model directory.",
    )
    parser.add_argument(
        "--cls-model-dir",
        help="Optional explicit PaddleOCR angle-classifier model directory.",
    )
    parser.add_argument(
        "--sample-step-frames",
        type=int,
        default=2,
        help="Audit every N frames. Use 2 or 3 for slow audit; use 1 for dense audit.",
    )
    parser.add_argument(
        "--frame-read-mode", choices=("sequential", "seek"), default="sequential",
        help="Read consecutive frames without seeking again (default), or use the legacy per-frame seek for A/B verification.",
    )
    parser.add_argument(
        "--det-normalization", choices=("original", "lut"), default="original",
        help="Experimental bit-exact uint8 detector normalization lookup; default keeps Paddle's original operator.",
    )
    parser.add_argument(
        "--start-time",
        type=float,
        default=0.0,
        help="Optional start time in seconds for testing one range.",
    )
    parser.add_argument(
        "--end-time",
        type=float,
        default=None,
        help="Optional exclusive end time in seconds for testing one range.",
    )
    parser.add_argument(
        "--ocr-scale",
        type=float,
        default=1.0,
        help="Upscale frames before OCR. Try 1.5 or 2.0 for tiny CJK text.",
    )
    parser.add_argument(
        "--det-limit-side-len",
        type=int,
        default=1920,
        help="PaddleOCR detector limit_side_len. Higher values preserve small text better.",
    )
    parser.add_argument(
        "--det-db-thresh",
        type=float,
        default=0.25,
        help="PaddleOCR DB detector pixel threshold.",
    )
    parser.add_argument(
        "--det-db-box-thresh",
        type=float,
        default=0.45,
        help="PaddleOCR DB detector box threshold. Lower values keep more tiny text candidates.",
    )
    parser.add_argument(
        "--det-db-unclip-ratio",
        type=float,
        default=1.8,
        help="PaddleOCR DB unclip ratio. Moderate expansion helps include strokes without merging far labels.",
    )
    parser.add_argument(
        "--max-gap-frames",
        type=int,
        default=4,
        help="Maximum sampled-frame gap before a text instance is treated as gone.",
    )
    parser.add_argument(
        "--no-bridge-missing-text-gaps",
        dest="bridge_missing_text_gaps",
        action="store_false",
        help="Disable template-matching bridge for short OCR dropout gaps.",
    )
    parser.set_defaults(bridge_missing_text_gaps=True)
    parser.add_argument(
        "--min-bridge-gap-frames",
        type=int,
        default=8,
        help="Only bridge OCR dropout gaps at least this long; shorter gaps are handled by normal tracking grace.",
    )
    parser.add_argument(
        "--max-bridge-gap-frames",
        type=int,
        default=60,
        help="Maximum missing OCR gap to bridge between similar text segments.",
    )
    parser.add_argument(
        "--bridge-chunk-frames",
        type=int,
        default=8,
        help="Static segment duration in frames when filling a bridged OCR gap.",
    )
    parser.add_argument(
        "--bridge-match-threshold",
        type=float,
        default=0.28,
        help="Minimum template-match confidence for gap bridge samples.",
    )
    parser.add_argument(
        "--max-bridge-bbox-width-ratio",
        type=float,
        default=0.2,
        help="Bridge only compact moving labels whose bbox width is below this frame-width ratio.",
    )
    parser.add_argument(
        "--max-bridge-bbox-height-ratio",
        type=float,
        default=0.16,
        help="Bridge only compact moving labels whose bbox height is below this frame-height ratio.",
    )
    parser.add_argument(
        "--max-temporal-vote-gap-frames",
        type=int,
        default=90,
        help="Nearby short CJK OCR variants vote to one stable text within this frame gap.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.35,
        help="Discard OCR detections below this confidence.",
    )
    parser.add_argument(
        "--text-similarity-threshold",
        type=float,
        default=0.8,
        help="Minimum normalized text similarity for same-instance merge.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.12,
        help="Minimum bbox IoU for same-instance merge when exposure is still safe.",
    )
    parser.add_argument(
        "--exposure-threshold",
        type=float,
        default=0.3,
        help="Split static segment when observed text is exposed outside cover by this ratio.",
    )
    parser.add_argument(
        "--slow-motion-split-px",
        type=float,
        default=10.0,
        help=(
            "Split a moving static segment after its robust bbox center drifts this many "
            "pixels from the segment anchor. Use 0 to disable."
        ),
    )
    parser.add_argument(
        "--slow-motion-min-detections",
        type=int,
        default=5,
        help="Require this many matched detections before a slow-motion position split.",
    )
    parser.add_argument(
        "--slow-motion-window",
        type=int,
        default=5,
        help="Number of recent bbox observations used to reject OCR bbox jitter.",
    )
    parser.add_argument(
        "--stationary-label-max-gap-frames",
        type=int,
        default=8,
        help=(
            "Join identical compact character-label segments across OCR dropouts "
            "up to this many missing frames when their boxes remain stationary."
        ),
    )
    parser.add_argument(
        "--stationary-label-max-center-shift-px",
        type=float,
        default=5.0,
        help=(
            "Maximum center displacement for joining stationary character-label "
            "segments. Moving labels beyond this distance remain split."
        ),
    )
    parser.add_argument(
        "--stationary-label-min-bbox-coverage",
        type=float,
        default=0.78,
        help=(
            "Minimum intersection coverage of the smaller bbox when joining "
            "stationary character-label segments."
        ),
    )
    parser.add_argument(
        "--cover-padding-px",
        type=int,
        default=8,
        help="Padding added around the detected text bbox for cover_bbox.",
    )
    parser.add_argument(
        "--single-char-min-evidence-ratio",
        type=float,
        default=0.45,
        help=(
            "In keyframe mode, drop isolated medium/low-confidence single-CJK "
            "artifacts observed in less than this fraction of sampled frames."
        ),
    )
    parser.add_argument(
        "--single-char-min-duration-frames",
        type=int,
        default=9,
        help=(
            "In smooth keyframe mode, drop isolated single-CJK artifacts "
            "lasting fewer than this many sampled frames."
        ),
    )
    parser.add_argument(
        "--keep-low-evidence-single-char",
        action="store_true",
        help="Keep low-evidence single-CJK segments instead of filtering them.",
    )
    parser.add_argument(
        "--short-label-min-duration-frames",
        type=int,
        default=12,
        help=(
            "Drop isolated labels up to three short CJK/alphanumeric tokens when "
            "their duration and evidence ratio are both below the configured limits."
        ),
    )
    parser.add_argument(
        "--short-label-min-evidence-ratio",
        type=float,
        default=0.60,
        help="Minimum sampled-frame evidence ratio for a short localization label.",
    )
    parser.add_argument(
        "--keep-low-evidence-short-label",
        action="store_true",
        help="Keep low-evidence short labels instead of filtering them.",
    )
    parser.add_argument(
        "--line-gap-factor",
        type=float,
        default=0.8,
        help="Merge OCR word boxes into one line only when horizontal gap is roughly one character/space.",
    )
    parser.add_argument(
        "--max-line-gap-height-ratio",
        type=float,
        default=0.8,
        help="Do not merge same-line OCR boxes when their horizontal gap exceeds this ratio of text height.",
    )
    parser.add_argument(
        "--max-line-width-ratio",
        type=float,
        default=0.68,
        help="Prevent chained same-line merges into an unusually wide bbox.",
    )
    parser.add_argument(
        "--block-vertical-gap-factor",
        type=float,
        default=1.35,
        help="Merge nearby stacked OCR lines into one multiline text block.",
    )
    parser.add_argument(
        "--min-block-horizontal-overlap",
        type=float,
        default=0.18,
        help="Minimum horizontal overlap ratio for stacked lines to share one block.",
    )
    parser.add_argument(
        "--max-block-width-ratio",
        type=float,
        default=0.72,
        help="Prevent multiline block grouping from swallowing far-apart independent labels.",
    )
    parser.add_argument(
        "--min-region-contrast",
        type=float,
        default=14.0,
        help="Discard faint OCR regions whose grayscale p90-p10 contrast is below this value. Use 0 to disable.",
    )
    parser.add_argument(
        "--keep-watermark-handles",
        action="store_true",
        help="Keep @username and meme-credit OCR regions instead of excluding them before caption grouping.",
    )
    parser.add_argument(
        "--keep-small-title-watermarks", action="store_true",
        help="Keep small book-title/vertical adaptation credits in smooth keyframe mode. Large opening titles are always kept.",
    )
    parser.add_argument(
        "--no-suppress-composite-label-detections",
        dest="suppress_composite_label_detections",
        action="store_false",
        help="Disable suppression of wide lower-frame detections that look like multiple labels merged together.",
    )
    parser.set_defaults(suppress_composite_label_detections=True)
    parser.add_argument(
        "--composite-label-y-ratio",
        type=float,
        default=0.62,
        help="Only suppress composite label detections below this y ratio of the frame.",
    )
    parser.add_argument(
        "--max-composite-label-width-ratio",
        type=float,
        default=0.22,
        help="Lower-frame short CJK detections wider than this are treated as likely merged labels.",
    )
    parser.add_argument(
        "--no-small-text-roi-pass",
        dest="small_text_roi_pass",
        action="store_false",
        help="Disable extra lower-frame ROI OCR pass for tiny CJK labels.",
    )
    parser.set_defaults(small_text_roi_pass=True)
    parser.add_argument(
        "--small-text-roi-scale",
        type=float,
        default=2.0,
        help="Upscale lower-frame ROI crops before OCR to catch small yellow labels.",
    )
    parser.add_argument(
        "--small-text-roi-every-frames",
        type=int,
        default=4,
        help="Run the extra small-text ROI OCR pass every N source frames. Lower catches more tiny text but is slower.",
    )
    parser.add_argument(
        "--no-suppress-tiny-ui-text",
        dest="suppress_tiny_ui_text",
        action="store_false",
        help="Disable contextual filtering of very small phone/game/advertising UI text.",
    )
    parser.set_defaults(suppress_tiny_ui_text=True)
    parser.add_argument(
        "--tiny-ui-max-height-ratio",
        type=float,
        default=0.065,
        help=(
            "Maximum frame-height ratio considered tiny UI text. Compact lower-frame "
            "character labels are preserved before this filter is applied."
        ),
    )
    parser.add_argument(
        "--min-segment-detections",
        type=int,
        default=2,
        help="Drop OCR-only segments with fewer detections. Bridge-generated segments are kept.",
    )
    parser.add_argument(
        "--scene-threshold",
        type=float,
        default=38.0,
        help="Mean grayscale frame-difference threshold for hard-cut detection.",
    )
    parser.add_argument(
        "--no-reuse-unchanged-frames",
        dest="reuse_unchanged_frames",
        action="store_false",
        help="Disable OCR reuse for visually unchanged frames.",
    )
    parser.set_defaults(reuse_unchanged_frames=True)
    parser.add_argument(
        "--unchanged-frame-threshold",
        type=float,
        default=1.2,
        help="Mean grayscale frame-difference threshold used to reuse previous OCR results.",
    )
    parser.add_argument(
        "--unchanged-local-threshold",
        type=float,
        default=8.0,
        help="99th-percentile preview difference allowed before forcing fresh OCR for a local text change.",
    )
    parser.add_argument(
        "--unchanged-text-roi-threshold",
        type=float,
        default=6.0,
        help=(
            "Mean grayscale change allowed inside previous text ROIs before "
            "forcing a fresh OCR pass. This catches small moving labels that are "
            "invisible to whole-frame percentiles."
        ),
    )
    parser.add_argument(
        "--progress-every-frames",
        type=int,
        default=300,
        help="Print progress every N source frames.",
    )
    parser.add_argument(
        "--include-non-cjk",
        action="store_true",
        help="Keep non-CJK OCR detections. By default only CJK/Japanese/Korean text is kept.",
    )
    return parser.parse_args()


def read_video_metadata(video_path: Path) -> VideoMetadata:
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if width <= 0 or height <= 0 or fps <= 0 or frame_count <= 0:
            raise RuntimeError(
                "Could not read usable video metadata. Check that OpenCV can decode the file.",
            )
        return VideoMetadata(
            filename=video_path.name,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_seconds=frame_count / fps,
            source_path=video_path.as_posix(),
            source_file_size_bytes=video_path.stat().st_size,
        )
    finally:
        cap.release()


def segment_cover_bbox_at_frame(
    segment: SegmentDraft,
    frame: int,
) -> PixelBBox | None:
    """Resolve final tracked cover geometry without changing OCR output data."""
    if frame < segment.first_frame or frame > segment.last_frame:
        return None
    if not segment.bbox_keyframes:
        return segment.cover_bbox
    keyframes = sorted(segment.bbox_keyframes, key=lambda item: item.frame)

    def keyframe_bbox(item: BBoxKeyframe) -> PixelBBox:
        return item.motion_cover_bbox or item.cover_bbox

    if frame <= keyframes[0].frame:
        return keyframe_bbox(keyframes[0])
    if frame >= keyframes[-1].frame:
        return keyframe_bbox(keyframes[-1])
    for start, end in zip(keyframes, keyframes[1:]):
        if start.frame <= frame <= end.frame:
            progress = (frame - start.frame) / max(1, end.frame - start.frame)
            return interpolate_bbox(keyframe_bbox(start), keyframe_bbox(end), progress)
    return segment.cover_bbox


def build_inpaint_bbox_mask(
    *,
    metadata: VideoMetadata,
    segments: list[SegmentDraft],
    frame: int,
    extra_padding_px: int,
) -> tuple[np.ndarray, list[str]]:
    mask = np.zeros((metadata.height, metadata.width), dtype=np.uint8)
    active_segment_ids: list[str] = []
    for segment in segments:
        bbox = segment_cover_bbox_at_frame(segment, frame)
        if bbox is None:
            continue
        padded = PixelBBox(
            bbox.x - extra_padding_px,
            bbox.y - extra_padding_px,
            bbox.width + extra_padding_px * 2,
            bbox.height + extra_padding_px * 2,
        )
        if (
            padded.x + padded.width <= 0
            or padded.y + padded.height <= 0
            or padded.x >= metadata.width
            or padded.y >= metadata.height
        ):
            continue
        clipped = clip_pixel_bbox_to_frame(padded, metadata.width, metadata.height)
        cv2.rectangle(
            mask,
            (clipped.x, clipped.y),
            (clipped.x + clipped.width - 1, clipped.y + clipped.height - 1),
            255,
            thickness=-1,
        )
        active_segment_ids.append(segment.id)
    return mask, active_segment_ids


def encode_archive_image(
    image: np.ndarray,
    *,
    extension: str,
    jpeg_quality: int,
) -> bytes:
    params: list[int]
    if extension == ".jpg":
        params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    else:
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, encoded = cv2.imencode(extension, image, params)
    if not ok:
        raise RuntimeError(f"Could not encode archive image as {extension}")
    return encoded.tobytes()


def export_inpaint_assets_zip(
    *,
    video_path: Path,
    output_path: Path,
    metadata: VideoMetadata,
    segments: list[SegmentDraft],
    start_frame: int,
    end_frame: int,
    frame_format: str,
    jpeg_quality: int,
    extra_padding_px: int,
    progress_every_frames: int,
) -> None:
    if frame_format not in {"jpg", "png"}:
        raise ValueError("inpaint-frame-format must be jpg or png")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("inpaint-jpeg-quality must be from 1 to 100")
    if extra_padding_px < 0:
        raise ValueError("inpaint-mask-extra-padding-px cannot be negative")
    start_frame = max(0, min(start_frame, metadata.frame_count - 1))
    end_frame = max(start_frame + 1, min(end_frame, metadata.frame_count))
    archive_frame_count = end_frame - start_frame
    index_width = max(4, len(str(max(0, archive_frame_count - 1))))
    frame_extension = ".jpg" if frame_format == "jpg" else ".png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_name(f"{output_path.name}.partial")
    partial_path.unlink(missing_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video for inpaint asset export: {video_path}")
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    active_mask_frames = 0
    try:
        with zipfile.ZipFile(
            partial_path,
            mode="w",
            compression=zipfile.ZIP_STORED,
            allowZip64=True,
        ) as archive:
            for archive_index, source_frame in enumerate(range(start_frame, end_frame)):
                ok, image = capture.read()
                if not ok or image is None:
                    raise RuntimeError(f"Could not decode source frame {source_frame}")
                mask, active_ids = build_inpaint_bbox_mask(
                    metadata=metadata,
                    segments=segments,
                    frame=source_frame,
                    extra_padding_px=extra_padding_px,
                )
                active_mask_frames += int(bool(active_ids))
                stem = f"{archive_index:0{index_width}d}"
                archive.writestr(
                    f"frames/{stem}{frame_extension}",
                    encode_archive_image(
                        image,
                        extension=frame_extension,
                        jpeg_quality=jpeg_quality,
                    ),
                )
                archive.writestr(
                    f"masks/{stem}.png",
                    encode_archive_image(mask, extension=".png", jpeg_quality=jpeg_quality),
                )
                completed = archive_index + 1
                if completed == 1 or completed % max(1, progress_every_frames) == 0:
                    print(
                        f"[video-ocr] inpaint assets {completed}/{archive_frame_count}: "
                        f"source_frame={source_frame}, active_masks={len(active_ids)}",
                    )
            manifest = {
                "type": "openreel-inpaint-assets-v1",
                "video": {
                    "filename": metadata.filename,
                    "width": metadata.width,
                    "height": metadata.height,
                    "frame_rate": round_float(metadata.fps),
                    "total_frames": metadata.frame_count,
                },
                "range": {
                    "source_start_frame": start_frame,
                    "source_end_frame_exclusive": end_frame,
                    "archive_frame_count": archive_frame_count,
                    "archive_indexing": "zero-based-relative",
                },
                "layout": {
                    "index_width": index_width,
                    "frame_pattern": f"frames/%0{index_width}d{frame_extension}",
                    "mask_pattern": f"masks/%0{index_width}d.png",
                    "frame_format": frame_format,
                    "jpeg_quality": jpeg_quality if frame_format == "jpg" else None,
                },
                "mask": {
                    "background_value": 0,
                    "remove_value": 255,
                    "geometry": "final-tracked-cover-bbox",
                    "extra_padding_px": extra_padding_px,
                    "active_mask_frames": active_mask_frames,
                },
            }
            archive.writestr(
                "manifest.json",
                json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
            )
        os.replace(partial_path, output_path)
    except BaseException:
        partial_path.unlink(missing_ok=True)
        raise
    finally:
        capture.release()
    print(
        f"[video-ocr] wrote inpaint assets: {output_path} "
        f"({archive_frame_count} frames, {active_mask_frames} with text)",
    )


def collect_video_detections(
    *,
    video_path: Path,
    metadata: VideoMetadata,
    ocr: PaddleOCR,
    start_frame: int,
    end_frame: int,
    sample_step_frames: int,
    ocr_scale: float,
    include_non_cjk: bool,
    min_confidence: float,
    line_gap_factor: float,
    max_line_gap_height_ratio: float,
    max_line_width_ratio: float,
    block_vertical_gap_factor: float,
    min_block_horizontal_overlap: float,
    max_block_width_ratio: float,
    min_region_contrast: float,
    suppress_composite_label_detections: bool,
    composite_label_y_ratio: float,
    max_composite_label_width_ratio: float,
    small_text_roi_pass: bool,
    small_text_roi_scale: float,
    small_text_roi_every_frames: int,
    suppress_tiny_ui_text: bool,
    tiny_ui_max_height_ratio: float,
    scene_threshold: float,
    reuse_unchanged_frames: bool,
    unchanged_frame_threshold: float,
    unchanged_local_threshold: float,
    unchanged_text_roi_threshold: float,
    progress_every_frames: int,
    keep_watermark_handles: bool = False,
    keep_small_title_watermarks: bool = False,
    edge_change_veto: bool = False,
    rotated_label_recovery: bool = True,
    frame_read_mode: str = "sequential",
    row_visibility: RowVisibility | None = None,
) -> tuple[list[Detection], list[int]]:
    if sample_step_frames <= 0:
        raise ValueError("sample-step-frames must be greater than 0")
    if frame_read_mode not in {"sequential", "seek"}:
        raise ValueError(f"Unsupported frame-read-mode: {frame_read_mode}")

    cap = cv2.VideoCapture(str(video_path))
    detections: list[Detection] = []
    shot_boundaries: list[int] = []
    previous_preview: np.ndarray | None = None
    previous_frame_detections: list[Detection] | None = None
    last_ocr_frame = -1
    refresh_interval = 3
    recent_frame_differences: list[float] = []
    label_history: list[Detection] = []
    recovered_label_count = 0
    reused_frame_count = 0
    ocr_frame_count = 0
    shot_index = 0

    try:
        frame_index = max(0, min(start_frame, metadata.frame_count - 1))
        stop_frame = max(frame_index + 1, min(end_frame, metadata.frame_count))
        next_decoded_frame: int | None = None
        while frame_index < stop_frame:
            # Seeking H.264 again for the next frame re-decodes its GOP.
            # Non-consecutive samples and the first frame keep exact seeking.
            if frame_read_mode == "seek" or next_decoded_frame != frame_index:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok:
                break
            next_decoded_frame = frame_index + 1

            preview = make_scene_preview(frame)
            frame_diff: float | None = None
            local_frame_diff: float | None = None
            text_roi_changed = False
            edge_frame_changed = False
            if previous_preview is not None:
                preview_difference = cv2.absdiff(preview, previous_preview)
                diff = float(np.mean(preview_difference))
                frame_diff = diff
                local_frame_diff = float(np.percentile(preview_difference, 99))
                text_roi_changed = text_regions_changed(
                    previous_preview,
                    preview,
                    previous_frame_detections or [],
                    frame_width=metadata.width,
                    frame_height=metadata.height,
                    threshold=unchanged_text_roi_threshold,
                )
                edge_frame_changed = edge_regions_changed(
                    previous_preview,
                    preview,
                    threshold=unchanged_text_roi_threshold,
                )
                scene_changed = diff >= scene_threshold
                if edge_change_veto:
                    scene_changed = scene_changed or active_scene_changed(
                        previous_preview, preview, threshold=scene_threshold,
                        baseline=(float(np.median(recent_frame_differences[-12:]))
                                  if len(recent_frame_differences) >= 3 else None),
                    )
                if scene_changed:
                    shot_index += 1
                    shot_boundaries.append(frame_index)
                    previous_frame_detections = None
                    refresh_interval = 3
                    recent_frame_differences.clear()
                    label_history.clear()
                else:
                    recent_frame_differences.append(diff)
                    recent_frame_differences = recent_frame_differences[-12:]
            previous_preview = preview

            can_reuse_previous_ocr = (
                reuse_unchanged_frames
                and previous_frame_detections is not None
                and frame_diff is not None
                and local_frame_diff is not None
                and frame_diff <= unchanged_frame_threshold
                and local_frame_diff <= unchanged_local_threshold
                and not text_roi_changed
                and (not edge_change_veto or not edge_frame_changed)
                and (not edge_change_veto or frame_index - last_ocr_frame < refresh_interval)
            )
            if can_reuse_previous_ocr:
                frame_detections = [
                    Detection(
                        text=detection.text,
                        bbox=detection.bbox,
                        confidence=detection.confidence,
                        frame=frame_index,
                        shot_index=shot_index,
                        source="reuse",
                    )
                    for detection in previous_frame_detections
                ]
                reused_frame_count += 1
            else:
                diagnostics: dict[str, bool] = {}
                proposals = [] if row_visibility is not None else None
                frame_detections = run_ocr_on_frame(
                    ocr=ocr,
                    frame=frame,
                    frame_index=frame_index,
                    shot_index=shot_index,
                    width=metadata.width,
                    height=metadata.height,
                    ocr_scale=ocr_scale,
                    include_non_cjk=include_non_cjk,
                    min_confidence=min_confidence,
                    line_gap_factor=line_gap_factor,
                    max_line_gap_height_ratio=max_line_gap_height_ratio,
                    max_line_width_ratio=max_line_width_ratio,
                    block_vertical_gap_factor=block_vertical_gap_factor,
                    min_block_horizontal_overlap=min_block_horizontal_overlap,
                    max_block_width_ratio=max_block_width_ratio,
                    min_region_contrast=min_region_contrast,
                    keep_watermark_handles=keep_watermark_handles,
                    keep_small_title_watermarks=keep_small_title_watermarks,
                    suppress_composite_label_detections=suppress_composite_label_detections,
                    composite_label_y_ratio=composite_label_y_ratio,
                    max_composite_label_width_ratio=max_composite_label_width_ratio,
                    small_text_roi_pass=small_text_roi_pass,
                    small_text_roi_scale=small_text_roi_scale,
                    small_text_roi_every_frames=small_text_roi_every_frames,
                    suppress_tiny_ui_text=suppress_tiny_ui_text,
                    tiny_ui_max_height_ratio=tiny_ui_max_height_ratio,
                    canonical_captions=edge_change_veto,
                    rotated_label_recovery=rotated_label_recovery,
                    diagnostics=diagnostics,
                    **({"row_proposals": proposals} if proposals is not None else {}),
                )
                if edge_change_veto and rotated_label_recovery:
                    frame_detections = stabilize_label_markers(
                        frame_detections, label_history, frame_index, shot_index,
                    )
                    recovered = recover_rotated_labels(
                        ocr=ocr, frame=frame, detections=frame_detections, history=label_history,
                        frame_index=frame_index, shot_index=shot_index,
                    )
                    recovered_label_count += len(recovered)
                    frame_detections.extend(recovered)
                    diagnostics["uncertain"] = diagnostics.get("uncertain", False) or bool(recovered)
                    if proposals is not None:
                        native_child = _recover_independent_composite(
                            ocr=ocr, frame=frame, detections=frame_detections, proposals=proposals,
                            history=label_history, frame_index=frame_index, shot_index=shot_index,
                        )
                        if native_child is not None:
                            recovered_label_count += 1
                            diagnostics["uncertain"] = True
                    label_history = [d for d in label_history if frame_index - d.frame <= 6]
                    label_history.extend(d for d in frame_detections if is_recoverable_label(d, metadata.width, metadata.height))
                refresh_interval = ocr_refresh_interval(
                    frame_detections,
                    uncertain=diagnostics.get("uncertain", False),
                    first_read=previous_frame_detections is None,
                )
                last_ocr_frame = frame_index
                previous_frame_detections = frame_detections
                ocr_frame_count += 1
            if row_visibility is not None:
                if can_reuse_previous_ocr:
                    frame_detections = row_visibility.reuse(frame_detections, frame_index, shot_index)
                else:
                    frame_detections = row_visibility.fresh(frame_detections, proposals, frame_index, shot_index)
            detections.extend(frame_detections)

            if frame_index % max(1, progress_every_frames) == 0:
                print(
                    f"[video-ocr] frame {frame_index}/{stop_frame}: "
                    f"{len(frame_detections)} detection(s), "
                    f"ocr_frames={ocr_frame_count}, reused={reused_frame_count}"
                    + (f", roi_recovered={recovered_label_count}" if edge_change_veto else ""),
                )
            frame_index += sample_step_frames
    except KeyboardInterrupt:
        raise PartialVideoOcrResult(
            detections=detections,
            shot_boundaries=shot_boundaries,
            last_frame=frame_index,
        )
    finally:
        cap.release()

    return detections, shot_boundaries


def is_recoverable_label(detection: Detection, width: int, height: int) -> bool:
    orientation = row_orientation(detection)
    rotated = orientation is not None and abs(orientation[1]) >= math.radians(35)
    height_limit = height * (0.25 if rotated else 0.18)
    return (
        "\n" not in detection.text and 1 <= len(cjk_content_text(detection.text)) <= 4
        and not re.search(r"[()\uff08\uff09]", detection.text)
        and detection.confidence >= 0.80
        and detection.bbox.width <= width * 0.25 and detection.bbox.height <= height_limit
        and not is_watermark_handle(detection.text)
    )


def rotate_ocr_crop(crop: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    height, width = crop.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    w = math.ceil(height * abs(matrix[0, 1]) + width * abs(matrix[0, 0]) - 1e-6)
    h = math.ceil(height * abs(matrix[0, 0]) + width * abs(matrix[0, 1]) - 1e-6)
    matrix[0, 2] += (w - width) / 2
    matrix[1, 2] += (h - height) / 2
    return cv2.warpAffine(crop, matrix, (w, h)), cv2.invertAffineTransform(matrix)


def recovery_label_key(text: str) -> str:
    # A decorative marker can disappear during rotation; names/digits cannot.
    return normalize_text(text).strip("*\uff0a\u2605\u2606")


def recent_label_instances(history: list[Detection], frame_index: int, shot_index: int) -> list[Detection]:
    chains: list[list[Detection]] = []
    for item in sorted(history, key=lambda d: (d.frame, d.confidence), reverse=True):
        if item.shot_index != shot_index or not 1 <= frame_index - item.frame <= 6:
            continue
        candidates = []
        for index, chain in enumerate(chains):
            last = chain[-1]
            dt = last.frame - item.frame
            distance = pixel_center_distance(last.bbox, item.bbox)
            limit = max(last.bbox.width, last.bbox.height, item.bbox.width, item.bbox.height)
            if recovery_label_key(last.text) != recovery_label_key(item.text):
                continue
            if dt == 0:
                eligible = bbox_intersection_coverage_of_smaller(last.bbox, item.bbox) >= 0.7
            else:
                eligible = 0 < dt <= 3 and distance <= limit * 1.5 * dt
            if eligible:
                candidates.append((distance, index))
        if candidates:
            chains[min(candidates)[1]].append(item)
        else:
            chains.append([item])
    return [replace(chain[0], text=max(chain, key=lambda d: (len(d.text), d.confidence)).text)
            for chain in chains if frame_index - chain[0].frame <= 3]


def stabilize_label_markers(
    detections: list[Detection], history: list[Detection], frame_index: int, shot_index: int,
) -> list[Detection]:
    result = list(detections)
    used: set[int] = set()
    for seed in recent_label_instances(history, frame_index, shot_index):
        matches = []
        for index, current in enumerate(result):
            if index in used or current.shot_index != shot_index or current.confidence < 0.80:
                continue
            if recovery_label_key(current.text) != recovery_label_key(seed.text):
                continue
            limit = max(seed.bbox.width, seed.bbox.height, current.bbox.width, current.bbox.height) * 1.5
            distance = pixel_center_distance(seed.bbox, current.bbox)
            if distance <= limit * (frame_index - seed.frame):
                matches.append((distance, index))
        if matches:
            index = min(matches)[1]
            used.add(index)
            if len(seed.text) > len(result[index].text):
                result[index] = replace(result[index], text=seed.text)
    return result


def recover_rotated_labels(
    *, ocr: Any, frame: np.ndarray, detections: list[Detection], history: list[Detection],
    frame_index: int, shot_index: int,
) -> list[Detection]:
    """Re-read a small predicted ROI; never extend a label without fresh OCR."""
    height, width = frame.shape[:2]
    recovered: list[Detection] = []
    attempted: list[Detection] = []
    for previous in recent_label_instances(history, frame_index, shot_index):
        age = frame_index - previous.frame
        if not 1 <= age <= 3 or previous.shot_index != shot_index:
            continue
        content = recovery_label_key(previous.text)
        radius = max(previous.bbox.width, previous.bbox.height) * 2
        if any(recovery_label_key(d.text) == content and pixel_center_distance(d.bbox, previous.bbox) < radius for d in attempted):
            continue
        if any(any(recovery_label_key(row) == content for row in d.text.splitlines())
               and pixel_center_distance(d.bbox, previous.bbox) < radius * age for d in [*detections, *recovered]):
            attempted.append(previous)
            continue
        if len(attempted) >= 3:
            break
        attempted.append(previous)
        older = next((d for d in sorted(history, key=lambda d: d.frame, reverse=True)
                      if d.frame < previous.frame and d.shot_index == shot_index
                      and recovery_label_key(d.text) == content
                      and pixel_center_distance(d.bbox, previous.bbox) < radius * (previous.frame - d.frame)), None)
        center = np.array(bbox_center(previous.bbox))
        orientation = row_orientation(previous)
        angle = math.degrees(orientation[1]) if orientation else 0.0
        angular_step = 0.0
        if older is not None:
            dt = max(1, previous.frame - older.frame)
            velocity = (center - np.array(bbox_center(older.bbox))) / dt
            center += np.clip(velocity * age, -radius, radius)
            old_orientation = row_orientation(older)
            if orientation and old_orientation:
                angular_step = ((angle - math.degrees(old_orientation[1]) + 90) % 180 - 90) / dt
                angle += max(-30, min(30, angular_step * age))
        margin = max(80, min(220, max(previous.bbox.width, previous.bbox.height) * 2))
        left, top = max(0, int(center[0] - margin)), max(0, int(center[1] - margin))
        right, bottom = min(width, int(center[0] + margin)), min(height, int(center[1] + margin))
        if min(right - left, bottom - top) < 20:
            continue
        crop = frame[top:bottom, left:right]
        base_angles = [angle, angle + (30 if angular_step >= 0 else -30), 0.0] if abs(angle) >= 5 else [0.0, 30.0, -30.0]
        # The quad axis is modulo 180 degrees. A single upside-down glyph may
        # defeat Paddle's line classifier, so explicitly test both polarities.
        angles = [value + flip for value in base_angles for flip in (0, 180)]
        for correction in dict.fromkeys(round(value, 1) for value in angles):
            rotated, inverse = rotate_ocr_crop(crop, correction)
            enlarged = cv2.resize(rotated, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            raw = ocr.ocr(cv2.cvtColor(enlarged, cv2.COLOR_BGR2RGB), cls=True)
            candidates = normalize_ocr_results(raw, frame_index=frame_index, shot_index=shot_index,
                                               width=rotated.shape[1], height=rotated.shape[0], coordinate_scale=2)
            matches = []
            for candidate in candidates:
                if candidate.confidence < 0.80 or recovery_label_key(candidate.text) != content:
                    continue
                points = np.asarray(candidate.polygon, dtype=float)
                if points.shape != (4, 2):
                    continue
                points = np.column_stack((points, np.ones(4))) @ inverse.T + np.array([left, top])
                x, y = np.floor(points.min(axis=0) + 1e-6).astype(int)
                x2, y2 = np.ceil(points.max(axis=0) - 1e-6).astype(int)
                bbox = PixelBBox(max(0, int(x)), max(0, int(y)), min(width, int(x2)) - max(0, int(x)), min(height, int(y2)) - max(0, int(y)))
                if min(bbox.width, bbox.height) <= 1 or math.dist(bbox_center(bbox), center) > radius:
                    continue
                if not 0.3 <= bbox.width * bbox.height / max(1, previous.bbox.width * previous.bbox.height) <= 3.0:
                    continue
                matches.append(replace(candidate, text=previous.text, bbox=bbox,
                                       polygon=tuple(map(tuple, points)), source="ocr_recovery"))
            if matches:
                recovered.append(min(matches, key=lambda d: math.dist(bbox_center(d.bbox), center)))
                break
    return recovered


def _recover_independent_composite(
    *, ocr: Any, frame: np.ndarray, detections: list[Detection],
    proposals: list[tuple[Detection, tuple[Detection, ...]]],
    history: list[Detection], frame_index: int, shot_index: int,
) -> Detection | None:
    """Replace a witnessed singleton composite only after one real ROI read."""
    height, width = frame.shape[:2]

    def valid(row: Detection) -> bool:
        b = row.bbox
        if (row.shot_index != shot_index or not .85 <= row.confidence <= 1
                or not re.fullmatch(r"[\u3400-\u9fff]{2,8}", row.text)
                or not (0 <= b.x < b.x + b.width <= width and 0 <= b.y < b.y + b.height <= height)
                or b.width <= b.height or len(row.polygon) != 4):
            return False
        q = np.asarray(row.polygon, dtype=float)
        if (q.shape != (4, 2) or not np.isfinite(q).all()
                or np.any(q.min(axis=0) < [b.x - 1e-6, b.y - 1e-6])
                or np.any(q.max(axis=0) > [b.x + b.width + 1e-6, b.y + b.height + 1e-6])):
            return False
        edges = np.roll(q, -1, axis=0) - q
        nxt = np.roll(edges, -1, axis=0)
        turns = edges[:, 0] * nxt[:, 1] - edges[:, 1] * nxt[:, 0]
        return bool(np.all(turns > 0) or np.all(turns < 0))

    def pair(left: PixelBBox, right: PixelBBox) -> bool:
        return (left.x + left.width < right.x
                and max(left.height, right.height) <= 1.5 * min(left.height, right.height)
                and abs(bbox_center(left)[1] - bbox_center(right)[1]) <= min(left.height, right.height) * .3)

    recent: dict[int, dict[str, list[Detection]]] = {}
    for item in history:
        if (item.source == "ocr" and 1 <= frame_index - item.frame <= 6
                and is_recoverable_label(item, width, height) and valid(item)):
            recent.setdefault(item.frame, {}).setdefault(item.text, []).append(item)
    reason = "insufficient fresh independent pair history"
    if len(recent) < 2:
        return None
    singleton = {id(p) for p, parts in proposals if len(parts) == 1 and p == parts[0]}
    eligible = []
    for index, parent in enumerate(detections):
        if (id(parent) not in singleton or parent.frame != frame_index
                or parent.source != "ocr" or not valid(parent)):
            continue
        box = parent.bbox
        inside = [d for d in detections if d is not parent
                  and bbox_intersection_coverage_of_smaller(box, d.bbox) >= .5]
        for cut in range(2, len(parent.text) - 1):
            a, b = parent.text[:cut], parent.text[cut:]
            if a == b or not inside:
                continue
            if len(inside) != 1:
                continue
            sibling, = inside
            if (sibling.text not in {a, b} or sibling.frame != frame_index
                    or sibling.source not in {"ocr", "ocr_recovery"} or not valid(sibling)
                    or bbox_intersection_coverage_of_smaller(box, sibling.bbox) < .8):
                continue
            expected = b if sibling.text == a else a
            witness = []
            competing = False
            for previous, labels in sorted(recent.items()):
                aa, bb = labels.get(a, ()), labels.get(b, ())
                if len(aa) > 1 or len(bb) > 1:
                    competing = True
                    break
                if len(aa) != 1 or len(bb) != 1 or not pair(aa[0].bbox, bb[0].bbox):
                    continue
                known, missing = (aa[0], bb[0]) if sibling.text == a else (bb[0], aa[0])
                if bbox_iou(known.bbox, sibling.bbox) < .5:
                    continue
                dx, dy = (round_int(v - u) for u, v in zip(bbox_center(known.bbox), bbox_center(sibling.bbox)))
                predicted = replace(missing.bbox, x=missing.bbox.x + dx, y=missing.bbox.y + dy)
                if bbox_intersection_coverage_of_smaller(box, predicted) < .8:
                    continue
                witness.append((previous, predicted))
            if not competing and len(witness) >= 2:
                eligible.append((index, parent, sibling, expected, witness))
    reason = "no unique compatible missing child"
    if len(eligible) != 1:
        return None
    index, parent, sibling, expected, witness = eligible[0]
    box, peer = parent.bbox, sibling.bbox
    reference = witness[-1][1]
    if any(bbox_iou(reference, prior) < .5 for _, prior in witness):
        reason = "inconsistent native geometry"
        return None
    missing_left = parent.text == expected + sibling.text
    if not (pair(reference, peer) if missing_left else pair(peer, reference)):
        reason = "non-independent predicted geometry"
        return None
    # Split in the evidenced blank interval rather than in either label.
    boundary = ((reference.x + reference.width + peer.x) // 2 if missing_left
                else (peer.x + peer.width + reference.x) // 2)
    x0, x1 = (box.x, boundary) if missing_left else (boundary, box.x + box.width)
    y0, y1 = box.y, box.y + box.height
    roi = (x0, y0, x1, y1)
    if not (box.x <= x0 < x1 <= box.x + box.width and min(y1 - y0, x1 - x0) > 1
            and bbox_intersection_coverage_of_smaller(
                box, PixelBBox(x0, y0, x1 - x0, y1 - y0)) == 1.):
        reason = "invalid ROI"
        return None
    raw = None
    called = True
    try:
        raw = ocr.ocr(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB), cls=True)
        if sum(len(page or ()) for page in (raw or ())) != 1:
            reason = "expected one raw row"
            return None
        recovered = normalize_ocr_results(
            raw, frame_index=frame_index, shot_index=shot_index, width=width, height=height,
            coordinate_scale=1, offset_x=x0, offset_y=y0,
        )
    except Exception:
        reason = "ROI invocation or normalization failed"
        return None
    reason = "unexpected reading, confidence or geometry"
    if len(recovered) != 1:
        return None
    child, = recovered
    native = child.bbox
    if (child.frame != frame_index or child.source != "ocr" or child.text != expected
            or not valid(child) or bbox_iou(reference, native) < .5
            or not (x0 <= native.x < native.x + native.width <= x1
                    and y0 <= native.y < native.y + native.height <= y1)):
        return None
    left, right = (native, peer) if missing_left else (peer, native)
    if (not pair(left, right)
            or bbox_intersection_coverage_of_smaller(box, native) < .8):
        return None
    # Check the uncovered parent pixels for a coherent glyph-sized stroke.
    # The exact concatenation is necessary but is not proof that this area is blank.
    gray = cv2.cvtColor(frame[y0:y1, box.x:box.x + box.width], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    for b in (left, right):
        edges[max(0, b.y - y0 - 2):b.y + b.height - y0 + 2,
              max(0, b.x - box.x - 2):b.x + b.width - box.x + 2] = 0
    _, _, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
    glyph_extent = min(left.height, right.height) * .25
    if any(w >= glyph_extent and h >= glyph_extent for _, _, w, h, _ in stats[1:]):
        reason = "unmatched visible stroke"
        return None
    native_child = replace(child, source="ocr_recovery")
    # Keep the original parent proposal as raw evidence; only the tracking
    # view and its emitted singleton gain the genuine new OCR row.
    proposals.append((native_child, (native_child,)))
    detections[index] = native_child
    reason = "accepted native child"
    return native_child


def reread_suspect_rotated_labels(
    detections: list[Detection], *, ocr: Any, frame: np.ndarray,
) -> list[Detection]:
    """Bootstrap a vertical label without requiring a previously correct name."""
    height, width = frame.shape[:2]
    result = list(detections)
    attempted: list[PixelBBox] = []
    for index, seed in enumerate(detections):
        box = seed.bbox
        if not (
            0.45 <= seed.confidence < 0.90 and 1 <= len(cjk_content_text(seed.text)) <= 4
            and '\n' not in seed.text and not is_watermark_handle(seed.text)
            and box.height >= box.width * 1.2
            and box.width <= width * .25 and box.height <= height * .35
        ):
            continue
        if any(bbox_intersection_coverage_of_smaller(box, other) >= .7 for other in attempted):
            continue
        if len(attempted) >= 2:
            break
        attempted.append(box)
        margin = max(16, round_int(box.height * .25))
        left, top = max(0, box.x - margin), max(0, box.y - margin)
        right, bottom = min(width, box.x + box.width + margin), min(height, box.y + box.height + margin)
        crop = frame[top:bottom, left:right]
        if min(crop.shape[:2]) < 8:
            continue
        for angle in (-90, 90):
            rotated, inverse = rotate_ocr_crop(crop, angle)
            enlarged = cv2.resize(rotated, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            raw = ocr.ocr(cv2.cvtColor(enlarged, cv2.COLOR_BGR2RGB), cls=True)
            candidates = normalize_ocr_results(
                raw, frame_index=seed.frame, shot_index=seed.shot_index,
                width=rotated.shape[1], height=rotated.shape[0], coordinate_scale=2,
            )
            matches = []
            for candidate in candidates:
                compact = normalize_text(candidate.text)
                if not (2 <= len(compact) <= 4 and all(contains_cjk(c) for c in compact)
                        and candidate.confidence >= max(.90, seed.confidence + .08)
                        and candidate.bbox.width >= candidate.bbox.height * 1.15):
                    continue
                points = np.asarray(candidate.polygon, dtype=float)
                if points.shape != (4, 2):
                    continue
                points = np.column_stack((points, np.ones(4))) @ inverse.T + np.array([left, top])
                x, y = np.floor(points.min(axis=0) + 1e-6).astype(int)
                x2, y2 = np.ceil(points.max(axis=0) - 1e-6).astype(int)
                restored = PixelBBox(max(0, int(x)), max(0, int(y)),
                                     min(width, int(x2)) - max(0, int(x)),
                                     min(height, int(y2)) - max(0, int(y)))
                if (min(restored.width, restored.height) <= 1
                        or bbox_iou(restored, box) < .5
                        or pixel_center_distance(restored, box) > min(box.width, box.height) * .35):
                    continue
                matches.append(replace(candidate, bbox=restored, polygon=tuple(map(tuple, points)),
                                       source='ocr_recovery'))
            if matches:
                result[index] = max(matches, key=lambda item: item.confidence)
                break
    return result


def reread_symbol_heavy_captions(
    detections: list[Detection], *, ocr: Any, frame: np.ndarray,
) -> list[Detection]:
    """The angle classifier can flip an upright line dominated by symbols."""
    height, width = frame.shape[:2]
    result = list(detections)
    attempted: list[PixelBBox] = []
    for index, seed in enumerate(detections):
        compact = normalize_text(seed.text)
        symbols = sum(c in '@#$%&*!?\uff03\uffe5\u00a5\uff05\uff01\uff1f' for c in compact)
        box = seed.bbox
        if not (seed.confidence < .90 and len(cjk_content_text(compact)) >= 1
                and symbols >= 2 and symbols / max(1, len(compact)) >= .30
                and box.width >= box.height * 3 and '\n' not in seed.text):
            continue
        if any(bbox_intersection_coverage_of_smaller(box, other) >= .7 for other in attempted):
            continue
        if len(attempted) >= 2:
            break
        attempted.append(box)
        margin = max(8, round_int(box.height * .3))
        left, top = max(0, box.x - margin), max(0, box.y - margin)
        right, bottom = min(width, box.x + box.width + margin), min(height, box.y + box.height + margin)
        crop = frame[top:bottom, left:right]
        if min(crop.shape[:2]) < 8:
            continue
        enlarged = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        raw = ocr.ocr(cv2.cvtColor(enlarged, cv2.COLOR_BGR2RGB), cls=False)
        candidates = normalize_ocr_results(
            raw, frame_index=seed.frame, shot_index=seed.shot_index,
            width=width, height=height, coordinate_scale=2, offset_x=left, offset_y=top,
        )
        matches = [candidate for candidate in candidates
                   if candidate.confidence >= max(.90, seed.confidence + .08)
                   and len(cjk_content_text(candidate.text)) > len(cjk_content_text(seed.text))
                   and is_symbol_censored_caption(candidate.text)
                   and bbox_iou(candidate.bbox, box) >= .65
                   and pixel_center_distance(candidate.bbox, box) <= box.height * .35]
        if matches:
            result[index] = replace(max(matches, key=lambda item: item.confidence), source='ocr_recovery')
    return result


def make_scene_preview(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA)


def active_image_rect(preview: np.ndarray) -> PixelBBox:
    """Exclude uniform black border rows/columns, never an interior dark patch."""
    height, width = preview.shape[:2]
    rows = np.flatnonzero(np.mean(preview > 12, axis=1) > 0.03)
    cols = np.flatnonzero(np.mean(preview > 12, axis=0) > 0.03)
    if not len(rows) or not len(cols):
        return PixelBBox(0, 0, width, height)
    x, y = int(cols[0]), int(rows[0])
    w, h = int(cols[-1]) - x + 1, int(rows[-1]) - y + 1
    if w * h < width * height * 0.25:
        return PixelBBox(0, 0, width, height)
    return PixelBBox(x, y, w, h)


def active_scene_changed(
    previous: np.ndarray, current: np.ndarray, *, threshold: float, baseline: float | None = None,
) -> bool:
    a, b = active_image_rect(previous), active_image_rect(current)
    # Union avoids manufacturing a cut when the estimated black border jitters.
    rect = union_bbox([a, b])
    difference = cv2.absdiff(previous, current)[rect.y:rect.y + rect.height, rect.x:rect.x + rect.width]
    mean = float(np.mean(difference))
    return mean >= threshold or (
        mean >= threshold * 0.75
        and float(np.mean(difference >= threshold * 0.5)) >= 0.55
        and float(np.percentile(difference, 75)) >= threshold
    ) or (
        baseline is not None
        and mean >= max(threshold * 0.45, baseline * 6)
        and float(np.mean(difference >= threshold * 0.5)) >= 0.35
        and float(np.percentile(difference, 75)) >= threshold * 0.8
    )


def ocr_refresh_interval(detections: list[Detection], *, uncertain: bool, first_read: bool) -> int:
    # Recheck suspect/new captions quickly; clean stationary frames still reuse OCR.
    if first_read or uncertain or any(item.confidence < 0.90 for item in detections):
        return 3
    return 30


def text_regions_changed(
    previous_preview: np.ndarray,
    current_preview: np.ndarray,
    previous_detections: list[Detection],
    *,
    frame_width: int,
    frame_height: int,
    threshold: float,
) -> bool:
    """Detect local text motion that is too small for whole-frame statistics."""
    if (
        not previous_detections
        or previous_preview.shape != current_preview.shape
        or frame_width <= 0
        or frame_height <= 0
    ):
        return False
    preview_height, preview_width = previous_preview.shape[:2]
    difference = cv2.absdiff(previous_preview, current_preview)
    for detection in previous_detections:
        bbox = detection.bbox
        left = math.floor(bbox.x / frame_width * preview_width)
        top = math.floor(bbox.y / frame_height * preview_height)
        right = math.ceil((bbox.x + bbox.width) / frame_width * preview_width)
        bottom = math.ceil((bbox.y + bbox.height) / frame_height * preview_height)
        margin_x = max(2, math.ceil(max(1, right - left) * 0.5))
        margin_y = max(2, math.ceil(max(1, bottom - top) * 0.5))
        left = max(0, left - margin_x)
        top = max(0, top - margin_y)
        right = min(preview_width, right + margin_x)
        bottom = min(preview_height, bottom + margin_y)
        if right <= left or bottom <= top:
            continue
        roi_difference = difference[top:bottom, left:right]
        if roi_difference.size and float(np.mean(roi_difference)) > max(0.0, threshold):
            return True
    return False


def edge_regions_changed(
    previous_preview: np.ndarray,
    current_preview: np.ndarray,
    *,
    threshold: float,
) -> bool:
    """Veto OCR reuse when a caption enters or exits a horizontal edge."""
    if previous_preview.shape != current_preview.shape or previous_preview.size == 0:
        return False
    difference = cv2.absdiff(previous_preview, current_preview)
    band_width = max(4, difference.shape[1] // 8)
    minimum_mean = max(0.8, threshold * 0.20)
    minimum_peak = max(10.0, threshold * 1.75)
    for band in (difference[:, :band_width], difference[:, -band_width:]):
        if band.size == 0:
            continue
        if (
            float(np.mean(band)) >= minimum_mean
            and float(np.percentile(band, 95)) >= minimum_peak
        ):
            return True
    return False


def run_ocr_on_frame(
    *,
    ocr: PaddleOCR,
    frame: np.ndarray,
    frame_index: int,
    shot_index: int,
    width: int,
    height: int,
    ocr_scale: float,
    include_non_cjk: bool,
    min_confidence: float,
    line_gap_factor: float,
    max_line_gap_height_ratio: float,
    max_line_width_ratio: float,
    block_vertical_gap_factor: float,
    min_block_horizontal_overlap: float,
    max_block_width_ratio: float,
    min_region_contrast: float,
    suppress_composite_label_detections: bool,
    composite_label_y_ratio: float,
    max_composite_label_width_ratio: float,
    small_text_roi_pass: bool,
    small_text_roi_scale: float,
    small_text_roi_every_frames: int,
    suppress_tiny_ui_text: bool,
    tiny_ui_max_height_ratio: float,
    keep_watermark_handles: bool = False,
    keep_small_title_watermarks: bool = False,
    canonical_captions: bool = False,
    diagnostics: dict[str, bool] | None = None,
    rotated_label_recovery: bool = True,
    row_proposals: list[tuple[Detection, tuple[Detection, ...]]] | None = None,
) -> list[Detection]:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    ocr_input = (
        cv2.resize(
            rgb,
            None,
            fx=ocr_scale,
            fy=ocr_scale,
            interpolation=cv2.INTER_CUBIC,
        )
        if ocr_scale > 1.0
        else rgb
    )
    raw_result = ocr.ocr(ocr_input, cls=True)
    detections = normalize_ocr_results(
        raw_result,
        frame_index=frame_index,
        shot_index=shot_index,
        width=width,
        height=height,
        coordinate_scale=max(1.0, ocr_scale),
    )
    if small_text_roi_pass and should_run_small_text_roi(
        frame_index,
        small_text_roi_every_frames,
    ):
        detections.extend(
            run_small_text_roi_pass(
                ocr=ocr,
                frame=frame,
                frame_index=frame_index,
                shot_index=shot_index,
                width=width,
                height=height,
                roi_scale=small_text_roi_scale,
            ),
        )
    if canonical_captions and rotated_label_recovery:
        detections = reread_suspect_rotated_labels(detections, ocr=ocr, frame=frame)
        detections = reread_symbol_heavy_captions(detections, ocr=ocr, frame=frame)
    if canonical_captions and not keep_small_title_watermarks:
        detections = suppress_mixed_credit_crops(detections, width=width, height=height)
        detections = [d for d in detections if not is_small_title_watermark(d, width, height)]
    if canonical_captions:
        detections = suppress_weak_glyph_crops(detections)
        detections = suppress_cross_row_crop_artifacts(detections)
    if diagnostics is not None:
        diagnostics["uncertain"] = canonical_captions and any(
            complete_detection_dominates(a, b)
            for a in detections for b in detections if a is not b
        )
    if not keep_watermark_handles:
        detections = exclude_watermark_handles(
            detections,
            frame=frame,
            ocr=ocr,
            frame_index=frame_index,
            shot_index=shot_index,
            prefer_complete=canonical_captions,
        )
    filtered = [
        detection
        for detection in detections
        if detection.confidence >= min_confidence
        and detection.bbox.width > 1
        and detection.bbox.height > 1
        and region_contrast(frame, detection.bbox) >= min_region_contrast
        and (include_non_cjk or contains_cjk(detection.text))
    ]
    if suppress_composite_label_detections:
        filtered = suppress_composite_label_detections_in_lower_frame(
            filtered,
            frame_width=width,
            frame_height=height,
            composite_label_y_ratio=composite_label_y_ratio,
            max_composite_label_width_ratio=max_composite_label_width_ratio,
        )
    filtered = dedupe_detections(filtered, prefer_complete=canonical_captions)
    filtered = sanitize_wide_single_character_labels(
        filtered,
        frame_width=width,
        frame_height=height,
    )
    filtered = [
        sanitize_oversized_short_label_box(
            detection,
            frame_width=width,
            frame_height=height,
        )
        for detection in filtered
    ]
    if canonical_captions:
        filtered = normalize_contextual_role_brackets(filtered)
    if suppress_tiny_ui_text:
        filtered = suppress_contextual_tiny_ui_detections(
            filtered,
            frame_width=width,
            frame_height=height,
            max_height_ratio=tiny_ui_max_height_ratio,
            active_rect=(source_active_image_rect(frame) if canonical_captions else None),
        )
    lines = group_nearby_line_detections(
        filtered,
        line_gap_factor=line_gap_factor,
        max_line_gap_height_ratio=max_line_gap_height_ratio,
        frame_width=width,
        frame_height=height,
        max_line_width_ratio=max_line_width_ratio,
        canonical_captions=canonical_captions,
    )
    if suppress_composite_label_detections:
        lines = suppress_composite_label_detections_in_lower_frame(
            lines,
            frame_width=width,
            frame_height=height,
            composite_label_y_ratio=composite_label_y_ratio,
            max_composite_label_width_ratio=max_composite_label_width_ratio,
        )
    blocks = group_nearby_multiline_blocks(
        lines,
        block_vertical_gap_factor=block_vertical_gap_factor,
        min_horizontal_overlap=min_block_horizontal_overlap,
        frame_width=width,
        frame_height=height,
        max_block_width_ratio=max_block_width_ratio,
        canonical_captions=canonical_captions,
        **({"row_proposals": row_proposals} if row_proposals is not None else {}),
    )
    return dedupe_detections(blocks, prefer_complete=canonical_captions)


def suppress_cross_row_crop_artifacts(detections: list[Detection]) -> list[Detection]:
    kept = []
    for item in detections:
        box = item.bbox
        if item.confidence >= .80 or box.height < box.width * 1.2 or len(cjk_content_text(item.text)) > 3:
            kept.append(item)
            continue
        rows = [d for d in detections if d is not item and d.confidence >= .90
                and d.frame == item.frame and d.shot_index == item.shot_index
                and d.bbox.width > d.bbox.height * 1.5
                and box.height > d.bbox.height * 1.5
                and horizontal_overlap_ratio(box,d.bbox) >= .75
                and box.y <= bbox_center(d.bbox)[1] <= box.y+box.height]
        crosses_rows = any(abs(bbox_center(a.bbox)[1]-bbox_center(b.bbox)[1]) >= min(a.bbox.height,b.bbox.height)*.6
                           for i,a in enumerate(rows) for b in rows[i+1:])
        if not crosses_rows:
            kept.append(item)
    return kept


def suppress_weak_glyph_crops(detections: list[Detection]) -> list[Detection]:
    """Reject a weak crop of one glyph already covered by a clear complete row."""
    return [d for d in detections if not (
        len(cjk_content_text(d.text)) == 1 and d.confidence < .90
        and any(row is not d and row.frame == d.frame and row.shot_index == d.shot_index
                and row.confidence >= .95 and "\n" not in row.text
                and len(cjk_content_text(row.text)) >= 3
                and row.bbox.width > d.bbox.width * 2
                and .7 <= d.bbox.height / max(1, row.bbox.height) <= 1.4
                and abs(bbox_center(d.bbox)[1]-bbox_center(row.bbox)[1]) <= row.bbox.height * .15
                and bbox_intersection_coverage_of_smaller(d.bbox,row.bbox) >= .85
                for row in detections))]


def suppress_mixed_credit_crops(
    detections: list[Detection], *, width: int, height: int,
) -> list[Detection]:
    """A crop merging credit + name loses to two independently detected rows."""
    credits = [d for d in detections if is_small_title_watermark(d,width,height)]
    result = []
    for item in detections:
        text = normalize_text(item.text)
        mixed = False
        if text.startswith("\u300a") and not text.endswith("\u300b"):
            for credit in credits:
                prefix = normalize_text(credit.text)
                if (credit is item or not text.startswith(prefix) or credit.frame != item.frame
                        or credit.shot_index != item.shot_index
                        or bbox_intersection_coverage_of_smaller(credit.bbox,item.bbox) < .85):
                    continue
                suffix = text[len(prefix):]
                mixed = any(row is not item and row is not credit and row.frame == item.frame
                            and row.shot_index == item.shot_index and row.confidence >= .95
                            and normalize_text(row.text) == suffix and bool(suffix)
                            and bbox_intersection_coverage_of_smaller(row.bbox,item.bbox) >= .90
                            for row in detections)
                if mixed:
                    break
        if not mixed:
            result.append(item)
    return result


def is_small_title_watermark(detection: Detection, width: int, height: int) -> bool:
    text = re.sub(r"\s+", "", detection.text)
    box = detection.bbox
    if "\n" in detection.text or box.width * box.height > width * height * 0.025:
        return False
    if text.startswith("\u6539\u7f16\u81ea") and "\u300a" in text:
        return box.width <= width * 0.05 and box.height > box.width * 2
    title_fragment = bool(re.fullmatch(r"(?:\u300a[\u3400-\u9fff]{1,10}\u300b?|[\u3400-\u9fff]{1,10}\u300b)", text))
    height_ratio = .075 if text.startswith("\u300a") and text.endswith("\u300b") else .060
    return title_fragment and box.height <= min(width, height) * height_ratio and box.width <= width * 0.32


def is_watermark_handle(text: str) -> bool:
    compact = re.sub(r"\s+", "", text).lower().replace("\uff20", "@")
    if "@" in compact and contains_cjk(compact):
        return True
    if re.fullmatch(r"[a-z][\u3400-\u9fff]{1,4}[a-z]{1,6}", compact):
        return True
    # Recognition can lose @ or confuse letters in a moving creator credit.
    suffix = re.search(r"([a-z]{2,6})[\u3400-\u9fff0-9o]?$", compact)
    return bool(
        suffix
        and contains_cjk(compact)
        and len(compact) <= 24
        and max(SequenceMatcher(None, suffix.group(1), token).ratio()
                for token in ("meme", "mene", "neme")) >= 0.65
    )


def is_symbol_censored_caption(text: str) -> bool:
    compact = re.sub(r"\s+", "", text).replace("\uff20", "@")
    prefix, marker, tail = compact.partition("@")
    if not marker or len(cjk_content_text(prefix)) < 2 or len(tail) < 2:
        return False
    symbols = sum(char in "@#$%&*!?\uff03\uffe5\u00a5\uff05\uff01\uff1f.\u2026" for char in tail)
    return symbols >= 2 and symbols / len(tail) >= 0.6


def exclude_watermark_handles(
    detections: list[Detection],
    *,
    frame: np.ndarray,
    ocr: Any,
    frame_index: int,
    shot_index: int,
    prefer_complete: bool = False,
) -> list[Detection]:
    def excluded(item: Detection) -> bool:
        return is_watermark_handle(item.text) and not (prefer_complete and is_symbol_censored_caption(item.text))

    kept = [item for item in detections if not excluded(item)]
    for item in dedupe_detections([d for d in detections if excluded(d)]):
        crop = crop_frame(frame, item.bbox)
        if crop.size == 0:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        kernel = max(3, min(31, item.bbox.height // 2) | 1)
        residual = cv2.subtract(gray, cv2.medianBlur(gray, kernel))
        strong = ((gray >= 150) & (residual >= 45)) | (
            (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 170) & (residual >= 30)
        )
        if np.count_nonzero(strong) < max(30, crop.shape[0] * crop.shape[1] * 0.025):
            continue
        # A faint handle may overlap a real caption. Re-read just its strong
        # strokes before discarding it, so the caption is not lost with it.
        isolated = np.zeros_like(crop)
        support = cv2.dilate(strong.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        isolated[support] = crop[support]
        padded = cv2.copyMakeBorder(isolated, 8, 8, 8, 8, cv2.BORDER_CONSTANT)
        recovered = normalize_ocr_results(
            ocr.ocr(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB), cls=True),
            frame_index=frame_index,
            shot_index=shot_index,
            width=frame.shape[1],
            height=frame.shape[0],
            coordinate_scale=1.0,
            offset_x=item.bbox.x - 8,
            offset_y=item.bbox.y - 8,
        )
        kept.extend(
            recovered_item for recovered_item in recovered
            if recovered_item.confidence >= 0.85
            and contains_cjk(recovered_item.text)
            and not is_watermark_handle(recovered_item.text)
            and len(cjk_content_text(recovered_item.text)) <= len(cjk_content_text(item.text))
        )
    return dedupe_detections(kept, prefer_complete=prefer_complete)


def should_run_small_text_roi(frame_index: int, every_frames: int) -> bool:
    interval = max(1, every_frames)
    return frame_index % interval == 0


def normalize_ocr_results(
    raw_result: Any,
    *,
    frame_index: int,
    shot_index: int,
    width: int,
    height: int,
    coordinate_scale: float,
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[Detection]:
    entries: list[Detection] = []
    for page in raw_result or []:
        for item in page or []:
            if not item or len(item) < 2:
                continue
            points = item[0]
            text_payload = item[1]
            if not points or not text_payload:
                continue
            text = str(text_payload[0]).strip()
            confidence = float(text_payload[1]) if len(text_payload) > 1 else 1.0
            if not text:
                continue
            xs = [float(point[0]) for point in points]
            ys = [float(point[1]) for point in points]
            left = math.floor(max(0, min(xs) / coordinate_scale + offset_x))
            top = math.floor(max(0, min(ys) / coordinate_scale + offset_y))
            right = math.ceil(min(width, max(xs) / coordinate_scale + offset_x))
            bottom = math.ceil(min(height, max(ys) / coordinate_scale + offset_y))
            if right <= left or bottom <= top:
                continue
            entries.append(
                Detection(
                    text=text,
                    bbox=PixelBBox(left, top, right - left, bottom - top),
                    confidence=confidence,
                    frame=frame_index,
                    shot_index=shot_index,
                    polygon=tuple((float(p[0]) / coordinate_scale + offset_x,
                                   float(p[1]) / coordinate_scale + offset_y) for p in points),
                ),
            )
    return entries


def run_small_text_roi_pass(
    *,
    ocr: Any,
    frame: np.ndarray,
    frame_index: int,
    shot_index: int,
    width: int,
    height: int,
    roi_scale: float,
) -> list[Detection]:
    if roi_scale <= 1.0:
        return []

    detections: list[Detection] = []
    for roi in get_small_text_rois(width, height):
        crop = crop_frame(frame, roi)
        if crop.size == 0:
            continue
        enhanced = enhance_small_text_roi(crop)
        scaled = cv2.resize(
            enhanced,
            None,
            fx=roi_scale,
            fy=roi_scale,
            interpolation=cv2.INTER_CUBIC,
        )
        rgb = cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB)
        raw_result = ocr.ocr(rgb, cls=True)
        detections.extend(
            normalize_ocr_results(
                raw_result,
                frame_index=frame_index,
                shot_index=shot_index,
                width=width,
                height=height,
                coordinate_scale=roi_scale,
                offset_x=roi.x,
                offset_y=roi.y,
            ),
        )
    return detections


def get_small_text_rois(width: int, height: int) -> list[PixelBBox]:
    lower_top = int(height * 0.38)
    lower_height = height - lower_top
    return [
        PixelBBox(0, lower_top, int(width * 0.56), lower_height),
        PixelBBox(int(width * 0.44), lower_top, int(width * 0.56), lower_height),
    ]


def enhance_small_text_roi(crop: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(crop, (0, 0), 1.0)
    sharpened = cv2.addWeighted(crop, 1.65, blurred, -0.65, 0)
    lab = cv2.cvtColor(sharpened, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR)


def group_nearby_line_detections(
    detections: list[Detection],
    *,
    line_gap_factor: float,
    max_line_gap_height_ratio: float,
    frame_width: int,
    frame_height: int,
    max_line_width_ratio: float,
    canonical_captions: bool = False,
) -> list[Detection]:
    lines: list[list[Detection]] = []
    # Gap/overlap logic extends a line to the right. Y-first ordering can visit
    # its right half first when OCR returns slightly tilted boxes.
    order = (lambda item: (item.bbox.x, item.bbox.y)) if canonical_captions else (lambda item: (item.bbox.y, item.bbox.x))
    for detection in sorted(detections, key=order):
        line = next(
            (
                candidate
                for candidate in lines
                if belongs_to_line(
                    detection,
                    candidate,
                    line_gap_factor=line_gap_factor,
                    max_line_gap_height_ratio=max_line_gap_height_ratio,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    max_line_width_ratio=max_line_width_ratio,
                    canonical_captions=canonical_captions,
                )
            ),
            None,
        )
        if line is None:
            lines.append([detection])
        else:
            line.append(detection)
            line.sort(key=lambda item: item.bbox.x)
    return [merge_line(line, preserve_repeated_runs=canonical_captions) for line in lines]


def group_nearby_multiline_blocks(
    lines: list[Detection],
    *,
    block_vertical_gap_factor: float,
    min_horizontal_overlap: float,
    frame_width: int,
    frame_height: int,
    max_block_width_ratio: float,
    canonical_captions: bool = False,
    row_proposals: list[tuple[Detection, tuple[Detection, ...]]] | None = None,
) -> list[Detection]:
    blocks: list[list[Detection]] = []
    for line in sorted(lines, key=lambda item: (item.bbox.y, item.bbox.x)):
        block = next(
            (
                candidate
                for candidate in blocks
                if belongs_to_multiline_block(
                    line,
                    candidate,
                    block_vertical_gap_factor=block_vertical_gap_factor,
                    min_horizontal_overlap=min_horizontal_overlap,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    max_block_width_ratio=max_block_width_ratio,
                    canonical_captions=canonical_captions,
                )
            ),
            None,
        )
        if block is None:
            blocks.append([line])
        else:
            block.append(line)
            block.sort(key=lambda item: (item.bbox.y, item.bbox.x))
    merged = [merge_multiline_block(block) for block in blocks]
    if row_proposals is not None:
        row_proposals.extend((proposal, tuple(rows)) for proposal, rows in zip(merged, blocks))
    return merged


def belongs_to_multiline_block(
    line: Detection,
    block: list[Detection],
    *,
    block_vertical_gap_factor: float,
    min_horizontal_overlap: float,
    frame_width: int,
    frame_height: int,
    max_block_width_ratio: float,
    canonical_captions: bool = False,
) -> bool:
    block_bbox = union_bbox([entry.bbox for entry in block])
    previous_line = max(block, key=lambda entry: entry.bbox.y)
    row_bbox = previous_line.bbox if canonical_captions else block_bbox
    union = union_bbox([block_bbox, line.bbox])
    if union.width > frame_width * max_block_width_ratio:
        return False
    if canonical_captions:
        if _incompatible_multiline_writing_axes(previous_line, line):
            return False
        if any(d.confidence < .9 and d.bbox.height > d.bbox.width * 1.2
               and 1 <= len(cjk_content_text(d.text)) <= 4 for d in (previous_line, line)):
            return False
        oriented = oriented_multiline_continuation(previous_line, line, frame_height=frame_height)
        if oriented is not None:
            return oriented
    row_height = float(np.median([entry.bbox.height for entry in block])) if canonical_captions else block_bbox.height
    min_height = max(1, min(line.bbox.height, row_height))
    max_height = max(line.bbox.height, row_height)
    if max_height / min_height > 1.65:
        return False
    block_bottom = block_bbox.y + block_bbox.height
    vertical_gap = line.bbox.y - block_bottom
    if vertical_gap < 0:
        # Wrapped rows can touch or overlap slightly because Paddle expands
        # the polygons. Alternate boxes for the same row overlap much more and
        # have nearly the same vertical center, so keep those separate here.
        block_center_y = row_bbox.y + row_bbox.height / 2
        line_center_y = line.bbox.y + line.bbox.height / 2
        vertical_overlap = -vertical_gap
        center_separation = line_center_y - block_center_y
        if (
            vertical_overlap > min_height * 0.35
            or center_separation < min_height * 0.65
        ):
            return False
        vertical_gap = 0

    crosses_top_region_boundary = (
        block_bbox.y < frame_height * 0.14 <= line.bbox.y
    )
    if (
        crosses_top_region_boundary
        and not is_strong_centered_multiline_continuation(
            line,
            block,
            frame_height=frame_height,
        )
    ):
        return False

    allowed_gap = min(
        max(4.0, min_height * block_vertical_gap_factor),
        max_height * 0.65,
    )
    if vertical_gap > allowed_gap:
        return False

    line_cjk_count = len(CJK_RE.findall(normalize_text(line.text)))
    block_cjk_count = len(
        CJK_RE.findall(normalize_text("".join(entry.text for entry in block)))
    )
    width_ratio = max(line.bbox.width, block_bbox.width) / max(
        1,
        min(line.bbox.width, block_bbox.width),
    )
    # Separate nearby character labels, and never attach a compact name label
    # to a much wider dialogue block belonging to somebody else.
    compact_pair_is_lower = (
        line.bbox.y >= frame_height * 0.50
        and block_bbox.y >= frame_height * 0.50
    )
    name_role_pair = canonical_captions and is_name_role_pair(previous_line, line)
    stacked_label = canonical_captions and is_tight_stacked_label(previous_line, line)
    if line_cjk_count <= 4 and block_cjk_count <= 4 and compact_pair_is_lower and not (name_role_pair or stacked_label):
        return False
    compact_line_is_lower = (
        (line_cjk_count <= 4 and line.bbox.y >= frame_height * 0.55)
        or (block_cjk_count <= 4 and block_bbox.y >= frame_height * 0.55)
    )
    centered_tail = canonical_captions and is_centered_caption_tail(previous_line, line)
    if compact_line_is_lower and width_ratio >= 1.8 and not name_role_pair and not centered_tail:
        return False

    overlap = horizontal_overlap_ratio(line.bbox, block_bbox)
    center_delta = abs(
        (line.bbox.x + line.bbox.width / 2)
        - (block_bbox.x + block_bbox.width / 2),
    )
    center_tolerance = max(line.bbox.width, block_bbox.width) * 0.32
    return overlap >= max(0.42, min_horizontal_overlap) and center_delta <= center_tolerance


def is_centered_caption_tail(upper: Detection, lower: Detection) -> bool:
    """A short final row can be much narrower than its tightly wrapped caption."""
    upper_count, lower_count = len(cjk_content_text(upper.text)), len(cjk_content_text(lower.text))
    a, b = upper.bbox, lower.bbox
    if not (upper_count >= 6 and 2 <= lower_count <= 4 and min(upper.confidence, lower.confidence) >= 0.85):
        return False
    if re.search(r"[()\uff08\uff09]", lower.text):
        return False
    glyph_ratio = (a.width / upper_count) / max(1, b.width / lower_count)
    return (
        0.8 <= a.height / max(1, b.height) <= 1.25
        and 0.7 <= glyph_ratio <= 1.4
        and abs(bbox_center(a)[0] - bbox_center(b)[0]) <= max(8, b.width * 0.15)
        and -min(a.height, b.height) * 0.25 <= b.y - (a.y + a.height) <= min(a.height, b.height) * 0.25
    )


def is_tight_stacked_label(upper: Detection, lower: Detection) -> bool:
    a, b = upper.bbox, lower.bbox
    return (
        2 <= len(cjk_content_text(upper.text)) <= 4
        and 2 <= len(cjk_content_text(lower.text)) <= 4
        and min(upper.confidence, lower.confidence) >= 0.90
        and not re.search(r"[()\uff08\uff09\u300a\u300b]", upper.text + lower.text)
        and max(a.width, b.width) <= min(a.width, b.width) * 1.15
        and max(a.height, b.height) <= min(a.height, b.height) * 1.20
        and abs(bbox_center(a)[0] - bbox_center(b)[0]) <= min(a.width, b.width) * 0.08
        and -min(a.height, b.height) * 0.15 <= b.y - a.y - a.height <= min(a.height, b.height) * 0.15
    )


def is_name_role_pair(name: Detection, role: Detection) -> bool:
    text = role.text.strip()
    bracketed = bool(re.fullmatch(r"[\uff08(][^\uff08\uff09()\n]{1,8}[\uff09)]", text))
    name_length = len(cjk_content_text(name.text))
    role_length = len(cjk_content_text(role.text))
    a, b = name.bbox, role.bbox
    return (
        bracketed and 1 <= name_length <= 6 and 1 <= role_length <= 6
        and "\n" not in name.text and name.confidence >= 0.90 and role.confidence >= 0.75
        and abs(bbox_center(a)[0] - bbox_center(b)[0]) <= min(a.width, b.width) * 0.25
        and -min(a.height, b.height) * 0.25 <= b.y - (a.y + a.height) <= min(a.height, b.height) * 0.65
        and max(a.width, b.width) <= min(a.width, b.width) * 2.2
    )


def normalize_contextual_role_brackets(detections: list[Detection]) -> list[Detection]:
    result = []
    for role in detections:
        text = role.text.strip()
        corrected_text = None
        if re.fullmatch(r"[\u300a\u3008<][^\n()\uff08\uff09]{1,8}[\uff09)]", text):
            corrected_text = "\uff08" + text[1:-1] + "\uff09"
        elif re.fullmatch(r"[\u3400-\u9fff]{1,6}[\uff09)]", text):
            corrected_text = "\uff08" + text[:-1] + "\uff09"
        elif re.fullmatch(r"[\uff08(][\u3400-\u9fff]{1,6}", text):
            corrected_text = "\uff08" + text[1:] + "\uff09"
        if corrected_text is not None:
            corrected = replace(role, text=corrected_text)
            if any(is_name_role_pair(name, corrected) for name in detections if name is not role):
                role = corrected
        result.append(role)
    return result


def repair_contextual_name_role_rows(
    detections: list[Detection], *, max_witness_gap_frames: int,
) -> list[Detection]:
    """Repair lost role punctuation using nearby complete labels, never missing rows."""
    witnesses: dict[tuple[int, str, str], list[Detection]] = {}
    frames: dict[tuple[int, int], list[Detection]] = {}
    for item in detections:
        frames.setdefault((item.shot_index, item.frame), []).append(item)
        rows = item.text.splitlines()
        if (len(rows) == 2 and item.confidence >= .90 and item.source != "reuse"
                and re.fullmatch(r"[\uff08(][\u3400-\u9fff]{1,6}[\uff09)]", rows[1].strip())):
            key = (item.shot_index, normalize_text(rows[0]), cjk_content_text(rows[1]))
            witnesses.setdefault(key, []).append(item)
    index = {}
    for key, items in witnesses.items():
        items.sort(key=lambda d: d.frame)
        index[key] = ([d.frame for d in items], items)
    result = []
    for (shot, frame), items in frames.items():
        used: set[int] = set()
        for ri, role in enumerate(items):
            if ri in used or not re.fullmatch(r"[\u3400-\u9fff]{1,6}", role.text.strip()):
                continue
            corrected = replace(role, text="\uff08" + role.text.strip() + "\uff09")
            parents = [p for p in items if len(p.text.splitlines()) == 2
                       and p.confidence >= .90
                       and re.fullmatch(r"[\uff08(][\u3400-\u9fff]{1,6}[\uff09)]",p.text.splitlines()[1].strip())
                       and cjk_content_text(p.text.splitlines()[1]) == cjk_content_text(role.text)
                       and .25 <= role.bbox.height / max(1,p.bbox.height) <= .70
                       and bbox_center(role.bbox)[1] > bbox_center(p.bbox)[1]
                       and bbox_intersection_coverage_of_smaller(role.bbox,p.bbox) >= .90]
            if len(parents) == 1:
                used.add(ri)
                continue
            candidates = []
            for ni, name in enumerate(items):
                if ni == ri or ni in used or not is_name_role_pair(name, corrected):
                    continue
                key = (shot, normalize_text(name.text), cjk_content_text(role.text))
                times, evidence = index.get(key, ([], []))
                nearby = evidence[bisect_left(times, frame-max_witness_gap_frames):
                                  bisect_right(times, frame+max_witness_gap_frames)]
                union = union_pixel_bboxes([name.bbox, role.bbox])
                if any(pixel_center_distance(union, w.bbox) <= max(12, union.height * .35)
                       and .65 <= union.width / max(1, w.bbox.width) <= 1.5
                       and .65 <= union.height / max(1, w.bbox.height) <= 1.5 for w in nearby):
                    candidates.append((ni, name, union))
            # Two plausible names are ambiguous; keep the original rows.
            if len(candidates) != 1:
                continue
            ni, name, union = candidates[0]
            used.update((ri, ni))
            result.append(Detection(name.text + "\n" + corrected.text, union,
                                    min(name.confidence, role.confidence), frame, shot,
                                    "reuse" if name.source == role.source == "reuse" else "ocr"))
        result.extend(item for i, item in enumerate(items) if i not in used)
    return sorted(result, key=lambda d: (d.frame, d.bbox.y, d.bbox.x))


def row_orientation(detection: Detection) -> tuple[np.ndarray, float, float, float] | None:
    if len(detection.polygon) != 4:
        return None
    points = np.asarray(detection.polygon, dtype=float)
    edge = (points[1] - points[0] + points[2] - points[3]) / 2
    angle = math.atan2(edge[1], edge[0])
    angle = (angle + math.pi / 2) % math.pi - math.pi / 2
    tangent = np.array([math.cos(angle), math.sin(angle)])
    normal = np.array([-tangent[1], tangent[0]])
    width = float(np.ptp(points @ tangent))
    height = float(np.ptp(points @ normal))
    if min(width, height) <= 1:
        return None
    return np.mean(points, axis=0), angle, width, height




def _incompatible_multiline_writing_axes(first: Detection, second: Detection) -> bool:
    def glyph_geometry(row: Detection) -> tuple[int, float, float, float] | None:
        text = row.text.strip()
        if not re.fullmatch(r"[\u3400-\u9fff]{2,}", text) or len(row.polygon) != 4:
            return None
        points = np.asarray(row.polygon, dtype=float)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            return None
        edges = np.roll(points, -1, axis=0) - points
        following = np.roll(edges, -1, axis=0)
        turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
        if not (np.all(turns > 0) or np.all(turns < 0)):
            return None
        geometry = row_orientation(row)
        if geometry is None:
            return None
        _, angle, width, height = geometry
        return len(text), angle, width, height

    a, b = glyph_geometry(first), glyph_geometry(second)
    if a is None or b is None:
        return False
    angle_gap = abs((a[1] - b[1] + math.pi / 2) % math.pi - math.pi / 2)
    if angle_gap > math.radians(8):
        return False

    # The quad's top edge can be horizontal for a vertical Han column.
    # Compare glyph advance along each local axis at a comparable glyph scale.
    for (row_n, _, row_w, row_h), (column_n, _, column_w, column_h) in ((a, b), (b, a)):
        if not (row_n >= 4 and .60 <= row_w / (row_n * row_h) <= 1.40
                and column_h >= 1.25 * row_h and column_w / column_h <= .60
                and .70 <= column_h / (column_n * column_w) <= 1.35):
            continue
        if column_n <= 4 and .60 <= column_w / row_h <= 1.35:
            return True
        # At different glyph scales the quad axes still give a reliable
        # distinction when both rows have clear opposing elongation.
        if column_w < .60 * row_h and row_w >= 3 * row_h and column_h >= 3 * column_w:
            return True
    return False


def oriented_multiline_continuation(upper: Detection, lower: Detection, *, frame_height: int) -> bool | None:
    """Compare rows in their local text axes, not overlapping upright envelopes."""
    a, b = row_orientation(upper), row_orientation(lower)
    if a is None or b is None:
        return None
    ca, aa, wa, ha = a
    cb, ab, wb, hb = b
    if max(abs(aa), abs(ab)) < math.radians(3):
        return None
    if max(abs(aa), abs(ab)) > math.radians(35) or abs(aa - ab) > math.radians(8):
        return False
    angle = (aa + ab) / 2
    along = abs(float((cb - ca) @ np.array([math.cos(angle), math.sin(angle)])))
    down = float((cb - ca) @ np.array([-math.sin(angle), math.cos(angle)]))
    if max(ha, hb) > min(ha, hb) * 1.65:
        return False
    if not min(ha, hb) * 0.65 <= down <= (ha + hb) / 2 + min(ha, hb) * 0.65:
        return False
    if along > min(wa, wb) * 0.30:
        return False
    count_a, count_b = len(cjk_content_text(upper.text)), len(cjk_content_text(lower.text))
    bracketed_role = bool(re.fullmatch(r"[\uff08(][^\uff08\uff09()\n]{1,8}[\uff09)]", lower.text.strip()))
    if count_a <= 4 and count_b <= 4 and min(upper.bbox.y, lower.bbox.y) >= frame_height * 0.5:
        return (bracketed_role and upper.confidence >= 0.90 and lower.confidence >= 0.75
                and max(wa, wb) <= min(wa, wb) * 2.2)
    return max(wa, wb) <= min(wa, wb) * 2.5


def is_strong_centered_multiline_continuation(
    line: Detection,
    block: list[Detection],
    *,
    frame_height: int,
) -> bool:
    """Allow a real wrapped caption to cross the top-region guard boundary."""
    if not block:
        return False

    previous_line = max(block, key=lambda entry: entry.bbox.y)
    previous_bbox = previous_line.bbox
    if (
        previous_bbox.y >= frame_height * 0.32
        or line.bbox.y >= frame_height * 0.32
    ):
        return False

    previous_cjk_count = len(CJK_RE.findall(normalize_text(previous_line.text)))
    line_cjk_count = len(CJK_RE.findall(normalize_text(line.text)))
    if previous_cjk_count < 4 or line_cjk_count < 4:
        return False

    min_height = max(1, min(previous_bbox.height, line.bbox.height))
    height_ratio = max(previous_bbox.height, line.bbox.height) / min_height
    if height_ratio > 1.5:
        return False

    previous_center_y = previous_bbox.y + previous_bbox.height / 2
    line_center_y = line.bbox.y + line.bbox.height / 2
    center_y_delta = line_center_y - previous_center_y
    if not min_height * 0.55 <= center_y_delta <= min_height * 1.45:
        return False

    overlap = horizontal_overlap_ratio(previous_bbox, line.bbox)
    previous_center_x = previous_bbox.x + previous_bbox.width / 2
    line_center_x = line.bbox.x + line.bbox.width / 2
    center_x_delta = abs(previous_center_x - line_center_x)
    center_x_tolerance = max(previous_bbox.width, line.bbox.width) * 0.18
    return overlap >= 0.72 and center_x_delta <= center_x_tolerance


def merge_multiline_block(block: list[Detection]) -> Detection:
    if len(block) == 1:
        return block[0]
    sorted_block = sorted(block, key=lambda item: (item.bbox.y, item.bbox.x))
    return Detection(
        text="\n".join(entry.text.strip() for entry in sorted_block),
        bbox=union_bbox([entry.bbox for entry in sorted_block]),
        confidence=sum(entry.confidence for entry in sorted_block) / len(sorted_block),
        frame=sorted_block[0].frame,
        shot_index=sorted_block[0].shot_index,
    )


def belongs_to_line(
    detection: Detection,
    line: list[Detection],
    *,
    line_gap_factor: float,
    max_line_gap_height_ratio: float,
    frame_width: int,
    frame_height: int,
    max_line_width_ratio: float,
    canonical_captions: bool = False,
) -> bool:
    line_bbox = union_bbox([entry.bbox for entry in line])
    candidate_bbox = union_bbox([line_bbox, detection.bbox])
    exceeds_normal_width = candidate_bbox.width > frame_width * max_line_width_ratio
    if (
        exceeds_normal_width
        and not is_wide_top_banner_line_continuation(
            detection,
            line_bbox,
            candidate_bbox,
            frame_width=frame_width,
            frame_height=frame_height,
        )
    ):
        return False
    center_y = detection.bbox.y + detection.bbox.height / 2
    line_center_y = line_bbox.y + line_bbox.height / 2
    max_height = max(detection.bbox.height, line_bbox.height)
    if vertical_overlap_ratio(detection.bbox, line_bbox) < 0.6:
        return False
    min_height = max(1, min(detection.bbox.height, line_bbox.height))
    height_ratio = max(detection.bbox.height, line_bbox.height) / min_height
    if height_ratio > 1.5:
        return False
    if abs(center_y - line_center_y) > max_height * 0.6:
        return False

    # Compact labels beside different characters may touch or overlap after
    # Paddle expands their polygons. Do not concatenate them into one name.
    compact_character_labels = (
        detection.bbox.y >= frame_height * 0.50
        and line_bbox.y >= frame_height * 0.50
        and len(CJK_RE.findall(normalize_text(detection.text))) <= 4
        and all(
            len(CJK_RE.findall(normalize_text(entry.text))) <= 4
            for entry in line
        )
        and detection.bbox.width <= frame_width * 0.26
        and line_bbox.width <= frame_width * 0.26
    )
    repeated_continuation = canonical_captions and adjacent_repeated_run(line, detection)
    if compact_character_labels and not repeated_continuation:
        return False

    right_edge = max(entry.bbox.x + entry.bbox.width for entry in line)
    gap = detection.bbox.x - right_edge
    if gap < 0:
        overlap_pixels = -gap
        current_text = merge_line_text(line)
        if (canonical_captions and re.search(r"[,\uff0c:\uff1a?\uff1f!\uff01]$", current_text.strip())
                and len(cjk_content_text(detection.text)) >= 4
                and min(detection.confidence, *(item.confidence for item in line)) >= .90
                and abs(center_y - line_center_y) <= min_height * .20
                and overlap_pixels <= min_height * .65):
            return True
        overlap_characters = longest_suffix_prefix_overlap(
            current_text,
            detection.text,
        )
        if (
            overlap_characters >= 1
            and overlap_pixels
            <= min(detection.bbox.width, line_bbox.width) * 0.72
        ):
            return True
        if overlap_pixels > min(detection.bbox.width, line_bbox.width) * 0.12:
            return False
        return True

    char_width = max(1.0, estimate_character_width(detection), *(estimate_character_width(e) for e in line))
    allowed_gap = min(
        max(6.0, char_width * line_gap_factor),
        min_height * max_line_gap_height_ratio,
    )
    if canonical_captions:
        left_count = len(cjk_content_text(merge_line_text(line)))
        right_count = len(cjk_content_text(detection.text))
        if (
            left_count >= 5 and right_count >= 2
            and candidate_bbox.width >= frame_width * 0.45
            and max(line_bbox.y, detection.bbox.y) < frame_height * 0.20
            and abs(center_y - line_center_y) <= min_height * 0.20
            and min(detection.confidence, *(item.confidence for item in line)) >= 0.85
            and 0.7 <= (line_bbox.width / left_count) / (detection.bbox.width / right_count) <= 1.4
        ):
            # Quotation marks and spaces can leave nearly a glyph-width gap
            # inside a single wide heading.
            allowed_gap = max(allowed_gap, min(char_width * 1.2, min_height * 0.9))
    return gap <= allowed_gap


def is_wide_top_banner_line_continuation(
    detection: Detection,
    line_bbox: PixelBBox,
    candidate_bbox: PixelBBox,
    *,
    frame_width: int,
    frame_height: int,
) -> bool:
    """Permit tightly adjacent pieces of one wide caption near the frame top."""
    if candidate_bbox.width > frame_width * 0.96:
        return False
    if (
        detection.bbox.y >= frame_height * 0.25
        or line_bbox.y >= frame_height * 0.25
    ):
        return False
    if vertical_overlap_ratio(detection.bbox, line_bbox) < 0.72:
        return False

    min_height = max(1, min(detection.bbox.height, line_bbox.height))
    height_ratio = max(detection.bbox.height, line_bbox.height) / min_height
    return height_ratio <= 1.6


def adjacent_repeated_run(line: list[Detection], candidate: Detection, *, max_gap_factor: float = 0.12) -> bool:
    token = repeated_cjk_run(candidate.text)
    if not token or not line or any(repeated_cjk_run(item.text) != token for item in line):
        return False
    previous = max(line, key=lambda item: item.bbox.x + item.bbox.width)
    a, b = previous.bbox, candidate.bbox
    pitch = min(estimate_character_width(previous), estimate_character_width(candidate))
    gap = b.x - (a.x + a.width)
    return (
        min(candidate.confidence, *(item.confidence for item in line)) >= 0.85
        and -0.45 * pitch <= gap <= max_gap_factor * min(a.height, b.height)
        and abs(bbox_center(a)[1] - bbox_center(b)[1]) <= 0.20 * max(a.height, b.height)
        and 0.55 <= estimate_character_width(previous) / max(1, estimate_character_width(candidate)) <= 1.8
    )


def merge_line(line: list[Detection], *, preserve_repeated_runs: bool = False) -> Detection:
    if len(line) == 1:
        return line[0]
    bbox = union_bbox([entry.bbox for entry in line])
    return Detection(
        text=merge_line_text(line, preserve_repeated_runs=preserve_repeated_runs),
        bbox=bbox,
        confidence=sum(entry.confidence for entry in line) / len(line),
        frame=line[0].frame,
        shot_index=line[0].shot_index,
    )


def merge_line_text(line: list[Detection], *, preserve_repeated_runs: bool = False) -> str:
    merged = ""
    previous: list[Detection] = []
    for entry in sorted(line, key=lambda item: item.bbox.x):
        if preserve_repeated_runs and adjacent_repeated_run(previous, entry, max_gap_factor=0.8):
            merged += entry.text.strip()
        else:
            merged = join_text_with_overlap(merged, entry.text.strip())
        previous.append(entry)
    return merged


def join_text_with_overlap(left: str, right: str) -> str:
    if not left:
        return right
    if not right:
        return left
    overlap = longest_suffix_prefix_overlap(left, right)
    return left + right[overlap:]


def longest_suffix_prefix_overlap(left: str, right: str) -> int:
    max_overlap = min(len(left), len(right))
    for size in range(max_overlap, 0, -1):
        if normalize_text(left[-size:]) == normalize_text(right[:size]):
            return size
    return 0


def estimate_character_width(detection: Detection) -> float:
    return detection.bbox.width / max(1, len(normalize_text(detection.text)))


def region_contrast(frame: np.ndarray, bbox: PixelBBox) -> float:
    left = max(0, bbox.x)
    top = max(0, bbox.y)
    right = min(frame.shape[1], bbox.x + bbox.width)
    bottom = min(frame.shape[0], bbox.y + bbox.height)
    if right <= left or bottom <= top:
        return 0.0
    crop = frame[top:bottom, left:right]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    low, high = np.percentile(gray, [10, 90])
    return float(high - low)


def complete_detection_dominates(complete: Detection, partial: Detection) -> bool:
    """Prefer a credible complete row over a contained crop, not a wide composite."""
    if complete.frame != partial.frame or complete.shot_index != partial.shot_index:
        return False
    if "\n" in complete.text:
        return multiline_contains_row(complete, partial)
    a, b = (normalize_text(item.text).strip("\u300a\u300b\u3008\u3009") for item in (complete, partial))
    interior_omission = (
        2 <= len(b) <= 3 and len(a) == len(b) + 1
        and a[0] == b[0] and a[-1] == b[-1]
        and any(a[:index] + a[index + 1:] == b for index in range(1, len(a) - 1))
        and bbox_iou(complete.bbox, partial.bbox) >= 0.85
    )
    covered_glyph = len(b) == 1 and len(a) >= 4 and bbox_intersection_coverage_of_smaller(complete.bbox, partial.bbox) >= 0.95
    if not b or a == b or (b not in a and not interior_omission and not covered_glyph) or "\n" in complete.text:
        return False
    if complete.confidence < 0.85 or complete.confidence + 0.12 < partial.confidence:
        return False
    ca, cb = complete.bbox, partial.bbox
    if max(ca.height, cb.height) > min(ca.height, cb.height) * 1.8:
        return False
    if abs(bbox_center(ca)[1] - bbox_center(cb)[1]) > min(ca.height, cb.height) * 0.30:
        return False
    if bbox_intersection_coverage_of_smaller(ca, cb) < 0.80:
        # ROI crops can inflate a glyph box beyond a correctly detected row.
        # Only literal substrings get this tolerance, never fuzzy/unknown glyphs.
        margin = round_int(min(ca.height, cb.height) * .30)
        expanded = PixelBBox(ca.x - margin, ca.y - margin,
                             ca.width + 2 * margin, ca.height + 2 * margin)
        if (b not in a or complete.confidence < .90
                or cb.width >= ca.width
                or bbox_intersection_coverage_of_smaller(expanded, cb) < .90):
            return False
    # Similar character pitch rejects a long box spanning independent labels.
    pitch_a, pitch_b = ca.width / max(1, len(a)), cb.width / max(1, len(b))
    if covered_glyph:
        return cb.width <= pitch_a * 1.4
    return 0.55 <= pitch_a / max(1, pitch_b) <= 1.65


def multiline_contains_row(parent: Detection, child: Detection) -> bool:
    rows = parent.text.splitlines()
    if len(rows) < 2 or "\n" in child.text or parent.confidence < 0.85:
        return False
    row_height = parent.bbox.height / len(rows)
    if not 0.65 <= child.bbox.height / max(1, row_height) <= 1.45:
        return False
    if bbox_intersection_coverage_of_smaller(parent.bbox, child.bbox) < 0.85:
        return False
    return any(
        normalize_text(row) == normalize_text(child.text)
        and abs(bbox_center(child.bbox)[1] - (parent.bbox.y + row_height * (i + 0.5))) <= row_height * 0.40
        for i, row in enumerate(rows)
    )


def repeated_cjk_run(text: str) -> str:
    compact = normalize_text(text)
    return compact[0] if compact and len(set(compact)) == 1 and contains_cjk(compact) else ""


def repeated_caption_contains(parent: Detection, child: Detection) -> bool:
    token = repeated_cjk_run(parent.text)
    parent_count, child_count = len(normalize_text(parent.text)), len(normalize_text(child.text))
    if not token or repeated_cjk_run(child.text) != token or parent_count <= child_count or parent.confidence < 0.85:
        return False
    a, b = parent.bbox, child.bbox
    return (
        bbox_intersection_coverage_of_smaller(a, b) >= 0.68
        and parent.confidence >= child.confidence - 0.03
        and abs(bbox_center(a)[1] - bbox_center(b)[1]) <= max(a.height, b.height) * 0.25
        and max(a.height, b.height) / max(1, min(a.height, b.height)) <= 1.4
        and 0.55 <= (a.width / parent_count) / max(1, b.width / child_count) <= 1.65
    )


def dedupe_detections(detections: list[Detection], *, prefer_complete: bool = False) -> list[Detection]:
    if prefer_complete:
        detections = [
            item for item in detections
            if not any(complete_detection_dominates(other, item) or repeated_caption_contains(other, item)
                       for other in detections if other is not item)
        ]
    kept: list[Detection] = []
    for detection in sorted(
        detections,
        key=lambda item: (
            -item.confidence,
            item.bbox.width * item.bbox.height,
            item.bbox.y,
            item.bbox.x,
        ),
    ):
        duplicate = next((existing for existing in kept if detections_are_duplicates(existing, detection)), None)
        if duplicate is None:
            kept.append(detection)
    return sorted(kept, key=lambda item: (item.bbox.y, item.bbox.x))


def suppress_contextual_tiny_ui_detections(
    detections: list[Detection],
    *,
    frame_width: int,
    frame_height: int,
    max_height_ratio: float,
    active_rect: PixelBBox | None = None,
) -> list[Detection]:
    """Drop tiny UI clusters while retaining compact labels attached to characters."""
    if max_height_ratio <= 0 or not detections:
        return detections

    max_tiny_height = max(12.0, frame_height * max_height_ratio)
    candidates = [
        detection
        for detection in detections
        if detection.bbox.height <= max_tiny_height
    ]
    if not candidates:
        return detections

    kept: list[Detection] = []
    for detection in detections:
        contextual_role = active_rect is not None and any(
            name is not detection and is_name_role_pair(name, detection) for name in detections
        )
        if detection not in candidates or contextual_role or (active_rect is not None and is_readable_story_label(detection, active_rect)) or is_likely_story_character_label(
            detection,
            frame_width=frame_width,
            frame_height=frame_height,
        ) or is_likely_centered_caption(
            detection, frame_width=frame_width, frame_height=frame_height,
        ):
            kept.append(detection)
            continue

        nearby = [
            candidate
            for candidate in candidates
            if tiny_ui_candidates_share_cluster(
                detection,
                candidate,
                frame_width=frame_width,
                frame_height=frame_height,
            )
        ]
        cluster_bbox = union_bbox([candidate.bbox for candidate in nearby])
        cluster_near_edge = (
            cluster_bbox.x >= frame_width * 0.68
            or cluster_bbox.x + cluster_bbox.width >= frame_width * 0.96
        )
        compact_cluster = (
            cluster_bbox.width <= frame_width * 0.38
            and cluster_bbox.height <= frame_height * 0.55
        )
        extremely_tiny = detection.bbox.height <= max(10.0, frame_height * 0.035)
        edge_ui_cluster = len(nearby) >= 2 and cluster_near_edge and compact_cluster
        dense_ui_cluster = len(nearby) >= 3 and compact_cluster
        long_edge_promo = (
            len(CJK_RE.findall(normalize_text(detection.text))) >= 5
            and detection.bbox.x >= frame_width * 0.75
        )
        if extremely_tiny or edge_ui_cluster or dense_ui_cluster or long_edge_promo:
            continue
        kept.append(detection)
    return kept


def source_active_image_rect(frame: np.ndarray) -> PixelBBox:
    rect = active_image_rect(make_scene_preview(frame))
    height, width = frame.shape[:2]
    return PixelBBox(
        round_int(rect.x * width / 96), round_int(rect.y * height / 54),
        round_int(rect.width * width / 96), round_int(rect.height * height / 54),
    )


def is_readable_story_label(detection: Detection, active_rect: PixelBBox) -> bool:
    box = detection.bbox
    count = len(cjk_content_text(detection.text))
    return (
        1 <= count <= 6 and detection.confidence >= 0.85
        and not is_watermark_handle(detection.text)
        and box.height >= max(18, active_rect.height * 0.038)
        and box.width <= active_rect.width * 0.30
        and box.y >= active_rect.y + active_rect.height * 0.25
        and box.y + box.height <= active_rect.y + active_rect.height + 4
        and box.x >= active_rect.x + active_rect.width * 0.04
        and box.x + box.width <= active_rect.x + active_rect.width * 0.94
    )


def is_likely_centered_caption(
    detection: Detection,
    *,
    frame_width: int,
    frame_height: int,
) -> bool:
    center_x, _ = bbox_center(detection.bbox)
    return (
        len(cjk_content_text(detection.text)) >= 3
        and not is_watermark_handle(detection.text)
        and detection.confidence >= 0.85
        and frame_width * 0.15 <= center_x <= frame_width * 0.85
        and detection.bbox.height >= max(14, frame_height * 0.025)
        and detection.bbox.width >= detection.bbox.height * 2.0
    )


def sanitize_oversized_short_label_box(
    detection: Detection,
    *,
    frame_width: int,
    frame_height: int,
) -> Detection:
    """Trim tall ROI boxes that swallow the character together with its label."""
    cjk_count = len(CJK_RE.findall(normalize_text(detection.text)))
    oversized = (
        1 <= cjk_count <= 3
        and detection.bbox.y >= frame_height * 0.50
        and detection.bbox.height >= frame_height * 0.145
        and detection.bbox.width <= frame_width * 0.20
        and detection.bbox.height >= detection.bbox.width * 1.25
    )
    if not oversized:
        return detection

    target_height = max(1, round_int(frame_height * 0.12))
    target_width = max(
        1,
        min(detection.bbox.width, round_int(target_height * 0.86)),
    )
    center_x = detection.bbox.x + detection.bbox.width / 2
    trimmed = clamp_pixel_bbox(
        PixelBBox(
            x=round_int(center_x - target_width / 2),
            y=detection.bbox.y + detection.bbox.height - target_height,
            width=target_width,
            height=target_height,
        ),
        frame_width,
        frame_height,
    )
    return Detection(
        text=detection.text,
        bbox=trimmed,
        confidence=detection.confidence,
        frame=detection.frame,
        shot_index=detection.shot_index,
    )


def sanitize_wide_single_character_labels(
    detections: list[Detection],
    *,
    frame_width: int,
    frame_height: int,
) -> list[Detection]:
    """Crop a one-character label away from a neighboring actor label."""
    sanitized: list[Detection] = []
    for detection in detections:
        cjk_count = len(CJK_RE.findall(normalize_text(detection.text)))
        wide_single = (
            cjk_count == 1
            and detection.bbox.y >= frame_height * 0.50
            and detection.bbox.width >= detection.bbox.height * 1.45
            and detection.bbox.width <= frame_width * 0.24
        )
        if not wide_single:
            sanitized.append(detection)
            continue

        same_row_neighbors = [
            other
            for other in detections
            if other is not detection
            and 1 <= len(CJK_RE.findall(normalize_text(other.text))) <= 4
            and vertical_overlap_ratio(detection.bbox, other.bbox) >= 0.60
            and pixel_center_distance(detection.bbox, other.bbox)
            <= frame_width * 0.18
        ]
        if not same_row_neighbors:
            sanitized.append(detection)
            continue

        target_width = max(1, min(
            detection.bbox.width,
            round_int(detection.bbox.height * 0.92),
        ))
        center_x = detection.bbox.x + detection.bbox.width / 2
        has_left_neighbor = any(
            other.bbox.x + other.bbox.width / 2 < center_x
            for other in same_row_neighbors
        )
        has_right_neighbor = any(
            other.bbox.x + other.bbox.width / 2 > center_x
            for other in same_row_neighbors
        )
        if has_left_neighbor and not has_right_neighbor:
            target_x = detection.bbox.x + detection.bbox.width - target_width
        elif has_right_neighbor and not has_left_neighbor:
            target_x = detection.bbox.x
        else:
            target_x = round_int(center_x - target_width / 2)
        bbox = clamp_pixel_bbox(
            PixelBBox(
                x=target_x,
                y=detection.bbox.y,
                width=target_width,
                height=detection.bbox.height,
            ),
            frame_width,
            frame_height,
        )
        sanitized.append(
            Detection(
                text=detection.text,
                bbox=bbox,
                confidence=detection.confidence,
                frame=detection.frame,
                shot_index=detection.shot_index,
            ),
        )
    return sanitized


def is_likely_story_character_label(
    detection: Detection,
    *,
    frame_width: int,
    frame_height: int,
) -> bool:
    cjk_count = len(CJK_RE.findall(normalize_text(detection.text)))
    return (
        1 <= cjk_count <= 4
        and detection.bbox.y >= frame_height * 0.50
        and detection.bbox.height >= frame_height * 0.052
        and detection.bbox.width <= frame_width * 0.26
    )


def tiny_ui_candidates_share_cluster(
    a: Detection,
    b: Detection,
    *,
    frame_width: int,
    frame_height: int,
) -> bool:
    if a is b:
        return True
    union = union_bbox([a.bbox, b.bbox])
    return (
        union.width <= frame_width * 0.32
        and union.height <= frame_height * 0.42
        and (
            horizontal_overlap_ratio(a.bbox, b.bbox) >= 0.18
            or pixel_center_distance(a.bbox, b.bbox)
            <= max(frame_width, frame_height) * 0.24
        )
    )


def detections_are_duplicates(a: Detection, b: Detection) -> bool:
    if a.frame != b.frame or a.shot_index != b.shot_index:
        return False
    coverage = bbox_intersection_coverage_of_smaller(a.bbox, b.bbox)
    iou = bbox_iou(a.bbox, b.bbox)
    similarity = text_similarity(a.text, b.text)
    normalized_a = normalize_text(a.text)
    normalized_b = normalize_text(b.text)
    text_containment = normalized_a in normalized_b or normalized_b in normalized_a
    if text_containment and coverage >= 0.55:
        return True
    if similarity >= 0.6 and (coverage >= 0.55 or iou >= 0.32):
        return True
    max_dimension = max(a.bbox.width, a.bbox.height, b.bbox.width, b.bbox.height)
    compact_same_geometry = (
        len(normalize_text(a.text)) <= 4
        and len(normalize_text(b.text)) <= 4
        and coverage >= 0.78
        and pixel_center_distance(a.bbox, b.bbox) <= max(8.0, max_dimension * 0.14)
    )
    return compact_same_geometry or (
        similarity >= 0.65
        and pixel_center_distance(a.bbox, b.bbox) <= max(8.0, max_dimension * 0.18)
    )


def suppress_composite_label_detections_in_lower_frame(
    detections: list[Detection],
    *,
    frame_width: int,
    frame_height: int,
    composite_label_y_ratio: float,
    max_composite_label_width_ratio: float,
) -> list[Detection]:
    kept: list[Detection] = []
    for detection in detections:
        if not is_likely_composite_lower_label(
            detection,
            frame_width=frame_width,
            frame_height=frame_height,
            composite_label_y_ratio=composite_label_y_ratio,
            max_composite_label_width_ratio=max_composite_label_width_ratio,
        ):
            kept.append(detection)
            continue

        contained_smaller_count = sum(
            1
            for other in detections
            if other is not detection
            and other.bbox.width * other.bbox.height < detection.bbox.width * detection.bbox.height * 0.7
            and bbox_intersection_coverage_of_smaller(detection.bbox, other.bbox) >= 0.55
        )
        if contained_smaller_count >= 1:
            continue

        extremely_wide_short_label = (
            len(normalize_text(detection.text)) <= 4
            and detection.bbox.width >= frame_width * 0.48
            and detection.bbox.height <= frame_height * 0.18
        )
        if extremely_wide_short_label:
            continue

        # If Paddle returns only the merged lower label, keep it but mark it by
        # letting later evidence/status review catch it. Dropping the only
        # detection would create a missing-text hole.
        kept.append(detection)
    return kept


def is_likely_composite_lower_label(
    detection: Detection,
    *,
    frame_width: int,
    frame_height: int,
    composite_label_y_ratio: float,
    max_composite_label_width_ratio: float,
) -> bool:
    normalized = normalize_text(detection.text)
    if "\n" in detection.text:
        return False
    if not contains_cjk(normalized):
        return False
    if len(normalized) < 1 or len(normalized) > 8:
        return False
    if detection.bbox.y < frame_height * composite_label_y_ratio:
        return False
    if detection.bbox.height > frame_height * 0.18:
        return False
    width_ratio = max_composite_label_width_ratio if len(normalized) >= 4 else 0.34
    return detection.bbox.width > frame_width * width_ratio


def merge_detections(
    detections: list[Detection],
    *,
    metadata: VideoMetadata,
    tracking_mode: str = "static",
    canonical_captions: bool = False,
    sample_step_frames: int,
    max_gap_frames: int,
    text_similarity_threshold: float,
    iou_threshold: float,
    exposure_threshold: float,
    slow_motion_split_px: float,
    slow_motion_min_detections: int,
    slow_motion_window: int,
    cover_padding_px: int,
) -> list[SegmentDraft]:
    active: list[SegmentDraft] = []
    completed: list[SegmentDraft] = []
    next_id = 1
    max_frame_gap = max(sample_step_frames, max_gap_frames)
    complete_readings: dict[int, list[Detection]] = {}

    detections_by_frame: dict[int, list[Detection]] = {}
    for detection in sorted(detections, key=lambda item: (item.frame, item.bbox.y, item.bbox.x)):
        detections_by_frame.setdefault(detection.frame, []).append(detection)

    for frame_index, frame_detections in detections_by_frame.items():
        shot_indices = {detection.shot_index for detection in frame_detections}
        still_active: list[SegmentDraft] = []
        for draft in active:
            if (
                draft.shot_index not in shot_indices
                or frame_index - draft.last_frame > max_frame_gap
            ):
                completed.append(draft)
            else:
                still_active.append(draft)
        active = still_active

        matches = assign_frame_detections_one_to_one(
            active=active,
            detections=frame_detections,
            text_similarity_threshold=text_similarity_threshold,
            iou_threshold=iou_threshold,
            protect_short_labels=canonical_captions,
        )
        matched_detection_ids = {id(detection) for _, detection in matches}
        for match, detection in matches:
            exposure = exposure_ratio(detection.bbox, match.cover_bbox)
            split_for_slow_motion = should_split_for_slow_motion(
                match,
                detection,
                split_px=slow_motion_split_px,
                min_detections=slow_motion_min_detections,
                window=slow_motion_window,
            )
            if tracking_mode == "static" and (
                exposure >= exposure_threshold or split_for_slow_motion
            ):
                completed.append(match)
                active.remove(match)
                active.append(
                    new_segment_draft(
                        detection,
                        segment_index=next_id,
                        cover_padding_px=cover_padding_px,
                        metadata=metadata,
                    ),
                )
                next_id += 1
            else:
                if canonical_captions and tracking_mode == "keyframes":
                    if (len(cjk_content_text(detection.text)) >= 5
                            and detection.source in {"ocr", "ocr_recovery"}):
                        complete_readings.setdefault(id(match), []).append(detection)
                match.last_frame = detection.frame
                match.confidence_sum += detection.confidence
                match.detection_count += 1
                match.observed_bboxes.append(detection.bbox)
                match.observations.append(
                    BBoxObservation(
                        frame=detection.frame,
                        bbox=detection.bbox,
                        confidence=detection.confidence,
                        source=detection.source,
                    ),
                )

        for detection in frame_detections:
            if id(detection) in matched_detection_ids:
                continue
            active.append(
                new_segment_draft(
                    detection,
                    segment_index=next_id,
                    cover_padding_px=cover_padding_px,
                    metadata=metadata,
                ),
            )
            if (canonical_captions and tracking_mode == "keyframes"
                    and len(cjk_content_text(detection.text)) >= 5
                    and detection.source in {"ocr", "ocr_recovery"}):
                complete_readings[id(active[-1])] = [detection]
            next_id += 1

    completed.extend(active)
    if canonical_captions and tracking_mode == "keyframes":
        for segment in completed:
            readings = complete_readings.get(id(segment), [])
            initial_text = segment.text
            promote_complete_caption_readings(segment, readings)
            if segment.text == initial_text:
                choose_direct_caption_consensus(segment, readings)
    return sorted(
        extend_segment_last_frames(completed, metadata, sample_step_frames),
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )


def choose_direct_caption_consensus(segment: SegmentDraft, readings: list[Detection]) -> None:
    """Vote inside a track too; reused/template frames are not recognition votes."""
    original = cjk_content_text(segment.text)
    if len(original) < 6 or "\n" in segment.text:
        return
    votes: dict[str, dict[int, Detection]] = {}
    for item in readings:
        content = cjk_content_text(item.text)
        if (item.source not in {"ocr", "ocr_recovery"} or item.confidence < .90
                or "\n" in item.text or len(content) < 6
                or abs(len(content)-len(original)) > 2
                or SequenceMatcher(None,original,content).ratio() < .82):
            continue
        key = "".join(c for c in normalize_text(item.text) if c.isalnum())
        by_frame = votes.setdefault(key,{})
        if item.frame not in by_frame or item.confidence > by_frame[item.frame].confidence:
            by_frame[item.frame] = item
    if not votes:
        return
    winner = max(votes.values(),key=len)
    total = sum(len(items) for items in votes.values())
    if len(winner) >= 3 and len(winner) / total >= .65:
        selected = max(winner.values(),key=lambda d:d.confidence).text
        original_key = "".join(c for c in normalize_text(segment.text) if c.isalnum())
        selected_key = "".join(c for c in normalize_text(selected) if c.isalnum())
        # This vote corrects recognition content, not punctuation. A slightly
        # higher-confidence crop must not delete a bracket from the same words.
        if selected_key != original_key:
            segment.text = selected


def promote_complete_caption_readings(segment: SegmentDraft, readings: list[Detection]) -> None:
    """Do not permanently keep the clipped first reading of a moving caption."""
    if not readings or "\n" in segment.text or len(segment.observations) < 3:
        return
    boxes = [o.bbox for o in segment.observations]
    centers = np.array([bbox_center(b) for b in boxes])
    if float(np.max(np.ptp(centers, axis=0))) < 10:
        return
    width = float(np.median([b.width for b in boxes]))
    height = float(np.median([b.height for b in boxes]))
    original = cjk_content_text(segment.text)
    candidates: dict[str, list[Detection]] = {}
    for item in readings:
        full = cjk_content_text(item.text)
        if (item.source not in {"ocr", "ocr_recovery"} or item.confidence < .94
                or "\n" in item.text or not (full.startswith(original) or full.endswith(original))
                or len(full) <= max(5, len(original))
                or not .7 <= item.bbox.height / max(1,height) <= 1.4
                or item.bbox.width < width * .9
                or not .65 <= (item.bbox.width/len(full)) / max(1,width/len(original)) <= 1.5):
            continue
        candidates.setdefault(item.text, []).append(item)
    supported = [text for text, items in candidates.items() if len({d.frame for d in items}) >= 2]
    if supported:
        segment.text = max(supported, key=lambda t: (len(cjk_content_text(t)),
                                                   sum(d.confidence for d in candidates[t])))


def should_split_for_slow_motion(
    draft: SegmentDraft,
    detection: Detection,
    *,
    split_px: float,
    min_detections: int,
    window: int,
) -> bool:
    """Add stable position samples while ignoring ordinary Paddle bbox jitter."""
    if split_px <= 0:
        return False
    required = max(2, min_detections)
    if draft.detection_count + 1 < required:
        return False

    recent = [*draft.observed_bboxes[-max(1, window - 1) :], detection.bbox]
    if len(recent) < min(required, max(2, window)):
        return False

    center_x = float(np.median([bbox.x + bbox.width / 2 for bbox in recent]))
    center_y = float(np.median([bbox.y + bbox.height / 2 for bbox in recent]))
    anchor_x = draft.anchor_bbox.x + draft.anchor_bbox.width / 2
    anchor_y = draft.anchor_bbox.y + draft.anchor_bbox.height / 2
    robust_drift = math.hypot(center_x - anchor_x, center_y - anchor_y)

    # Scale the threshold slightly for large boxes, while compact moving labels
    # retain the requested denser sampling. The median window prevents single-
    # frame OCR box wobble from producing extra static segments.
    adaptive_threshold = max(
        split_px,
        min(draft.anchor_bbox.width, draft.anchor_bbox.height) * 0.08,
    )
    return robust_drift >= adaptive_threshold


def assign_frame_detections_one_to_one(
    *,
    active: list[SegmentDraft],
    detections: list[Detection],
    text_similarity_threshold: float,
    iou_threshold: float,
    protect_short_labels: bool = False,
) -> list[tuple[SegmentDraft, Detection]]:
    candidates: list[tuple[float, int, int]] = []
    for draft_index, draft in enumerate(active):
        reference_bbox = draft.observed_bboxes[-1] if draft.observed_bboxes else draft.anchor_bbox
        for detection_index, detection in enumerate(detections):
            if draft.shot_index != detection.shot_index:
                continue
            if protect_short_labels and short_label_content_conflicts(draft.text, detection.text):
                continue
            if protect_short_labels and draft.text.count("\n") != detection.text.count("\n"):
                continue
            similarity = text_similarity(draft.text, detection.text)
            if similarity < text_similarity_threshold:
                continue
            iou = bbox_iou(reference_bbox, detection.bbox)
            coverage = bbox_intersection_coverage_of_smaller(reference_bbox, detection.bbox)
            distance = pixel_center_distance(reference_bbox, detection.bbox)
            max_dimension = max(
                reference_bbox.width,
                reference_bbox.height,
                detection.bbox.width,
                detection.bbox.height,
            )
            if (
                iou < iou_threshold
                and coverage < 0.35
                and distance > max(24.0, max_dimension * 1.15)
            ):
                continue
            normalized_distance = distance / max(1.0, max_dimension)
            score = similarity * 2.0 + iou + coverage * 0.45 - normalized_distance * 0.12
            candidates.append((score, draft_index, detection_index))

    matches: list[tuple[SegmentDraft, Detection]] = []
    used_drafts: set[int] = set()
    used_detections: set[int] = set()
    for _, draft_index, detection_index in sorted(candidates, reverse=True):
        if draft_index in used_drafts or detection_index in used_detections:
            continue
        used_drafts.add(draft_index)
        used_detections.add(detection_index)
        matches.append((active[draft_index], detections[detection_index]))
    return matches


def new_segment_draft(
    detection: Detection,
    *,
    segment_index: int,
    cover_padding_px: int,
    metadata: VideoMetadata,
) -> SegmentDraft:
    cover_bbox = pad_bbox(
        detection.bbox,
        cover_padding_px,
        width=metadata.width,
        height=metadata.height,
    )
    return SegmentDraft(
        id=f"ocr_{segment_index:03d}",
        text=detection.text,
        shot_index=detection.shot_index,
        first_frame=detection.frame,
        last_frame=detection.frame,
        anchor_bbox=detection.bbox,
        cover_bbox=cover_bbox,
        confidence_sum=detection.confidence,
        detection_count=1,
        source=detection.source,
        observed_bboxes=[detection.bbox],
        observations=[
            BBoxObservation(
                frame=detection.frame,
                bbox=detection.bbox,
                confidence=detection.confidence,
                source=detection.source,
            ),
        ],
    )


def extend_segment_last_frames(
    segments: list[SegmentDraft],
    metadata: VideoMetadata,
    sample_step_frames: int,
) -> list[SegmentDraft]:
    for segment in segments:
        segment.last_frame = min(
            metadata.frame_count - 1,
            segment.last_frame + max(0, sample_step_frames - 1),
        )
    return segments


def stabilize_segment_geometry(
    segments: list[SegmentDraft],
    *,
    metadata: VideoMetadata,
    cover_padding_px: int,
) -> None:
    """Use robust observed geometry instead of one possibly noisy first OCR box."""
    for segment in segments:
        if not segment.observed_bboxes:
            continue
        bboxes = segment.observed_bboxes
        anchor = PixelBBox(
            x=round_int(float(np.median([bbox.x for bbox in bboxes]))),
            y=round_int(float(np.median([bbox.y for bbox in bboxes]))),
            width=max(1, round_int(float(np.median([bbox.width for bbox in bboxes])))),
            height=max(1, round_int(float(np.median([bbox.height for bbox in bboxes])))),
        )
        segment.anchor_bbox = clamp_pixel_bbox(anchor, metadata.width, metadata.height)
        segment.cover_bbox = pad_bbox(
            segment.anchor_bbox,
            cover_padding_px,
            width=metadata.width,
            height=metadata.height,
        )


def apply_temporal_text_voting(
    segments: list[SegmentDraft],
    *,
    max_gap_frames: int,
    metadata: VideoMetadata,
    cover_padding_px: int,
    protect_short_labels: bool = False,
) -> None:
    groups: list[list[SegmentDraft]] = []
    for segment in sorted(segments, key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x)):
        group = next(
            (
                candidate
                for candidate in groups
                if belongs_to_temporal_vote_group(
                    segment,
                    candidate,
                    max_gap_frames=max_gap_frames,
                    protect_short_labels=protect_short_labels,
                )
            ),
            None,
        )
        if group is None:
            groups.append([segment])
        else:
            group.append(segment)

    for group in groups:
        if len(group) < 2:
            continue
        voted_text = choose_temporal_vote_text(group, protect_short_labels=protect_short_labels)
        stabilize_temporal_vote_group_geometry(
            group,
            voted_text=voted_text,
            metadata=metadata,
            cover_padding_px=cover_padding_px,
        )
        for segment in group:
            segment.text = voted_text


def belongs_to_temporal_vote_group(
    segment: SegmentDraft,
    group: list[SegmentDraft],
    *,
    max_gap_frames: int,
    protect_short_labels: bool = False,
) -> bool:
    latest = max(group, key=lambda item: item.last_frame)
    if protect_short_labels and segment.text.count("\n") != latest.text.count("\n"):
        return False
    if protect_short_labels and any(short_label_content_conflicts(segment.text, item.text) for item in group):
        return False
    if segment.shot_index != latest.shot_index:
        return False
    if segment.first_frame - latest.last_frame > max_gap_frames:
        return False
    if not texts_are_temporal_variants(segment.text, latest.text):
        return False
    width_ratio = max(segment.cover_bbox.width, latest.cover_bbox.width) / max(
        1,
        min(segment.cover_bbox.width, latest.cover_bbox.width),
    )
    height_ratio = max(segment.cover_bbox.height, latest.cover_bbox.height) / max(
        1,
        min(segment.cover_bbox.height, latest.cover_bbox.height),
    )
    if width_ratio > 1.9 or height_ratio > 1.8:
        return False
    coverage = bbox_intersection_coverage_of_smaller(segment.cover_bbox, latest.cover_bbox)
    distance = pixel_center_distance(segment.cover_bbox, latest.cover_bbox)
    max_dimension = max(
        segment.cover_bbox.width,
        segment.cover_bbox.height,
        latest.cover_bbox.width,
        latest.cover_bbox.height,
    )
    temporal_overlap = min(segment.last_frame, latest.last_frame) - max(
        segment.first_frame,
        latest.first_frame,
    ) + 1
    if temporal_overlap > 0 and coverage < 0.5:
        return False
    return coverage >= 0.28 or distance <= min(140.0, max(32.0, max_dimension * 0.72))


def choose_temporal_vote_text(group: list[SegmentDraft], *, protect_short_labels: bool = False) -> str:
    scores: dict[str, tuple[float, float]] = {}
    display_text: dict[str, str] = {}
    members: dict[str, list[SegmentDraft]] = {}
    for segment in group:
        key = normalize_text(segment.text)
        count, confidence = scores.get(key, (0, 0.0))
        evidence_count = float(segment.detection_count)
        if protect_short_labels and segment.observations:
            evidence_count = sum(
                1.0 if item.source in {"ocr", "ocr_tracker", "ocr_recovery"} else 0.1
                for item in segment.observations
            )
        scores[key] = (
            count + evidence_count,
            confidence + segment.average_confidence * evidence_count,
        )
        display_text.setdefault(key, segment.text)
        members.setdefault(key, []).append(segment)
    best_key = max(
        scores,
        key=lambda key: (
            scores[key][0],
            scores[key][1],
            len(normalize_text(display_text[key])),
        ),
    )

    contents = {key: cjk_content_text(text) for key, text in display_text.items()}
    if not protect_short_labels and contents and max(len(content) for content in contents.values()) <= 4:
        total_count = sum(count for count, _ in scores.values())
        average_areas = {
            key: sum(
                segment.anchor_bbox.width
                * segment.anchor_bbox.height
                * segment.detection_count
                for segment in key_members
            )
            / max(1, sum(segment.detection_count for segment in key_members))
            for key, key_members in members.items()
        }
        max_area = max(average_areas.values())
        stable_core_candidates: list[str] = []
        for key, content in contents.items():
            count, confidence_sum = scores[key]
            average_confidence = confidence_sum / max(1, count)
            other_confidences = [
                other_confidence_sum / max(1, other_count)
                for other_key, (other_count, other_confidence_sum) in scores.items()
                if other_key != key
            ]
            enough_evidence = count >= max(2, math.ceil(total_count * 0.08))
            clearly_cleaner_than_variants = (
                count >= 1
                and other_confidences
                and average_confidence >= max(other_confidences) + 0.10
            )
            if (
                content
                and all(content in other for other in contents.values())
                and (enough_evidence or clearly_cleaner_than_variants)
                and average_confidence >= 0.90
                and average_areas[key] >= max_area * 0.35
            ):
                stable_core_candidates.append(key)
        if stable_core_candidates:
            best_key = min(
                stable_core_candidates,
                key=lambda key: (
                    len(contents[key]),
                    -scores[key][0],
                    -(scores[key][1] / max(1, scores[key][0])),
                ),
            )
    return display_text[best_key]


def stabilize_temporal_vote_group_geometry(
    group: list[SegmentDraft],
    *,
    voted_text: str,
    metadata: VideoMetadata,
    cover_padding_px: int,
) -> None:
    voted_content = cjk_content_text(voted_text)
    references = [
        segment
        for segment in group
        if cjk_content_text(segment.text) == voted_content
    ]
    if not voted_content or not references:
        return
    reference_width = max(
        1,
        round_int(float(np.median([segment.anchor_bbox.width for segment in references]))),
    )
    reference_height = max(
        1,
        round_int(float(np.median([segment.anchor_bbox.height for segment in references]))),
    )

    for segment in group:
        original_content = cjk_content_text(segment.text)
        if original_content == voted_content:
            continue
        if voted_content in original_content:
            if original_content.endswith(voted_content):
                x = segment.anchor_bbox.x + segment.anchor_bbox.width - reference_width
            elif original_content.startswith(voted_content):
                x = segment.anchor_bbox.x
            else:
                x = round_int(
                    segment.anchor_bbox.x
                    + segment.anchor_bbox.width / 2
                    - reference_width / 2,
                )
        elif original_content in voted_content:
            if voted_content.startswith(original_content):
                x = segment.anchor_bbox.x
            elif voted_content.endswith(original_content):
                x = segment.anchor_bbox.x + segment.anchor_bbox.width - reference_width
            else:
                x = round_int(
                    segment.anchor_bbox.x
                    + segment.anchor_bbox.width / 2
                    - reference_width / 2,
                )
        else:
            continue
        y = round_int(
            segment.anchor_bbox.y
            + segment.anchor_bbox.height / 2
            - reference_height / 2,
        )
        segment.anchor_bbox = clamp_pixel_bbox(
            PixelBBox(x, y, reference_width, reference_height),
            metadata.width,
            metadata.height,
        )
        segment.cover_bbox = pad_bbox(
            segment.anchor_bbox,
            cover_padding_px,
            width=metadata.width,
            height=metadata.height,
        )
        segment.observed_bboxes = [segment.anchor_bbox]


def stabilize_contained_text_fragments(
    segments: list[SegmentDraft],
    *,
    max_gap_frames: int,
    metadata: VideoMetadata,
    cover_padding_px: int,
    preserve_membership: bool = False,
) -> None:
    ordered = sorted(segments, key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x))
    for fragment in ordered:
        fragment_cjk_count = len(CJK_RE.findall(normalize_text(fragment.text)))
        if fragment_cjk_count > 2:
            continue
        best: SegmentDraft | None = None
        best_score = float("-inf")
        for previous in ordered:
            if previous is fragment or previous.first_frame >= fragment.first_frame:
                continue
            if preserve_membership and (
                previous.text.count("\n") != fragment.text.count("\n")
                or short_label_content_conflicts(previous.text, fragment.text)
                or cjk_content_text(fragment.text) not in cjk_content_text(previous.text)
            ):
                continue
            gap = fragment.first_frame - previous.last_frame - 1
            if gap < 0 or gap > max_gap_frames:
                continue
            if previous.shot_index != fragment.shot_index or previous.detection_count < 3:
                continue
            if (
                fragment.average_confidence >= 0.92
                and previous.average_confidence
                < fragment.average_confidence - 0.10
            ):
                continue
            previous_cjk_count = len(CJK_RE.findall(normalize_text(previous.text)))
            if previous_cjk_count < fragment_cjk_count + 2:
                continue
            coverage = max(
                bbox_intersection_coverage_of_smaller(previous.cover_bbox, fragment.cover_bbox),
                bbox_intersection_coverage_of_smaller(previous.anchor_bbox, fragment.anchor_bbox),
            )
            if coverage < 0.58:
                continue
            previous_area = previous.cover_bbox.width * previous.cover_bbox.height
            fragment_area = fragment.cover_bbox.width * fragment.cover_bbox.height
            if fragment_area > previous_area * 0.72:
                continue
            distance = pixel_center_distance(previous.cover_bbox, fragment.cover_bbox)
            score = coverage * 2.0 - distance / max(1.0, previous.cover_bbox.width) - gap * 0.05
            if score > best_score:
                best = previous
                best_score = score
        if best is not None:
            fragment_content = cjk_content_text(fragment.text)
            best_content = cjk_content_text(best.text)
            reference = best.anchor_bbox
            observed = fragment.anchor_bbox
            if best_content.startswith(fragment_content):
                expanded_x = observed.x
            elif best_content.endswith(fragment_content):
                expanded_x = observed.x + observed.width - reference.width
            else:
                expanded_x = round_int(
                    observed.x + observed.width / 2 - reference.width / 2,
                )
            expanded_y = round_int(
                observed.y + observed.height / 2 - reference.height / 2,
            )
            fragment.anchor_bbox = clamp_pixel_bbox(
                PixelBBox(
                    x=expanded_x,
                    y=expanded_y,
                    width=reference.width,
                    height=reference.height,
                ),
                metadata.width,
                metadata.height,
            )
            fragment.cover_bbox = pad_bbox(
                fragment.anchor_bbox,
                cover_padding_px,
                width=metadata.width,
                height=metadata.height,
            )
            fragment.observed_bboxes = [fragment.anchor_bbox]
            fragment.text = best.text


def bridge_missing_text_gaps(
    *,
    video_path: Path,
    segments: list[SegmentDraft],
    metadata: VideoMetadata,
    min_gap_frames: int,
    max_gap_frames: int,
    chunk_frames: int,
    match_threshold: float,
    max_bridge_bbox_width_ratio: float,
    max_bridge_bbox_height_ratio: float,
    cover_padding_px: int,
) -> list[SegmentDraft]:
    if max_gap_frames <= 0 or chunk_frames <= 0:
        return segments

    sorted_segments = sorted(
        segments,
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )
    bridge_pairs = select_bridge_pairs(
        sorted_segments,
        metadata=metadata,
        min_gap_frames=min_gap_frames,
        max_gap_frames=max_gap_frames,
        max_bridge_bbox_width_ratio=max_bridge_bbox_width_ratio,
        max_bridge_bbox_height_ratio=max_bridge_bbox_height_ratio,
    )
    bridged: list[SegmentDraft] = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        for index, segment in enumerate(sorted_segments):
            bridged.append(segment)
            target_index = bridge_pairs.get(index)
            if target_index is None:
                continue
            next_segment = sorted_segments[target_index]
            gap_start = segment.last_frame + 1
            gap_end = next_segment.first_frame - 1
            if gap_end < gap_start:
                continue

            bridge_segments = build_template_bridge_segments(
                cap=cap,
                current=segment,
                next_segment=next_segment,
                metadata=metadata,
                gap_start=gap_start,
                gap_end=gap_end,
                chunk_frames=chunk_frames,
                match_threshold=match_threshold,
                cover_padding_px=cover_padding_px,
            )
            bridged.extend(bridge_segments)
    finally:
        cap.release()
    return bridged


def select_bridge_pairs(
    segments: list[SegmentDraft],
    *,
    metadata: VideoMetadata,
    min_gap_frames: int,
    max_gap_frames: int,
    max_bridge_bbox_width_ratio: float,
    max_bridge_bbox_height_ratio: float,
) -> dict[int, int]:
    candidates: list[tuple[float, int, int]] = []
    for source_index, segment in enumerate(segments):
        if segment.detection_count < 2 or not is_bridgeable_label_segment(
            segment,
            metadata=metadata,
            max_bridge_bbox_width_ratio=max_bridge_bbox_width_ratio,
            max_bridge_bbox_height_ratio=max_bridge_bbox_height_ratio,
        ):
            continue
        for target_index in range(source_index + 1, len(segments)):
            candidate = segments[target_index]
            if candidate.first_frame <= segment.last_frame:
                continue
            gap = candidate.first_frame - segment.last_frame - 1
            if gap > max_gap_frames:
                break
            if gap < min_gap_frames or candidate.detection_count < 2:
                continue
            if segment.shot_index != candidate.shot_index:
                continue
            if not is_bridgeable_label_segment(
                candidate,
                metadata=metadata,
                max_bridge_bbox_width_ratio=max_bridge_bbox_width_ratio,
                max_bridge_bbox_height_ratio=max_bridge_bbox_height_ratio,
            ):
                continue
            if text_similarity(segment.text, candidate.text) < 0.88:
                continue
            center_distance = pixel_center_distance(segment.cover_bbox, candidate.cover_bbox)
            max_motion_distance = min(180.0, max(48.0, gap * 7.0))
            if center_distance > max_motion_distance:
                continue
            if bridge_gap_has_spatial_conflict(
                segment,
                candidate,
                segments,
                source_index=source_index,
                target_index=target_index,
            ):
                continue
            score = gap + center_distance / 8.0 - min(
                segment.detection_count,
                candidate.detection_count,
            ) * 0.02
            candidates.append((score, source_index, target_index))

    selected: dict[int, int] = {}
    used_sources: set[int] = set()
    used_targets: set[int] = set()
    for _, source_index, target_index in sorted(candidates):
        if source_index in used_sources or target_index in used_targets:
            continue
        used_sources.add(source_index)
        used_targets.add(target_index)
        selected[source_index] = target_index
    return selected


def bridge_gap_has_spatial_conflict(
    current: SegmentDraft,
    next_segment: SegmentDraft,
    segments: list[SegmentDraft],
    *,
    source_index: int,
    target_index: int,
) -> bool:
    gap_start = current.last_frame + 1
    gap_end = next_segment.first_frame - 1
    for index, other in enumerate(segments):
        if index in {source_index, target_index}:
            continue
        overlap_start = max(gap_start, other.first_frame)
        overlap_end = min(gap_end, other.last_frame)
        if overlap_end < overlap_start or other.shot_index != current.shot_index:
            continue
        midpoint = (overlap_start + overlap_end) / 2
        progress = (midpoint - gap_start + 1) / max(1, gap_end - gap_start + 2)
        predicted = interpolate_bbox(current.cover_bbox, next_segment.cover_bbox, progress)
        coverage = bbox_intersection_coverage_of_smaller(predicted, other.cover_bbox)
        max_dimension = max(
            predicted.width,
            predicted.height,
            other.cover_bbox.width,
            other.cover_bbox.height,
        )
        if coverage >= 0.3 or pixel_center_distance(predicted, other.cover_bbox) <= max(
            28.0,
            max_dimension * 0.48,
        ):
            return True
    return False


def is_bridgeable_label_segment(
    segment: SegmentDraft,
    *,
    metadata: VideoMetadata,
    max_bridge_bbox_width_ratio: float,
    max_bridge_bbox_height_ratio: float,
) -> bool:
    normalized = normalize_text(segment.text)
    return (
        "\n" not in segment.text
        and 1 <= len(normalized) <= 4
        and contains_cjk(normalized)
        and segment.cover_bbox.width <= metadata.width * max_bridge_bbox_width_ratio
        and segment.cover_bbox.height <= metadata.height * max_bridge_bbox_height_ratio
    )


def build_template_bridge_segments(
    *,
    cap: cv2.VideoCapture,
    current: SegmentDraft,
    next_segment: SegmentDraft,
    metadata: VideoMetadata,
    gap_start: int,
    gap_end: int,
    chunk_frames: int,
    match_threshold: float,
    cover_padding_px: int,
) -> list[SegmentDraft]:
    start_bbox = current.observed_bboxes[-1] if current.observed_bboxes else current.anchor_bbox
    end_bbox = next_segment.observed_bboxes[0] if next_segment.observed_bboxes else next_segment.anchor_bbox
    template_frame = read_frame(cap, current.last_frame)
    if template_frame is None:
        return []
    template = crop_frame(template_frame, start_bbox)
    if template.size == 0:
        return []

    tracked: list[tuple[int, PixelBBox, float]] = []
    sample_frames = list(range(gap_start, gap_end + 1, max(1, min(chunk_frames, gap_end - gap_start + 1))))
    if sample_frames[-1] != gap_end:
        sample_frames.append(gap_end)

    for frame_index in sample_frames:
        progress = (frame_index - gap_start + 1) / max(1, gap_end - gap_start + 2)
        predicted = interpolate_bbox(start_bbox, end_bbox, progress)
        frame = read_frame(cap, frame_index)
        if frame is None:
            continue
        matched_bbox, confidence = match_template_bbox(
            frame=frame,
            template=template,
            predicted=predicted,
            metadata=metadata,
        )
        tracked.append(
            (
                frame_index,
                matched_bbox if confidence >= match_threshold else predicted,
                confidence,
            ),
        )

    reliable = [sample for sample in tracked if sample[2] >= match_threshold]
    required_reliable = max(2, math.ceil(len(tracked) * 0.55))
    if len(reliable) < required_reliable:
        return []

    bridge_segments: list[SegmentDraft] = []
    for chunk_start in range(gap_start, gap_end + 1, chunk_frames):
        chunk_end = min(gap_end, chunk_start + chunk_frames - 1)
        chunk_samples = [
            (frame_index, bbox, score)
            for frame_index, bbox, score in tracked
            if chunk_start <= frame_index <= chunk_end and score >= match_threshold
        ]
        if not chunk_samples:
            continue
        bboxes = [bbox for _, bbox, _ in chunk_samples]
        bbox = average_pixel_bbox(bboxes)
        cover_bbox = pad_bbox(
            bbox,
            cover_padding_px,
            width=metadata.width,
            height=metadata.height,
        )
        confidence = sum(score for _, _, score in chunk_samples) / len(chunk_samples)
        bridge_segments.append(
            SegmentDraft(
                id="ocr_bridge",
                text=current.text,
                shot_index=current.shot_index,
                first_frame=chunk_start,
                last_frame=chunk_end,
                anchor_bbox=bbox,
                cover_bbox=cover_bbox,
                confidence_sum=confidence,
                detection_count=len(chunk_samples),
                source="bridge",
                observed_bboxes=bboxes,
                observations=[
                    BBoxObservation(
                        frame=frame_index,
                        bbox=sample_bbox,
                        confidence=score,
                        source="bridge",
                    )
                    for frame_index, sample_bbox, score in chunk_samples
                ],
            ),
        )
    return bridge_segments


def read_frame(cap: cv2.VideoCapture, frame_index: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    return frame if ok else None


def crop_frame(frame: np.ndarray, bbox: PixelBBox) -> np.ndarray:
    left = max(0, bbox.x)
    top = max(0, bbox.y)
    right = min(frame.shape[1], bbox.x + bbox.width)
    bottom = min(frame.shape[0], bbox.y + bbox.height)
    if right <= left or bottom <= top:
        return np.empty((0, 0, 3), dtype=frame.dtype)
    return frame[top:bottom, left:right]


def match_template_bbox(
    *,
    frame: np.ndarray,
    template: np.ndarray,
    predicted: PixelBBox,
    metadata: VideoMetadata,
    feature_mode: str = "gray",
) -> tuple[PixelBBox, float]:
    template_gray = template_match_features(template, feature_mode=feature_mode)
    margin_x = max(80, int(predicted.width * 2.5))
    margin_y = max(80, int(predicted.height * 2.5))
    search_left = max(0, predicted.x - margin_x)
    search_top = max(0, predicted.y - margin_y)
    search_right = min(metadata.width, predicted.x + predicted.width + margin_x)
    search_bottom = min(metadata.height, predicted.y + predicted.height + margin_y)
    search = frame[search_top:search_bottom, search_left:search_right]
    if (
        search.size == 0
        or template_gray.shape[0] > search.shape[0]
        or template_gray.shape[1] > search.shape[1]
    ):
        return predicted, 0.0
    search_gray = template_match_features(search, feature_mode=feature_mode)
    result = cv2.matchTemplate(search_gray, template_gray, cv2.TM_CCOEFF_NORMED)
    _, max_value, _, max_location = cv2.minMaxLoc(result)
    matched = PixelBBox(
        x=search_left + max_location[0],
        y=search_top + max_location[1],
        width=predicted.width,
        height=predicted.height,
    )
    return clamp_pixel_bbox(matched, metadata.width, metadata.height), float(max_value)


def template_match_features(image: np.ndarray, *, feature_mode: str) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if feature_mode not in {"edges", "edges_strict"}:
        return gray
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 40, 120)
    edge_ratio = float(np.count_nonzero(edges)) / max(1, edges.size)
    if feature_mode == "edges" and (edge_ratio < 0.005 or edge_ratio > 0.45):
        return gray
    return cv2.dilate(edges, np.ones((2, 2), dtype=np.uint8), iterations=1)


def interpolate_bbox(a: PixelBBox, b: PixelBBox, progress: float) -> PixelBBox:
    t = min(1.0, max(0.0, progress))
    return PixelBBox(
        x=round_int(a.x + (b.x - a.x) * t),
        y=round_int(a.y + (b.y - a.y) * t),
        width=max(1, round_int(a.width + (b.width - a.width) * t)),
        height=max(1, round_int(a.height + (b.height - a.height) * t)),
    )


def average_pixel_bbox(bboxes: list[PixelBBox]) -> PixelBBox:
    return PixelBBox(
        x=round_int(sum(bbox.x for bbox in bboxes) / len(bboxes)),
        y=round_int(sum(bbox.y for bbox in bboxes) / len(bboxes)),
        width=max(1, round_int(sum(bbox.width for bbox in bboxes) / len(bboxes))),
        height=max(1, round_int(sum(bbox.height for bbox in bboxes) / len(bboxes))),
    )


def clamp_pixel_bbox(bbox: PixelBBox, width: int, height: int) -> PixelBBox:
    left = min(max(0, bbox.x), max(0, width - 1))
    top = min(max(0, bbox.y), max(0, height - 1))
    right = min(width, left + max(1, bbox.width))
    bottom = min(height, top + max(1, bbox.height))
    return PixelBBox(left, top, max(1, right - left), max(1, bottom - top))


def clip_pixel_bbox_to_frame(bbox: PixelBBox, width: int, height: int) -> PixelBBox:
    left = min(max(0, bbox.x), max(0, width - 1))
    top = min(max(0, bbox.y), max(0, height - 1))
    right = min(width, max(left + 1, bbox.x + bbox.width))
    bottom = min(height, max(top + 1, bbox.y + bbox.height))
    return PixelBBox(left, top, max(1, right - left), max(1, bottom - top))


def pad_bbox_unbounded(bbox: PixelBBox, padding: int) -> PixelBBox:
    return PixelBBox(
        bbox.x - padding,
        bbox.y - padding,
        max(1, bbox.width + padding * 2),
        max(1, bbox.height + padding * 2),
    )


def renumber_segments(segments: list[SegmentDraft]) -> list[SegmentDraft]:
    sorted_segments = sorted(
        segments,
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )
    for index, segment in enumerate(sorted_segments, start=1):
        segment.id = f"ocr_{index:03d}"
    return sorted_segments


def filter_segments_by_evidence(
    segments: list[SegmentDraft],
    *,
    min_segment_detections: int,
    min_bridge_confidence: float,
) -> list[SegmentDraft]:
    if min_segment_detections <= 1:
        return segments
    return [
        segment
        for segment in segments
        if (
            segment.source == "bridge"
            and segment.detection_count >= 1
            and segment.average_confidence >= min_bridge_confidence
        )
        or (
            segment.source != "bridge"
            and segment.detection_count >= min_segment_detections
        )
    ]


def resolve_temporal_segment_conflicts(
    segments: list[SegmentDraft],
    *,
    max_gap_frames: int,
    preserve_membership: bool = False,
) -> list[SegmentDraft]:
    """Remove overlapping OCR alternatives without thinning motion samples."""
    native_parts = _reveal_protection(segments)[1] if preserve_membership else frozenset()
    resolved = absorb_stable_contained_fragments(
        segments,
        max_gap_frames=max_gap_frames,
        preserve_membership=preserve_membership,
        _native_parts=native_parts,
    )
    resolved = absorb_fragments_covered_by_composite_chains(
        resolved,
        max_gap_frames=max_gap_frames,
        preserve_membership=preserve_membership,
        _native_parts=native_parts,
    )
    resolved = trim_overlapping_same_text_segments(resolved)
    return sorted(
        resolved,
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )


def trim_multiline_child_duplicates(
    segments: list[SegmentDraft], *, include_repeated_runs: bool = False,
) -> list[SegmentDraft]:
    """Remove only confirmed overlap; keep a child before/after its parent ends."""
    parents = [s for s in segments if s.detection_count >= 2 and (
        "\n" in s.text or (include_repeated_runs and repeated_cjk_run(s.text) and len(normalize_text(s.text)) >= 2)
    )]
    result: list[SegmentDraft] = []
    for child in segments:
        if "\n" in child.text:
            result.append(child)
            continue
        observations = normalize_segment_observations(child)
        ranges = [(child.first_frame, child.last_frame)]
        for parent in parents:
            if child.shot_index != parent.shot_index:
                continue
            repeated_parent = include_repeated_runs and bool(repeated_cjk_run(parent.text))
            if repeated_parent:
                if repeated_cjk_run(child.text) != repeated_cjk_run(parent.text) or len(normalize_text(child.text)) >= len(normalize_text(parent.text)):
                    continue
            elif normalize_text(child.text) not in [normalize_text(row) for row in parent.text.splitlines()]:
                continue
            first, last = max(child.first_frame, parent.first_frame), min(child.last_frame, parent.last_frame)
            if first > last:
                continue
            overlapping = [item for item in observations if first <= item.frame <= last]
            if not overlapping:
                continue
            parent_observations = normalize_segment_observations(parent)
            matches = sum(
                (repeated_caption_contains if repeated_parent else multiline_contains_row)(
                    Detection(parent.text, interpolate_observation_bbox(parent_observations, item.frame),
                              parent.average_confidence, item.frame, parent.shot_index),
                    Detection(child.text, item.bbox, item.confidence, item.frame, child.shot_index),
                ) for item in overlapping
            )
            if matches < len(overlapping) * 0.8:
                continue
            remaining = []
            for start, end in ranges:
                if last < start or first > end:
                    remaining.append((start, end))
                else:
                    if start < first:
                        remaining.append((start, first - 1))
                    if end > last:
                        remaining.append((last + 1, end))
            ranges = remaining
        if ranges == [(child.first_frame, child.last_frame)]:
            result.append(child)
            continue
        for index, (start, end) in enumerate(ranges):
            part = replace(child, id=f"{child.id}_part{index}", first_frame=start, last_frame=end)
            kept = {item.frame: item for item in observations if start <= item.frame <= end}
            for frame in (start, end):
                if frame not in kept:
                    kept[frame] = BBoxObservation(frame, interpolate_observation_bbox(observations, frame),
                                                 child.average_confidence, "layout_union")
            replace_segment_observations(part, sorted(kept.values(), key=lambda item: item.frame))
            result.append(part)
    return sorted(result, key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x))


def absorb_stable_contained_fragments(
    segments: list[SegmentDraft],
    *,
    max_gap_frames: int,
    preserve_membership: bool = False,
    _native_parts: frozenset[int] | None = None,
) -> list[SegmentDraft]:
    """Let a stable full sentence replace short OCR fragments of that sentence."""
    resolved = list(segments)
    native_parts = (_native_parts if _native_parts is not None
                    else _reveal_protection(segments)[1]) if preserve_membership else frozenset()
    removed_ids: set[int] = set()
    ranked = sorted(
        resolved,
        key=lambda item: (
            -len(cjk_content_text(item.text)),
            -(item.last_frame - item.first_frame + 1),
            -item.detection_count,
            -item.average_confidence,
        ),
    )
    for composite in ranked:
        if id(composite) in removed_ids:
            continue
        composite_text = cjk_content_text(composite.text)
        composite_duration = composite.last_frame - composite.first_frame + 1
        if len(composite_text) < 4:
            continue

        for fragment in resolved:
            if fragment is composite or id(fragment) in removed_ids or id(fragment) in native_parts:
                continue
            if preserve_membership and (
                short_label_content_conflicts(composite.text, fragment.text)
                or composite.text.count("\n") != fragment.text.count("\n")
            ):
                continue
            if fragment.shot_index != composite.shot_index:
                continue
            fragment_text = cjk_content_text(fragment.text)
            if (
                len(fragment_text) < 2
                or fragment_text == composite_text
            ):
                continue

            overlap_frames = min(composite.last_frame, fragment.last_frame) - max(
                composite.first_frame,
                fragment.first_frame,
            ) + 1
            if overlap_frames <= 0:
                continue
            fragment_duration = fragment.last_frame - fragment.first_frame + 1
            if fragment_duration > max(12, composite_duration + max_gap_frames):
                continue

            coverage = bbox_intersection_coverage_of_smaller(
                composite.cover_bbox,
                fragment.cover_bbox,
            )
            if coverage < 0.62:
                continue
            same_row = abs(
                (composite.cover_bbox.y + composite.cover_bbox.height / 2)
                - (fragment.cover_bbox.y + fragment.cover_bbox.height / 2)
            ) <= max(composite.cover_bbox.height, fragment.cover_bbox.height) * 0.55
            contained_in_multiline = "\n" in composite.text and coverage >= 0.78
            if not same_row and not contained_in_multiline:
                continue

            text_is_contained = fragment_text in composite_text
            strong_spatial_alternative = (
                len(composite_text) >= max(5, len(fragment_text))
                and coverage >= 0.72
                and (
                    composite_duration >= fragment_duration * 3
                    or composite.detection_count >= fragment.detection_count * 3
                )
            )
            if not text_is_contained and not strong_spatial_alternative:
                continue

            evidence_dominates = (
                composite_duration >= max(8, fragment_duration * 1.5)
                or composite.detection_count >= max(4, fragment.detection_count * 1.5)
                or coverage >= 0.86
            )
            if not evidence_dominates:
                continue
            composite.first_frame = min(composite.first_frame, fragment.first_frame)
            composite.last_frame = max(composite.last_frame, fragment.last_frame)
            removed_ids.add(id(fragment))

    return [segment for segment in resolved if id(segment) not in removed_ids]


def absorb_fragments_covered_by_composite_chains(
    segments: list[SegmentDraft],
    *,
    max_gap_frames: int,
    preserve_membership: bool = False,
    _native_parts: frozenset[int] | None = None,
) -> list[SegmentDraft]:
    """Remove a line fragment when a continuous full-text chain covers its time."""
    native_parts = (_native_parts if _native_parts is not None
                    else _reveal_protection(segments)[1]) if preserve_membership else frozenset()
    removed_ids: set[int] = set()
    for fragment in segments:
        if id(fragment) in native_parts:
            continue
        fragment_text = cjk_content_text(fragment.text)
        if len(fragment_text) < 2:
            continue
        fragment_duration = fragment.last_frame - fragment.first_frame + 1
        by_text: dict[str, list[SegmentDraft]] = {}
        for composite in segments:
            if composite is fragment or composite.shot_index != fragment.shot_index:
                continue
            if preserve_membership and (
                short_label_content_conflicts(composite.text, fragment.text)
                or composite.text.count("\n") != fragment.text.count("\n")
            ):
                continue
            composite_text = cjk_content_text(composite.text)
            if (
                len(composite_text) < len(fragment_text) + 2
                or ("\n" not in composite.text and len(composite_text) < len(fragment_text) + 3)
            ):
                continue
            if (
                composite.first_frame > fragment.last_frame + max_gap_frames
                or composite.last_frame < fragment.first_frame - max_gap_frames
            ):
                continue
            coverage = bbox_intersection_coverage_of_smaller(
                composite.cover_bbox,
                fragment.cover_bbox,
            )
            if coverage < 0.55:
                continue
            text_is_contained = fragment_text in composite_text
            strong_spatial_alternative = (
                coverage >= 0.55
                and len(composite_text) >= len(fragment_text)
            )
            if not text_is_contained and not strong_spatial_alternative:
                continue
            by_text.setdefault(composite_text, []).append(composite)

        for chain in by_text.values():
            ordered = sorted(chain, key=lambda item: (item.first_frame, item.last_frame))
            chain_start = ordered[0].first_frame
            chain_end = ordered[0].last_frame
            chain_detections = ordered[0].detection_count
            chains: list[tuple[int, int, int]] = []
            for item in ordered[1:]:
                if item.first_frame <= chain_end + max_gap_frames + 1:
                    chain_end = max(chain_end, item.last_frame)
                    chain_detections += item.detection_count
                else:
                    chains.append((chain_start, chain_end, chain_detections))
                    chain_start = item.first_frame
                    chain_end = item.last_frame
                    chain_detections = item.detection_count
            chains.append((chain_start, chain_end, chain_detections))

            if any(
                max(0, min(chain_end, fragment.last_frame) - max(chain_start, fragment.first_frame) + 1)
                >= fragment_duration * 0.72
                and chain_detections >= max(4, fragment.detection_count * 1.35)
                for chain_start, chain_end, chain_detections in chains
            ):
                removed_ids.add(id(fragment))
                break

    return [segment for segment in segments if id(segment) not in removed_ids]


def trim_overlapping_same_text_segments(
    segments: list[SegmentDraft],
) -> list[SegmentDraft]:
    """Keep slow-motion samples sequential, never doubled at one timestamp."""
    resolved = list(segments)
    removed_ids: set[int] = set()
    groups: dict[tuple[int, str], list[SegmentDraft]] = {}
    for segment in resolved:
        groups.setdefault((segment.shot_index, normalize_text(segment.text)), []).append(segment)

    for group in groups.values():
        if len(group) < 2:
            continue
        ranked = sorted(
            group,
            key=lambda item: (
                -(item.last_frame - item.first_frame + 1),
                -item.detection_count,
                -item.average_confidence,
            ),
        )
        for dominant_index, dominant in enumerate(ranked):
            if id(dominant) in removed_ids:
                continue
            for weaker in ranked[dominant_index + 1 :]:
                if id(weaker) in removed_ids:
                    continue
                overlap_start = max(dominant.first_frame, weaker.first_frame)
                overlap_end = min(dominant.last_frame, weaker.last_frame)
                if overlap_end < overlap_start:
                    continue
                coverage = bbox_intersection_coverage_of_smaller(
                    dominant.cover_bbox,
                    weaker.cover_bbox,
                )
                if coverage < 0.55:
                    continue

                left_frames = max(0, dominant.first_frame - weaker.first_frame)
                right_frames = max(0, weaker.last_frame - dominant.last_frame)
                if left_frames <= 0 and right_frames <= 0:
                    removed_ids.add(id(weaker))
                    continue
                if left_frames >= right_frames:
                    weaker.last_frame = dominant.first_frame - 1
                else:
                    weaker.first_frame = dominant.last_frame + 1
                clamp_segment_evidence_to_duration(weaker)

    return [
        segment
        for segment in resolved
        if id(segment) not in removed_ids and segment.last_frame >= segment.first_frame
    ]


def clamp_segment_evidence_to_duration(segment: SegmentDraft) -> None:
    duration = max(1, segment.last_frame - segment.first_frame + 1)
    if segment.detection_count <= duration:
        return
    average_confidence = segment.average_confidence
    segment.detection_count = duration
    segment.confidence_sum = average_confidence * duration


def coalesce_stationary_label_segments(
    segments: list[SegmentDraft],
    *,
    metadata: VideoMetadata,
    max_gap_frames: int,
    max_center_shift_px: float,
    min_bbox_coverage: float,
    cover_padding_px: int,
) -> list[SegmentDraft]:
    """Join OCR-jitter fragments of one stationary compact character label.

    The lower-frame high-resolution ROI pass can produce a box a few pixels
    different from the full-frame OCR box.  Slow-motion splitting must keep
    genuinely moving labels aligned, but those alternating boxes used to turn
    a stationary label into a chain of 3-4-frame CapCut objects.  Only exact
    text matches with nearly identical geometry are joined here, so labels
    moving across the frame remain split.
    """
    if not segments:
        return []

    maximum_gap = max(0, max_gap_frames)
    maximum_shift = max(0.0, max_center_shift_px)
    minimum_coverage = min(1.0, max(0.0, min_bbox_coverage))
    result: list[SegmentDraft] = []

    for segment in sorted(
        segments,
        key=lambda item: (item.first_frame, item.last_frame, item.cover_bbox.y, item.cover_bbox.x),
    ):
        normalized = normalize_text(segment.text)
        cjk_count = len(CJK_RE.findall(normalized))
        compact_label = (
            bool(normalized)
            and "\n" not in segment.text
            and 1 <= cjk_count <= 6
            and segment.cover_bbox.width <= metadata.width * 0.32
            and segment.cover_bbox.height <= metadata.height * 0.20
        )
        if not compact_label:
            result.append(segment)
            continue

        candidates: list[tuple[float, SegmentDraft]] = []
        for previous in reversed(result):
            missing_frames = segment.first_frame - previous.last_frame - 1
            if missing_frames > maximum_gap:
                # Entries are ordered by start time, but long-lived segments can
                # end after later short entries, so keep looking backward.
                continue
            if missing_frames < 0:
                continue
            if previous.shot_index != segment.shot_index:
                continue
            if normalize_text(previous.text) != normalized:
                continue
            previous_cjk_count = len(CJK_RE.findall(normalize_text(previous.text)))
            if not 1 <= previous_cjk_count <= 6 or "\n" in previous.text:
                continue
            coverage = bbox_intersection_coverage_of_smaller(
                previous.cover_bbox,
                segment.cover_bbox,
            )
            center_shift = pixel_center_distance(previous.cover_bbox, segment.cover_bbox)
            if coverage < minimum_coverage or center_shift > maximum_shift:
                continue
            candidates.append((center_shift, previous))

        if not candidates:
            result.append(segment)
            continue

        _, previous = min(candidates, key=lambda item: item[0])
        previous.last_frame = max(previous.last_frame, segment.last_frame)
        previous.confidence_sum += segment.confidence_sum
        previous.detection_count += segment.detection_count
        previous.observed_bboxes.extend(segment.observed_bboxes)
        previous.observations.extend(segment.observations)
        if previous.source != "ocr" and segment.source == "ocr":
            previous.source = "ocr"
        clamp_segment_evidence_to_duration(previous)

    stabilize_segment_geometry(
        result,
        metadata=metadata,
        cover_padding_px=cover_padding_px,
    )
    return sorted(
        result,
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )


def coalesce_stationary_overlay_segments(
    segments: list[SegmentDraft],
    *,
    metadata: VideoMetadata,
    max_gap_frames: int,
    max_center_shift_px: float,
    min_bbox_coverage: float,
    cover_padding_px: int,
    row_visibility: RowVisibility | None = None,
) -> list[SegmentDraft]:
    """Close short OCR dropouts for stable captions, including long banners."""
    if not segments:
        return []

    result: list[SegmentDraft] = []
    maximum_gap = max(0, max_gap_frames)
    maximum_shift = max(0.0, max_center_shift_px)
    minimum_coverage = min(1.0, max(0.0, min_bbox_coverage))
    for segment in sorted(
        segments,
        key=lambda item: (item.first_frame, item.last_frame, item.cover_bbox.y, item.cover_bbox.x),
    ):
        normalized = normalize_text(segment.text)
        if not normalized:
            result.append(segment)
            continue

        candidates: list[tuple[float, SegmentDraft]] = []
        for previous in reversed(result):
            missing_frames = segment.first_frame - previous.last_frame - 1
            if missing_frames < 0 or missing_frames > maximum_gap:
                continue
            if previous.shot_index != segment.shot_index:
                continue
            if normalize_text(previous.text) != normalized:
                continue
            coverage = bbox_intersection_coverage_of_smaller(
                previous.cover_bbox,
                segment.cover_bbox,
            )
            center_shift = pixel_center_distance(previous.cover_bbox, segment.cover_bbox)
            if coverage < minimum_coverage or center_shift > maximum_shift:
                continue
            if row_visibility is not None and not row_visibility.permits_stationary_join(previous, segment):
                continue
            candidates.append((center_shift + missing_frames * 0.01, previous))

        if not candidates:
            result.append(segment)
            continue

        _, previous = min(candidates, key=lambda item: item[0])
        merge_segment_observations(previous, segment)

    stabilize_segment_geometry(
        result,
        metadata=metadata,
        cover_padding_px=cover_padding_px,
    )
    return sorted(
        result,
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )


def bridge_verified_stationary_dropouts(
    segments: list[SegmentDraft],
    *,
    video_path: Path,
    metadata: VideoMetadata,
    max_gap_frames: int,
    cover_padding_px: int,
) -> list[SegmentDraft]:
    """Recover short stable-caption gaps after noisy OCR alternatives are removed."""
    if max_gap_frames <= 0 or len(segments) < 2:
        return segments
    cap = cv2.VideoCapture(str(video_path))
    result: list[SegmentDraft] = []
    try:
        for segment in sorted(segments, key=lambda s: (s.first_frame, s.last_frame)):
            candidates = [
                previous for previous in result
                if 0 < segment.first_frame - previous.last_frame - 1 <= max_gap_frames
                and previous.shot_index == segment.shot_index
                and normalize_text(previous.text).lstrip("*\uff0a") == normalize_text(segment.text).lstrip("*\uff0a")
                and contains_cjk(segment.text)
                and min(previous.detection_count, segment.detection_count) >= 2
                and pixel_center_distance(previous.anchor_bbox, segment.anchor_bbox) <= 8
                and bbox_intersection_coverage_of_smaller(previous.anchor_bbox, segment.anchor_bbox) >= 0.8
            ]
            joined = False
            for previous in sorted(candidates, key=lambda s: -s.last_frame):
                if any(raw_observations_show_motion(normalize_segment_observations(item))
                       for item in (previous, segment)):
                    continue
                before = last_segment_observation(previous)
                after = first_segment_observation(segment)
                source_frame = read_frame(cap, before.frame)
                if source_frame is None:
                    continue
                template = crop_frame(source_frame, before.bbox)
                if template.size == 0 or float(np.std(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY))) < 5.0:
                    continue
                verified: list[BBoxObservation] = []
                for frame_index in range(previous.last_frame + 1, segment.first_frame):
                    frame = read_frame(cap, frame_index)
                    if frame is None:
                        break
                    progress = (frame_index - before.frame) / max(1, after.frame - before.frame)
                    predicted = interpolate_bbox(before.bbox, after.bbox, progress)
                    bbox, score = match_template_bbox(
                        frame=frame, template=template, predicted=predicted, metadata=metadata,
                    )
                    if score < 0.80 or pixel_center_distance(bbox, predicted) > max(8, before.bbox.height * 0.15):
                        break
                    if segment.first_frame - previous.last_frame - 1 > 12:
                        edge_bbox, edge_score = match_template_bbox(
                            frame=frame, template=template, predicted=predicted, metadata=metadata,
                            feature_mode="edges",
                        )
                        if edge_score < .90 or pixel_center_distance(edge_bbox, predicted) > 8:
                            break
                    verified.append(BBoxObservation(frame_index, bbox, score, "bridge"))
                if len(verified) != segment.first_frame - previous.last_frame - 1:
                    continue
                previous.observations.extend(verified)
                merge_segment_observations(previous, segment)
                joined = True
                break
            if not joined:
                result.append(segment)
    finally:
        cap.release()
    stabilize_segment_geometry(result, metadata=metadata, cover_padding_px=cover_padding_px)
    return result


def coalesce_persistent_static_overlays(
    segments: list[SegmentDraft],
    *,
    metadata: VideoMetadata,
    cover_padding_px: int,
    minimum_span_ratio: float = 0.8,
    minimum_coverage_ratio: float = 0.9,
    maximum_gap_frames: int = 8,
    maximum_size_ratio: float = 1.15,
) -> list[SegmentDraft]:
    """Join stable overlays that persist across hard scene cuts."""
    if len(segments) < 2:
        return segments

    analysis_start = min(segment.first_frame for segment in segments)
    analysis_end = max(segment.last_frame for segment in segments)
    analysis_duration = max(1, analysis_end - analysis_start + 1)
    grouped: dict[str, list[SegmentDraft]] = {}
    for segment in segments:
        normalized = normalize_text(segment.text)
        if normalized:
            grouped.setdefault(normalized, []).append(segment)

    removed_ids: set[int] = set()
    for group in grouped.values():
        if len(group) < 2:
            continue
        ordered = sorted(group, key=lambda item: (item.first_frame, item.last_frame))
        span_start = ordered[0].first_frame
        span_end = max(item.last_frame for item in ordered)
        span_duration = max(1, span_end - span_start + 1)
        if span_duration / analysis_duration < minimum_span_ratio:
            continue

        intervals = sorted((item.first_frame, item.last_frame) for item in ordered)
        occupied = 0
        merged_start, merged_end = intervals[0]
        largest_gap = 0
        for start, end in intervals[1:]:
            if start <= merged_end + 1:
                merged_end = max(merged_end, end)
                continue
            occupied += merged_end - merged_start + 1
            largest_gap = max(largest_gap, start - merged_end - 1)
            merged_start, merged_end = start, end
        occupied += merged_end - merged_start + 1
        if occupied / span_duration < minimum_coverage_ratio:
            continue
        if largest_gap > maximum_gap_frames:
            continue

        # Each fragment has already been stabilized within its shot. Judge
        # cross-shot persistence from those robust boxes so a few raw OCR
        # outliers cannot veto an otherwise fixed overlay.
        geometry_boxes = [segment.anchor_bbox for segment in ordered]
        centers = np.array([bbox_center(item) for item in geometry_boxes], dtype=float)
        median_center = np.median(centers, axis=0)
        center_distances = np.linalg.norm(centers - median_center, axis=1)
        median_height = float(np.median([item.height for item in geometry_boxes]))
        maximum_center_shift = max(8.0, median_height * 0.1)
        if float(np.percentile(center_distances, 95)) > maximum_center_shift:
            continue

        widths = np.array([item.width for item in geometry_boxes], dtype=float)
        heights = np.array([item.height for item in geometry_boxes], dtype=float)
        width_ratio = float(np.percentile(widths, 95)) / max(
            1.0,
            float(np.percentile(widths, 5)),
        )
        height_ratio = float(np.percentile(heights, 95)) / max(
            1.0,
            float(np.percentile(heights, 5)),
        )
        if width_ratio > maximum_size_ratio or height_ratio > maximum_size_ratio:
            continue

        target = max(
            ordered,
            key=lambda item: (
                item.detection_count,
                item.last_frame - item.first_frame,
                item.average_confidence,
            ),
        )
        for fragment in ordered:
            if fragment is target:
                continue
            merge_segment_observations(target, fragment)
            removed_ids.add(id(fragment))
        target.first_frame = span_start
        target.last_frame = span_end
        target.tracking = "static"
        target.bbox_keyframes = []

    result = [segment for segment in segments if id(segment) not in removed_ids]
    stabilize_segment_geometry(
        result,
        metadata=metadata,
        cover_padding_px=cover_padding_px,
    )
    return sorted(
        result,
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )


def stabilize_transition_observation_prefixes(
    segments: list[SegmentDraft],
    *,
    shot_boundaries: list[int],
    settle_frames: int,
    metadata: VideoMetadata,
) -> None:
    """Neutralize unstable endpoints created during multi-frame transitions."""
    settle = max(0, settle_frames)
    if settle == 0 or len(shot_boundaries) < 2:
        return
    clusters: list[list[int]] = []
    for boundary in sorted(set(shot_boundaries)):
        if clusters and boundary <= clusters[-1][-1] + 1:
            clusters[-1].append(boundary)
        else:
            clusters.append([boundary])
    transition_ranges = [cluster for cluster in clusters if len(cluster) >= 2]
    for segment in segments:
        transition = next(
            (
                cluster
                for cluster in transition_ranges
                if cluster[0] <= segment.first_frame <= cluster[-1] + 1
            ),
            None,
        )
        if transition is None:
            continue
        observations = normalize_segment_observations(segment)
        if len(observations) < settle + 3:
            continue
        stable_start = segment.first_frame + settle
        stable_candidates = [
            item
            for item in observations
            if stable_start <= item.frame <= stable_start + max(4, settle + 1)
        ]
        prefix = [item for item in observations if item.frame < stable_start]
        if len(stable_candidates) < 3 or not prefix:
            continue
        stable_centers = np.array(
            [bbox_center(item.bbox) for item in stable_candidates],
            dtype=float,
        )
        stable_center = np.median(stable_centers, axis=0)
        median_width = float(np.median([item.bbox.width for item in stable_candidates]))
        median_height = float(np.median([item.bbox.height for item in stable_candidates]))
        stability_threshold = max(10.0, min(median_width, median_height) * 0.12)
        stable_spread = float(
            np.percentile(np.linalg.norm(stable_centers - stable_center, axis=1), 90),
        )
        deviation_threshold = max(18.0, min(median_width, median_height) * 0.30)
        prefix_distances = [
            math.dist(bbox_center(item.bbox), tuple(stable_center))
            for item in prefix
        ]
        if stable_spread > stability_threshold or max(prefix_distances) <= deviation_threshold:
            continue
        replacements = {item.frame for item in prefix}
        stabilized: list[BBoxObservation] = []
        for observation in observations:
            if observation.frame not in replacements:
                stabilized.append(observation)
                continue
            bbox = bbox_from_center(
                float(stable_center[0]),
                float(stable_center[1]),
                observation.bbox.width,
                observation.bbox.height,
                metadata=metadata,
            )
            stabilized.append(
                BBoxObservation(
                    frame=observation.frame,
                    bbox=bbox,
                    confidence=min(observation.confidence, 0.70),
                    source="transition_stabilized",
                ),
            )
        replace_segment_observations(segment, stabilized)


def refine_motion_observations_with_template_tracking(
    *,
    video_path: Path,
    segments: list[SegmentDraft],
    metadata: VideoMetadata,
    match_threshold: float,
    smooth_profile: bool = True,
    row_visibility: RowVisibility | None = None,
) -> None:
    """Refine moving OCR centers against the source pixels at every frame."""
    threshold = min(1.0, max(0.0, match_threshold))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return
    try:
        native_index = row_visibility._template_native_index() if row_visibility is not None else None
        for segment in segments:
            if row_visibility is not None:
                row_visibility._template_lineage.pop(id(segment), None)
            original = tuple(segment.observations) if row_visibility is not None else ()
            pairs = [] if row_visibility is not None else None
            observations = normalize_segment_observations(segment)
            if not raw_observations_show_motion(observations):
                continue
            refined = track_segment_observations(
                cap,
                segment=segment,
                observations=observations,
                metadata=metadata,
                match_threshold=threshold,
                smooth_profile=smooth_profile,
                **({"_lineage_pairs": pairs} if pairs is not None else {}),
            )
            if len(refined) >= 2:
                replace_segment_observations(segment, refined)
                if row_visibility is not None:
                    row_visibility._commit_template_lineage(segment, original, refined, pairs, native_index)
    finally:
        cap.release()


def raw_observations_show_motion(
    observations: list[BBoxObservation],
    *,
    minimum_span_px: float = 18.0,
) -> bool:
    if len(observations) < 3:
        return False
    centers = np.array([bbox_center(item.bbox) for item in observations], dtype=float)
    robust_span = math.hypot(
        float(np.percentile(centers[:, 0], 90) - np.percentile(centers[:, 0], 10)),
        float(np.percentile(centers[:, 1], 90) - np.percentile(centers[:, 1], 10)),
    )
    net_shift = math.dist(tuple(centers[0]), tuple(centers[-1]))
    return (
        max(robust_span, net_shift) >= minimum_span_px
        or has_coherent_motion_interval([tuple(center) for center in centers])
    )


def track_segment_observations(
    cap: cv2.VideoCapture,
    *,
    segment: SegmentDraft,
    observations: list[BBoxObservation],
    metadata: VideoMetadata,
    match_threshold: float,
    smooth_profile: bool = True,
    skip_redundant_matches: bool = True,
    _lineage_pairs: list[tuple[int, BBoxObservation | None, BBoxObservation]] | None = None,
) -> list[BBoxObservation]:
    by_frame = {item.frame: item for item in observations}
    cap.set(cv2.CAP_PROP_POS_FRAMES, segment.first_frame)
    previous_frame: np.ndarray | None = None
    previous_bbox: PixelBBox | None = None
    velocity = np.zeros(2, dtype=float)
    refined: list[BBoxObservation] = []
    for frame_index in range(segment.first_frame, segment.last_frame + 1):
        ok, frame = cap.read()
        if not ok:
            break
        raw = by_frame.get(frame_index)
        if previous_frame is None or previous_bbox is None:
            if raw is not None:
                refined.append(raw)
                previous_bbox = raw.bbox
            previous_frame = frame
            continue

        predicted = raw.bbox if raw is not None else translate_bbox(previous_bbox, velocity, metadata)
        matched_bbox = predicted
        match_score = 0.0
        # These observations win regardless of the template's score or position.
        keep_direct = smooth_profile and skip_redundant_matches and prefer_raw_observation(
            raw, previous_bbox, velocity,
        )
        template = None if keep_direct else crop_frame(previous_frame, previous_bbox)
        if template is not None and template.size:
            match_predicted = PixelBBox(
                predicted.x,
                predicted.y,
                previous_bbox.width,
                previous_bbox.height,
            )
            matched_bbox, match_score = match_template_bbox(
                frame=frame,
                template=template,
                predicted=match_predicted,
                metadata=metadata,
                feature_mode="edges" if smooth_profile else "gray",
            )
        selected = select_tracked_observation(
            frame_index=frame_index,
            raw=raw,
            matched_bbox=matched_bbox,
            match_score=match_score,
            previous_bbox=previous_bbox,
            velocity=velocity,
            metadata=metadata,
            match_threshold=match_threshold,
            prefer_direct_ocr=smooth_profile,
        )
        if selected is not None:
            if _lineage_pairs is not None and selected is not raw:
                _lineage_pairs.append((frame_index, raw, selected))
            previous_center = np.array(bbox_center(previous_bbox), dtype=float)
            selected_center = np.array(bbox_center(selected.bbox), dtype=float)
            measured_velocity = selected_center - previous_center
            velocity = velocity * 0.55 + measured_velocity * 0.45
            previous_bbox = selected.bbox
            refined.append(selected)
        previous_frame = frame
    return refined


def prefer_raw_observation(
    raw: BBoxObservation | None,
    previous_bbox: PixelBBox,
    velocity: np.ndarray,
) -> bool:
    if raw is None:
        return False
    expected_center = np.array(bbox_center(previous_bbox), dtype=float) + velocity
    raw_center = np.array(bbox_center(raw.bbox), dtype=float)
    dimension = max(raw.bbox.width, raw.bbox.height, previous_bbox.width, previous_bbox.height)
    plausible_distance = max(20.0, max(16.0, dimension * 0.45) * 1.45)
    distance = float(np.linalg.norm(raw_center - expected_center))
    return (
        raw.source == "fragment_projection" and distance <= plausible_distance * 1.5
    ) or (
        raw.source in {"ocr", "ocr_recovery"} and raw.confidence >= 0.90
        and (raw.source == "ocr_recovery" or distance <= plausible_distance)
    )


def select_tracked_observation(
    *,
    frame_index: int,
    raw: BBoxObservation | None,
    matched_bbox: PixelBBox,
    match_score: float,
    previous_bbox: PixelBBox,
    velocity: np.ndarray,
    metadata: VideoMetadata,
    match_threshold: float,
    prefer_direct_ocr: bool = True,
) -> BBoxObservation | None:
    if match_score < match_threshold:
        return raw
    if prefer_direct_ocr and prefer_raw_observation(raw, previous_bbox, velocity):
        return raw
    expected_center = np.array(bbox_center(previous_bbox), dtype=float) + velocity
    matched_center = np.array(bbox_center(matched_bbox), dtype=float)
    if raw is None:
        return BBoxObservation(
            frame=frame_index,
            bbox=matched_bbox,
            confidence=match_score,
            source="tracker",
        )
    raw_center = np.array(bbox_center(raw.bbox), dtype=float)
    dimension = max(raw.bbox.width, raw.bbox.height, previous_bbox.width, previous_bbox.height)
    agreement_gate = max(16.0, dimension * 0.45)
    raw_expected_distance = float(np.linalg.norm(raw_center - expected_center))
    match_expected_distance = float(np.linalg.norm(matched_center - expected_center))
    raw_match_distance = float(np.linalg.norm(raw_center - matched_center))
    use_match = (
        raw_match_distance > agreement_gate
        and match_score >= min(0.95, match_threshold + 0.10)
        and match_expected_distance + agreement_gate * 0.25 < raw_expected_distance
    )
    if use_match:
        center = matched_center
        source = "tracker"
        confidence = match_score
    elif raw_match_distance <= agreement_gate:
        tracker_weight = min(0.35, max(0.10, (match_score - match_threshold) * 0.75 + 0.10))
        center = raw_center * (1.0 - tracker_weight) + matched_center * tracker_weight
        source = "ocr_tracker"
        confidence = max(raw.confidence, match_score)
    else:
        return raw
    bbox = bbox_from_center(
        float(center[0]),
        float(center[1]),
        raw.bbox.width,
        raw.bbox.height,
        metadata=metadata,
    )
    return BBoxObservation(frame_index, bbox, confidence, source)


def translate_bbox(
    bbox: PixelBBox,
    velocity: np.ndarray,
    metadata: VideoMetadata,
) -> PixelBBox:
    center = np.array(bbox_center(bbox), dtype=float) + velocity
    return bbox_from_center(
        float(center[0]),
        float(center[1]),
        bbox.width,
        bbox.height,
        metadata=metadata,
    )


def bbox_from_center(
    center_x: float,
    center_y: float,
    width: int,
    height: int,
    *,
    metadata: VideoMetadata,
) -> PixelBBox:
    return clamp_pixel_bbox(
        PixelBBox(
            round_int(center_x - width / 2),
            round_int(center_y - height / 2),
            max(1, width),
            max(1, height),
        ),
        metadata.width,
        metadata.height,
    )


def replace_segment_observations(
    segment: SegmentDraft,
    observations: list[BBoxObservation],
) -> None:
    ordered = sorted(observations, key=lambda item: item.frame)
    segment.observations = ordered
    segment.observed_bboxes = [item.bbox for item in ordered]
    segment.detection_count = len(ordered)
    segment.confidence_sum = sum(item.confidence for item in ordered)


def absorb_overlapping_motion_fragments(
    segments: list[SegmentDraft],
    *,
    metadata: VideoMetadata,
    cover_padding_px: int,
    minimum_overlap_observations: int = 2,
    minimum_match_ratio: float = 0.8,
    maximum_size_ratio: float = 1.8,
) -> list[SegmentDraft]:
    """Absorb short same-text satellites that follow an existing motion path."""
    result = list(segments)
    while True:
        candidates: list[tuple[float, SegmentDraft, SegmentDraft]] = []
        grouped: dict[tuple[int, str], list[SegmentDraft]] = {}
        for segment in result:
            grouped.setdefault(
                (segment.shot_index, normalize_text(segment.text)),
                [],
            ).append(segment)

        for group in grouped.values():
            if len(group) < 2:
                continue
            for left_index, left in enumerate(group[:-1]):
                for right in group[left_index + 1 :]:
                    dominant, fragment = sorted(
                        (left, right),
                        key=lambda item: (
                            item.detection_count,
                            item.last_frame - item.first_frame + 1,
                            item.average_confidence,
                        ),
                        reverse=True,
                    )
                    score = motion_fragment_match_score(
                        dominant,
                        fragment,
                        minimum_overlap_observations=minimum_overlap_observations,
                        minimum_match_ratio=minimum_match_ratio,
                        maximum_size_ratio=maximum_size_ratio,
                    )
                    if score is not None:
                        candidates.append((score, dominant, fragment))

        if not candidates:
            break
        _, dominant, fragment = max(candidates, key=lambda item: item[0])
        merge_segment_observations(dominant, fragment)
        result.remove(fragment)

    stabilize_segment_geometry(
        result,
        metadata=metadata,
        cover_padding_px=cover_padding_px,
    )
    return sorted(
        result,
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )


def motion_fragment_match_score(
    dominant: SegmentDraft,
    fragment: SegmentDraft,
    *,
    minimum_overlap_observations: int,
    minimum_match_ratio: float,
    maximum_size_ratio: float,
    maximum_frame_lag: int = 2,
) -> float | None:
    overlap_start = max(dominant.first_frame, fragment.first_frame)
    overlap_end = min(dominant.last_frame, fragment.last_frame)
    if overlap_end - overlap_start + 1 < minimum_overlap_observations:
        return None

    dominant_observations = normalize_segment_observations(dominant)
    fragment_observations = [
        item
        for item in normalize_segment_observations(fragment)
        if overlap_start <= item.frame <= overlap_end
    ]
    if len(fragment_observations) < minimum_overlap_observations:
        return None

    matched_distances: list[float] = []
    compared = 0
    for observation in fragment_observations:
        predictions = [
            predicted
            for candidate_frame in range(
                observation.frame - max(0, maximum_frame_lag),
                observation.frame + max(0, maximum_frame_lag) + 1,
            )
            if (
                predicted := interpolate_observation_bbox(
                    dominant_observations,
                    candidate_frame,
                )
            )
            is not None
        ]
        if not predictions:
            continue
        predicted = min(
            predictions,
            key=lambda item: pixel_center_distance(item, observation.bbox),
        )
        width_ratio = max(predicted.width, observation.bbox.width) / max(
            1,
            min(predicted.width, observation.bbox.width),
        )
        height_ratio = max(predicted.height, observation.bbox.height) / max(
            1,
            min(predicted.height, observation.bbox.height),
        )
        if width_ratio > maximum_size_ratio or height_ratio > maximum_size_ratio:
            compared += 1
            continue
        distance = pixel_center_distance(predicted, observation.bbox)
        threshold = max(
            12.0,
            max(
                predicted.width,
                predicted.height,
                observation.bbox.width,
                observation.bbox.height,
            )
            * 0.35,
        )
        compared += 1
        if distance <= threshold:
            matched_distances.append(distance / threshold)

    if compared < minimum_overlap_observations:
        return None
    match_ratio = len(matched_distances) / compared
    if match_ratio < minimum_match_ratio:
        return None
    average_distance = sum(matched_distances) / max(1, len(matched_distances))
    return match_ratio - average_distance * 0.1


def interpolate_observation_bbox(
    observations: list[BBoxObservation],
    frame: int,
) -> PixelBBox | None:
    if not observations or frame < observations[0].frame or frame > observations[-1].frame:
        return None
    for observation in observations:
        if observation.frame == frame:
            return observation.bbox
    for previous, following in zip(observations, observations[1:]):
        if previous.frame < frame < following.frame:
            progress = (frame - previous.frame) / max(1, following.frame - previous.frame)
            return interpolate_bbox(previous.bbox, following.bbox, progress)
    return None


def merge_segment_observations(
    target: SegmentDraft,
    source: SegmentDraft,
) -> None:
    by_frame: dict[int, BBoxObservation] = {}
    for observation in [*target.observations, *source.observations]:
        previous = by_frame.get(observation.frame)
        if previous is None or observation.confidence > previous.confidence:
            by_frame[observation.frame] = observation
    if not by_frame:
        for segment in (target, source):
            by_frame[segment.first_frame] = first_segment_observation(segment)
            by_frame[segment.last_frame] = last_segment_observation(segment)

    target.first_frame = min(target.first_frame, source.first_frame)
    target.last_frame = max(target.last_frame, source.last_frame)
    target.observations = sorted(by_frame.values(), key=lambda item: item.frame)
    target.observed_bboxes = [item.bbox for item in target.observations]
    target.detection_count = len(target.observations)
    target.confidence_sum = sum(item.confidence for item in target.observations)
    if target.source != "ocr" and source.source == "ocr":
        target.source = "ocr"


def verify_reveal_glyph_path(
    cap: cv2.VideoCapture, *, first: BBoxObservation, following: BBoxObservation,
    full_width: int, full_height: int, suffix: bool, metadata: VideoMetadata,
) -> list[BBoxObservation] | None:
    """Verify the surviving glyph through a short gap, including the next OCR frame."""
    if not 1 <= following.frame-first.frame <= 3:
        return None
    frame = read_frame(cap,first.frame)
    if frame is None:
        return None
    b = first.bbox
    patch_width = min(b.width,round_int(b.height*1.1))
    patch_box = PixelBBox(b.x+b.width-patch_width if suffix else b.x,b.y,patch_width,b.height)
    template = crop_frame(frame,patch_box)
    if template is None or not template.size:
        return None
    gray = cv2.cvtColor(template,cv2.COLOR_BGR2GRAY)
    if np.count_nonzero(cv2.Canny(gray,40,120)) < max(8,gray.size*.005):
        return None
    end = following.bbox
    end_patch = PixelBBox(end.x+end.width-patch_width if suffix else end.x,
                         round_int(bbox_center(end)[1]-b.height/2),patch_width,b.height)
    if abs(end_patch.x-patch_box.x) < 2:
        return None
    result = []
    for index in range(first.frame+1,following.frame+1):
        frame = read_frame(cap,index)
        if frame is None:
            return None
        predicted = interpolate_bbox(patch_box,end_patch,(index-first.frame)/(following.frame-first.frame))
        matched, score = match_template_bbox(frame=frame,template=template,predicted=predicted,metadata=metadata)
        edge_box, edge_score = match_template_bbox(frame=frame,template=template,predicted=predicted,
                                                  metadata=metadata,feature_mode="edges_strict")
        if (not math.isfinite(score) or not math.isfinite(edge_score)
                or score < .85 or edge_score < .50
                or pixel_center_distance(matched,edge_box) > 3
                or pixel_center_distance(matched,predicted) > max(12,full_height*.30)):
            return None
        if index < following.frame:
            left = matched.x+matched.width-full_width if suffix else matched.x
            result.append(BBoxObservation(index,PixelBBox(left,
                round_int(bbox_center(matched)[1]-full_height/2),full_width,full_height),
                min(.86,score),"fragment_projection"))
    return result


def coalesce_pixel_verified_reveals(
    segments: list[SegmentDraft], *, detections: list[Detection], video_path: Path,
    metadata: VideoMetadata, cover_padding_px: int,
    _protection: tuple[dict[int, tuple[bool, bool]], frozenset[int]] | None = None,
) -> list[SegmentDraft]:
    """Recover a complete caption from prefixes/suffixes revealed by an occluder.

    Geometry is calibrated from full direct readings, not the clipped first box.
    Only source-verified adjoining fragments are joined; no invisible time is added.
    """
    by_text: dict[tuple[int,str],list[Detection]] = {}
    by_frame: dict[tuple[int,int],list[Detection]] = {}
    for d in detections:
        if d.confidence < .85 or "\n" in d.text:
            continue
        if d.source in {"ocr","ocr_recovery"}:
            by_text.setdefault((d.shot_index,cjk_content_text(d.text)),[]).append(d)
        by_frame.setdefault((d.shot_index,d.frame),[]).append(d)
    result = list(segments)
    decisions, protected_parts = _reveal_protection(result) if _protection is None else _protection
    protected = decisions.keys() | protected_parts
    cap = None
    try:
        for target in sorted(result,key=lambda s:len(cjk_content_text(s.text)),reverse=True):
            text = cjk_content_text(target.text)
            if target not in result or id(target) in protected or "\n" in target.text or len(text) < 2:
                continue
            original = normalize_segment_observations(target)
            reference = {o.frame:o.bbox for o in original}
            full = [d for d in by_text.get((target.shot_index,text),[])
                    if d.frame in reference and d.confidence >= .90
                    and bbox_intersection_coverage_of_smaller(d.bbox,reference[d.frame]) >= .8
                    and abs(bbox_center(d.bbox)[1]-bbox_center(reference[d.frame])[1]) <= d.bbox.height*.3]
            if len({d.frame for d in full}) < 2:
                continue
            width = round_int(float(np.median([d.bbox.width for d in full])))
            height = round_int(float(np.median([d.bbox.height for d in full])))
            changed = True
            while changed:
                changed = False
                for part in sorted(result,key=lambda s:s.last_frame,reverse=True):
                    token = cjk_content_text(part.text)
                    if (part is target or id(part) in protected or part.shot_index != target.shot_index or "\n" in part.text
                            or not token or len(token) >= len(text)
                            or part.first_frame >= target.first_frame
                            or part.last_frame >= target.last_frame
                            or target.first_frame-part.last_frame > 3
                            or part.average_confidence < .85):
                        continue
                    suffix = text.endswith(token)
                    if not suffix and not text.startswith(token):
                        continue
                    partial = normalize_segment_observations(part)
                    if len(partial) < 2 or len(original) < 3:
                        continue
                    def project(box, content):
                        if (not .65 <= box.height/max(1,height) <= 1.5
                                or not .55 <= (box.width/max(1,len(content)))/(width/len(text)) <= 1.8):
                            return None
                        if content == text:
                            return PixelBBox(round_int(bbox_center(box)[0]-width/2),
                                round_int(bbox_center(box)[1]-height/2),width,height)
                        left = box.x+box.width-width if text.endswith(content) else box.x
                        return PixelBBox(left,round_int(bbox_center(box)[1]-height/2),width,height)
                    projected = []
                    for item in partial:
                        box = project(item.bbox,token)
                        if box is None:
                            break
                        projected.append(replace(item,bbox=box,confidence=min(.86,item.confidence),source="fragment_projection"))
                    if len(projected) != len(partial):
                        continue
                    corrected = []
                    for item in original:
                        if item.source == "fragment_projection":
                            corrected.append(item)
                            continue
                        rows = [d for d in by_frame.get((target.shot_index,item.frame),[])
                                if cjk_content_text(d.text)
                                and (text.startswith(cjk_content_text(d.text)) or text.endswith(cjk_content_text(d.text)))
                                and bbox_intersection_coverage_of_smaller(d.bbox,item.bbox) >= .8
                                and abs(bbox_center(d.bbox)[1]-bbox_center(item.bbox)[1]) <= height*.3]
                        row = max(rows,key=lambda d:(cjk_content_text(d.text)==text,d.confidence),default=None)
                        box = project(row.bbox,cjk_content_text(row.text)) if row else None
                        corrected.append(replace(item,bbox=box,source="fragment_projection") if box else item)
                    overlap = [(o,interpolate_observation_bbox(corrected,o.frame)) for o in projected
                               if target.first_frame <= o.frame <= target.last_frame]
                    if overlap:
                        agreement = sum(b is not None and pixel_center_distance(o.bbox,b) <= max(12,height*.4)
                                        for o,b in overlap)
                        if agreement / len(overlap) < .8:
                            continue
                    last = partial[-1]
                    next_obs = next((o for o in corrected if o.frame > last.frame),None)
                    if next_obs is None or next_obs.frame-last.frame > 3:
                        continue
                    if abs(bbox_center(projected[-1].bbox)[1]-bbox_center(next_obs.bbox)[1]) > max(10,height*.3):
                        continue
                    movement = next_obs.bbox.x-projected[-1].bbox.x
                    if (suffix and movement <= 0) or (not suffix and movement >= 0):
                        continue
                    if abs(movement)/(next_obs.frame-last.frame) > max(24,height*.6):
                        continue
                    if cap is None:
                        cap = cv2.VideoCapture(str(video_path))
                    if not cap.isOpened():
                        return segments
                    bridge = verify_reveal_glyph_path(cap,first=last,following=next_obs,
                        full_width=width,full_height=height,suffix=suffix,metadata=metadata)
                    if bridge is None:
                        continue
                    combined = {o.frame:o for o in [*projected,*bridge,*corrected]}
                    target.first_frame = part.first_frame
                    replace_segment_observations(target,sorted(combined.values(),key=lambda o:o.frame))
                    original = normalize_segment_observations(target)
                    result.remove(part)
                    changed = True
                    break
    finally:
        if cap is not None:
            cap.release()
    stabilize_segment_geometry(result,metadata=metadata,cover_padding_px=cover_padding_px)
    return sorted(result,key=lambda s:(s.first_frame,s.cover_bbox.y,s.cover_bbox.x))


def _reveal_protection(segments: list[SegmentDraft]) -> tuple[dict[int, tuple[bool, bool]], frozenset[int]]:
    """Freeze R3 witnesses before either reveal stage consumes a draft."""
    fresh = {"ocr", "ocr_recovery"}

    def scoped_samples(segment: SegmentDraft, first: int, last: int) -> dict[int, BBoxObservation]:
        samples: dict[int, BBoxObservation] = {}
        conflicting: set[int] = set()
        for item in segment.observations:
            if not first <= item.frame <= last or item.bbox.width <= 0 or item.bbox.height <= 0:
                continue
            previous = samples.get(item.frame)
            if previous is not None and (previous.bbox, previous.source) != (item.bbox, item.source):
                conflicting.add(item.frame)
            samples[item.frame] = item
        return {frame: item for frame, item in samples.items() if frame not in conflicting}

    def independent_parts(target: SegmentDraft, text: str) -> tuple[bool, bool, set[int]]:
        seed = scoped_samples(target, target.first_frame, target.last_frame)
        if len(seed) < 2:
            return False, False, set()
        prefix, suffix = [], []
        for part in segments:
            if (part is target or part.shot_index != target.shot_index or "\n" in part.text
                    or part.first_frame > target.last_frame or part.last_frame < target.first_frame
                    or part.average_confidence < .85):
                continue
            token = cjk_content_text(part.text)
            if not token or len(token) >= len(text):
                continue
            at_start, at_end = text.startswith(token), text.endswith(token)
            if not (at_start or at_end):
                continue
            samples = {
                frame: item.bbox for frame, item in scoped_samples(
                    part, part.first_frame, part.last_frame,
                ).items() if item.source in fresh
            }
            if at_start and samples:
                prefix.append((part, token, samples))
            if at_end and samples:
                suffix.append((part, token, samples))

        # A seed may keep its identity through exact, consecutive reuse, but
        # neither reuse nor projected geometry votes for either child.
        qualified = set()
        for frame, item in sorted(seed.items()):
            previous = seed.get(frame - 1)
            if item.source in fresh or (
                item.source == "reuse" and frame - 1 in qualified and item.bbox == previous.bbox
            ):
                qualified.add(frame)

        witnesses = []
        duration = target.last_frame - target.first_frame + 1

        def separate(a: PixelBBox, b: PixelBBox, box: PixelBBox) -> bool:
            return (box.x <= a.x and a.x + a.width < b.x and b.x + b.width <= box.x + box.width
                    and a.y <= bbox_center(b)[1] <= a.y + a.height
                    and b.y <= bbox_center(a)[1] <= b.y + b.height
                    and box.y <= min(a.y, b.y)
                    and max(a.y + a.height, b.y + b.height) <= box.y + box.height)

        for left, first, left_samples in prefix:
            for right, last, right_samples in suffix:
                if left is right or len(first) + len(last) > len(text):
                    continue
                common = left_samples.keys() & right_samples.keys()
                frames = {f for f in seed.keys() & common
                          if separate(left_samples[f], right_samples[f], seed[f].bbox)}
                # A short composite read may replace a child inside its own
                # span. Nearby joint reads on both sides can veto absorption,
                # but do not prove that the composite is redundant.
                bracketed = False
                if common:
                    ordered = sorted(common)
                    for f in qualified:
                        if seed[f].source not in fresh:
                            continue
                        lo, hi = bisect_left(ordered, f), bisect_right(ordered, f)
                        if lo == 0 or hi == len(ordered):
                            continue
                        before, after = ordered[lo - 1], ordered[hi]
                        if (max(f - before, after - f) <= duration
                                and separate(left_samples[before], right_samples[before], seed[f].bbox)
                                and separate(left_samples[after], right_samples[after], seed[f].bbox)):
                            bracketed = True
                            break
                if frames or bracketed:
                    witnesses.append((left, right, frames, bracketed))
        members = {id(part) for left, right, frames, bracketed in witnesses
                   if len(frames) >= 2 or bracketed for part in (left, right)}
        if not members:
            return False, False, members
        if len(witnesses) != 1:
            return True, False, members
        left, right, frames, _ = witnesses[0]
        return True, (
            target.text == left.text + right.text
            and len(qualified & frames) == duration
        ), members

    decisions = {}
    protected_parts = set()
    for target in segments:
        text = cjk_content_text(target.text)
        if "\n" in target.text or len(text) < 2 or target.average_confidence < .85:
            continue
        protected, redundant, parts = independent_parts(target, text)
        if protected:
            decisions[id(target)] = protected, redundant
            protected_parts.update(parts)
    return decisions, frozenset(protected_parts)


def coalesce_revealed_caption_fragments(
    segments: list[SegmentDraft], *, metadata: VideoMetadata, cover_padding_px: int,
    _protection: tuple[dict[int, tuple[bool, bool]], frozenset[int]] | None = None,
) -> list[SegmentDraft]:
    """Use visible prefix/suffix anchors when a caption emerges behind an object.

    Unlike screen-edge tracking this needs no canvas boundary. It requires
    literal containment and spatial agreement; it never fills a hidden interval.
    """

    result = list(segments)
    decisions, protected_parts = _reveal_protection(result) if _protection is None else _protection
    eligible = []
    for target in result:
        if "\n" in target.text:
            continue
        text = cjk_content_text(target.text)
        short_name = 3 <= len(text) <= 4 and bool(re.fullmatch(r"[\u3400-\u9fff]{3,4}",target.text))
        if (len(text) < 6 and not short_name) or target.average_confidence < .85:
            continue
        eligible.append((target, text, short_name, decisions.get(id(target), (False, False))))
    for target, text, short_name, (protected, redundant) in sorted(
        eligible, key=lambda item: len(item[1]), reverse=True,
    ):
        if target not in result or id(target) in protected_parts:
            continue
        if protected:
            if redundant and len(normalize_segment_observations(target)) >= 3:
                result.remove(target)
            continue
        changed = True
        while changed:
            changed = False
            observed = normalize_segment_observations(target)
            if len(observed) < 3:
                break
            width = round_int(float(np.median([o.bbox.width for o in observed])))
            height = round_int(float(np.median([o.bbox.height for o in observed])))
            for part in sorted(result, key=lambda s: s.first_frame):
                if (part is target or id(part) in protected_parts or id(part) in decisions
                        or part.shot_index != target.shot_index or "\n" in part.text):
                    continue
                token = cjk_content_text(part.text)
                if not token or len(token) >= len(text) or part.average_confidence < .85:
                    continue
                if short_name and (len(token) < 2 or part.text != token
                                   or min(part.last_frame,target.last_frame)-max(part.first_frame,target.first_frame)+1 < 2
                                   or min(part.average_confidence,target.average_confidence) < .95):
                    continue
                suffix = text.endswith(token)
                if not suffix and not text.startswith(token):
                    continue
                gap = max(part.first_frame-target.last_frame-1, target.first_frame-part.last_frame-1, 0)
                if gap > 0:
                    continue
                partial = normalize_segment_observations(part)
                if len(partial) < 2:
                    continue
                projected = []
                for item in partial:
                    b = item.bbox
                    pitch_ratio = (b.width / len(token)) / max(1, width / len(text))
                    if not .55 <= pitch_ratio <= 1.8 or not .65 <= b.height / max(1,height) <= 1.6:
                        break
                    left = b.x+b.width-width if suffix else b.x
                    projected.append(BBoxObservation(item.frame, PixelBBox(left,round_int(bbox_center(b)[1]-height/2),width,height),
                                                     min(.86,item.confidence),'fragment_projection'))
                if len(projected) != len(partial):
                    continue
                overlaps = [(p, interpolate_observation_bbox(observed,p.frame)) for p in projected
                            if target.first_frame <= p.frame <= target.last_frame]
                if overlaps:
                    good = sum(b is not None and pixel_center_distance(p.bbox,b) <= max(12,height*.35)
                               for p,b in overlaps)
                    if len(overlaps) < 2 or good / len(overlaps) < .8:
                        continue
                else:
                    before = part.last_frame < target.first_frame
                    a, b = (projected[-1],observed[0]) if before else (projected[0],observed[-1])
                    nearby = observed[:8] if before else observed[-8:]
                    speed = robust_endpoint_velocity(nearby,[bbox_center(o.bbox) for o in nearby],from_start=before)
                    predicted = np.array(bbox_center(b.bbox)) + speed*(a.frame-b.frame)
                    if np.linalg.norm(np.array(bbox_center(a.bbox))-predicted) > max(12,height*.5):
                        continue
                    # A stationary independent short label is not a reveal chain.
                    span = np.ptp(np.array([bbox_center(o.bbox) for o in observed]),axis=0)
                    if float(np.max(span)) < 10:
                        continue
                by_frame = {o.frame:o for o in projected}
                by_frame.update({o.frame:o for o in observed})
                target.first_frame = min(target.first_frame,part.first_frame)
                target.last_frame = max(target.last_frame,part.last_frame)
                replace_segment_observations(target,sorted(by_frame.values(),key=lambda o:o.frame))
                result.remove(part)
                changed = True
                break
    stabilize_segment_geometry(result,metadata=metadata,cover_padding_px=cover_padding_px)
    return sorted(result,key=lambda s:(s.first_frame,s.cover_bbox.y,s.cover_bbox.x))


def coalesce_canonical_caption_layouts(
    segments: list[SegmentDraft],
    *,
    metadata: VideoMetadata,
    cover_padding_px: int,
    preserve_membership: bool = False,
) -> list[SegmentDraft]:
    """Join one multiline caption that alternates between parent and line boxes."""
    result = list(segments)
    removed_ids: set[int] = set()
    parent_groups: dict[tuple[int, tuple[str, ...]], list[SegmentDraft]] = {}
    for segment in result:
        lines = canonical_caption_lines(segment.text)
        if preserve_membership and any(re.fullmatch(r"[\uff08(].+[\uff09)]", row.strip()) for row in segment.text.splitlines()):
            # Names/roles are grouped from actual per-frame rows. A later name
            # alone must not extend the lifetime of a vanished role.
            continue
        if len(lines) >= 2:
            parent_groups.setdefault((segment.shot_index, tuple(lines)), []).append(segment)

    for (shot_index, lines), parents in sorted(
        parent_groups.items(),
        key=lambda item: min(segment.first_frame for segment in item[1]),
    ):
        active_parents = [item for item in parents if id(item) not in removed_ids]
        if not active_parents:
            continue
        possible: list[tuple[SegmentDraft, int | None]] = []
        for candidate in result:
            if id(candidate) in removed_ids or candidate.shot_index != shot_index:
                continue
            candidate_lines = canonical_caption_lines(candidate.text)
            if tuple(candidate_lines) == lines:
                possible.append((candidate, None))
                continue
            line_index = caption_component_line_index(candidate.text, list(lines))
            if line_index is None:
                continue
            if any(
                caption_layout_geometry_matches(candidate.anchor_bbox, parent.anchor_bbox)
                for parent in active_parents
            ):
                possible.append((candidate, line_index))

        for family in split_caption_layout_families(possible):
            family_segments = [item[0] for item in family]
            family_parents = [
                item for item, line_index in family
                if line_index is None and item in active_parents
            ]
            component_lines = {
                line_index for _, line_index in family if line_index is not None
            }
            if not family_parents or len(component_lines) < 2:
                continue

            if preserve_membership:
                by_frame = _verified_caption_layout_frames(family, lines, metadata)
                if by_frame is None:
                    continue
            else:
                by_frame = {}
                for family_segment, line_index in family:
                    for observation in normalize_segment_observations(family_segment):
                        by_frame.setdefault(observation.frame, []).append(
                            (observation, line_index, family_segment),
                        )

            target = max(
                family_parents,
                key=lambda item: (
                    item.detection_count,
                    item.last_frame - item.first_frame,
                    item.average_confidence,
                ),
            )
            parent_observations = [
                observation
                for parent in family_parents
                for observation in normalize_segment_observations(parent)
            ]
            full_width = max(
                1,
                round_int(float(np.median([item.bbox.width for item in parent_observations]))),
            )
            full_height = max(
                1,
                round_int(float(np.median([item.bbox.height for item in parent_observations]))),
            )
            parent_center = tuple(
                np.median(
                    np.asarray([bbox_center(item.bbox) for item in parent_observations]),
                    axis=0,
                ),
            )
            merged_observations: list[BBoxObservation] = []
            for frame, frame_items in sorted(by_frame.items()):
                direct_parents = [item[0] for item in frame_items if item[1] is None]
                if direct_parents:
                    merged_observations.append(
                        max(direct_parents, key=lambda item: item.confidence),
                    )
                    continue
                best_by_line: dict[int, tuple[BBoxObservation, SegmentDraft]] = {}
                for observation, line_index, family_segment in frame_items:
                    if line_index is None:
                        continue
                    previous = best_by_line.get(line_index)
                    if previous is None or observation.confidence > previous[0].confidence:
                        best_by_line[line_index] = (observation, family_segment)
                if not best_by_line:
                    continue
                if len(best_by_line) >= 2:
                    union = union_pixel_bboxes(
                        [item[0].bbox for item in best_by_line.values()],
                    )
                    center_x, center_y = bbox_center(union)
                else:
                    observation, component = next(iter(best_by_line.values()))
                    component_center = bbox_center(component.anchor_bbox)
                    observed_center = bbox_center(observation.bbox)
                    center_x = observed_center[0] + parent_center[0] - component_center[0]
                    center_y = observed_center[1] + parent_center[1] - component_center[1]
                bbox = PixelBBox(
                    round_int(center_x - full_width / 2),
                    round_int(center_y - full_height / 2),
                    full_width,
                    full_height,
                )
                merged_observations.append(
                    BBoxObservation(
                        frame=frame,
                        bbox=bbox,
                        confidence=float(np.mean([item[0].confidence for item in best_by_line.values()])),
                        source="layout_union",
                    ),
                )

            if len(merged_observations) < 2:
                continue
            target.text = max(
                family_parents,
                key=lambda item: (
                    len(normalize_edge_fragment_text(item.text)),
                    item.detection_count,
                    item.average_confidence,
                ),
            ).text
            target.first_frame = min(item.first_frame for item in family_segments)
            target.last_frame = max(item.last_frame for item in family_segments)
            replace_segment_observations(target, merged_observations)
            for family_segment in family_segments:
                if family_segment is not target:
                    removed_ids.add(id(family_segment))

    merged = [segment for segment in result if id(segment) not in removed_ids]
    stabilize_segment_geometry(
        merged,
        metadata=metadata,
        cover_padding_px=cover_padding_px,
    )
    return sorted(
        merged,
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )


def _verified_caption_layout_frames(
    family: list[tuple[SegmentDraft, int | None]],
    lines: tuple[str, ...],
    metadata: VideoMetadata,
) -> dict[int, list[tuple[BBoxObservation, int | None, SegmentDraft]]] | None:
    """Require existing parent or unambiguous full child evidence on every frame."""
    row_indices = set(range(len(lines)))
    parent_text = next(segment.text for segment, row in family if row is None)
    rows = parent_text.splitlines()
    if len(rows) != len(lines) or len(set(lines)) != len(lines):
        return None

    by_frame: dict[int, list[tuple[BBoxObservation, int | None, SegmentDraft]]] = {}
    for segment, row in family:
        if segment.text != (parent_text if row is None else rows[row]) or segment.bbox_keyframes:
            return None
        # Normalization can synthesize endpoints; only the supplied observations
        # can justify consuming an original track.
        expected_frame = segment.first_frame
        established = False
        for obs in sorted(segment.observations, key=lambda item: item.frame):
            bbox = obs.bbox
            if (
                obs.frame != expected_frame
                or not (0 <= obs.frame <= segment.last_frame and obs.frame < metadata.frame_count)
                or not (0 <= bbox.x < bbox.x + bbox.width <= metadata.width
                        and 0 <= bbox.y < bbox.y + bbox.height <= metadata.height)
                or not math.isfinite(obs.confidence)
            ):
                return None
            if obs.source in {"ocr", "ocr_recovery"}:
                established = True
            elif obs.source != "reuse" or not established:
                return None
            by_frame.setdefault(obs.frame, []).append((obs, row, segment))
            expected_frame += 1
        if expected_frame != segment.last_frame + 1 or not established:
            return None

    first = min(segment.first_frame for segment, _ in family)
    last = max(segment.last_frame for segment, _ in family)
    if len(by_frame) != last - first + 1:
        return None
    for items in by_frame.values():
        if len(items) == 1 and items[0][1] is None:
            continue
        if len(items) != len(rows) or {row for _, row, _ in items} != row_indices:
            return None
        boxes = [obs.bbox for obs, _, _ in sorted(items, key=lambda item: item[1])]
        for upper, lower in zip(boxes, boxes[1:]):
            if (bbox_center(upper)[1] >= lower.y
                    or bbox_center(lower)[1] <= upper.y + upper.height
                    or horizontal_overlap_ratio(upper, lower) <= 0):
                return None
    return by_frame


def canonical_caption_lines(text: str) -> list[str]:
    return [
        normalized
        for line in text.splitlines()
        for normalized in [normalize_edge_fragment_text(line)]
        if normalized
    ]


def caption_component_line_index(text: str, lines: list[str]) -> int | None:
    candidate = normalize_edge_fragment_text(text)
    if not candidate or "\n" in text:
        return None
    scores: list[tuple[float, int]] = []
    for index, line in enumerate(lines):
        if candidate in line or line in candidate:
            overlap_ratio = min(len(candidate), len(line)) / max(len(candidate), len(line))
            scores.append((0.75 + overlap_ratio * 0.25, index))
            continue
        scores.append((SequenceMatcher(None, candidate, line).ratio(), index))
    score, index = max(scores, default=(0.0, -1))
    return index if score >= 0.58 else None


def caption_layout_geometry_matches(child: PixelBBox, parent: PixelBBox) -> bool:
    child_center = bbox_center(child)
    parent_center = bbox_center(parent)
    inside_vertical_band = (
        parent.y - child.height * 0.6
        <= child_center[1]
        <= parent.y + parent.height + child.height * 0.6
    )
    width_ratio = max(child.width, parent.width) / max(1, min(child.width, parent.width))
    return (
        inside_vertical_band
        and width_ratio <= 5.0
        and (
            horizontal_overlap_ratio(child, parent) >= 0.35
            or abs(child_center[0] - parent_center[0]) <= max(24.0, parent.width * 0.25)
        )
    )


def split_caption_layout_families(
    items: list[tuple[SegmentDraft, int | None]],
) -> list[list[tuple[SegmentDraft, int | None]]]:
    families: list[list[tuple[SegmentDraft, int | None]]] = []
    for item in sorted(items, key=lambda value: (value[0].first_frame, value[0].last_frame)):
        if not families:
            families.append([item])
            continue
        family_end = max(value[0].last_frame for value in families[-1])
        if item[0].first_frame <= family_end + 1:
            families[-1].append(item)
        else:
            families.append([item])
    return families


def union_pixel_bboxes(bboxes: list[PixelBBox]) -> PixelBBox:
    left = min(item.x for item in bboxes)
    top = min(item.y for item in bboxes)
    right = max(item.x + item.width for item in bboxes)
    bottom = max(item.y + item.height for item in bboxes)
    return PixelBBox(left, top, max(1, right - left), max(1, bottom - top))


def coalesce_continuous_static_overlays_across_shots(
    segments: list[SegmentDraft],
    *,
    metadata: VideoMetadata,
    cover_padding_px: int,
) -> list[SegmentDraft]:
    """Join an unchanged overlay split only by an adjacent scene boundary."""
    result: list[SegmentDraft] = []
    for segment in sorted(segments, key=lambda item: (item.first_frame, item.last_frame)):
        joined = False
        for previous in reversed(result):
            gap = segment.first_frame - previous.last_frame - 1
            if gap < 0:
                continue
            if gap > 1:
                continue
            if previous.shot_index == segment.shot_index:
                continue
            if normalize_text(previous.text) != normalize_text(segment.text):
                continue
            previous_observations = normalize_segment_observations(previous)
            segment_observations = normalize_segment_observations(segment)
            if raw_observations_show_motion(previous_observations) or raw_observations_show_motion(
                segment_observations,
            ):
                continue
            height = float(np.median([previous.anchor_bbox.height, segment.anchor_bbox.height]))
            if pixel_center_distance(previous.anchor_bbox, segment.anchor_bbox) > max(8.0, height * 0.1):
                continue
            width_ratio = max(previous.anchor_bbox.width, segment.anchor_bbox.width) / max(
                1,
                min(previous.anchor_bbox.width, segment.anchor_bbox.width),
            )
            height_ratio = max(previous.anchor_bbox.height, segment.anchor_bbox.height) / max(
                1,
                min(previous.anchor_bbox.height, segment.anchor_bbox.height),
            )
            if width_ratio > 1.15 or height_ratio > 1.15:
                continue
            merge_segment_observations(previous, segment)
            previous.tracking = "static"
            previous.bbox_keyframes = []
            joined = True
            break
        if not joined:
            result.append(segment)

    stabilize_segment_geometry(
        result,
        metadata=metadata,
        cover_padding_px=cover_padding_px,
    )
    return sorted(
        result,
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )


EDGE_TEXT_CONFUSIONS = str.maketrans(
    {
        "\u7c73": "\u54aa",
        "\u963f": "\u554a",
        "\u8c61": "\u50cf",
    },
)


def normalize_edge_fragment_text(text: str) -> str:
    return cjk_content_text(text).translate(EDGE_TEXT_CONFUSIONS)


def edge_fragment_texts_match(a: str, b: str) -> bool:
    normalized_a = normalize_edge_fragment_text(a)
    normalized_b = normalize_edge_fragment_text(b)
    if not normalized_a or not normalized_b:
        return False
    if normalized_a in normalized_b or normalized_b in normalized_a:
        return True
    shorter = min(len(normalized_a), len(normalized_b))
    minimum_overlap = max(2, min(4, math.ceil(shorter * 0.45)))
    for size in range(shorter, minimum_overlap - 1, -1):
        if normalized_a[-size:] == normalized_b[:size]:
            return True
        if normalized_b[-size:] == normalized_a[:size]:
            return True
    return SequenceMatcher(None, normalized_a, normalized_b).ratio() >= 0.62


def choose_edge_fragment_text(a: SegmentDraft, b: SegmentDraft) -> str:
    def rank(segment: SegmentDraft) -> tuple[int, int, float]:
        return (
            len(normalize_edge_fragment_text(segment.text)),
            segment.detection_count,
            segment.average_confidence,
        )

    return max((a, b), key=rank).text


def coalesce_edge_clipped_motion_fragments(
    segments: list[SegmentDraft],
    *,
    metadata: VideoMetadata,
    sample_step_frames: int,
    cover_padding_px: int,
    max_gap_frames: int | None = None,
    canonical_motion: bool = True,
) -> list[SegmentDraft]:
    """Join edge fragments while retaining the full caption's motion geometry."""
    if not canonical_motion:
        return coalesce_edge_clipped_motion_fragments_legacy(
            segments,
            metadata=metadata,
            sample_step_frames=sample_step_frames,
            cover_padding_px=cover_padding_px,
        )
    maximum_gap = (
        max(0, sample_step_frames - 1)
        if max_gap_frames is None
        else max(0, max_gap_frames)
    )
    ordered = sorted(
        segments,
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )
    native: dict[int, tuple[list[int], dict[int, BBoxObservation]]] = {}

    def native_samples(segment: SegmentDraft) -> tuple[list[int], dict[int, BBoxObservation]]:
        key = id(segment)
        if key not in native:
            samples: dict[int, BBoxObservation] = {}
            ambiguous: set[int] = set()
            for item in segment.observations:
                if (item.source not in {"ocr", "ocr_recovery"}
                        or not segment.first_frame <= item.frame <= segment.last_frame
                        or item.bbox.width <= 0 or item.bbox.height <= 0):
                    continue
                previous = samples.get(item.frame)
                if previous is not None and previous.bbox != item.bbox:
                    ambiguous.add(item.frame)
                samples[item.frame] = item
            for frame in ambiguous:
                del samples[frame]
            native[key] = sorted(samples), samples
        return native[key]

    def supports_transition(
        canonical: SegmentDraft, fragment: SegmentDraft, *, short_tail: bool,
    ) -> bool:
        # Freeze both tracks' existing measurements before projection can
        # insert synthetic endpoints or carry derived edge geometry forward.
        whole_frames, whole = native_samples(canonical)
        part_frames, part = native_samples(fragment)
        if not whole or not part:
            return False

        def close_frames(frames: list[int], frame: int) -> list[int]:
            step = max(1, sample_step_frames)
            near = frames[bisect_left(frames, frame - step):bisect_right(frames, frame + step)]
            if not near:
                return []
            distance = min(abs(f - frame) for f in near)
            return [f for f in near if abs(f - frame) == distance]

        def speed(frames: list[int], observations: dict[int, BBoxObservation], frame: int, start: bool) -> float:
            index = bisect_left(frames, frame)
            local = frames[index:index + 13] if start else frames[max(0, index - 12):index + 1]
            samples = [observations[f] for f in local]
            return robust_endpoint_velocity(samples, [bbox_center(o.bbox) for o in samples], from_start=start)[0]

        def boxes_overlap(a: PixelBBox, b: PixelBBox) -> bool:
            return (max(a.y, b.y) < min(a.y + a.height, b.y + b.height)
                    and max(a.x, b.x) < min(a.x + a.width, b.x + b.width))

        def matches(fragment_frame: int, canonical_frame: int, *, entering: bool) -> bool:
            # Prefer the samples closest to the handoff, not a distant edge
            # contact elsewhere in an otherwise interior track.
            touching = [f for f in close_frames(part_frames, fragment_frame)
                        if bbox_is_horizontally_clipped(part[f].bbox, metadata)]
            near_whole = close_frames(whole_frames, canonical_frame)
            if not touching or not near_whole:
                return False
            for a_frame in touching:
                part_x = speed(part_frames, part, a_frame, not entering)
                for b_frame in near_whole:
                    whole_x = speed(whole_frames, whole, b_frame, entering)
                    if (abs(whole_x) >= 1 and abs(part_x) >= 1 and whole_x * part_x < 0) or (
                        short_tail and abs(whole_x) < 1
                    ):
                        continue
                    x, y = part[a_frame].bbox, whole[b_frame].bbox
                    if max(x.y, y.y) >= min(x.y + x.height, y.y + y.height):
                        continue
                    if x.x < y.x + y.width and y.x < x.x + x.width:
                        return True
                    # Two separated boxes require displacement in the native
                    # direction; a loose screen-edge test is not continuity.
                    gap = max(x.x - (y.x + y.width), y.x - (x.x + x.width))
                    delta = b_frame - a_frame
                    forward = 1 if y.x >= x.x + x.width else -1
                    reach = max(forward * whole_x * delta, forward * part_x * delta)
                    if reach > 0 and reach >= gap:
                        return True
            return False

        transitions = []
        if fragment.first_frame < canonical.first_frame:
            transitions.append((min(fragment.last_frame, canonical.first_frame), canonical.first_frame, True))
        if fragment.last_frame > canonical.last_frame:
            transitions.append((max(fragment.first_frame, canonical.last_frame), canonical.last_frame, False))
        if not transitions:
            if short_tail or not any(bbox_is_horizontally_clipped(o.bbox, metadata) for o in part.values()):
                return False
            # Deletion needs coverage of the sampled span, including any
            # off-cadence native witness. Reuse/projection cannot fill a hole.
            required = set(range(fragment.first_frame, fragment.last_frame + 1, max(1, sample_step_frames)))
            required.add(fragment.last_frame)
            required.update(o.frame for o in fragment.observations
                            if o.source in {"ocr", "ocr_recovery"}
                            and fragment.first_frame <= o.frame <= fragment.last_frame)
            if not required <= part.keys():
                return False
            fragment_text = normalize_edge_fragment_text(fragment.text)

            def covers(owner: SegmentDraft, samples: dict[int, BBoxObservation]) -> bool:
                if not fragment_text or fragment_text not in normalize_edge_fragment_text(owner.text):
                    return False
                if not part.keys() <= samples.keys():
                    return False
                for frame, item in part.items():
                    a, b = item.bbox, samples[frame].bbox
                    if not boxes_overlap(a, b):
                        return False
                    ax, ay = bbox_center(a)
                    bx, by = bbox_center(b)
                    if not (a.y <= by <= a.y + a.height and b.y <= ay <= b.y + b.height):
                        return False
                    aligned = a.x <= bx <= a.x + a.width and b.x <= ax <= b.x + b.width
                    clipped_subset = (
                        bbox_is_horizontally_clipped(a, metadata)
                        and b.x <= a.x and a.x + a.width <= b.x + b.width
                    )
                    if not (aligned or clipped_subset):
                        return False
                return True

            if not covers(canonical, whole):
                return False
            for other in ordered:
                if (other is canonical or other is fragment or id(other) in removed_ids
                        or other.shot_index != fragment.shot_index
                        or other.first_frame > fragment.first_frame or other.last_frame < fragment.last_frame):
                    continue
                _, alternative = native_samples(other)
                if covers(other, alternative) and (
                    normalize_edge_fragment_text(other.text) != normalize_edge_fragment_text(canonical.text)
                    or any(alternative[f].bbox != whole[f].bbox for f in part)
                ):
                    return False
            return True
        return all(matches(a, b, entering=entering) for a, b, entering in transitions)

    removed_ids: set[int] = set()
    changed = True
    while changed:
        changed = False
        for first in ordered:
            if id(first) in removed_ids:
                continue
            for second in ordered:
                if second is first or id(second) in removed_ids:
                    continue
                if second.shot_index != first.shot_index:
                    continue
                frame_gap = max(
                    first.first_frame - second.last_frame - 1,
                    second.first_frame - first.last_frame - 1,
                    0,
                )
                if frame_gap > maximum_gap:
                    continue

                canonical, fragment = sorted(
                    (first, second),
                    key=lambda item: (
                        len(normalize_edge_fragment_text(item.text)),
                        item.detection_count,
                        item.average_confidence,
                    ),
                    reverse=True,
                )
                if not edge_segments_share_lane(canonical, fragment):
                    continue
                if not edge_segments_touch_horizontal_boundary(
                    canonical,
                    fragment,
                    metadata=metadata,
                ):
                    continue

                canonical_direction = segment_horizontal_direction(canonical)
                fragment_direction = segment_horizontal_direction(fragment)
                if (
                    canonical_direction
                    and fragment_direction
                    and canonical_direction != fragment_direction
                ):
                    continue
                text_matches = edge_fragment_texts_match(canonical.text, fragment.text)
                short_tail = is_short_edge_tail_fragment(
                    canonical,
                    fragment,
                    frame_gap=frame_gap,
                    sample_step_frames=sample_step_frames,
                    metadata=metadata,
                )
                if not text_matches and not short_tail:
                    continue
                if not supports_transition(canonical, fragment, short_tail=short_tail and not text_matches):
                    continue

                projected = project_fragment_onto_canonical_track(
                    canonical,
                    fragment,
                    metadata=metadata,
                )
                if not projected:
                    continue
                canonical.first_frame = min(canonical.first_frame, fragment.first_frame)
                canonical.last_frame = max(canonical.last_frame, fragment.last_frame)
                canonical.text = choose_edge_fragment_text(canonical, fragment)
                replace_segment_observations(canonical, projected)
                if canonical.source != "ocr" and fragment.source == "ocr":
                    canonical.source = "ocr"
                removed_ids.add(id(fragment))
                changed = True
                break
            if changed:
                break

    result = [segment for segment in ordered if id(segment) not in removed_ids]
    stabilize_segment_geometry(
        result,
        metadata=metadata,
        cover_padding_px=cover_padding_px,
    )
    return sorted(
        result,
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )


def coalesce_edge_clipped_motion_fragments_legacy(
    segments: list[SegmentDraft],
    *,
    metadata: VideoMetadata,
    sample_step_frames: int,
    cover_padding_px: int,
) -> list[SegmentDraft]:
    ordered = sorted(
        segments,
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )
    removed_ids: set[int] = set()
    changed = True
    while changed:
        changed = False
        for previous in ordered:
            if id(previous) in removed_ids:
                continue
            previous_last = last_segment_observation(previous)
            previous_first = first_segment_observation(previous)
            previous_dx = bbox_center(previous_last.bbox)[0] - bbox_center(previous_first.bbox)[0]
            for following in ordered:
                if following is previous or id(following) in removed_ids:
                    continue
                if following.shot_index != previous.shot_index:
                    continue
                frame_gap = following.first_frame - previous.last_frame - 1
                if frame_gap < 0 or frame_gap >= max(1, sample_step_frames):
                    continue
                if not edge_fragment_texts_match(previous.text, following.text):
                    continue
                following_first = first_segment_observation(following)
                following_last = last_segment_observation(following)
                previous_center = bbox_center(previous_last.bbox)
                following_center = bbox_center(following_first.bbox)
                row_threshold = max(
                    16.0,
                    max(previous_last.bbox.height, following_first.bbox.height) * 0.65,
                )
                if abs(previous_center[1] - following_center[1]) > row_threshold:
                    continue
                following_dx = (
                    bbox_center(following_last.bbox)[0]
                    - bbox_center(following_first.bbox)[0]
                )
                meaningful_vectors = [
                    value for value in (previous_dx, following_dx) if abs(value) >= 6
                ]
                if (
                    len(meaningful_vectors) == 2
                    and meaningful_vectors[0] * meaningful_vectors[1] < 0
                ):
                    continue
                near_horizontal_edge = any(
                    bbox.x <= max(12, round_int(bbox.height * 0.25))
                    or bbox.x + bbox.width
                    >= metadata.width - max(12, round_int(bbox.height * 0.25))
                    for bbox in (previous_last.bbox, following_first.bbox)
                )
                endpoint_distance = math.dist(previous_center, following_center)
                maximum_distance = max(
                    36.0,
                    previous_last.bbox.height * 1.5,
                    min(previous_last.bbox.width, following_first.bbox.width) * 0.42,
                )
                if endpoint_distance > maximum_distance or not near_horizontal_edge:
                    continue
                canonical_text = choose_edge_fragment_text(previous, following)
                merge_segment_observations(previous, following)
                previous.text = canonical_text
                removed_ids.add(id(following))
                changed = True
                break
            if changed:
                break

    result = [segment for segment in ordered if id(segment) not in removed_ids]
    stabilize_segment_geometry(
        result,
        metadata=metadata,
        cover_padding_px=cover_padding_px,
    )
    return sorted(
        result,
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )


def edge_segments_share_lane(canonical: SegmentDraft, fragment: SegmentDraft) -> bool:
    canonical_center = bbox_center(canonical.anchor_bbox)
    fragment_center = bbox_center(fragment.anchor_bbox)
    canonical_lines = canonical_caption_lines(canonical.text)
    if len(canonical_lines) >= 2 and caption_component_line_index(
        fragment.text,
        canonical_lines,
    ) is not None:
        return (
            canonical.anchor_bbox.y - fragment.anchor_bbox.height * 0.75
            <= fragment_center[1]
            <= canonical.anchor_bbox.y
            + canonical.anchor_bbox.height
            + fragment.anchor_bbox.height * 0.75
        )
    row_threshold = max(
        16.0,
        max(canonical.anchor_bbox.height, fragment.anchor_bbox.height) * 0.75,
    )
    return abs(canonical_center[1] - fragment_center[1]) <= row_threshold


def edge_segments_touch_horizontal_boundary(
    first: SegmentDraft,
    second: SegmentDraft,
    *,
    metadata: VideoMetadata,
) -> bool:
    observations = [
        first_segment_observation(first),
        last_segment_observation(first),
        first_segment_observation(second),
        last_segment_observation(second),
    ]
    return any(
        item.bbox.x <= max(12, round_int(item.bbox.height * 0.35))
        or item.bbox.x + item.bbox.width
        >= metadata.width - max(12, round_int(item.bbox.height * 0.35))
        for item in observations
    )


def segment_horizontal_direction(segment: SegmentDraft) -> int:
    observations = normalize_segment_observations(segment)
    if len(observations) < 2:
        return 0
    centers = [bbox_center(item.bbox) for item in observations]
    deltas = [
        (current[0] - previous[0]) / max(1, current_observation.frame - previous_observation.frame)
        for previous_observation, current_observation, previous, current in zip(
            observations,
            observations[1:],
            centers,
            centers[1:],
        )
        if abs(current[0] - previous[0]) >= 2.0
    ]
    if not deltas:
        return 0
    velocity = float(np.median(deltas))
    return 1 if velocity >= 1.0 else -1 if velocity <= -1.0 else 0


def is_short_edge_tail_fragment(
    canonical: SegmentDraft,
    fragment: SegmentDraft,
    *,
    frame_gap: int,
    sample_step_frames: int,
    metadata: VideoMetadata,
) -> bool:
    fragment_duration = fragment.last_frame - fragment.first_frame + 1
    canonical_text = normalize_edge_fragment_text(canonical.text)
    fragment_text = normalize_edge_fragment_text(fragment.text)
    return (
        frame_gap <= 1
        and fragment_duration <= max(4, sample_step_frames * 4)
        and len(canonical_text) >= 6
        and 1 <= len(fragment_text) <= max(8, len(canonical_text))
        and segment_horizontal_direction(canonical) != 0
        and edge_segments_share_join_boundary(canonical, fragment, metadata=metadata)
    )


def edge_segments_share_join_boundary(
    first: SegmentDraft,
    second: SegmentDraft,
    *,
    metadata: VideoMetadata,
) -> bool:
    if first.last_frame <= second.first_frame:
        first_bbox = last_segment_observation(first).bbox
        second_bbox = first_segment_observation(second).bbox
    elif second.last_frame <= first.first_frame:
        first_bbox = first_segment_observation(first).bbox
        second_bbox = last_segment_observation(second).bbox
    else:
        first_bbox = last_segment_observation(first).bbox
        second_bbox = last_segment_observation(second).bbox

    def edges(bbox: PixelBBox) -> tuple[bool, bool]:
        margin = max(12, round_int(bbox.height * 0.35))
        return (
            bbox.x <= margin,
            bbox.x + bbox.width >= metadata.width - margin,
        )

    first_edges = edges(first_bbox)
    second_edges = edges(second_bbox)
    return any(a and b for a, b in zip(first_edges, second_edges))


def project_fragment_onto_canonical_track(
    canonical: SegmentDraft,
    fragment: SegmentDraft,
    *,
    metadata: VideoMetadata,
) -> list[BBoxObservation]:
    canonical_observations = normalize_segment_observations(canonical)
    fragment_observations = normalize_segment_observations(fragment)
    if not canonical_observations or not fragment_observations:
        return []
    full_width = max(
        1,
        round_int(float(np.percentile([item.bbox.width for item in canonical_observations], 85))),
    )
    full_height = max(
        1,
        round_int(float(np.percentile([item.bbox.height for item in canonical_observations], 60))),
    )
    canonical_centers = reconstruct_full_bbox_centers(
        canonical_observations,
        fixed_width=full_width,
        fixed_height=full_height,
        metadata=metadata,
    )
    canonical_by_frame = {
        observation.frame: (observation, center)
        for observation, center in zip(canonical_observations, canonical_centers)
    }
    fragment_by_frame = {item.frame: item for item in fragment_observations}
    overlap_frames = sorted(set(canonical_by_frame).intersection(fragment_by_frame))
    projected_by_frame = {
        observation.frame: observation for observation in canonical_observations
    }

    if overlap_frames:
        offsets = np.asarray(
            [
                np.subtract(
                    canonical_by_frame[frame][1],
                    bbox_center(fragment_by_frame[frame].bbox),
                )
                for frame in overlap_frames
            ],
            dtype=float,
        )
        offset = np.median(offsets, axis=0)
        for observation in fragment_observations:
            if observation.frame in projected_by_frame:
                continue
            fragment_center = np.asarray(bbox_center(observation.bbox), dtype=float)
            center = fragment_center + offset
            if bbox_is_horizontally_clipped(observation.bbox, metadata):
                center = np.asarray(reconstruct_full_bbox_centers(
                    [observation], fixed_width=full_width, fixed_height=full_height, metadata=metadata,
                )[0])
            projected_by_frame[observation.frame] = projected_motion_observation(
                observation,
                center=center,
                width=full_width,
                height=full_height,
            )
    else:
        fragment_precedes = fragment.last_frame < canonical.first_frame
        endpoint_index = 0 if fragment_precedes else -1
        endpoint_observation = canonical_observations[endpoint_index]
        endpoint_center = np.asarray(canonical_centers[endpoint_index], dtype=float)
        velocity = robust_endpoint_velocity(
            canonical_observations,
            canonical_centers,
            from_start=fragment_precedes,
        )
        projected_fragment_centers = []
        for observation in fragment_observations:
            if bbox_is_horizontally_clipped(observation.bbox, metadata):
                center = np.asarray(reconstruct_full_bbox_centers(
                    [observation], fixed_width=full_width, fixed_height=full_height, metadata=metadata,
                )[0])
            else:
                predicted = endpoint_center + velocity * (observation.frame - endpoint_observation.frame)
                # The full box must still contain the observed partial text.
                # A velocity estimate is only a prior, never evidence that a
                # stationary visible fragment has continued off screen.
                bbox = observation.bbox
                center = np.array([
                    np.clip(predicted[0], bbox.x + min(bbox.width, full_width) - full_width / 2,
                            bbox.x + full_width / 2),
                    bbox_center(bbox)[1],
                ])
            projected_fragment_centers.append((observation.frame, center))
        anchors = sorted([(endpoint_observation.frame, endpoint_center), *projected_fragment_centers],
                         key=lambda item: item[0])
        first_frame = min(canonical.first_frame, fragment.first_frame)
        last_frame = max(canonical.last_frame, fragment.last_frame)
        fill_range = (
            range(first_frame, canonical.first_frame)
            if fragment_precedes
            else range(canonical.last_frame + 1, last_frame + 1)
        )
        fragment_confidence = float(
            np.median([item.confidence for item in fragment_observations]),
        )
        for frame in fill_range:
            center = np.array([np.interp(frame, [item[0] for item in anchors],
                                         [item[1][axis] for item in anchors]) for axis in (0, 1)])
            source_observation = fragment_by_frame.get(
                frame,
                BBoxObservation(
                    frame=frame,
                    bbox=fragment.anchor_bbox,
                    confidence=min(0.78, fragment_confidence),
                    source="fragment_projection",
                ),
            )
            projected_by_frame[frame] = projected_motion_observation(
                source_observation,
                center=center,
                width=full_width,
                height=full_height,
            )

    return sorted(projected_by_frame.values(), key=lambda item: item.frame)


def robust_endpoint_velocity(
    observations: list[BBoxObservation],
    centers: list[tuple[float, float]],
    *,
    from_start: bool,
) -> np.ndarray:
    pairs = list(zip(observations, observations[1:], centers, centers[1:]))
    if from_start:
        pairs = pairs[:12]
    else:
        pairs = pairs[-12:]
    velocities = [
        np.subtract(current_center, previous_center)
        / max(1, current.frame - previous.frame)
        for previous, current, previous_center, current_center in pairs
    ]
    if not velocities:
        return np.zeros(2, dtype=float)
    return np.median(np.asarray(velocities, dtype=float), axis=0)


def projected_motion_observation(
    observation: BBoxObservation,
    *,
    center: np.ndarray,
    width: int,
    height: int,
) -> BBoxObservation:
    return BBoxObservation(
        frame=observation.frame,
        bbox=PixelBBox(
            round_int(float(center[0]) - width / 2),
            round_int(float(center[1]) - height / 2),
            width,
            height,
        ),
        confidence=min(0.86, observation.confidence),
        source="fragment_projection",
    )


def short_label_has_nearby_evidence(segment: SegmentDraft, segments: list[SegmentDraft]) -> bool:
    """Flash cuts must not erase a freshly read label seen again next door.

    This retains separate shot timing; it never fills a gap or creates a track.
    Reused/template frames alone cannot corroborate either side.
    """
    text = normalize_text(segment.text)
    if not text or len(text) > 4 or not all(contains_cjk(char) for char in text):
        return False
    observations = normalize_segment_observations(segment)
    direct = [o for o in observations if o.source in {"ocr", "ocr_recovery"} and o.confidence >= 0.95]
    if not direct or segment.last_frame - segment.first_frame < 2:
        return False
    for other in segments:
        if other is segment or normalize_text(other.text) != text:
            continue
        if other.first_frame > segment.last_frame:
            gap = other.first_frame - segment.last_frame - 1
            endpoint = observations[-1]
            candidates = normalize_segment_observations(other)
        elif other.last_frame < segment.first_frame:
            gap = segment.first_frame - other.last_frame - 1
            endpoint = observations[0]
            candidates = list(reversed(normalize_segment_observations(other)))
        else:
            continue
        if gap > 2 or not candidates:
            continue
        peer = candidates[0]
        if not any(o.source in {"ocr", "ocr_recovery"} and o.confidence >= 0.95 for o in candidates):
            continue
        a, b = endpoint.bbox, peer.bbox
        if (0.8 <= a.width / max(1, b.width) <= 1.25
                and 0.8 <= a.height / max(1, b.height) <= 1.25
                and pixel_center_distance(a, b) <= max(12, min(a.height, b.height) * 0.4)):
            return True
    return False


def filter_keyframe_artifacts(
    segments: list[SegmentDraft],
    *,
    metadata: VideoMetadata,
    sample_step_frames: int,
    single_char_min_evidence_ratio: float,
    keep_low_evidence_single_char: bool,
    single_char_min_duration_frames: int = 9,
    short_label_min_duration_frames: int = 0,
    short_label_min_evidence_ratio: float = 0.0,
    keep_low_evidence_short_label: bool = False,
    corroborate_short_labels: bool = False,
) -> list[SegmentDraft]:
    removed_ids: set[int] = set()
    minimum_ratio = min(1.0, max(0.0, single_char_min_evidence_ratio))
    for segment in segments:
        if keep_low_evidence_single_char:
            break
        text = cjk_content_text(segment.text)
        visible_token = "".join(
            character for character in normalize_text(segment.text) if character.isalnum()
        )
        if len(text) != 1 or len(visible_token) != 1:
            continue
        sampled_duration = max(
            1,
            math.floor((segment.last_frame - segment.first_frame) / max(1, sample_step_frames)) + 1,
        )
        evidence_ratio = segment.detection_count / sampled_duration
        edge_margin = max(8, round_int(segment.cover_bbox.height * 0.2))
        touches_edge = (
            segment.cover_bbox.x <= edge_margin
            or segment.cover_bbox.y <= edge_margin
            or segment.cover_bbox.x + segment.cover_bbox.width >= metadata.width - edge_margin
            or segment.cover_bbox.y + segment.cover_bbox.height >= metadata.height - edge_margin
        )
        belongs_to_chain = any(
            other is not segment
            and other.shot_index == segment.shot_index
            and max(
                other.first_frame - segment.last_frame - 1,
                segment.first_frame - other.last_frame - 1,
                0,
            )
            <= max(2, sample_step_frames * 2)
            and text in cjk_content_text(other.text)
            and abs(bbox_center(other.cover_bbox)[1] - bbox_center(segment.cover_bbox)[1])
            <= max(other.cover_bbox.height, segment.cover_bbox.height)
            for other in segments
        )
        ordered_observations = normalize_segment_observations(segment)
        centers = [bbox_center(item.bbox) for item in ordered_observations]
        path_length = sum(
            math.hypot(current[0] - previous[0], current[1] - previous[1])
            for previous, current in zip(centers, centers[1:])
        )
        net_shift = (
            math.hypot(
                centers[-1][0] - centers[0][0],
                centers[-1][1] - centers[0][1],
            )
            if len(centers) >= 2
            else 0.0
        )
        coherent_short_motion = (
            len(centers) >= 3
            and evidence_ratio >= 0.75
            and net_shift >= max(18.0, segment.cover_bbox.height * 0.5)
            and net_shift / max(1.0, path_length) >= 0.65
        )
        edge_fragment = touches_edge and (belongs_to_chain or coherent_short_motion)
        too_short = sampled_duration < max(0, single_char_min_duration_frames)
        corroborated = corroborate_short_labels and short_label_has_nearby_evidence(segment, segments)
        if too_short and not belongs_to_chain and not coherent_short_motion and not edge_fragment and not corroborated:
            removed_ids.add(id(segment))
            continue
        if (
            segment.average_confidence < 0.75
            and evidence_ratio < minimum_ratio
            and not edge_fragment
            and not belongs_to_chain
            and not corroborated
        ):
            removed_ids.add(id(segment))

    if not keep_low_evidence_short_label and short_label_min_duration_frames > 0:
        short_label_ratio = min(1.0, max(0.0, short_label_min_evidence_ratio))
        for segment in segments:
            if id(segment) in removed_ids or segment.source != "ocr":
                continue
            normalized = "".join(
                character for character in normalize_text(segment.text) if character.isalnum()
            )
            if not normalized or len(normalized) > 3:
                continue
            sampled_duration = max(
                1,
                math.floor(
                    (segment.last_frame - segment.first_frame) / max(1, sample_step_frames),
                )
                + 1,
            )
            if sampled_duration >= short_label_min_duration_frames:
                continue
            direct_observations = sum(
                observation.source != "reuse"
                for observation in normalize_segment_observations(segment)
            )
            evidence_ratio = direct_observations / sampled_duration
            if evidence_ratio >= short_label_ratio:
                continue
            if corroborate_short_labels and short_label_has_nearby_evidence(segment, segments):
                continue
            edge_margin = max(8, round_int(segment.cover_bbox.height * 0.2))
            crosses_horizontal_edge = (
                segment.cover_bbox.x <= edge_margin
                or segment.cover_bbox.x + segment.cover_bbox.width
                >= metadata.width - edge_margin
            )
            if not crosses_horizontal_edge:
                removed_ids.add(id(segment))

    for composite in segments:
        if id(composite) in removed_ids:
            continue
        sampled_duration = max(
            1,
            math.floor((composite.last_frame - composite.first_frame) / max(1, sample_step_frames)) + 1,
        )
        composite_text = normalize_edge_fragment_text(composite.text)
        if sampled_duration > 2 or len(composite_text) < 6:
            continue
        components: list[SegmentDraft] = []
        for candidate in segments:
            if candidate is composite or id(candidate) in removed_ids:
                continue
            if candidate.shot_index != composite.shot_index or candidate.detection_count < 4:
                continue
            temporal_gap = max(
                candidate.first_frame - composite.last_frame - 1,
                composite.first_frame - candidate.last_frame - 1,
                0,
            )
            if temporal_gap > max(2, sample_step_frames * 2):
                continue
            candidate_text = normalize_edge_fragment_text(candidate.text)
            if len(candidate_text) < 3 or candidate_text not in composite_text:
                continue
            if bbox_intersection_coverage_of_smaller(
                composite.cover_bbox,
                candidate.cover_bbox,
            ) < 0.55:
                continue
            components.append(candidate)
        if len(components) < 2:
            continue
        covered_characters = {
            index
            for component in components
            for start in [composite_text.find(normalize_edge_fragment_text(component.text))]
            if start >= 0
            for index in range(start, start + len(normalize_edge_fragment_text(component.text)))
        }
        if len(covered_characters) / len(composite_text) >= 0.65:
            removed_ids.add(id(composite))

    return [segment for segment in segments if id(segment) not in removed_ids]


def coalesce_motion_track_segments(
    segments: list[SegmentDraft],
    *,
    metadata: VideoMetadata,
    sample_step_frames: int,
    max_gap_frames: int,
    cover_padding_px: int,
) -> list[SegmentDraft]:
    """Join adjacent fragments that form one continuous moving text instance."""
    result: list[SegmentDraft] = []
    maximum_gap = max(sample_step_frames, max_gap_frames)
    frame_diagonal = math.hypot(metadata.width, metadata.height)

    for segment in sorted(
        segments,
        key=lambda item: (
            item.first_frame,
            item.last_frame,
            item.cover_bbox.y,
            item.cover_bbox.x,
        ),
    ):
        candidates: list[tuple[float, SegmentDraft]] = []
        segment_first = first_segment_observation(segment)
        for previous in reversed(result):
            gap = segment.first_frame - previous.last_frame - 1
            if gap < 0 or gap > maximum_gap:
                continue
            if previous.shot_index != segment.shot_index:
                continue
            if normalize_text(previous.text) != normalize_text(segment.text):
                continue

            previous_last = last_segment_observation(previous)
            width_ratio = max(
                previous_last.bbox.width,
                segment_first.bbox.width,
            ) / max(1, min(previous_last.bbox.width, segment_first.bbox.width))
            height_ratio = max(
                previous_last.bbox.height,
                segment_first.bbox.height,
            ) / max(1, min(previous_last.bbox.height, segment_first.bbox.height))
            if width_ratio > 2.0 or height_ratio > 2.0:
                continue

            frame_delta = max(1, segment_first.frame - previous_last.frame)
            max_dimension = max(
                previous_last.bbox.width,
                previous_last.bbox.height,
                segment_first.bbox.width,
                segment_first.bbox.height,
            )
            maximum_distance = min(
                frame_diagonal * 0.35,
                max(64.0, frame_delta * 24.0, max_dimension * 1.35),
            )
            distance = pixel_center_distance(
                previous_last.bbox,
                segment_first.bbox,
            )
            if distance > maximum_distance:
                continue
            candidates.append((distance / max(1.0, maximum_distance) + gap * 0.01, previous))

        if not candidates:
            result.append(segment)
            continue

        _, previous = min(candidates, key=lambda item: item[0])
        previous.last_frame = max(previous.last_frame, segment.last_frame)
        previous.confidence_sum += segment.confidence_sum
        previous.detection_count += segment.detection_count
        previous.observed_bboxes.extend(segment.observed_bboxes)
        previous.observations.extend(segment.observations)
        if previous.source != "ocr" and segment.source == "ocr":
            previous.source = "ocr"
        clamp_segment_evidence_to_duration(previous)

    stabilize_segment_geometry(
        result,
        metadata=metadata,
        cover_padding_px=cover_padding_px,
    )
    return sorted(
        result,
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )


def first_segment_observation(segment: SegmentDraft) -> BBoxObservation:
    if segment.observations:
        return min(segment.observations, key=lambda item: item.frame)
    return BBoxObservation(
        frame=segment.first_frame,
        bbox=segment.anchor_bbox,
        confidence=segment.average_confidence,
        source=segment.source,
    )


def last_segment_observation(segment: SegmentDraft) -> BBoxObservation:
    if segment.observations:
        return max(segment.observations, key=lambda item: item.frame)
    return BBoxObservation(
        frame=segment.last_frame,
        bbox=segment.anchor_bbox,
        confidence=segment.average_confidence,
        source=segment.source,
    )


def finalize_motion_tracking(
    segments: list[SegmentDraft],
    *,
    metadata: VideoMetadata,
    cover_padding_px: int,
    motion_profile: str = "smooth",
    smoothing_window: int = 5,
    minimum_shift_px: float = 10.0,
    simplify_tolerance_px: float = 3.0,
    keyframe_density: str = "adaptive",
) -> None:
    if keyframe_density not in {"adaptive", "every-frame"}:
        raise ValueError(f"Unsupported motion keyframe density: {keyframe_density}")
    for segment in segments:
        segment.tracking = "static"
        segment.bbox_keyframes = []
        observations = normalize_segment_observations(segment)
        if len(observations) < 2:
            continue

        size_percentile = 60 if motion_profile == "smooth" else 50
        fixed_width = max(
            1,
            round_int(float(np.percentile([item.bbox.width for item in observations], size_percentile))),
        )
        fixed_height = max(
            1,
            round_int(float(np.percentile([item.bbox.height for item in observations], size_percentile))),
        )
        reconstructed_centers = reconstruct_full_bbox_centers(
            observations,
            fixed_width=fixed_width,
            fixed_height=fixed_height,
            metadata=metadata,
        )
        fast_motion = (
            motion_profile == "smooth"
            and robust_motion_speed(observations, reconstructed_centers) >= 12.0
        )
        centers = smooth_observation_centers(
            observations,
            smoothing_window=3 if fast_motion else smoothing_window,
            reject_outliers=motion_profile == "smooth",
            raw_centers=reconstructed_centers,
            preserve_confident_endpoints=fast_motion,
        )
        centers = smooth_constant_velocity_centers(
            observations,
            centers,
            fast_motion=fast_motion,
        )
        if motion_profile == "smooth":
            detected_centers = [bbox_center(item.bbox) for item in observations]
            edge_directional_motion = edge_path_has_directional_motion(
                observations,
                detected_centers,
                metadata=metadata,
            )
            if not (
                centers_have_smooth_motion(detected_centers)
                or edge_directional_motion
            ):
                continue
            centers = smooth_dominant_axis_centers(
                observations,
                centers,
                force_edge_monotonic=edge_directional_motion,
                metadata=metadata,
            )
        candidates: list[BBoxKeyframe] = []
        for observation, (center_x, center_y) in zip(observations, centers):
            motion_text_bbox = PixelBBox(
                x=round_int(center_x - fixed_width / 2),
                y=round_int(center_y - fixed_height / 2),
                width=fixed_width,
                height=fixed_height,
            )
            motion_cover_bbox = pad_bbox_unbounded(
                motion_text_bbox,
                cover_padding_px,
            )
            text_bbox = clip_pixel_bbox_to_frame(
                motion_text_bbox,
                metadata.width,
                metadata.height,
            )
            candidates.append(
                BBoxKeyframe(
                    frame=observation.frame,
                    text_bbox=text_bbox,
                    cover_bbox=clip_pixel_bbox_to_frame(
                        motion_cover_bbox,
                        metadata.width,
                        metadata.height,
                    ),
                    confidence=observation.confidence,
                    motion_cover_bbox=motion_cover_bbox,
                ),
            )

        if motion_profile == "smooth":
            if not path_has_smooth_motion(candidates):
                continue
        else:
            candidate_centers = [keyframe_motion_center(item) for item in candidates]
            centers_x = [item[0] for item in candidate_centers]
            centers_y = [item[1] for item in candidate_centers]
            motion_span = math.hypot(
                max(centers_x) - min(centers_x),
                max(centers_y) - min(centers_y),
            )
            if motion_span < minimum_shift_px:
                continue

        tolerance = (
            2.0
            if fast_motion
            else 3.0
            if motion_profile == "smooth"
            else simplify_tolerance_px
        )
        keyframes = (
            densify_bbox_keyframes(candidates)
            if keyframe_density == "every-frame"
            else simplify_bbox_keyframes(candidates, tolerance)
        )
        if motion_profile == "smooth" and keyframe_density == "adaptive":
            spaced = enforce_minimum_keyframe_spacing(
                keyframes,
                minimum_frame_gap=1 if fast_motion else 3,
            )
            # Spacing must not erase a turn or exceed the RDP error budget.
            if keyframe_path_error(candidates, spaced) <= tolerance:
                keyframes = spaced
        if len(keyframes) < 2:
            continue
        segment.tracking = "keyframed"
        segment.bbox_keyframes = keyframes
        segment.anchor_bbox = keyframes[0].text_bbox
        segment.cover_bbox = keyframes[0].cover_bbox


def smooth_observation_centers(
    observations: list[BBoxObservation],
    *,
    smoothing_window: int,
    reject_outliers: bool,
    raw_centers: list[tuple[float, float]] | None = None,
    preserve_confident_endpoints: bool = False,
) -> list[tuple[float, float]]:
    raw = raw_centers or [bbox_center(item.bbox) for item in observations]
    if len(raw) <= 2:
        return raw

    filtered = list(raw)
    if reject_outliers:
        median_height = float(np.median([item.bbox.height for item in observations]))
        median_confidence = float(np.median([item.confidence for item in observations]))
        threshold = max(12.0, median_height * 0.35)
        for index in range(1, len(raw) - 1):
            previous = observations[index - 1]
            current = observations[index]
            following = observations[index + 1]
            progress = (current.frame - previous.frame) / max(
                1,
                following.frame - previous.frame,
            )
            expected = (
                raw[index - 1][0] + (raw[index + 1][0] - raw[index - 1][0]) * progress,
                raw[index - 1][1] + (raw[index + 1][1] - raw[index - 1][1]) * progress,
            )
            residual = math.hypot(
                raw[index][0] - expected[0],
                raw[index][1] - expected[1],
            )
            previous_distance = math.dist(raw[index - 1], raw[index])
            following_distance = math.dist(raw[index], raw[index + 1])
            neighbor_distance = math.dist(raw[index - 1], raw[index + 1])
            isolated_spike = (
                neighbor_distance <= threshold
                and previous_distance > threshold * 2
                and following_distance > threshold * 2
            )
            low_confidence = current.confidence < max(0.75, median_confidence - 0.12)
            if residual > threshold and (
                not preserve_confident_endpoints
                or low_confidence
                or isolated_spike
            ):
                filtered[index] = expected

        if len(raw) >= 5:
            if not (preserve_confident_endpoints and observations[0].confidence >= 0.75):
                filtered[0] = smooth_endpoint_center(
                    observations[:3],
                    raw[:3],
                    observations[0].frame,
                    threshold,
                )
            if not (preserve_confident_endpoints and observations[-1].confidence >= 0.75):
                filtered[-1] = smooth_endpoint_center(
                    observations[-3:],
                    raw[-3:],
                    observations[-1].frame,
                    threshold,
                )

    radius = max(0, smoothing_window // 2)
    smoothed: list[tuple[float, float]] = []
    for index, center in enumerate(filtered):
        if index in {0, len(filtered) - 1}:
            smoothed.append(center)
            continue
        start = max(0, index - radius)
        end = min(len(filtered), index + radius + 1)
        neighborhood = filtered[start:end]
        smoothed.append(
            (
                float(np.median([item[0] for item in neighborhood])),
                float(np.median([item[1] for item in neighborhood])),
            ),
        )
    return smoothed


def smooth_constant_velocity_centers(
    observations: list[BBoxObservation],
    centers: list[tuple[float, float]],
    *,
    fast_motion: bool,
) -> list[tuple[float, float]]:
    """Apply a confidence-weighted forward Kalman pass and RTS smoothing pass."""
    if len(observations) < 4 or len(observations) != len(centers):
        return centers
    dimensions = [min(item.bbox.width, item.bbox.height) for item in observations]
    measurement_sigma = max(2.0, float(np.median(dimensions)) * (0.035 if fast_motion else 0.055))
    velocities = [
        np.subtract(current, previous) / max(1, current_observation.frame - previous_observation.frame)
        for previous_observation, current_observation, previous, current in zip(
            observations,
            observations[1:],
            centers,
            centers[1:],
        )
    ]
    accelerations = [
        float(np.linalg.norm(current - previous))
        for previous, current in zip(velocities, velocities[1:])
    ]
    acceleration_sigma = max(
        3.0 if fast_motion else 1.5,
        (float(np.percentile(accelerations, 60)) * 0.65 if accelerations else 0.0),
    )
    first_dt = max(1, observations[1].frame - observations[0].frame)
    first_velocity = np.subtract(centers[1], centers[0]) / first_dt
    state = np.array([centers[0][0], centers[0][1], first_velocity[0], first_velocity[1]], dtype=float)
    covariance = np.diag([measurement_sigma**2, measurement_sigma**2, 400.0, 400.0])
    observation_matrix = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        dtype=float,
    )
    identity = np.eye(4, dtype=float)
    filtered_states = [state.copy()]
    filtered_covariances = [covariance.copy()]
    predicted_states = [state.copy()]
    predicted_covariances = [covariance.copy()]
    transitions = [np.eye(4, dtype=float)]
    for index in range(1, len(observations)):
        dt = max(1, observations[index].frame - observations[index - 1].frame)
        transition = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        noise_input = np.array(
            [[0.5 * dt * dt, 0.0], [0.0, 0.5 * dt * dt], [dt, 0.0], [0.0, dt]],
            dtype=float,
        )
        process_noise = (
            noise_input
            @ np.diag([acceleration_sigma**2, acceleration_sigma**2])
            @ noise_input.T
            + identity * 1e-4
        )
        predicted_state = transition @ state
        predicted_covariance = transition @ covariance @ transition.T + process_noise
        source_multiplier = {
            "reuse": 4.0,
            "bridge": 2.0,
            "tracker": 1.4,
            "fragment_projection": 2.0,
            "layout_union": 1.3,
            "transition_stabilized": 6.0,
        }.get(observations[index].source, 1.0)
        confidence = max(0.2, observations[index].confidence)
        variance = (measurement_sigma * source_multiplier / confidence) ** 2
        measurement_noise = np.diag([variance, variance])
        innovation_covariance = (
            observation_matrix @ predicted_covariance @ observation_matrix.T
            + measurement_noise
        )
        gain = (
            predicted_covariance
            @ observation_matrix.T
            @ np.linalg.pinv(innovation_covariance)
        )
        measurement = np.array(centers[index], dtype=float)
        state = predicted_state + gain @ (measurement - observation_matrix @ predicted_state)
        covariance = (identity - gain @ observation_matrix) @ predicted_covariance
        transitions.append(transition)
        predicted_states.append(predicted_state)
        predicted_covariances.append(predicted_covariance)
        filtered_states.append(state.copy())
        filtered_covariances.append(covariance.copy())

    smoothed_states = [item.copy() for item in filtered_states]
    for index in range(len(observations) - 2, -1, -1):
        smoother_gain = (
            filtered_covariances[index]
            @ transitions[index + 1].T
            @ np.linalg.pinv(predicted_covariances[index + 1])
        )
        smoothed_states[index] = filtered_states[index] + smoother_gain @ (
            smoothed_states[index + 1] - predicted_states[index + 1]
        )
    result = [(float(item[0]), float(item[1])) for item in smoothed_states]
    preserved_indexes = (
        range(len(observations))
        if fast_motion
        else (0, len(observations) - 1)
    )
    for index in preserved_indexes:
        observation = observations[index]
        minimum_confidence = 0.90 if fast_motion else 0.85
        if observation.source in {"ocr", "ocr_recovery"} and observation.confidence >= minimum_confidence:
            result[index] = centers[index]
    return result


def robust_motion_speed(
    observations: list[BBoxObservation],
    centers: list[tuple[float, float]],
) -> float:
    speeds = [
        math.dist(previous_center, current_center)
        / max(1, current.frame - previous.frame)
        for previous, current, previous_center, current_center in zip(
            observations,
            observations[1:],
            centers,
            centers[1:],
        )
    ]
    if not speeds:
        return 0.0
    return float(np.percentile(speeds, 90))


def reconstruct_full_bbox_centers(
    observations: list[BBoxObservation],
    *,
    fixed_width: int,
    fixed_height: int,
    metadata: VideoMetadata,
) -> list[tuple[float, float]]:
    centers: list[tuple[float, float]] = []
    edge_margin = max(3, round_int(fixed_height * 0.12))
    for observation in observations:
        bbox = observation.bbox
        center_x, center_y = bbox_center(bbox)
        if bbox.x <= edge_margin:
            center_x = bbox.x + bbox.width - fixed_width / 2
        elif (
            bbox.x + bbox.width >= metadata.width - edge_margin
        ):
            center_x = bbox.x + fixed_width / 2
        if bbox.y <= edge_margin:
            center_y = bbox.y + bbox.height - fixed_height / 2
        elif (
            bbox.y + bbox.height >= metadata.height - edge_margin
        ):
            center_y = bbox.y + fixed_height / 2
        centers.append((center_x, center_y))
    return centers


def edge_path_has_directional_motion(
    observations: list[BBoxObservation],
    centers: list[tuple[float, float]],
    *,
    metadata: VideoMetadata,
    minimum_net_shift_px: float = 40.0,
) -> bool:
    if len(observations) < 4 or len(centers) < 4:
        return False
    edge_margin = max(
        8,
        round_int(float(np.median([item.bbox.height for item in observations])) * 0.2),
    )
    edge_flags = [
        item.bbox.x <= edge_margin
        or item.bbox.x + item.bbox.width >= metadata.width - edge_margin
        for item in observations
    ]
    robust_full_width = float(
        np.percentile([item.bbox.width for item in observations], 85),
    )
    endpoint_is_clipped = (
        observations[0].bbox.x < 0
        or observations[0].bbox.x + observations[0].bbox.width > metadata.width
        or (edge_flags[0] and observations[0].bbox.width < robust_full_width * 0.93)
    ) or (
        observations[-1].bbox.x < 0
        or observations[-1].bbox.x + observations[-1].bbox.width > metadata.width
        or (edge_flags[-1] and observations[-1].bbox.width < robust_full_width * 0.93)
    )
    if not endpoint_is_clipped:
        return False
    net_x = centers[-1][0] - centers[0][0]
    x_values = np.array([item[0] for item in centers], dtype=float)
    robust_span = float(np.percentile(x_values, 90) - np.percentile(x_values, 10))
    return abs(net_x) >= minimum_net_shift_px and robust_span >= minimum_net_shift_px


def smooth_dominant_axis_centers(
    observations: list[BBoxObservation],
    centers: list[tuple[float, float]],
    *,
    force_edge_monotonic: bool = False,
    metadata: VideoMetadata | None = None,
) -> list[tuple[float, float]]:
    if len(centers) < 5:
        return centers
    x_values = [item[0] for item in centers]
    y_values = [item[1] for item in centers]
    x_span = float(np.percentile(x_values, 90) - np.percentile(x_values, 10))
    y_span = float(np.percentile(y_values, 90) - np.percentile(y_values, 10))
    axis = 0 if x_span >= y_span * 1.35 else 1 if y_span >= x_span * 1.35 else None
    if axis is None or max(x_span, y_span) < 18:
        return centers

    values = x_values if axis == 0 else y_values
    turn_indexes = sustained_direction_turns(values)
    if force_edge_monotonic:
        turn_indexes = confirmed_edge_direction_turns(
            observations,
            values,
            turn_indexes,
            metadata=metadata,
        )
    boundaries = [0, *turn_indexes, len(values) - 1]
    fitted = list(values)
    for start, end in zip(boundaries, boundaries[1:]):
        if end <= start:
            continue
        if force_edge_monotonic and len(boundaries) == 2:
            deltas = [
                current - previous
                for previous, current in zip(values, values[1:])
                if abs(current - previous) >= 1.0
            ]
            direction = 1 if not deltas or float(np.median(deltas)) >= 0 else -1
        else:
            direction = 1 if values[end] >= values[start] else -1
        section = isotonic_regression(values[start : end + 1], increasing=direction > 0)
        fitted[start : end + 1] = section

    result = list(centers)
    for index, value in enumerate(fitted):
        if not force_edge_monotonic and abs(value - values[index]) > 3.0:
            return centers
        if axis == 0:
            result[index] = (value, centers[index][1])
        else:
            result[index] = (centers[index][0], value)
    return result


def confirmed_edge_direction_turns(
    observations: list[BBoxObservation],
    values: list[float],
    candidate_turns: list[int],
    *,
    metadata: VideoMetadata | None,
    minimum_observations: int = 4,
    minimum_shift_px: float = 15.0,
) -> list[int]:
    if metadata is None:
        return []
    confirmed: list[int] = []
    for turn in candidate_turns:
        start = turn + 1
        end = min(len(observations), start + minimum_observations)
        if end - start < minimum_observations:
            continue
        evidence = observations[start:end]
        if not all(
            item.source == "ocr"
            and item.confidence >= 0.80
            and not bbox_is_horizontally_clipped(item.bbox, metadata)
            for item in evidence
        ):
            continue
        if abs(values[end - 1] - values[turn]) < minimum_shift_px:
            continue
        confirmed.append(turn)
    return confirmed


def bbox_is_horizontally_clipped(
    bbox: PixelBBox,
    metadata: VideoMetadata,
) -> bool:
    margin = max(3, round_int(bbox.height * 0.12))
    return bbox.x <= margin or bbox.x + bbox.width >= metadata.width - margin


def sustained_direction_turns(
    values: list[float],
    *,
    minimum_observations: int = 4,
    minimum_shift_px: float = 15.0,
) -> list[int]:
    if len(values) < minimum_observations * 2:
        return []
    net = values[-1] - values[0]
    direction = 1 if net >= 0 else -1
    turns: list[int] = []
    index = 1
    while index + minimum_observations - 1 < len(values):
        end = index + minimum_observations - 1
        shift = values[end] - values[index - 1]
        deltas = [values[pos] - values[pos - 1] for pos in range(index, end + 1)]
        opposite_count = sum(delta * direction <= -2.0 for delta in deltas)
        if shift * direction <= -minimum_shift_px and opposite_count >= minimum_observations - 1:
            turns.append(index - 1)
            direction *= -1
            index = end + 1
            continue
        index += 1
    return turns


def isotonic_regression(values: list[float], *, increasing: bool) -> list[float]:
    multiplier = 1.0 if increasing else -1.0
    blocks: list[list[float]] = []
    for value in values:
        blocks.append([value * multiplier, 1.0])
        while len(blocks) >= 2 and blocks[-2][0] > blocks[-1][0]:
            right = blocks.pop()
            left = blocks.pop()
            weight = left[1] + right[1]
            blocks.append([(left[0] * left[1] + right[0] * right[1]) / weight, weight])
    result: list[float] = []
    for average, weight in blocks:
        result.extend([average * multiplier] * round_int(weight))
    return result[: len(values)]


def smooth_endpoint_center(
    observations: list[BBoxObservation],
    centers: list[tuple[float, float]],
    endpoint_frame: int,
    threshold: float,
) -> tuple[float, float]:
    del observations, endpoint_frame, threshold
    return (
        float(np.median([item[0] for item in centers])),
        float(np.median([item[1] for item in centers])),
    )


def path_has_smooth_motion(
    keyframes: list[BBoxKeyframe],
    *,
    jitter_span_px: float = 18.0,
    strong_span_px: float = 40.0,
    minimum_net_shift_px: float = 20.0,
    minimum_path_efficiency: float = 0.65,
    maximum_reversals: int = 2,
) -> bool:
    if len(keyframes) < 2:
        return False
    centers = [keyframe_motion_center(item) for item in keyframes]
    return centers_have_smooth_motion(
        centers,
        jitter_span_px=jitter_span_px,
        strong_span_px=strong_span_px,
        minimum_net_shift_px=minimum_net_shift_px,
        minimum_path_efficiency=minimum_path_efficiency,
        maximum_reversals=maximum_reversals,
    )


def centers_have_smooth_motion(
    centers: list[tuple[float, float]],
    *,
    jitter_span_px: float = 18.0,
    strong_span_px: float = 40.0,
    minimum_net_shift_px: float = 20.0,
    minimum_path_efficiency: float = 0.65,
    maximum_reversals: int = 2,
) -> bool:
    if len(centers) < 2:
        return False
    # A return trip or a short excursion during a long hold can have almost
    # zero net shift. Judge sustained local movement before whole-track stats.
    if has_coherent_motion_interval(centers, minimum_shift_px=strong_span_px):
        return True
    x_values = np.array([item[0] for item in centers], dtype=float)
    y_values = np.array([item[1] for item in centers], dtype=float)
    robust_span = math.hypot(
        float(np.percentile(x_values, 90) - np.percentile(x_values, 10)),
        float(np.percentile(y_values, 90) - np.percentile(y_values, 10)),
    )
    net_shift = math.hypot(
        centers[-1][0] - centers[0][0],
        centers[-1][1] - centers[0][1],
    )
    effective_span = max(robust_span, net_shift)
    if effective_span < jitter_span_px:
        return False
    path_length = sum(
        math.hypot(current[0] - previous[0], current[1] - previous[1])
        for previous, current in zip(centers, centers[1:])
    )
    efficiency = net_shift / max(1e-6, path_length)
    reversals = count_path_reversals(centers)
    if effective_span >= strong_span_px:
        return (
            reversals <= max(4, maximum_reversals)
            and net_shift >= minimum_net_shift_px
            and efficiency >= 0.35
        )
    return (
        net_shift >= minimum_net_shift_px
        and efficiency >= minimum_path_efficiency
        and reversals <= maximum_reversals
    )


def has_coherent_motion_interval(
    centers: list[tuple[float, float]],
    *,
    minimum_shift_px: float = 40.0,
) -> bool:
    for intervals in (4, 8, 12):
        for start in range(len(centers) - intervals):
            section = centers[start : start + intervals + 1]
            displacement = np.subtract(section[-1], section[0])
            net_shift = float(np.linalg.norm(displacement))
            if net_shift < minimum_shift_px:
                continue
            steps = np.diff(np.asarray(section, dtype=float), axis=0)
            lengths = np.linalg.norm(steps, axis=1)
            if net_shift / max(1e-6, float(lengths.sum())) < 0.80:
                continue
            # At least four observations must corroborate the movement. A
            # single bad bbox surrounded by repeated frames is not a path.
            along_path = steps @ (displacement / net_shift)
            if int(np.count_nonzero(along_path >= 2.0)) >= 3:
                return True
    return False


def count_path_reversals(centers: list[tuple[float, float]]) -> int:
    vectors = [
        (current[0] - previous[0], current[1] - previous[1])
        for previous, current in zip(centers, centers[1:])
        if math.hypot(current[0] - previous[0], current[1] - previous[1]) >= 2.0
    ]
    reversals = 0
    for previous, current in zip(vectors, vectors[1:]):
        previous_length = math.hypot(*previous)
        current_length = math.hypot(*current)
        dot = previous[0] * current[0] + previous[1] * current[1]
        if dot < -0.25 * previous_length * current_length:
            reversals += 1
    return reversals


def normalize_segment_observations(
    segment: SegmentDraft,
) -> list[BBoxObservation]:
    by_frame: dict[int, BBoxObservation] = {}
    for observation in segment.observations:
        if not segment.first_frame <= observation.frame <= segment.last_frame:
            continue
        previous = by_frame.get(observation.frame)
        if previous is None or observation.confidence >= previous.confidence:
            by_frame[observation.frame] = observation

    if not by_frame:
        fallback = BBoxObservation(
            frame=segment.first_frame,
            bbox=segment.anchor_bbox,
            confidence=segment.average_confidence,
            source=segment.source,
        )
        by_frame[segment.first_frame] = fallback

    ordered = sorted(by_frame.values(), key=lambda item: item.frame)
    if ordered[0].frame != segment.first_frame:
        first = ordered[0]
        ordered.insert(
            0,
            BBoxObservation(
                frame=segment.first_frame,
                bbox=first.bbox,
                confidence=first.confidence,
                source=first.source,
            ),
        )
    if ordered[-1].frame != segment.last_frame:
        last = ordered[-1]
        ordered.append(
            BBoxObservation(
                frame=segment.last_frame,
                bbox=last.bbox,
                confidence=last.confidence,
                source=last.source,
            ),
        )
    return ordered


def simplify_bbox_keyframes(
    keyframes: list[BBoxKeyframe],
    tolerance_px: float,
) -> list[BBoxKeyframe]:
    if len(keyframes) <= 2:
        return keyframes
    keep = {0, len(keyframes) - 1}

    def simplify_range(start_index: int, end_index: int) -> None:
        if end_index - start_index <= 1:
            return
        start = keyframes[start_index]
        end = keyframes[end_index]
        start_center = keyframe_motion_center(start)
        end_center = keyframe_motion_center(end)
        duration = max(1, end.frame - start.frame)
        maximum_error = -1.0
        maximum_index = -1
        for index in range(start_index + 1, end_index):
            current = keyframes[index]
            progress = (current.frame - start.frame) / duration
            expected_x = start_center[0] + (end_center[0] - start_center[0]) * progress
            expected_y = start_center[1] + (end_center[1] - start_center[1]) * progress
            current_center = keyframe_motion_center(current)
            error = math.hypot(
                current_center[0] - expected_x,
                current_center[1] - expected_y,
            )
            if error > maximum_error:
                maximum_error = error
                maximum_index = index
        if maximum_index >= 0 and maximum_error > max(0.0, tolerance_px):
            keep.add(maximum_index)
            simplify_range(start_index, maximum_index)
            simplify_range(maximum_index, end_index)

    simplify_range(0, len(keyframes) - 1)
    return [keyframe for index, keyframe in enumerate(keyframes) if index in keep]


def densify_bbox_keyframes(keyframes: list[BBoxKeyframe]) -> list[BBoxKeyframe]:
    if len(keyframes) < 2:
        return keyframes
    dense: list[BBoxKeyframe] = []
    for start, end in zip(keyframes, keyframes[1:]):
        if not dense:
            dense.append(start)
        duration = max(1, end.frame - start.frame)
        for frame in range(start.frame + 1, end.frame):
            progress = (frame - start.frame) / duration
            start_motion = start.motion_cover_bbox or start.text_bbox
            end_motion = end.motion_cover_bbox or end.text_bbox
            dense.append(
                BBoxKeyframe(
                    frame=frame,
                    text_bbox=interpolate_bbox(start.text_bbox, end.text_bbox, progress),
                    cover_bbox=interpolate_bbox(start.cover_bbox, end.cover_bbox, progress),
                    confidence=start.confidence
                    + (end.confidence - start.confidence) * progress,
                    motion_cover_bbox=interpolate_bbox(start_motion, end_motion, progress),
                ),
            )
        dense.append(end)
    return dense


def keyframe_motion_center(keyframe: BBoxKeyframe) -> tuple[float, float]:
    return bbox_center(keyframe.motion_cover_bbox or keyframe.text_bbox)


def keyframe_path_error(
    observations: list[BBoxKeyframe],
    keyframes: list[BBoxKeyframe],
) -> float:
    if not keyframes:
        return float("inf")
    index = 0
    maximum = 0.0
    for observation in observations:
        while index + 1 < len(keyframes) and keyframes[index + 1].frame < observation.frame:
            index += 1
        before = keyframes[index]
        after = keyframes[min(index + 1, len(keyframes) - 1)]
        progress = (observation.frame - before.frame) / max(1, after.frame - before.frame)
        start = keyframe_motion_center(before)
        end = keyframe_motion_center(after)
        expected = tuple(a + (b - a) * progress for a, b in zip(start, end))
        maximum = max(maximum, math.dist(keyframe_motion_center(observation), expected))
    return maximum


def enforce_minimum_keyframe_spacing(
    keyframes: list[BBoxKeyframe],
    *,
    minimum_frame_gap: int,
) -> list[BBoxKeyframe]:
    if len(keyframes) <= 2 or minimum_frame_gap <= 1:
        return keyframes
    result = [keyframes[0]]
    for keyframe in keyframes[1:-1]:
        if keyframe.frame - result[-1].frame >= minimum_frame_gap:
            result.append(keyframe)
    final = keyframes[-1]
    if final.frame - result[-1].frame < minimum_frame_gap and len(result) > 1:
        result.pop()
    result.append(final)
    return result


def limit_monotonic_keyframes(
    keyframes: list[BBoxKeyframe],
    *,
    maximum_count: int,
) -> list[BBoxKeyframe]:
    if len(keyframes) <= maximum_count or maximum_count < 2:
        return keyframes
    centers = [keyframe_motion_center(item) for item in keyframes]
    if count_path_reversals(centers) > 1:
        return keyframes
    selected = {
        round_int(index * (len(keyframes) - 1) / (maximum_count - 1))
        for index in range(maximum_count)
    }
    selected.update({0, len(keyframes) - 1})
    return [item for index, item in enumerate(keyframes) if index in selected]


def bbox_center(bbox: PixelBBox) -> tuple[float, float]:
    return (bbox.x + bbox.width / 2, bbox.y + bbox.height / 2)


def suppress_duplicate_segments(
    segments: list[SegmentDraft], *, preserve_membership: bool = False,
) -> list[SegmentDraft]:
    native_cache: dict[int, dict[int, PixelBBox] | None] = {}

    def fresh_boxes(segment: SegmentDraft) -> dict[int, PixelBBox] | None:
        key = id(segment)
        if key not in native_cache:
            boxes: dict[int, PixelBBox] = {}
            for observation in segment.observations:
                box = observation.bbox
                if (observation.source != "ocr" or not segment.first_frame <= observation.frame <= segment.last_frame
                        or box.width <= 0 or box.height <= 0
                        or not 0 < observation.confidence <= 1):
                    continue
                if observation.frame in boxes and boxes[observation.frame] != box:
                    native_cache[key] = None
                    return None
                boxes[observation.frame] = box
            native_cache[key] = boxes
        return native_cache[key]

    def parallel_native_tracks(a: SegmentDraft, b: SegmentDraft) -> bool:
        left, right = fresh_boxes(a), fresh_boxes(b)
        if not left or not right:
            return False
        shared = left.keys() & right.keys()
        if len(shared) < 2:
            return False
        direction = None
        for frame in shared:
            x, y = left[frame], right[frame]
            vertical = x.height > x.width and y.height > y.width
            horizontal = x.width > x.height and y.width > y.height
            if not vertical and not horizontal:
                return False
            ax, ay = bbox_center(x)
            bx, by = bbox_center(y)
            across, along = (bx - ax, by - ay) if vertical else (by - ay, bx - ax)
            across_sizes = (x.width, y.width) if vertical else (x.height, y.height)
            along_sizes = (x.height, y.height) if vertical else (x.width, y.width)
            # The long axes must be alongside each other, with neither center
            # inside the other's cross-axis span, in a stable order.
            if 2 * abs(across) <= max(across_sizes) or 2 * abs(along) >= min(along_sizes):
                return False
            layout = vertical, across > 0
            if direction is not None and direction != layout:
                return False
            direction = layout
        return True

    ranked = sorted(
        segments,
        key=lambda segment: (
            segment.source != "ocr",
            -segment.detection_count,
            -(segment.last_frame - segment.first_frame + 1),
            -segment.average_confidence,
            segment.first_frame,
        ),
    )
    kept: list[SegmentDraft] = []
    for segment in ranked:
        duplicate = next(
            (
                existing
                for existing in kept
                if not (preserve_membership and (
                    existing.text.count("\n") != segment.text.count("\n")
                    or short_label_content_conflicts(existing.text, segment.text)
                )) and segments_are_duplicates(existing, segment)
                and not (preserve_membership and parallel_native_tracks(existing, segment))
            ),
            None,
        )
        if duplicate is None:
            kept.append(segment)
    return sorted(
        kept,
        key=lambda item: (item.first_frame, item.cover_bbox.y, item.cover_bbox.x),
    )


def segments_are_duplicates(a: SegmentDraft, b: SegmentDraft) -> bool:
    if a.shot_index != b.shot_index:
        return False
    overlap_start = max(a.first_frame, b.first_frame)
    overlap_end = min(a.last_frame, b.last_frame)
    if overlap_end < overlap_start:
        return False
    overlap_frames = overlap_end - overlap_start + 1
    shorter_duration = max(
        1,
        min(a.last_frame - a.first_frame + 1, b.last_frame - b.first_frame + 1),
    )
    temporal_overlap_ratio = overlap_frames / shorter_duration
    candidate_duration = max(1, b.last_frame - b.first_frame + 1)
    candidate_overlap_ratio = overlap_frames / candidate_duration
    if candidate_overlap_ratio < 0.75:
        return False
    coverage = bbox_intersection_coverage_of_smaller(a.cover_bbox, b.cover_bbox)
    similarity = text_similarity(a.text, b.text)
    normalized_a = normalize_text(a.text)
    normalized_b = normalize_text(b.text)
    content_a = cjk_content_text(a.text)
    content_b = cjk_content_text(b.text)
    if (normalized_a == normalized_b or content_a == content_b) and coverage >= 0.45:
        return True
    cjk_count_a = len(CJK_RE.findall(normalized_a))
    cjk_count_b = len(CJK_RE.findall(normalized_b))
    longer, shorter = (a, b) if cjk_count_a >= cjk_count_b else (b, a)
    longer_count = max(cjk_count_a, cjk_count_b)
    shorter_count = min(cjk_count_a, cjk_count_b)
    longer_area = longer.cover_bbox.width * longer.cover_bbox.height
    shorter_area = shorter.cover_bbox.width * shorter.cover_bbox.height
    contained_fragment = (
        longer_count >= 4
        and shorter_count <= max(3, math.floor(longer_count * 0.45))
        and coverage >= 0.72
        and shorter_area <= longer_area * 0.78
        and longer.detection_count >= shorter.detection_count * 2
    )
    if contained_fragment:
        return True
    if temporal_overlap_ratio < 0.55:
        return False
    text_containment = (
        normalized_a in normalized_b
        or normalized_b in normalized_a
        or (content_a and content_a in content_b)
        or (content_b and content_b in content_a)
    )
    if text_containment and coverage >= 0.52:
        return True
    compact_same_geometry = (
        len(normalize_text(a.text)) <= 4
        and len(normalize_text(b.text)) <= 4
        and coverage >= 0.76
    )
    if compact_same_geometry:
        return True
    if similarity < 0.6:
        return False
    if coverage >= 0.45:
        return True
    max_dimension = max(
        a.cover_bbox.width,
        a.cover_bbox.height,
        b.cover_bbox.width,
        b.cover_bbox.height,
    )
    return pixel_center_distance(a.cover_bbox, b.cover_bbox) <= max(16.0, max_dimension * 0.22)


def build_ocr_timeline_payload(
    metadata: VideoMetadata,
    segments: list[SegmentDraft],
    *,
    sample_step_frames: int,
    shot_boundaries: list[int],
    tracking_mode: str = "static",
    motion_profile: str = "smooth",
    motion_keyframe_density: str = "adaptive",
    partial: bool = False,
) -> dict[str, Any]:
    tracking_note = (
        "Moving text uses linear position bbox_keyframes; static text keeps a single bbox."
        if tracking_mode == "keyframes"
        else "No keyframes are generated; moving labels are split into static cover segments when exposure threshold is crossed."
    )
    return {
        "type": "chinese-ocr-localization-timeline-v1",
        "video": {
            "filename": metadata.filename,
            "source_path": metadata.source_path,
            "source_file_size_bytes": metadata.source_file_size_bytes,
            "width": metadata.width,
            "height": metadata.height,
            "duration_seconds": round_float(metadata.duration_seconds),
            "duration_microseconds": round(metadata.duration_seconds * 1_000_000),
            "frame_rate": round_float(metadata.fps),
            "total_frames": metadata.frame_count,
            "frame_indexing": "zero-based",
            "timing_mode": "constant-frame-rate",
            "frame_rate_mode": "constant",
            "pixel_aspect_ratio": None,
            "rotation_degrees": 0,
            "display_matrix": None,
            "analysis_stream": {
                "width": metadata.width,
                "height": metadata.height,
            },
            "coordinate_mapping": {
                "target_width": metadata.width,
                "target_height": metadata.height,
                "scale_x": 1.0,
                "scale_y": 1.0,
                "offset_x": 0.0,
                "offset_y": 0.0,
                "rotation_degrees": 0,
                "mapping_mode": "identity",
            },
        },
        "coordinate_system": {
            "origin": "top-left",
            "unit": "pixel",
            "x_direction": "right",
            "y_direction": "down",
            "bbox_extent": "[x, x + width) x [y, y + height)",
        },
        "analysis": {
            "engine": "local-paddleocr",
            "sample_step_frames": sample_step_frames,
            **(
                {"motion_profile": motion_profile}
                if tracking_mode == "keyframes"
                else {}
            ),
            **(
                {"motion_keyframe_density": motion_keyframe_density}
                if tracking_mode == "keyframes"
                else {}
            ),
            "shot_boundaries": shot_boundaries,
            "partial": partial,
            "notes": [
                "Generated by local PaddleOCR; manually review low-confidence and needs_review rows.",
                tracking_note,
            ],
        },
        "segments": [
            serialize_ocr_timeline_segment(
                segment,
                metadata,
                sample_step_frames=sample_step_frames,
            )
            for segment in segments
        ],
    }


def serialize_ocr_timeline_segment(
    segment: SegmentDraft,
    metadata: VideoMetadata,
    *,
    sample_step_frames: int = 1,
) -> dict[str, Any]:
    confidence = segment.average_confidence
    sampled_duration = max(
        1,
        math.floor(
            (segment.last_frame - segment.first_frame) / max(1, sample_step_frames),
        )
        + 1,
    )
    source_counts: dict[str, int] = {}
    for observation in normalize_segment_observations(segment):
        source_counts[observation.source] = source_counts.get(observation.source, 0) + 1
    # A reused observation has passed both whole-frame and text-ROI change
    # checks, so it is useful persistence evidence but weaker than a fresh OCR
    # or pixel-tracker measurement.
    evidence_count = sum(
        count * (0.5 if source == "reuse" else 1.0)
        for source, count in source_counts.items()
    )
    evidence_ratio = min(1.0, evidence_count / sampled_duration)
    verified = (
        confidence >= 0.65
        and segment.detection_count >= 2
        and evidence_ratio >= 0.45
    )
    payload: dict[str, Any] = {
        "id": segment.id,
        "text": segment.text,
        "first_visible_frame": segment.first_frame,
        "last_visible_frame": segment.last_frame,
        "start_time": round_float(segment.first_frame / metadata.fps),
        "end_time": round_float((segment.last_frame + 1) / metadata.fps),
        "tracking": segment.tracking,
        "text_bbox": bbox_to_dict(segment.anchor_bbox),
        "cover_bbox": bbox_to_dict(segment.cover_bbox),
        "bbox_keyframes": [
            {
                "frame": keyframe.frame,
                "time": round_float(keyframe.frame / metadata.fps),
                "text_bbox": bbox_to_dict(keyframe.text_bbox),
                "cover_bbox": bbox_to_dict(keyframe.cover_bbox),
                **(
                    {"motion_cover_bbox": bbox_to_dict(keyframe.motion_cover_bbox)}
                    if keyframe.motion_cover_bbox is not None
                    else {}
                ),
                "confidence": round_float(keyframe.confidence),
            }
            for keyframe in segment.bbox_keyframes
        ],
        "ocr_confidence": confidence_label(confidence),
        "localization_confidence": confidence_label(confidence),
        "evidence_source": segment.source,
        "detection_count": segment.detection_count,
        "evidence_ratio": round_float(evidence_ratio),
        "observation_source_counts": source_counts,
        "status": "verified" if verified else "needs_review",
    }
    return payload


def build_openreel_complete_ai_payload(
    metadata: VideoMetadata,
    segments: list[SegmentDraft],
) -> dict[str, Any]:
    return {
        "type": "openreel-complete-ai-localization",
        "sourceLanguage": "zh",
        "targetLanguage": "vi",
        "segments": [serialize_openreel_segment(segment, metadata) for segment in segments],
    }


def serialize_openreel_segment(
    segment: SegmentDraft,
    metadata: VideoMetadata,
) -> dict[str, Any]:
    moving = segment.tracking == "keyframed" and len(segment.bbox_keyframes) >= 2
    motion_samples = (
        [
            {
                "time": round_float(keyframe.frame / metadata.fps),
                "bbox": normalize_bbox(keyframe.cover_bbox, metadata),
                "confidence": round_float(keyframe.confidence),
            }
            for keyframe in segment.bbox_keyframes
        ]
        if moving
        else []
    )
    payload: dict[str, Any] = {
        "id": segment.id,
        "sourceText": segment.text,
        "translatedText": "",
        "startTime": round_float(segment.first_frame / metadata.fps),
        "endTime": round_float((segment.last_frame + 1) / metadata.fps),
        "bbox": normalize_bbox(segment.cover_bbox, metadata),
        "originalBbox": normalize_bbox(segment.anchor_bbox, metadata),
        "sourceMaskBbox": normalize_bbox(segment.cover_bbox, metadata),
        "maskMode": "background",
        "confidence": round_float(segment.average_confidence),
        "enabled": True,
        "reviewed": False,
        "stylePreset": "meme-white-black",
        "motionStatus": "moving" if moving else "static",
        "motionSamples": motion_samples,
    }
    if moving:
        payload["motionSampleCount"] = len(motion_samples)
    return payload


def text_similarity(a: str, b: str) -> float:
    normalized_a = normalize_text(a)
    normalized_b = normalize_text(b)
    if normalized_a == normalized_b:
        return 1.0
    if not normalized_a or not normalized_b:
        return 0.0
    if normalized_a in normalized_b or normalized_b in normalized_a:
        return min(len(normalized_a), len(normalized_b)) / max(
            len(normalized_a),
            len(normalized_b),
        )
    return SequenceMatcher(None, normalized_a, normalized_b).ratio()


def texts_are_temporal_variants(a: str, b: str) -> bool:
    normalized_a = normalize_text(a)
    normalized_b = normalize_text(b)
    if not normalized_a or not normalized_b:
        return False
    similarity = text_similarity(normalized_a, normalized_b)
    if similarity >= 0.8:
        return True

    # Long lines often lose or corrupt one short portion while the same pixels
    # stay on screen. Spatial and shot checks are intentionally left to the
    # temporal caller so this relaxed text threshold cannot join distant text.
    if len(normalized_a) >= 6 and len(normalized_b) >= 6 and similarity >= 0.72:
        return True

    # Short CJK labels are commonly misread by one character, for example
    # 爸爸 -> 爸备 / 备爸. Treat them as variants only when they share visible
    # CJK characters; bbox/time proximity is checked by the caller.
    if len(normalized_a) <= 4 and len(normalized_b) <= 4:
        chars_a = set(CJK_RE.findall(normalized_a))
        chars_b = set(CJK_RE.findall(normalized_b))
        if not chars_a or not chars_b:
            return False
        shared = len(chars_a.intersection(chars_b))
        return shared / max(1, min(len(chars_a), len(chars_b))) >= 0.5

    return False


def short_label_content_conflicts(a: str, b: str) -> bool:
    """A shared character is not evidence that two names/roles mean the same thing."""
    rows_a, rows_b = a.splitlines(), b.splitlines()
    if len(rows_a) != len(rows_b):
        return False
    for row_a, row_b in zip(rows_a, rows_b):
        if (repeated_cjk_run(row_a) and repeated_cjk_run(row_a) == repeated_cjk_run(row_b)
                and len(normalize_text(row_a)) != len(normalize_text(row_b))):
            return True
        ca = "".join(char for char in row_a if char.isalnum())
        cb = "".join(char for char in row_b if char.isalnum())
        if ca != cb and 1 <= len(ca) <= 4 and 1 <= len(cb) <= 4:
            return True
        digits_a, digits_b = re.findall(r"\d+", row_a), re.findall(r"\d+", row_b)
        if digits_a and digits_b and digits_a != digits_b:
            return True
    return False


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower())


def cjk_content_text(text: str) -> str:
    return "".join(CJK_RE.findall(normalize_text(text)))


def contains_cjk(text: str) -> bool:
    return bool(CJK_RE.search(text))


def bbox_iou(a: PixelBBox, b: PixelBBox) -> float:
    left = max(a.x, b.x)
    top = max(a.y, b.y)
    right = min(a.x + a.width, b.x + b.width)
    bottom = min(a.y + a.height, b.y + b.height)
    intersection = max(0, right - left) * max(0, bottom - top)
    if intersection <= 0:
        return 0.0
    union = a.width * a.height + b.width * b.height - intersection
    return intersection / union if union > 0 else 0.0


def bbox_intersection_coverage_of_smaller(a: PixelBBox, b: PixelBBox) -> float:
    intersection = bbox_intersection_area(a, b)
    smaller_area = max(1, min(a.width * a.height, b.width * b.height))
    return intersection / smaller_area


def pixel_center_distance(a: PixelBBox, b: PixelBBox) -> float:
    ax = a.x + a.width / 2
    ay = a.y + a.height / 2
    bx = b.x + b.width / 2
    by = b.y + b.height / 2
    return math.hypot(ax - bx, ay - by)


def horizontal_overlap_ratio(a: PixelBBox, b: PixelBBox) -> float:
    left = max(a.x, b.x)
    right = min(a.x + a.width, b.x + b.width)
    overlap = max(0, right - left)
    smaller_width = max(1, min(a.width, b.width))
    return overlap / smaller_width


def vertical_overlap_ratio(a: PixelBBox, b: PixelBBox) -> float:
    top = max(a.y, b.y)
    bottom = min(a.y + a.height, b.y + b.height)
    overlap = max(0, bottom - top)
    smaller_height = max(1, min(a.height, b.height))
    return overlap / smaller_height


def exposure_ratio(text_bbox: PixelBBox, cover_bbox: PixelBBox) -> float:
    text_right = text_bbox.x + text_bbox.width
    text_bottom = text_bbox.y + text_bbox.height
    cover_right = cover_bbox.x + cover_bbox.width
    cover_bottom = cover_bbox.y + cover_bbox.height
    overflow_left = max(0, cover_bbox.x - text_bbox.x) / max(1, text_bbox.width)
    overflow_right = max(0, text_right - cover_right) / max(1, text_bbox.width)
    overflow_top = max(0, cover_bbox.y - text_bbox.y) / max(1, text_bbox.height)
    overflow_bottom = max(0, text_bottom - cover_bottom) / max(1, text_bbox.height)
    intersection = bbox_intersection_area(text_bbox, cover_bbox)
    outside_area_ratio = 1.0 - intersection / max(1, text_bbox.width * text_bbox.height)
    return max(
        overflow_left,
        overflow_right,
        overflow_top,
        overflow_bottom,
        outside_area_ratio,
    )


def bbox_intersection_area(a: PixelBBox, b: PixelBBox) -> int:
    left = max(a.x, b.x)
    top = max(a.y, b.y)
    right = min(a.x + a.width, b.x + b.width)
    bottom = min(a.y + a.height, b.y + b.height)
    return max(0, right - left) * max(0, bottom - top)


def union_bbox(bboxes: list[PixelBBox]) -> PixelBBox:
    left = min(bbox.x for bbox in bboxes)
    top = min(bbox.y for bbox in bboxes)
    right = max(bbox.x + bbox.width for bbox in bboxes)
    bottom = max(bbox.y + bbox.height for bbox in bboxes)
    return PixelBBox(left, top, right - left, bottom - top)


def pad_bbox(
    bbox: PixelBBox,
    padding: int,
    *,
    width: int,
    height: int,
) -> PixelBBox:
    left = max(0, bbox.x - padding)
    top = max(0, bbox.y - padding)
    right = min(width, bbox.x + bbox.width + padding)
    bottom = min(height, bbox.y + bbox.height + padding)
    return PixelBBox(left, top, max(1, right - left), max(1, bottom - top))


def bbox_to_dict(bbox: PixelBBox) -> dict[str, int]:
    return {
        "x": bbox.x,
        "y": bbox.y,
        "width": bbox.width,
        "height": bbox.height,
    }


def normalize_bbox(bbox: PixelBBox, metadata: VideoMetadata) -> dict[str, float]:
    return {
        "x": round_float(bbox.x / metadata.width),
        "y": round_float(bbox.y / metadata.height),
        "width": round_float(bbox.width / metadata.width),
        "height": round_float(bbox.height / metadata.height),
    }


def confidence_label(confidence: float) -> str:
    if confidence >= 0.75:
        return "high"
    if confidence >= 0.55:
        return "medium"
    return "low"


def round_float(value: float) -> float:
    return round(float(value), 6)


def round_int(value: float) -> int:
    return int(round(value))


def seconds_to_frame(
    value: float | None,
    fps: float,
    fallback_frame: int | None = None,
) -> int:
    if value is None:
        if fallback_frame is None:
            return 0
        return fallback_frame
    if not math.isfinite(value) or value < 0:
        raise ValueError("start-time/end-time must be non-negative finite seconds")
    return int(math.floor(value * fps))


def map_language(language: str) -> str:
    if language in {"chi_sim", "chinese-simplified", "zh", "cn"}:
        return "ch"
    if language in {"chi_tra", "chinese-traditional"}:
        return "chinese_cht"
    if language in {"jpn", "japanese", "ja"}:
        return "japan"
    if language in {"kor", "korean", "ko"}:
        return "korean"
    if language in {"eng", "english"}:
        return "en"
    return language


if __name__ == "__main__":
    raise SystemExit(main())
