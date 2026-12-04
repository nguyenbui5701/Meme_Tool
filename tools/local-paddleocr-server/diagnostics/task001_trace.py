"""Opt-in TASK-001 trace. Does not alter OCR decisions or modify canonical files."""
import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from functools import wraps
import hashlib
import inspect
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

TOOL = Path(__file__).resolve().parents[1]
ROOT = TOOL.parents[1]
BASELINE_SHA256 = "593f858461036d646d75c0b3764cf0f6ba1d3d86eb6148aa2e41f95f714f220c"
CANONICAL = "video_ocr_timeline_v4_smooth_fix3_no_flicker"
SEGMENT_STAGES = (
    "merge_detections", "stabilize_segment_geometry", "stabilize_contained_text_fragments",
    "apply_temporal_text_voting", "bridge_missing_text_gaps", "coalesce_pixel_verified_reveals",
    "coalesce_revealed_caption_fragments", "coalesce_canonical_caption_layouts",
    "resolve_temporal_segment_conflicts", "coalesce_stationary_label_segments",
    "coalesce_stationary_overlay_segments", "coalesce_motion_track_segments",
    "absorb_overlapping_motion_fragments", "coalesce_edge_clipped_motion_fragments",
    "coalesce_continuous_static_overlays_across_shots", "filter_keyframe_artifacts",
    "filter_segments_by_evidence", "suppress_duplicate_segments", "bridge_verified_stationary_dropouts",
    "coalesce_persistent_static_overlays", "trim_multiline_child_duplicates",
    "stabilize_transition_observation_prefixes", "refine_motion_observations_with_template_tracking",
    "finalize_motion_tracking", "renumber_segments",
)
DETECTION_STAGES = (
    "normalize_ocr_results", "group_nearby_line_detections", "group_nearby_multiline_blocks",
    "dedupe_detections", "exclude_watermark_handles", "suppress_weak_glyph_crops",
    "suppress_mixed_credit_crops", "suppress_cross_row_crop_artifacts",
    "suppress_contextual_tiny_ui_detections", "recover_rotated_labels",
    "reread_suspect_rotated_labels", "reread_symbol_heavy_captions",
)
VOTE_STAGES = ("choose_direct_caption_consensus", "promote_complete_caption_readings",
               "choose_temporal_vote_text")


def approved_windows():
    spec = ROOT / "Task" / "TASK-001-ocr-quality-m7-m11.md"
    return set(re.findall(r"@\{v='(m\d+)';a=([\d.]+);b=([\d.]+)\}", spec.read_text(encoding="utf-8")))


def segment_snapshot(rows, watches):
    return [{
        "id": r.id, "text": r.text, "shot": r.shot_index,
        "first": r.first_frame, "last": r.last_frame, "bbox": asdict(r.anchor_bbox),
        "confidence": r.average_confidence,
        "sources": dict(Counter(o.source for o in r.observations)),
        "observations": [asdict(o) for o in r.observations if o.frame in watches],
        "keyframes": [asdict(k) for k in r.bbox_keyframes],
    } for r in rows]


def trace_json(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(type(value).__name__)


class Trace:
    def __init__(self, stream, watches, canonical_file):
        self.stream, self.watches, self.canonical_file = stream, watches, canonical_file
        self.lines = {}

    def emit(self, event, **fields):
        self.stream.write(json.dumps({"event": event, **fields}, ensure_ascii=False, default=trace_json) + "\n")

    def context(self, frame):
        while frame:
            if frame.f_code.co_filename == self.canonical_file and "frame_index" in frame.f_locals:
                return frame.f_locals["frame_index"], frame.f_locals.get("shot_index")
            frame = frame.f_back
        return None, None

    def hook(self, frame, event, _):
        if event != "call":
            return None
        name, filename = frame.f_code.co_name, frame.f_code.co_filename
        if filename == self.canonical_file and name in self.lines:
            return self.stage_line
        if name == "__call__" and Path(filename).name == "predict_system.py":
            at, _ = self.context(frame)
            if at in self.watches:
                frame.f_trace_lines = False
                return self.paddle_return
        return None

    def paddle_return(self, frame, event, _):
        if event == "return":
            v = frame.f_locals
            at, shot = self.context(frame)
            parents = []
            parent = frame.f_back
            while parent and len(parents) < 5:
                if parent.f_code.co_filename == self.canonical_file:
                    parents.append(parent.f_code.co_name)
                parent = parent.f_back
            self.emit("paddle_raw", frame=at, shot=shot, callers=parents,
                      input_shape=getattr(v.get("img"), "shape", None),
                      coordinate_space="Paddle input; see normalized event for source offsets",
                      polygons=v.get("dt_boxes"), pre_drop_readings=v.get("rec_res"),
                      accepted_polygons=v.get("filter_boxes"), accepted_readings=v.get("filter_rec_res"),
                      drop_score=getattr(v.get("self"), "drop_score", None))

    def stage_line(self, frame, event, _):
        if event != "line":
            return self.stage_line
        v = frame.f_locals
        at = v.get("frame_index")
        mark = self.lines[frame.f_code.co_name].get(frame.f_lineno)
        if not mark or at not in self.watches:
            return self.stage_line
        shot = v.get("shot_index")
        if mark == "frame_decision":
            self.emit(mark, frame=at, shot=shot, **{k: v.get(k) for k in (
                "can_reuse_previous_ocr", "scene_changed", "frame_diff", "local_frame_diff",
                "text_roi_changed", "edge_frame_changed", "refresh_interval", "last_ocr_frame",
            )}, rows=[asdict(d) for d in v["frame_detections"]])
        elif mark == "filter":
            passed = v["filtered"]
            self.emit(mark, frame=at, shot=shot,
                      before=[asdict(d) for d in v["detections"]],
                      after=[asdict(d) for d in passed],
                      thresholds={k: v[k] for k in ("min_confidence", "min_region_contrast", "include_non_cjk")})
        else:
            self.emit(mark, frame=at, shot=sorted(v["shot_indices"]),
                      active=segment_snapshot(v["active"], self.watches),
                      matches=[{"track": t.id, "detection": asdict(d)} for t, d in v["matches"]])
        return self.stage_line

    def bookmark(self, fn, text, mark):
        lines, start = inspect.getsourcelines(fn)
        points = [start+i for i, line in enumerate(lines) if line.strip() == text]
        if len(points) != 1:
            raise ValueError(f"Unresolved trace bookmark: {fn.__name__}/{mark}")
        self.lines.setdefault(fn.__name__, {})[points[0]] = mark

    def wrap(self, fn):
        signature = inspect.signature(fn)
        name = fn.__name__

        @wraps(fn)
        def observed(*args, **kwargs):
            if name in VOTE_STAGES:
                rows = args[0] if name == "choose_temporal_vote_text" else [args[0]]
                watched = any(r.first_frame <= n <= r.last_frame for r in rows for n in self.watches)
                if not watched:
                    return fn(*args, **kwargs)
                before = segment_snapshot(rows, self.watches)
                votes = {}
                if len(args) > 1:
                    for d in args[1]:
                        votes.setdefault((d.text, d.source), set()).add(d.frame)
                result = fn(*args, **kwargs)
                self.emit(name, before=before, after=segment_snapshot(rows, self.watches),
                          choice=result, distinct_frames=[{"text": t, "source": s, "frames": sorted(ns)}
                                                         for (t, s), ns in votes.items()])
                return result
            if name == "serialize_ocr_timeline_segment":
                result = fn(*args, **kwargs)
                self.emit("serialize", input=segment_snapshot([args[0]], self.watches), output=result)
                return result
            if name in SEGMENT_STAGES:
                bound = signature.bind(*args, **kwargs).arguments
                segments = bound.get("segments", [])
                before = segment_snapshot(segments, self.watches)
                result = fn(*args, **kwargs)
                self.emit(name, before=before, after=segment_snapshot(
                    result if isinstance(result, list) else segments, self.watches))
                return result
            at, shot = self.context(sys._getframe(1))
            if at not in self.watches:
                return fn(*args, **kwargs)
            bound = signature.bind(*args, **kwargs).arguments
            before = [asdict(d) for d in bound.get("detections", bound.get("lines", []))]
            result = fn(*args, **kwargs)
            self.emit(name, frame=at, shot=shot, before=before, after=[asdict(d) for d in result],
                      mapping={k: bound[k] for k in ("coordinate_scale", "offset_x", "offset_y") if k in bound})
            return result
        return observed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("start")
    p.add_argument("end")
    p.add_argument("--watch", nargs="+", type=int, required=True)
    p.add_argument("--out", type=Path, required=True, help="New directory under ignored reports/")
    a = p.parse_args()
    if not a.video.is_file() or (a.video.stem, a.start, a.end) not in approved_windows():
        p.error("Select an original input and exact window from TASK-001.")
    if not 1 <= len(a.watch) <= 60 or any(not int(float(a.start)*30) <= n < float(a.end)*30 for n in a.watch):
        p.error("Watch 1-60 frame IDs inside the approved 30 FPS window.")
    out = a.out.resolve()
    if out.parent != (ROOT / "reports").resolve():
        p.error("Use a new direct child of reports/ for all raw evidence.")
    source = TOOL / (CANONICAL + ".py")
    if hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != BASELINE_SHA256:
        p.error("Canonical OCR source differs from the approved baseline.")
    sys.path.insert(0, str(TOOL))
    import importlib
    ocr = importlib.import_module(CANONICAL)
    out.mkdir(parents=True, exist_ok=False)
    argv = [str(source), str(a.video.resolve()), "--start-time", a.start, "--end-time", a.end,
            "--output", str(out / "timeline.json"), "--tracking-mode", "keyframes", "--motion-profile", "smooth",
            "--motion-keyframe-density", "adaptive", "--sample-step-frames", "1", "--ocr-scale", "1.0",
            "--det-normalization", "lut", "--frame-read-mode", "sequential", "--progress-every-frames", "150"]
    with (out / "trace.jsonl").open("x", encoding="utf-8") as stream, ExitStack() as stack:
        trace = Trace(stream, set(a.watch), ocr.main.__code__.co_filename)
        trace.bookmark(ocr.collect_video_detections, "detections.extend(frame_detections)", "frame_decision")
        trace.bookmark(ocr.run_ocr_on_frame, "filtered = dedupe_detections(filtered, prefer_complete=canonical_captions)", "filter")
        trace.bookmark(ocr.merge_detections, "matched_detection_ids = {id(detection) for _, detection in matches}", "assignment")
        for name in SEGMENT_STAGES + DETECTION_STAGES + VOTE_STAGES + ("serialize_ocr_timeline_segment",):
            stack.enter_context(patch.object(ocr, name, trace.wrap(getattr(ocr, name))))
        stack.enter_context(patch.object(sys, "argv", argv))
        old_trace = sys.gettrace()
        stack.callback(sys.settrace, old_trace)
        trace.emit("run", baseline=BASELINE_SHA256, window=[a.start, a.end], watches=a.watch)
        sys.settrace(trace.hook)
        code = ocr.main()
        sys.settrace(old_trace)
        trace.emit("exit", code=code)
        return code


if __name__ == "__main__":
    raise SystemExit(main())
