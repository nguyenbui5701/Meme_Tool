from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from localize_capcut_draft import (
    TranslationResult,
    build_localized_draft,
    enforce_safety_policy,
    normalize_overlay_text,
    parse_translation_batch,
    select_style_donor,
    validated_ocr_segments,
)
from validate_capcut_keyframe_draft import load_json, validate_platform_identity


TRANSLATION_SCHEMA = "openreel-vietnamese-translations-v1"
DEFAULT_PROJECT_ROOT = (
    Path(os.environ.get("LOCALAPPDATA", ""))
    / "CapCut"
    / "User Data"
    / "Projects"
    / "com.lveditor.draft"
)
INVALID_PROJECT_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
SAFE_VIDEO_EXTRA_BUCKETS = {
    "canvases",
    "material_colors",
    "placeholder_infos",
    "sound_channel_mappings",
    "speeds",
    "vocal_separations",
}


@dataclass(frozen=True)
class VideoProbe:
    path: Path
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float
    rotation_degrees: int
    has_audio: bool


@dataclass(frozen=True)
class RebasedDraft:
    draft: dict[str, Any]
    timeline_id: str
    video_segment_id: str
    old_video_path: str
    old_video_material_id: str


def new_uuid() -> str:
    return str(uuid.uuid4()).upper()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Install a new CapCut project from an OCR timeline, a ChatGPT "
            "translation file, a target video, and one reusable local template."
        ),
    )
    parser.add_argument("ocr_json", help="PaddleOCR timeline JSON.")
    parser.add_argument("translations_json", help="Translation-only ChatGPT JSON.")
    parser.add_argument("--video", required=True, help="Exact video used by the new project.")
    parser.add_argument(
        "--template-project",
        required=True,
        help="Reusable CapCut project directory containing draft_content.json and draft_meta_info.json.",
    )
    parser.add_argument(
        "--project-name",
        help="New CapCut project folder/name. Defaults to <video-stem>-localized.",
    )
    parser.add_argument(
        "--capcut-project-root",
        default=str(DEFAULT_PROJECT_ROOT),
        help="CapCut project root. Defaults to the current Windows user's local project root.",
    )
    parser.add_argument("--style-material-id")
    parser.add_argument(
        "--background-cover-mode",
        choices=("compact", "ocr", "content"),
        default="compact",
    )
    parser.add_argument(
        "--safety-profile",
        choices=("multi-platform", "prompt-v1.3"),
        default="multi-platform",
    )
    return parser.parse_args()


def progress(message: str) -> None:
    print(f"[capcut-project] {message}", flush=True)


def parse_fraction(value: Any) -> float:
    text = str(value or "0").strip()
    if not text or text in {"0/0", "N/A"}:
        return 0.0
    try:
        return float(Fraction(text))
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe_video(path: Path, *, ffprobe: str | None = None) -> VideoProbe:
    executable = ffprobe or shutil.which("ffprobe")
    if not executable:
        raise ValueError("ffprobe was not found on PATH")
    result = subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        raise ValueError(f"ffprobe failed: {result.stderr.strip() or 'unknown error'}")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ValueError("ffprobe returned invalid JSON") from error
    streams = payload.get("streams") or []
    video_streams = [item for item in streams if item.get("codec_type") == "video"]
    if len(video_streams) != 1:
        raise ValueError("Target file must contain exactly one video stream")
    stream = video_streams[0]
    fps = parse_fraction(stream.get("avg_frame_rate")) or parse_fraction(
        stream.get("r_frame_rate"),
    )
    duration = float(
        stream.get("duration")
        or (payload.get("format") or {}).get("duration")
        or 0
    )
    total_frames = int(stream.get("nb_frames") or 0)
    if total_frames <= 0 and fps > 0 and duration > 0:
        total_frames = round(fps * duration)
    rotation = int(float((stream.get("tags") or {}).get("rotate") or 0))
    for item in stream.get("side_data_list") or []:
        if item.get("rotation") is not None:
            rotation = int(float(item["rotation"]))
            break
    rotation = ((rotation + 180) % 360) - 180
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    if min(width, height, total_frames) <= 0 or fps <= 0 or duration <= 0:
        raise ValueError("Target video metadata is incomplete")
    return VideoProbe(
        path=path,
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration_seconds=duration,
        rotation_degrees=rotation,
        has_audio=any(item.get("codec_type") == "audio" for item in streams),
    )


def validate_video_against_ocr(ocr: dict[str, Any], probe: VideoProbe) -> None:
    video = ocr.get("video") or {}
    expected_width = int(video.get("width") or 0)
    expected_height = int(video.get("height") or 0)
    expected_fps = float(video.get("frame_rate") or 0)
    expected_frames = int(video.get("total_frames") or 0)
    expected_rotation = int(video.get("rotation_degrees") or 0)
    if (probe.width, probe.height) != (expected_width, expected_height):
        raise ValueError(
            f"Video dimensions {probe.width}x{probe.height} do not match OCR "
            f"{expected_width}x{expected_height}",
        )
    if abs(probe.fps - expected_fps) > 0.01:
        raise ValueError(f"Video FPS {probe.fps:.6f} does not match OCR {expected_fps:.6f}")
    if abs(probe.total_frames - expected_frames) > 1:
        raise ValueError(
            f"Video frame count {probe.total_frames} does not match OCR {expected_frames}",
        )
    if probe.rotation_degrees != expected_rotation:
        raise ValueError(
            f"Video rotation {probe.rotation_degrees} does not match OCR {expected_rotation}",
        )
    expected_duration = expected_frames / expected_fps
    if abs(probe.duration_seconds - expected_duration) > (1.0 / expected_fps):
        raise ValueError(
            f"Video duration {probe.duration_seconds:.6f}s does not match OCR "
            f"{expected_duration:.6f}s",
        )


def load_chatgpt_translations(
    ocr: dict[str, Any],
    payload: dict[str, Any],
    *,
    safety_profile: str,
) -> dict[str, TranslationResult]:
    if payload.get("type") != TRANSLATION_SCHEMA:
        raise ValueError(f"Translation JSON type must be {TRANSLATION_SCHEMA!r}")
    segments = validated_ocr_segments(ocr)
    expected_ids = [str(item["id"]) for item in segments]
    source_by_id = {str(item["id"]): str(item["text"]) for item in segments}
    video = payload.get("video") or {}
    ocr_video = ocr.get("video") or {}
    if str(video.get("filename") or "") != str(ocr_video.get("filename") or ""):
        raise ValueError("Translation JSON filename does not match OCR JSON")
    if int(video.get("totalFrames") or 0) != int(ocr_video.get("total_frames") or 0):
        raise ValueError("Translation JSON frame count does not match OCR JSON")
    rows = payload.get("translations")
    if not isinstance(rows, list):
        raise ValueError("Translation JSON must contain a translations array")
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Every translation entry must be an object")
        segment_id = str(row.get("id") or "")
        if segment_id in seen:
            raise ValueError(f"Duplicate translation ID: {segment_id}")
        seen.add(segment_id)
        if segment_id not in source_by_id:
            continue
        translated_source = str(row.get("sourceText") or "")
        if translated_source != source_by_id[segment_id]:
            raise ValueError(
                f"Translation sourceText does not match OCR: {segment_id}; "
                f"OCR={source_by_id[segment_id][:80]!r}, "
                f"translation={translated_source[:80]!r}. "
                "Check that translations use this OCR JSON, or run align_ocr_translations.py."
            )
    parsed = parse_translation_batch(
        payload,
        expected_ids,
        source_text_by_id=source_by_id,
    )
    return {
        segment_id: enforce_safety_policy(result, safety_profile)
        for segment_id, result in parsed.items()
    }


def find_template_video(
    draft: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    materials = {
        item.get("id"): item
        for item in (draft.get("materials") or {}).get("videos", [])
        if isinstance(item, dict) and item.get("id")
    }
    candidates: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for track in draft.get("tracks") or []:
        if track.get("type") != "video":
            continue
        for segment in track.get("segments") or []:
            material = materials.get(segment.get("material_id"))
            if material is not None:
                candidates.append((track, segment, material))
    if len(candidates) != 1:
        raise ValueError("Template project must contain exactly one video segment")
    return candidates[0]


def clone_video_extras(
    template_materials: dict[str, Any],
    ref_ids: list[str],
    target_materials: dict[str, Any],
) -> list[str]:
    by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    for bucket, values in template_materials.items():
        if not isinstance(values, list):
            continue
        for value in values:
            if isinstance(value, dict) and value.get("id"):
                by_id[str(value["id"])] = (bucket, value)
    cloned_ids: list[str] = []
    for ref_id in ref_ids:
        match = by_id.get(str(ref_id))
        if match is None:
            raise ValueError(f"Template video extra material is missing: {ref_id}")
        bucket, value = match
        if bucket not in SAFE_VIDEO_EXTRA_BUCKETS:
            continue
        cloned = copy.deepcopy(value)
        cloned["id"] = new_uuid()
        target_materials.setdefault(bucket, []).append(cloned)
        cloned_ids.append(cloned["id"])
    return cloned_ids


def reset_config_references(draft: dict[str, Any]) -> None:
    config = draft.get("config")
    if isinstance(config, dict):
        for key in (
            "attachment_info",
            "subtitle_taskinfo",
            "lyrics_taskinfo",
            "multi_language_list",
        ):
            if key in config:
                config[key] = []
        for key in ("subtitle_recognition_id", "lyrics_recognition_id"):
            if key in config:
                config[key] = ""
        config["subtitle_sync"] = False
        config["lyrics_sync"] = True
    assistant = draft.get("function_assistant_info")
    if isinstance(assistant, dict):
        for key, value in list(assistant.items()):
            if key.endswith("_segid_list") and isinstance(value, list):
                assistant[key] = []
            elif key.endswith("_applied") and isinstance(value, bool):
                assistant[key] = False


def rebase_template_draft(
    template: dict[str, Any],
    ocr: dict[str, Any],
    probe: VideoProbe,
    *,
    timeline_id: str,
) -> RebasedDraft:
    validate_platform_identity(template)
    template_track, template_segment, template_video = find_template_video(template)
    draft = copy.deepcopy(template)
    duration_us = round(int((ocr.get("video") or {})["total_frames"]) / probe.fps * 1_000_000)
    template_materials = template.get("materials") or {}
    materials: dict[str, Any] = {
        name: ([] if isinstance(value, list) else copy.deepcopy(value))
        for name, value in template_materials.items()
    }
    materials.setdefault("videos", [])
    materials.setdefault("texts", [])

    video_material_id = new_uuid()
    video_material = copy.deepcopy(template_video)
    video_material.update(
        {
            "id": video_material_id,
            "unique_id": uuid.uuid4().hex,
            "type": "video",
            "duration": duration_us,
            "path": probe.path.as_posix(),
            "media_path": "",
            "material_name": probe.path.name,
            "width": probe.width,
            "height": probe.height,
            "has_audio": probe.has_audio,
            "reverse_path": "",
            "intensifies_path": "",
            "reverse_intensifies_path": "",
            "intensifies_audio_path": "",
            "cartoon_path": "",
            "crop_scale": 1.0,
            "crop_ratio": "free",
            "crop": {
                "upper_left_x": 0.0,
                "upper_left_y": 0.0,
                "upper_right_x": 1.0,
                "upper_right_y": 0.0,
                "lower_left_x": 0.0,
                "lower_left_y": 1.0,
                "lower_right_x": 1.0,
                "lower_right_y": 1.0,
            },
        },
    )
    video_algorithm = video_material.get("video_algorithm")
    if isinstance(video_algorithm, dict):
        for key in (
            "algorithms",
            "gameplay_configs",
            "ai_in_painting_config",
            "ai_background_configs",
            "skip_algorithm_index",
        ):
            if key in video_algorithm:
                video_algorithm[key] = []
        for key in (
            "time_range",
            "complement_frame_config",
            "motion_blur_config",
            "deflicker",
            "noise_reduction",
            "quality_enhance",
            "super_resolution",
            "smart_complement_frame",
            "aigc_generate",
            "aigc_generate_list",
            "mouth_shape_driver",
            "ai_expression_driven",
            "ai_motion_driven",
            "image_interpretation",
        ):
            if key in video_algorithm:
                video_algorithm[key] = None
    materials["videos"] = [video_material]

    video_segment_id = new_uuid()
    video_segment = copy.deepcopy(template_segment)
    video_segment.update(
        {
            "id": video_segment_id,
            "material_id": video_material_id,
            "source_timerange": {"start": 0, "duration": duration_us},
            "target_timerange": {"start": 0, "duration": duration_us},
            "render_timerange": {"start": 0, "duration": 0},
            "speed": 1.0,
            "reverse": False,
            "is_loop": False,
            "common_keyframes": [],
            "keyframe_refs": [],
            "raw_segment_id": "",
            "group_id": "",
            "render_index": 0,
            "track_render_index": 0,
            "enable_lut": False,
            "enable_adjust": False,
            "enable_hsl": False,
            "enable_color_curves": False,
            "enable_hsl_curves": False,
            "enable_color_wheels": False,
            "enable_color_match_adjust": False,
            "enable_color_correct_adjust": False,
            "enable_adjust_mask": False,
            "enable_smart_color_adjust": False,
            "enable_video_mask": False,
            "enable_mask_stroke": False,
            "enable_mask_shadow": False,
            "enable_color_adjust_pro": False,
            "clip": {
                "scale": {"x": 1.0, "y": 1.0},
                "rotation": 0.0,
                "transform": {"x": 0.0, "y": 0.0},
                "flip": {"vertical": False, "horizontal": False},
                "alpha": 1.0,
            },
            "uniform_scale": {"on": True, "value": 1.0},
        },
    )
    video_segment["extra_material_refs"] = clone_video_extras(
        template_materials,
        list(template_segment.get("extra_material_refs") or []),
        materials,
    )
    video_track = copy.deepcopy(template_track)
    video_track["id"] = new_uuid()
    video_track["type"] = "video"
    video_track["segments"] = [video_segment]

    draft["id"] = timeline_id
    draft["duration"] = duration_us
    draft["fps"] = probe.fps
    draft["materials"] = materials
    draft["tracks"] = [video_track]
    draft["relationships"] = []
    draft["keyframe_graph_list"] = []
    keyframes = draft.get("keyframes")
    if isinstance(keyframes, dict):
        for key in list(keyframes):
            keyframes[key] = []
    reset_config_references(draft)
    return RebasedDraft(
        draft=draft,
        timeline_id=timeline_id,
        video_segment_id=video_segment_id,
        old_video_path=str(template_video.get("path") or ""),
        old_video_material_id=str(template_video.get("id") or ""),
    )


def find_meta_video_template(meta: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups = meta.get("draft_materials")
    if not isinstance(groups, list):
        raise ValueError("Template draft_meta_info.json has no draft_materials")
    video_groups = [item for item in groups if int(item.get("type", -1)) == 0]
    if len(video_groups) != 1 or not isinstance(video_groups[0].get("value"), list):
        raise ValueError("Template metadata must contain one video material group")
    values = video_groups[0]["value"]
    if not values:
        raise ValueError("Template metadata has no video material skeleton")
    return groups, values[-1]


def build_meta_info(
    template_meta: dict[str, Any],
    probe: VideoProbe,
    *,
    project_name: str,
    project_root: Path,
    destination: Path,
    duration_us: int,
    project_id: str,
    video_segment_id: str,
) -> dict[str, Any]:
    meta = copy.deepcopy(template_meta)
    groups, video_template = find_meta_video_template(template_meta)
    now_us = time.time_ns() // 1_000
    now_s = now_us // 1_000_000
    video_entry = copy.deepcopy(video_template)
    video_entry.update(
        {
            "id": str(uuid.uuid4()),
            "create_time": now_s,
            "import_time": now_s,
            "import_time_ms": now_us,
            "duration": duration_us,
            "extra_info": probe.path.name,
            "file_Path": probe.path.as_posix(),
            "height": probe.height,
            "width": probe.width,
            "roughcut_time_range": {"start": 0, "duration": duration_us},
            "sub_time_range": {"start": -1, "duration": -1},
            "metetype": "video",
            "type": 0,
        },
    )
    meta["draft_materials"] = [
        {**copy.deepcopy(group), "value": [video_entry] if int(group.get("type", -1)) == 0 else []}
        for group in groups
    ]
    meta.update(
        {
            "draft_id": project_id,
            "draft_name": project_name,
            "draft_fold_path": destination.as_posix(),
            "draft_root_path": project_root.as_posix(),
            "draft_cover": "draft_cover.jpg",
            "draft_need_rename_folder": False,
            "tm_duration": duration_us,
            "tm_draft_create": now_us,
            "tm_draft_modified": now_us,
            "tm_draft_removed": 0,
        },
    )
    segment_info = meta.get("draft_segment_extra_info")
    if isinstance(segment_info, dict):
        segment_info["extra_segmend_id"] = video_segment_id
    elif isinstance(segment_info, list):
        valid_entries = [item for item in segment_info if isinstance(item, dict)]
        if valid_entries:
            for item in valid_entries:
                item["extra_segmend_id"] = video_segment_id
        else:
            meta["draft_segment_extra_info"] = [
                {
                    "extra_mask_aspect_ratio_locked": False,
                    "extra_segmend_id": video_segment_id,
                },
            ]
    for key, value in list(meta.items()):
        if key.startswith("cloud_") or key.startswith("draft_cloud_"):
            if isinstance(value, bool):
                meta[key] = False
            elif isinstance(value, (int, float)):
                meta[key] = 0
            else:
                meta[key] = ""
        elif key.startswith("tm_draft_cloud_"):
            meta[key] = -1 if key.endswith(("entry_id", "parent_entry_id", "space_id", "user_id")) else 0
    return meta


def sanitize_project_name(value: str) -> str:
    name = INVALID_PROJECT_NAME.sub("_", value).strip().rstrip(".")
    if not name or name in {".", ".."}:
        raise ValueError("Project name is empty or invalid")
    return name


def capcut_is_running() -> bool:
    if os.name != "nt":
        return False
    result = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq CapCut.exe", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
        check=False,
    )
    return "capcut.exe" in result.stdout.casefold()


def encode_json(value: dict[str, Any]) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def load_optional_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def clear_attachment_editing(path: Path) -> None:
    if not path.is_file():
        return
    attachment = load_optional_json(path)
    editing = attachment.get("editing_draft")
    if isinstance(editing, dict):
        editing["paste_segment_list"] = []
        cover_info = editing.get("cover_extra_info")
        if isinstance(cover_info, dict):
            cover_info["draft_id"] = ""
            cover_info["select_segment_id"] = ""
    path.write_bytes(encode_json(attachment))


def active_segment_ids(draft: dict[str, Any]) -> list[str]:
    return [
        str(segment["id"])
        for track in draft.get("tracks") or []
        if isinstance(track, dict)
        for segment in track.get("segments") or []
        if isinstance(segment, dict) and segment.get("id")
    ]


def write_timeline_id_mapping(timeline: Path, draft: dict[str, Any]) -> None:
    mapping_path = timeline / "common_attachment" / "attachment_id_mapping.json"
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"short_id": str(index), "uuid": segment_id}
        for index, segment_id in enumerate(active_segment_ids(draft), start=1000)
    ]
    mapping_path.write_bytes(
        encode_json(
            {
                "id_mapping": {
                    "mapping": rows,
                    "next_index": 1000 + len(rows),
                    "version": "1.0.0",
                },
            },
        ),
    )


def prepare_timeline_skeleton(timelines: Path, timeline_id: str) -> Path:
    timelines.mkdir(parents=True, exist_ok=True)
    candidates = [
        path
        for path in timelines.iterdir()
        if path.is_dir() and (path / "draft_content.json").is_file()
    ]
    if len(candidates) > 1:
        raise ValueError("Template project must contain exactly one active timeline")
    timeline = timelines / timeline_id
    if candidates:
        candidates[0].replace(timeline)
    else:
        timeline.mkdir(parents=True)
    return timeline


def write_timeline_registry(timelines: Path, timeline_id: str) -> None:
    registry_path = timelines / "project.json"
    registry = load_optional_json(registry_path)
    now_us = time.time_ns() // 1_000
    registry.update(
        {
            "id": new_uuid(),
            "main_timeline_id": timeline_id,
            "create_time": now_us,
            "update_time": now_us,
            "version": int(registry.get("version") or 0),
            "timelines": [
                {
                    "create_time": now_us,
                    "id": timeline_id,
                    "is_marked_delete": False,
                    "name": "Timeline 01",
                    "update_time": now_us,
                },
            ],
        },
    )
    registry.setdefault(
        "config",
        {
            "color_space": -1,
            "mixed_track_mode_on": False,
            "render_index_track_mode_on": False,
            "use_float_render": False,
        },
    )
    payload = encode_json(registry)
    registry_path.write_bytes(payload)
    (timelines / "project.json.bak").write_bytes(payload)


def write_project_files(
    staging: Path,
    draft: dict[str, Any],
    meta: dict[str, Any],
    *,
    timeline_id: str,
    video_path: Path,
) -> None:
    content = encode_json(draft)
    (staging / "draft_content.json").write_bytes(content)
    backup = staging / "draft_content.json.bak"
    if backup.exists():
        backup.write_bytes(content)
    for autosave in staging.glob("template-*.tmp"):
        autosave.write_bytes(content)

    timelines = staging / "Timelines"
    timeline = prepare_timeline_skeleton(timelines, timeline_id)
    (timeline / "draft_content.json").write_bytes(content)
    (timeline / "draft_content.json.bak").write_bytes(content)
    for autosave in timeline.glob("template-*.tmp"):
        autosave.write_bytes(content)
    for snapshot_name in ("template.json", "template.tmp"):
        snapshot = timeline / snapshot_name
        if snapshot.exists():
            snapshot.write_bytes(content)
    patch_dir = timeline / "attachment" / "patch"
    if patch_dir.exists():
        shutil.rmtree(patch_dir)
    patch_dir.mkdir(parents=True, exist_ok=True)
    (patch_dir / "patch.json").write_bytes(encode_json({"patch_data": []}))
    clear_attachment_editing(timeline / "attachment_editing.json")
    write_timeline_id_mapping(timeline, draft)
    write_timeline_registry(timelines, timeline_id)
    (staging / "draft_meta_info.json").write_bytes(encode_json(meta))
    (staging / "timeline_layout.json").write_bytes(
        encode_json(
            {
                "dockItems": [
                    {
                        "dockIndex": 0,
                        "ratio": 1,
                        "timelineIds": [timeline_id],
                        "timelineNames": ["Timeline 01"],
                    },
                ],
                "layoutOrientation": 1,
            },
        ),
    )
    write_auxiliary_project_state(staging, meta)
    write_project_cover(video_path, staging / "draft_cover.jpg")
    shutil.copy2(staging / "draft_cover.jpg", timeline / "draft_cover.jpg")


def write_auxiliary_project_state(staging: Path, meta: dict[str, Any]) -> None:
    (staging / "key_value.json").write_bytes(b"{}")
    meta_videos = [
        value
        for group in meta.get("draft_materials") or []
        if int(group.get("type", -1)) == 0
        for value in group.get("value") or []
    ]
    virtual_store = {
        "draft_materials": [],
        "draft_virtual_store": [
            {
                "type": 0,
                "value": [
                    {
                        "creation_time": 0,
                        "display_name": "",
                        "filter_type": 0,
                        "id": "",
                        "import_time": 0,
                        "import_time_us": 0,
                        "material_color_tag": "",
                        "sort_sub_type": 0,
                        "sort_type": 0,
                        "subdraft_filter_type": 0,
                    },
                ],
            },
            {
                "type": 1,
                "value": [
                    {"child_id": str(item.get("id") or ""), "parent_id": ""}
                    for item in meta_videos
                ],
            },
            {"type": 2, "value": []},
        ],
    }
    (staging / "draft_virtual_store.json").write_bytes(encode_json(virtual_store))
    clear_attachment_editing(staging / "attachment_editing.json")
    settings_path = staging / "draft_settings"
    if settings_path.is_file():
        now_s = int(time.time())
        settings = settings_path.read_text(encoding="utf-8-sig", errors="replace")
        settings = re.sub(r"(?m)^draft_create_time=.*$", f"draft_create_time={now_s}", settings)
        settings = re.sub(r"(?m)^draft_last_edit_time=.*$", f"draft_last_edit_time={now_s}", settings)
        settings = re.sub(r"(?m)^real_edit_seconds=.*$", "real_edit_seconds=0", settings)
        settings = re.sub(r"(?m)^real_edit_keys=.*$", "real_edit_keys=0", settings)
        settings_path.write_text(settings, encoding="utf-8")


def write_project_cover(video_path: Path, output_path: Path) -> None:
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open target video for project cover: {video_path}")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, count // 3))
        ok, frame = capture.read()
        if not ok or frame is None:
            raise ValueError("Could not decode a frame for draft_cover.jpg")
        height, width = frame.shape[:2]
        max_side = max(width, height)
        if max_side > 960:
            scale = 960 / max_side
            frame = cv2.resize(
                frame,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        if not cv2.imwrite(str(output_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            raise ValueError("Could not write draft_cover.jpg")
    finally:
        capture.release()


def validate_project_payload(
    ocr: dict[str, Any],
    draft: dict[str, Any],
    meta: dict[str, Any],
    *,
    template: dict[str, Any],
    probe: VideoProbe,
    old_video_path: str,
    old_video_material_id: str,
) -> None:
    if draft.get("platform") != template.get("platform") or draft.get(
        "last_modified_platform",
    ) != template.get("last_modified_platform"):
        raise ValueError("Template platform identity changed")
    videos = (draft.get("materials") or {}).get("videos") or []
    video_tracks = [track for track in draft.get("tracks") or [] if track.get("type") == "video"]
    if len(videos) != 1 or len(video_tracks) != 1 or len(video_tracks[0].get("segments") or []) != 1:
        raise ValueError("Built draft must contain exactly one video material and segment")
    if Path(str(videos[0].get("path") or "")).resolve() != probe.path.resolve():
        raise ValueError("Built draft points to the wrong target video")
    expected_ids = {str(item["id"]) for item in validated_ocr_segments(ocr)}
    actual_ids = [
        str(segment.get("raw_segment_id"))
        for track in draft.get("tracks") or []
        if track.get("type") == "text"
        for segment in track.get("segments") or []
    ]
    if set(actual_ids) != expected_ids or len(actual_ids) != len(expected_ids):
        raise ValueError("Built project localization IDs do not match OCR")
    meta_videos = [
        value
        for group in meta.get("draft_materials") or []
        if int(group.get("type", -1)) == 0
        for value in group.get("value") or []
    ]
    if len(meta_videos) != 1 or meta_videos[0].get("file_Path") != probe.path.as_posix():
        raise ValueError("draft_meta_info.json does not contain exactly the target video")
    video_segment_id = str(video_tracks[0]["segments"][0].get("id") or "")
    segment_info = meta.get("draft_segment_extra_info")
    if isinstance(segment_info, dict):
        extra_segment_ids = [str(segment_info.get("extra_segmend_id") or "")]
    elif isinstance(segment_info, list):
        extra_segment_ids = [
            str(item.get("extra_segmend_id") or "")
            for item in segment_info
            if isinstance(item, dict)
        ]
    else:
        extra_segment_ids = []
    if extra_segment_ids and any(item != video_segment_id for item in extra_segment_ids):
        raise ValueError("draft_meta_info.json points to an obsolete video segment")
    active_json = encode_json(draft) + encode_json(meta)
    if old_video_path and old_video_path != probe.path.as_posix() and old_video_path.encode("utf-8") in active_json:
        raise ValueError("Old template video path remains in the new project")
    if old_video_material_id and old_video_material_id.encode("utf-8") in active_json:
        raise ValueError("Old template video material ID remains in the new project")


def install_project(
    ocr: dict[str, Any],
    translations: dict[str, TranslationResult],
    probe: VideoProbe,
    *,
    template_project: Path,
    project_root: Path,
    project_name: str,
    style_material_id: str | None,
    background_cover_mode: str,
) -> Path:
    draft_path = template_project / "draft_content.json"
    meta_path = template_project / "draft_meta_info.json"
    if not draft_path.is_file() or not meta_path.is_file():
        raise ValueError("Template project must contain draft_content.json and draft_meta_info.json")
    if not project_root.is_dir():
        raise ValueError(f"CapCut project root does not exist: {project_root}")
    destination = project_root / project_name
    if destination.exists():
        raise ValueError(f"CapCut project already exists; refusing to overwrite: {destination}")
    template_draft = load_json(draft_path)
    template_meta = load_json(meta_path)
    select_style_donor(
        template_draft,
        style_draft=None,
        material_id=style_material_id,
    )
    timeline_id = new_uuid()
    project_id = new_uuid()
    rebased = rebase_template_draft(
        template_draft,
        ocr,
        probe,
        timeline_id=timeline_id,
    )
    localized, _ = build_localized_draft(
        ocr,
        rebased.draft,
        translations,
        style_draft=template_draft,
        style_material_id=style_material_id,
        background_cover_mode=background_cover_mode,
    )
    duration_us = int(localized.get("duration") or 0)
    meta = build_meta_info(
        template_meta,
        probe,
        project_name=project_name,
        project_root=project_root,
        destination=destination,
        duration_us=duration_us,
        project_id=project_id,
        video_segment_id=rebased.video_segment_id,
    )
    validate_project_payload(
        ocr,
        localized,
        meta,
        template=template_draft,
        probe=probe,
        old_video_path=rebased.old_video_path,
        old_video_material_id=rebased.old_video_material_id,
    )

    staging = project_root / f".openreel-{uuid.uuid4().hex}.tmp"
    try:
        shutil.copytree(template_project, staging)
        write_project_files(
            staging,
            localized,
            meta,
            timeline_id=timeline_id,
            video_path=probe.path,
        )
        root_bytes = (staging / "draft_content.json").read_bytes()
        timeline_bytes = (staging / "Timelines" / timeline_id / "draft_content.json").read_bytes()
        if root_bytes != timeline_bytes:
            raise ValueError("Root draft and timeline mirror differ")
        registry = load_optional_json(staging / "Timelines" / "project.json")
        registered_ids = [
            str(item.get("id") or "")
            for item in registry.get("timelines") or []
            if isinstance(item, dict)
        ]
        if registry.get("main_timeline_id") != timeline_id or registered_ids != [timeline_id]:
            raise ValueError("CapCut timeline registry does not match the generated timeline")
        mapping = load_optional_json(
            staging
            / "Timelines"
            / timeline_id
            / "common_attachment"
            / "attachment_id_mapping.json",
        )
        mapped_ids = {
            str(item.get("uuid") or "")
            for item in ((mapping.get("id_mapping") or {}).get("mapping") or [])
            if isinstance(item, dict)
        }
        if mapped_ids != set(active_segment_ids(localized)):
            raise ValueError("CapCut timeline ID mapping is incomplete")
        staging.replace(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def main() -> int:
    args = parse_args()
    try:
        if capcut_is_running():
            raise ValueError("CapCut is running. Close CapCut before installing a project")
        ocr_path = Path(args.ocr_json).expanduser().resolve()
        translations_path = Path(args.translations_json).expanduser().resolve()
        video_path = Path(args.video).expanduser().resolve()
        template_project = Path(args.template_project).expanduser().resolve()
        project_root = Path(args.capcut_project_root).expanduser().resolve()
        if not video_path.is_file():
            raise ValueError(f"Target video was not found: {video_path}")
        ocr = load_json(ocr_path)
        payload = load_json(translations_path)
        project_name = sanitize_project_name(args.project_name or f"{video_path.stem}-localized")
        progress(f"probing target video: {video_path}")
        probe = probe_video(video_path)
        validate_video_against_ocr(ocr, probe)
        progress("validating translation JSON")
        translations = load_chatgpt_translations(
            ocr,
            payload,
            safety_profile=args.safety_profile,
        )
        progress(f"building project: {project_name}")
        destination = install_project(
            ocr,
            translations,
            probe,
            template_project=template_project,
            project_root=project_root,
            project_name=project_name,
            style_material_id=args.style_material_id,
            background_cover_mode=args.background_cover_mode,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"CapCut project build failed: {error}", file=sys.stderr)
        return 2
    progress(f"installed: {destination}")
    progress("Open CapCut again to load the new project")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
