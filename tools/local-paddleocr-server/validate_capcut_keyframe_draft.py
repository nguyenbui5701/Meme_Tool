from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


POSITION_X = "KFTypePositionX"
POSITION_Y = "KFTypePositionY"


@dataclass
class DraftTextEntry:
    track_index: int
    segment: dict[str, Any]
    material: dict[str, Any]


@dataclass(frozen=True)
class DisplayRect:
    left: float
    top: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.left + self.width

    @property
    def bottom(self) -> float:
        return self.top + self.height


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and repair CapCut localization position keyframes.",
    )
    parser.add_argument("ocr_json", help="PaddleOCR keyframe timeline JSON.")
    parser.add_argument("draft_json", help="CapCut draft_content.json.")
    parser.add_argument("--output", required=True, help="New repaired draft path.")
    parser.add_argument(
        "--reference-draft",
        help=(
            "Valid local CapCut draft_content.json used to restore missing "
            "top-level schema and machine platform identity."
        ),
    )
    parser.add_argument(
        "--report",
        help="Optional validation report path. Defaults next to --output.",
    )
    parser.add_argument(
        "--fix-keyframes",
        action="store_true",
        help="Replace localization Position X/Y groups with the exact OCR path.",
    )
    parser.add_argument(
        "--fit-text",
        action="store_true",
        help="Shrink or wrap translated text without moving its center.",
    )
    parser.add_argument(
        "--minimum-font-scale",
        type=float,
        default=0.75,
        help="Smallest font scale allowed by --fit-text.",
    )
    parser.add_argument(
        "--allow-missing-segments",
        action="store_true",
        help=(
            "Repair only OCR layers present in an incomplete draft. The output "
            "is partial and missing IDs remain in the validation report."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ocr_path = Path(args.ocr_json).expanduser().resolve()
    draft_path = Path(args.draft_json).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    report_path = (
        Path(args.report).expanduser().resolve()
        if args.report
        else output_path.with_name(f"{output_path.stem}.validation.json")
    )
    if output_path == draft_path:
        print("--output must not overwrite the input draft", file=sys.stderr)
        return 2

    try:
        ocr = load_json(ocr_path)
        draft = load_json(draft_path)
        fixed = copy.deepcopy(draft)
        hydrated_fields: list[str] = []
        if args.reference_draft:
            reference_path = Path(args.reference_draft).expanduser().resolve()
            hydrated_fields = hydrate_draft_from_reference(
                fixed,
                load_json(reference_path),
            )
        report = repair_draft(
            ocr,
            fixed,
            fix_keyframes=args.fix_keyframes,
            fit_text=args.fit_text,
            minimum_font_scale=args.minimum_font_scale,
            allow_missing_segments=args.allow_missing_segments,
        )
        report["hydratedTopLevelFields"] = hydrated_fields
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"CapCut draft validation failed: {error}", file=sys.stderr)
        return 2

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(fixed, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[capcut-kf] matched={report['matchedSegmentCount']} "
        f"keyframes_fixed={report['keyframesFixedCount']} "
        f"text_fitted={report['textFittedCount']} "
        f"missing={report['missingSegmentCount']} "
        f"manual_review={len(report['manualReview'])}",
    )
    print(f"[capcut-kf] wrote: {output_path}")
    print(f"[capcut-kf] report: {report_path}")
    return 0


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ValueError(f"File not found: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def hydrate_draft_from_reference(
    draft: dict[str, Any],
    reference: dict[str, Any],
) -> list[str]:
    """Restore top-level CapCut schema fields without replacing timeline data."""
    hydrated: list[str] = []
    for key, value in reference.items():
        if key not in draft:
            draft[key] = copy.deepcopy(value)
            hydrated.append(key)
    for key in ("platform", "last_modified_platform"):
        if key in reference and draft.get(key) != reference[key]:
            draft[key] = copy.deepcopy(reference[key])
            if key not in hydrated:
                hydrated.append(key)
    validate_platform_identity(draft)
    return hydrated


def validate_platform_identity(draft: dict[str, Any]) -> None:
    missing: list[str] = []
    for key in ("platform", "last_modified_platform"):
        value = draft.get(key)
        if not isinstance(value, dict):
            missing.append(key)
            continue
        if not value.get("app_version") or not value.get("device_id"):
            missing.append(key)
    if missing:
        raise ValueError(
            "CapCut draft is missing local platform identity: "
            f"{', '.join(missing)}. Pass --reference-draft using a project "
            "that opens correctly on this machine.",
        )


def repair_draft(
    ocr: dict[str, Any],
    draft: dict[str, Any],
    *,
    fix_keyframes: bool,
    fit_text: bool,
    minimum_font_scale: float,
    allow_missing_segments: bool = False,
) -> dict[str, Any]:
    ocr_segments = ocr.get("segments")
    if not isinstance(ocr_segments, list) or not ocr_segments:
        raise ValueError("OCR JSON has no segments")
    video = ocr.get("video") or {}
    fps = float(video.get("frame_rate") or 0)
    video_width = int(video.get("width") or 0)
    video_height = int(video.get("height") or 0)
    if fps <= 0 or video_width <= 0 or video_height <= 0:
        raise ValueError("OCR JSON has invalid video metadata")

    canvas = draft.get("canvas_config") or {}
    canvas_width = int(canvas.get("width") or 0)
    canvas_height = int(canvas.get("height") or 0)
    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError("CapCut draft has invalid canvas_config")
    validate_platform_identity(draft)

    display_rect = infer_video_display_rect(
        draft,
        video_width=video_width,
        video_height=video_height,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
    )
    entries = collect_text_entries(draft)
    mapping, missing_segment_ids = map_ocr_segments_to_draft(
        ocr_segments,
        entries,
        allow_missing_segments=allow_missing_segments,
        fps=fps,
        video_width=video_width,
        video_height=video_height,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        display_rect=display_rect,
    )

    keyframes_fixed = 0
    mapped_ocr_segments = [
        item for item in ocr_segments if item["id"] in mapping
    ]
    for ocr_segment in mapped_ocr_segments:
        entry = mapping[ocr_segment["id"]]
        entry.segment["raw_segment_id"] = ocr_segment["id"]
        if fix_keyframes:
            repair_segment_keyframes(
                ocr_segment,
                entry.segment,
                fps=fps,
                video_width=video_width,
                video_height=video_height,
                canvas_width=canvas_width,
                canvas_height=canvas_height,
                display_rect=display_rect,
            )
            if (
                ocr_segment.get("tracking") == "keyframed"
                and len(ocr_segment.get("bbox_keyframes") or []) >= 2
            ):
                keyframes_fixed += 1

    manual_review: list[dict[str, Any]] = []
    fitted: dict[str, float] = {}
    if fit_text:
        fitted, manual_review = fit_localization_text(
            mapped_ocr_segments,
            mapping,
            fps=fps,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
            video_width=video_width,
            video_height=video_height,
            display_rect=display_rect,
            minimum_font_scale=min(1.0, max(0.1, minimum_font_scale)),
        )

    return {
        "matchedSegmentCount": len(mapping),
        "sourceSegmentCount": len(ocr_segments),
        "missingSegmentCount": len(missing_segment_ids),
        "missingSegmentIds": missing_segment_ids,
        "keyframesFixedCount": keyframes_fixed,
        "textFittedCount": len(fitted),
        "fittedSegments": [
            {"id": segment_id, "fontScale": round(scale, 6)}
            for segment_id, scale in sorted(fitted.items())
        ],
        "manualReview": manual_review,
        "videoDisplayRect": {
            "left": display_rect.left,
            "top": display_rect.top,
            "width": display_rect.width,
            "height": display_rect.height,
        },
    }


def collect_text_entries(draft: dict[str, Any]) -> list[DraftTextEntry]:
    materials = {
        item.get("id"): item
        for item in (draft.get("materials") or {}).get("texts", [])
        if item.get("id")
    }
    entries: list[DraftTextEntry] = []
    for track_index, track in enumerate(draft.get("tracks") or []):
        for segment in track.get("segments") or []:
            material = materials.get(segment.get("material_id"))
            if material is not None:
                entries.append(DraftTextEntry(track_index, segment, material))
    return entries


def infer_video_display_rect(
    draft: dict[str, Any],
    *,
    video_width: int,
    video_height: int,
    canvas_width: int,
    canvas_height: int,
) -> DisplayRect:
    video_materials = {
        item.get("id"): item
        for item in (draft.get("materials") or {}).get("videos", [])
        if item.get("id")
    }
    candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for track in draft.get("tracks") or []:
        if track.get("type") != "video":
            continue
        for segment in track.get("segments") or []:
            material = video_materials.get(segment.get("material_id"))
            if material is None:
                continue
            if int(material.get("width") or 0) == video_width and int(
                material.get("height") or 0,
            ) == video_height:
                candidates.append((segment, material))
    if len(candidates) != 1:
        raise ValueError(
            "Cannot uniquely identify the source video segment in the CapCut draft",
        )

    segment, material = candidates[0]
    crop = material.get("crop") or {}
    expected_crop = {
        "upper_left_x": 0.0,
        "upper_left_y": 0.0,
        "upper_right_x": 1.0,
        "upper_right_y": 0.0,
        "lower_left_x": 0.0,
        "lower_left_y": 1.0,
        "lower_right_x": 1.0,
        "lower_right_y": 1.0,
    }
    if any(abs(float(crop.get(key, value)) - value) > 1e-6 for key, value in expected_crop.items()):
        raise ValueError("Cropped video display mapping is not supported safely")
    clip = segment.get("clip") or {}
    if abs(float(clip.get("rotation") or 0)) > 1e-6:
        raise ValueError("Rotated video display mapping is not supported safely")

    base_scale = min(canvas_width / video_width, canvas_height / video_height)
    clip_scale = clip.get("scale") or {}
    display_width = video_width * base_scale * float(clip_scale.get("x") or 1)
    display_height = video_height * base_scale * float(clip_scale.get("y") or 1)
    transform = clip.get("transform") or {}
    center_x = canvas_width / 2 + float(transform.get("x") or 0) * canvas_width / 2
    center_y = canvas_height / 2 - float(transform.get("y") or 0) * canvas_height / 2
    return DisplayRect(
        left=center_x - display_width / 2,
        top=center_y - display_height / 2,
        width=display_width,
        height=display_height,
    )


def map_ocr_segments_to_draft(
    ocr_segments: list[dict[str, Any]],
    entries: list[DraftTextEntry],
    *,
    allow_missing_segments: bool = False,
    **mapping_options: Any,
) -> tuple[dict[str, DraftTextEntry], list[str]]:
    by_id = {item["id"]: item for item in ocr_segments}
    mapping: dict[str, DraftTextEntry] = {}
    used_entries: set[int] = set()
    for entry in entries:
        raw_id = entry.segment.get("raw_segment_id")
        if raw_id not in by_id:
            continue
        if raw_id in mapping:
            raise ValueError(f"Duplicate raw_segment_id in draft: {raw_id}")
        if not timeranges_close(
            draft_timerange(entry.segment),
            ocr_timerange(by_id[raw_id], mapping_options["fps"]),
        ):
            raise ValueError(f"Timeline mismatch for raw_segment_id: {raw_id}")
        mapping[raw_id] = entry
        used_entries.add(id(entry))

    remaining_ocr = [item for item in ocr_segments if item["id"] not in mapping]
    grouped_ocr: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for item in remaining_ocr:
        grouped_ocr.setdefault(ocr_timerange(item, mapping_options["fps"]), []).append(item)

    missing_segment_ids: list[str] = []
    for timerange, group in grouped_ocr.items():
        candidates = [
            entry
            for entry in entries
            if id(entry) not in used_entries
            and timeranges_close(draft_timerange(entry.segment), timerange)
        ]
        if len(candidates) < len(group):
            missing_segment_ids.extend(item["id"] for item in group)
            continue
        if len(group) > 8 or len(candidates) > 10:
            raise ValueError(f"Too many ambiguous layers at timerange {timerange}")

        ranked: list[tuple[float, tuple[DraftTextEntry, ...]]] = []
        for assignment in itertools.permutations(candidates, len(group)):
            score = sum(
                transform_distance(
                    expected_segment_transform(item, **mapping_options),
                    entry.segment,
                )
                for item, entry in zip(group, assignment)
            )
            ranked.append((score, assignment))
        ranked.sort(key=lambda item: item[0])
        if len(ranked) > 1 and abs(ranked[0][0] - ranked[1][0]) < 1e-9:
            ids = ", ".join(item["id"] for item in group)
            raise ValueError(f"Ambiguous legacy draft mapping for OCR segment(s): {ids}")
        for item, entry in zip(group, ranked[0][1]):
            mapping[item["id"]] = entry
            used_entries.add(id(entry))

    missing_segment_ids = sorted(
        set(missing_segment_ids),
        key=lambda value: int(value.rsplit("_", 1)[-1]),
    )
    if missing_segment_ids and not allow_missing_segments:
        preview = ", ".join(missing_segment_ids)
        raise ValueError(
            f"Draft is missing {len(missing_segment_ids)} OCR segment layer(s): "
            f"{preview}. Regenerate the ChatGPT draft or use "
            "--allow-missing-segments only for a partial review draft.",
        )
    return mapping, missing_segment_ids


def ocr_timerange(segment: dict[str, Any], fps: float) -> tuple[int, int]:
    first_frame = int(segment["first_visible_frame"])
    last_frame = int(segment["last_visible_frame"])
    return (
        round(first_frame / fps * 1_000_000),
        round((last_frame - first_frame + 1) / fps * 1_000_000),
    )


def draft_timerange(segment: dict[str, Any]) -> tuple[int, int]:
    timerange = segment.get("target_timerange") or {}
    return (int(timerange.get("start") or 0), int(timerange.get("duration") or 0))


def timeranges_close(
    left: tuple[int, int],
    right: tuple[int, int],
    tolerance_us: int = 2,
) -> bool:
    return (
        abs(left[0] - right[0]) <= tolerance_us
        and abs(left[1] - right[1]) <= tolerance_us
    )


def expected_segment_transform(segment: dict[str, Any], **options: Any) -> tuple[float, float]:
    keyframes = segment.get("bbox_keyframes") or []
    bbox = keyframe_position_bbox(keyframes[-1]) if keyframes else segment["cover_bbox"]
    return map_bbox_center_to_transform(bbox, **options)


def keyframe_position_bbox(keyframe: dict[str, Any]) -> dict[str, Any]:
    motion_bbox = keyframe.get("motion_cover_bbox")
    return motion_bbox if isinstance(motion_bbox, dict) else keyframe["cover_bbox"]


def map_bbox_center_to_transform(
    bbox: dict[str, Any],
    *,
    video_width: int,
    video_height: int,
    canvas_width: int,
    canvas_height: int,
    display_rect: DisplayRect,
    **_: Any,
) -> tuple[float, float]:
    center_x = float(bbox["x"]) + float(bbox["width"]) / 2
    center_y = float(bbox["y"]) + float(bbox["height"]) / 2
    canvas_x = display_rect.left + center_x / video_width * display_rect.width
    canvas_y = display_rect.top + center_y / video_height * display_rect.height
    return (
        2 * canvas_x / canvas_width - 1,
        1 - 2 * canvas_y / canvas_height,
    )


def transform_distance(expected: tuple[float, float], segment: dict[str, Any]) -> float:
    transform = ((segment.get("clip") or {}).get("transform") or {})
    return math.hypot(
        float(transform.get("x") or 0) - expected[0],
        float(transform.get("y") or 0) - expected[1],
    )


def repair_segment_keyframes(
    ocr_segment: dict[str, Any],
    draft_segment: dict[str, Any],
    *,
    fps: float,
    **mapping_options: Any,
) -> None:
    keyframes = ocr_segment.get("bbox_keyframes") or []
    if ocr_segment.get("tracking") != "keyframed" or len(keyframes) < 2:
        draft_segment["common_keyframes"] = []
        draft_segment["keyframe_refs"] = []
        transform = map_bbox_center_to_transform(
            ocr_segment["cover_bbox"],
            **mapping_options,
        )
        set_segment_transform(draft_segment, transform)
        return

    first_frame = int(ocr_segment["first_visible_frame"])
    duration = draft_timerange(draft_segment)[1]
    values: list[tuple[int, float, float]] = []
    for item in keyframes:
        transform_x, transform_y = map_bbox_center_to_transform(
            keyframe_position_bbox(item),
            **mapping_options,
        )
        offset = round((int(item["frame"]) - first_frame) / fps * 1_000_000)
        values.append((min(duration, max(0, offset)), transform_x, transform_y))

    extras = canonical_constant_groups(draft_segment.get("common_keyframes") or [])
    draft_segment["common_keyframes"] = [
        build_position_group(POSITION_X, [(offset, x) for offset, x, _ in values]),
        build_position_group(POSITION_Y, [(offset, y) for offset, _, y in values]),
        *extras,
    ]
    draft_segment["keyframe_refs"] = []
    set_segment_transform(draft_segment, (values[-1][1], values[-1][2]))


def build_position_group(
    property_type: str,
    values: list[tuple[int, float]],
) -> dict[str, Any]:
    return {
        "id": new_uuid(),
        "material_id": "",
        "property_type": property_type,
        "keyframe_list": [
            {
                "id": new_uuid(),
                "curveType": "Line",
                "time_offset": offset,
                "left_control": {"x": 0.0, "y": 0.0},
                "right_control": {"x": 0.0, "y": 0.0},
                "values": [value],
                "string_value": "",
                "graphID": "",
            }
            for offset, value in values
        ],
    }


def canonical_constant_groups(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for group in groups:
        property_type = group.get("property_type")
        if property_type in {POSITION_X, POSITION_Y}:
            continue
        items = group.get("keyframe_list") or []
        if not items:
            continue
        item = copy.deepcopy(items[0])
        item["id"] = new_uuid()
        item["curveType"] = "Line"
        item["time_offset"] = 0
        if property_type == "KFTypeScaleX":
            item["values"] = [1.0]
        elif property_type == "KFTypeRotation":
            item["values"] = [0.0]
        else:
            continue
        fixed_group = copy.deepcopy(group)
        fixed_group["id"] = new_uuid()
        fixed_group["keyframe_list"] = [item]
        result.append(fixed_group)
    return result


def set_segment_transform(segment: dict[str, Any], value: tuple[float, float]) -> None:
    clip = segment.setdefault("clip", {})
    transform = clip.setdefault("transform", {})
    transform["x"], transform["y"] = value


def new_uuid() -> str:
    return str(uuid.uuid4()).upper()


def fit_localization_text(
    ocr_segments: list[dict[str, Any]],
    mapping: dict[str, DraftTextEntry],
    *,
    fps: float,
    canvas_width: int,
    canvas_height: int,
    video_width: int,
    video_height: int,
    display_rect: DisplayRect,
    minimum_font_scale: float,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    factors = {item["id"]: 1.0 for item in ocr_segments}
    sizes: dict[str, tuple[float, float]] = {}
    manual_review: list[dict[str, Any]] = []
    safe_rect = DisplayRect(
        display_rect.left + 12,
        display_rect.top + 12,
        max(1, display_rect.width - 24),
        max(1, display_rect.height - 24),
    )

    for item in ocr_segments:
        entry = mapping[item["id"]]
        size = measure_material(entry.material)
        sizes[item["id"]] = size
        required = safe_area_scale(
            item,
            size,
            video_width=video_width,
            video_height=video_height,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
            display_rect=display_rect,
            safe_rect=safe_rect,
        )
        if required < minimum_font_scale and try_wrap_material(entry.material):
            size = measure_material(entry.material)
            sizes[item["id"]] = size
            required = safe_area_scale(
                item,
                size,
                video_width=video_width,
                video_height=video_height,
                canvas_width=canvas_width,
                canvas_height=canvas_height,
                display_rect=display_rect,
                safe_rect=safe_rect,
            )
        factors[item["id"]] = max(minimum_font_scale, min(1.0, required))
        if required < minimum_font_scale:
            manual_review.append(
                review_item(item["id"], item["start_time"], "safe_area"),
            )

    shrink_for_collisions(
        ocr_segments,
        sizes,
        factors,
        minimum_font_scale=minimum_font_scale,
        fps=fps,
        video_width=video_width,
        video_height=video_height,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        display_rect=display_rect,
    )

    unresolved = find_collisions(
        ocr_segments,
        sizes,
        factors,
        fps=fps,
        video_width=video_width,
        video_height=video_height,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
        display_rect=display_rect,
    )
    manual_review.extend(unresolved)

    fitted: dict[str, float] = {}
    for item in ocr_segments:
        factor = factors[item["id"]]
        if factor < 1.0 - 1e-6:
            scale_material_font(mapping[item["id"]].material, factor)
            fitted[item["id"]] = factor
    return fitted, deduplicate_review(manual_review)


def material_text(material: dict[str, Any]) -> tuple[dict[str, Any], str]:
    try:
        content = json.loads(material.get("content") or "{}")
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid CapCut text material content: {material.get('id')}") from error
    return content, str(content.get("text") or "")


def measure_material(material: dict[str, Any]) -> tuple[float, float]:
    content, text = material_text(material)
    styles = content.get("styles") or []
    style = styles[0] if styles else {}
    font = style.get("font") or {}
    font_path = Path(str(font.get("path") or material.get("font_path") or ""))
    if not font_path.exists():
        raise ValueError(f"Font file not found for text material {material.get('id')}: {font_path}")
    font_size = max(1, round(float(material.get("text_size") or 30)))
    loaded_font = ImageFont.truetype(str(font_path), font_size)
    draw = ImageDraw.Draw(Image.new("L", (1, 1)))
    spacing = max(0, round(font_size * float(material.get("line_spacing") or 0)))
    box = draw.multiline_textbbox((0, 0), text or " ", font=loaded_font, spacing=spacing)
    return (max(1.0, box[2] - box[0] + 16), max(1.0, box[3] - box[1] + 12))


def try_wrap_material(material: dict[str, Any]) -> bool:
    content, text = material_text(material)
    if "\n" in text or len(text) <= 12 or " " not in text:
        return False
    words = text.split()
    if len(words) < 2:
        return False
    best_index = min(
        range(1, len(words)),
        key=lambda index: abs(len(" ".join(words[:index])) - len(" ".join(words[index:]))),
    )
    content["text"] = " ".join(words[:best_index]) + "\n" + " ".join(words[best_index:])
    for style in content.get("styles") or []:
        value = style.get("range")
        if isinstance(value, list) and len(value) == 2:
            style["range"] = [0, len(content["text"])]
    material["content"] = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    return True


def scale_material_font(material: dict[str, Any], factor: float) -> None:
    for key in ("font_size", "text_size", "subtitle_template_original_fontsize"):
        value = material.get(key)
        if isinstance(value, (int, float)) and value > 0:
            material[key] = value * factor
    content, _ = material_text(material)
    for style in content.get("styles") or []:
        if isinstance(style.get("size"), (int, float)):
            style["size"] *= factor
    material["content"] = json.dumps(content, ensure_ascii=False, separators=(",", ":"))


def safe_area_scale(
    segment: dict[str, Any],
    size: tuple[float, float],
    *,
    safe_rect: DisplayRect,
    **mapping_options: Any,
) -> float:
    result = 1.0
    for frame in segment_sample_frames(segment):
        center = segment_canvas_center(segment, frame, **mapping_options)
        available_width = max(0.0, 2 * min(center[0] - safe_rect.left, safe_rect.right - center[0]))
        available_height = max(0.0, 2 * min(center[1] - safe_rect.top, safe_rect.bottom - center[1]))
        result = min(result, available_width / size[0], available_height / size[1])
    return result


def shrink_for_collisions(
    segments: list[dict[str, Any]],
    sizes: dict[str, tuple[float, float]],
    factors: dict[str, float],
    *,
    minimum_font_scale: float,
    **mapping_options: Any,
) -> None:
    for _ in range(20):
        collisions = collision_pairs(segments, sizes, factors, **mapping_options)
        if not collisions:
            return
        changed = False
        for left, right, _ in collisions:
            left_ratio = translated_expansion_ratio(left, sizes[left["id"]])
            right_ratio = translated_expansion_ratio(right, sizes[right["id"]])
            ordered = (
                (left, right)
                if left_ratio >= right_ratio
                else (right, left)
            )
            for target in ordered:
                current = factors[target["id"]]
                reduced = max(minimum_font_scale, current * 0.95)
                if reduced < current - 1e-6:
                    factors[target["id"]] = reduced
                    changed = True
                    break
        if not changed:
            return


def find_collisions(
    segments: list[dict[str, Any]],
    sizes: dict[str, tuple[float, float]],
    factors: dict[str, float],
    **mapping_options: Any,
) -> list[dict[str, Any]]:
    return [
        {
            "segmentIds": [left["id"], right["id"]],
            "time": round(frame / float(mapping_options["fps"]), 6),
            "reason": "collision",
        }
        for left, right, frame in collision_pairs(
            segments,
            sizes,
            factors,
            **mapping_options,
        )
    ]


def collision_pairs(
    segments: list[dict[str, Any]],
    sizes: dict[str, tuple[float, float]],
    factors: dict[str, float],
    **mapping_options: Any,
) -> list[tuple[dict[str, Any], dict[str, Any], int]]:
    collisions: list[tuple[dict[str, Any], dict[str, Any], int]] = []
    for index, left in enumerate(segments[:-1]):
        for right in segments[index + 1 :]:
            first = max(int(left["first_visible_frame"]), int(right["first_visible_frame"]))
            last = min(int(left["last_visible_frame"]), int(right["last_visible_frame"]))
            if first > last:
                continue
            for frame in range(first, last + 1):
                left_rect = segment_text_rect(
                    left,
                    frame,
                    sizes[left["id"]],
                    factors[left["id"]],
                    **mapping_options,
                )
                right_rect = segment_text_rect(
                    right,
                    frame,
                    sizes[right["id"]],
                    factors[right["id"]],
                    **mapping_options,
                )
                if rectangles_overlap(left_rect, right_rect):
                    collisions.append((left, right, frame))
                    break
    return collisions


def segment_text_rect(
    segment: dict[str, Any],
    frame: int,
    size: tuple[float, float],
    factor: float,
    **mapping_options: Any,
) -> tuple[float, float, float, float]:
    center_x, center_y = segment_canvas_center(segment, frame, **mapping_options)
    width = size[0] * factor
    height = size[1] * factor
    return (
        center_x - width / 2,
        center_y - height / 2,
        center_x + width / 2,
        center_y + height / 2,
    )


def rectangles_overlap(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> bool:
    return not (
        left[2] <= right[0]
        or right[2] <= left[0]
        or left[3] <= right[1]
        or right[3] <= left[1]
    )


def segment_sample_frames(segment: dict[str, Any]) -> list[int]:
    keyframes = segment.get("bbox_keyframes") or []
    if keyframes:
        return [int(item["frame"]) for item in keyframes]
    return [int(segment["first_visible_frame"]), int(segment["last_visible_frame"])]


def segment_canvas_center(
    segment: dict[str, Any],
    frame: int,
    **mapping_options: Any,
) -> tuple[float, float]:
    bbox = segment_bbox_at_frame(segment, frame)
    transform = map_bbox_center_to_transform(bbox, **mapping_options)
    return (
        (transform[0] + 1) * float(mapping_options["canvas_width"]) / 2,
        (1 - transform[1]) * float(mapping_options["canvas_height"]) / 2,
    )


def segment_bbox_at_frame(segment: dict[str, Any], frame: int) -> dict[str, float]:
    keyframes = segment.get("bbox_keyframes") or []
    if not keyframes:
        return segment["cover_bbox"]
    if frame <= int(keyframes[0]["frame"]):
        return keyframe_position_bbox(keyframes[0])
    if frame >= int(keyframes[-1]["frame"]):
        return keyframe_position_bbox(keyframes[-1])
    for previous, following in zip(keyframes, keyframes[1:]):
        previous_frame = int(previous["frame"])
        following_frame = int(following["frame"])
        if previous_frame <= frame <= following_frame:
            progress = (frame - previous_frame) / max(1, following_frame - previous_frame)
            previous_bbox = keyframe_position_bbox(previous)
            following_bbox = keyframe_position_bbox(following)
            return {
                key: float(previous_bbox[key])
                + (float(following_bbox[key]) - float(previous_bbox[key]))
                * progress
                for key in ("x", "y", "width", "height")
            }
    return keyframe_position_bbox(keyframes[-1])


def translated_expansion_ratio(
    segment: dict[str, Any],
    size: tuple[float, float],
) -> float:
    source_width = max(1.0, float(segment["cover_bbox"]["width"]))
    return size[0] / source_width


def review_item(segment_id: str, time: float, reason: str) -> dict[str, Any]:
    return {"segmentIds": [segment_id], "time": round(float(time), 6), "reason": reason}


def deduplicate_review(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for item in items:
        key = (tuple(item["segmentIds"]), item["reason"])
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
