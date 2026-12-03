"""Reassign translation rows to the current OCR IDs using their source text."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any


SCHEMA = "openreel-vietnamese-translations-v1"
SPACE_RE = re.compile(r"\s+")
DECORATIVE_MARKERS = "*\uff0a\u2605\u2606"


def comparable_source(text: str) -> str:
    return SPACE_RE.sub("", text).translate(str.maketrans({"\uff08": "(", "\uff09": ")"}))


def numeric_id(value: str) -> int:
    match = re.fullmatch(r"ocr_(\d+)", value)
    return int(match.group(1)) if match else 1_000_000


def align_translations(
    ocr: dict[str, Any], translations: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if translations.get("type") != SCHEMA:
        raise ValueError(f"Translation JSON type must be {SCHEMA!r}")
    video = ocr.get("video") or {}
    translation_video = translations.get("video") or {}
    if (
        translation_video.get("filename") != video.get("filename")
        or translation_video.get("totalFrames") != video.get("total_frames")
    ):
        raise ValueError("Translation filename/frame count does not match OCR video")
    segments = ocr.get("segments")
    rows = translations.get("translations")
    if not isinstance(segments, list) or not isinstance(rows, list):
        raise ValueError("Both inputs must contain segment/translation arrays")
    ids = [str(segment.get("id") or "") for segment in segments if isinstance(segment, dict)]
    row_ids = [str(row.get("id") or "") for row in rows if isinstance(row, dict)]
    if (len(ids) != len(segments) or len(row_ids) != len(rows)
            or not all(ids) or not all(row_ids)
            or len(set(ids)) != len(ids) or len(set(row_ids)) != len(row_ids)):
        raise ValueError("OCR or translation IDs are missing or duplicated")
    if any(not isinstance(s.get("text"), str) or not s["text"] for s in segments):
        raise ValueError("OCR segment has no source text")
    if any(not isinstance(row.get("sourceText"), str)
           or not isinstance(row.get("translatedText"), str)
           or not row["translatedText"].strip() for row in rows):
        raise ValueError("Translation row has no source or translated text")

    matches: dict[int, tuple[int, str]] = {}
    unused = set(range(len(rows)))

    def assign(stage: str, eligible: Any) -> None:
        for index, segment in enumerate(segments):
            if index in matches:
                continue
            candidates = [row_index for row_index in unused
                          if eligible(segment, rows[row_index])]
            if not candidates:
                continue
            chosen = min(candidates, key=lambda row_index: (
                abs(numeric_id(row_ids[row_index]) - numeric_id(ids[index])), row_index,
            ))
            matches[index] = (chosen, stage)
            unused.remove(chosen)

    assign("same-id", lambda s, r: s["id"] == r["id"] and s["text"] == r["sourceText"])
    assign("source", lambda s, r: s["text"] == r["sourceText"])
    assign("format", lambda s, r: comparable_source(s["text"]) == comparable_source(r["sourceText"]))
    assign("marker", lambda s, r: (
        s["text"].lstrip(DECORATIVE_MARKERS) == r["sourceText"].lstrip(DECORATIVE_MARKERS)
        and s["text"] != r["sourceText"]
        and bool(s["text"].lstrip(DECORATIVE_MARKERS))
        and (s["text"].startswith(tuple(DECORATIVE_MARKERS))
             or r["sourceText"].startswith(tuple(DECORATIVE_MARKERS)))
    ))
    if not matches and segments:
        raise ValueError("No source text matches this OCR timeline")

    aligned = copy.deepcopy(translations)
    output_rows = []
    remapped = []
    fallback = []
    for index, segment in enumerate(segments):
        segment_id, source = ids[index], segment["text"]
        if index in matches:
            row_index, stage = matches[index]
            row = copy.deepcopy(rows[row_index])
            if row["id"] != segment_id or stage != "same-id":
                remapped.append(f"{segment_id} <- {row['id']} ({stage})")
            if stage == "marker" and source.startswith("*") and not row["translatedText"].startswith("*"):
                row["translatedText"] = "*" + row["translatedText"]
            row["id"], row["sourceText"] = segment_id, source
        else:
            fallback.append(segment_id)
            row = {
                "id": segment_id, "sourceText": source, "translatedText": source,
                "safetyCategories": [], "safetyAction": "none", "confidence": "low",
                "needsReview": True,
            }
        output_rows.append(row)
    aligned["translations"] = output_rows
    return aligned, {
        "matched": len(matches), "remapped": remapped, "fallback": fallback,
        "unused": [row_ids[index] for index in sorted(unused)],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ocr_json", type=Path)
    parser.add_argument("translations_json", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        source_paths = {args.ocr_json.resolve(), args.translations_json.resolve()}
        output = args.output.resolve()
        if output in source_paths or output.exists():
            raise ValueError("Output must be a new file, distinct from both inputs")
        ocr = json.loads(args.ocr_json.read_text(encoding="utf-8-sig"))
        translations = json.loads(args.translations_json.read_text(encoding="utf-8-sig"))
        aligned, report = align_translations(ocr, translations)
        # Use the project builder's strict validator before writing a usable file.
        from build_capcut_project import load_chatgpt_translations

        load_chatgpt_translations(ocr, aligned, safety_profile="multi-platform")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent,
                                         prefix=output.name + ".", suffix=".tmp", delete=False) as temp:
            temp.write(json.dumps(aligned, ensure_ascii=False, indent=2) + "\n")
            temp_path = Path(temp.name)
        try:
            os.replace(temp_path, output)
        finally:
            temp_path.unlink(missing_ok=True)
        print(f"[translations] wrote: {output}")
        print(f"[translations] matched={report['matched']} remapped={len(report['remapped'])} "
              f"fallback={len(report['fallback'])} unused={len(report['unused'])}")
        if report["remapped"]:
            print("[translations] reassigned: " + ", ".join(report["remapped"]))
        if report["fallback"]:
            print("[translations] REVIEW source-text fallback IDs: " + ", ".join(report["fallback"]))
        if report["unused"]:
            print("[translations] unused old IDs: " + ", ".join(report["unused"]))
        return 3 if report["fallback"] else 0
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"[translations] ERROR: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
