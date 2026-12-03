from __future__ import annotations

import argparse
import bisect
import copy
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from validate_capcut_keyframe_draft import (
    POSITION_X,
    POSITION_Y,
    infer_video_display_rect,
    load_json,
    measure_material,
    repair_draft,
    scale_material_font,
    validate_platform_identity,
)


CACHE_VERSION = 2
POLICY_VERSION = "capcut-local-translation-v1.3.2-adaptive-review-role-colors-v2"
SEGMENT_ROLES = ("label", "dialogue", "caption", "narration", "title", "warning")
DEFAULT_ENDPOINT = "http://127.0.0.1:11434/api/chat"
DEFAULT_HEALTH_ENDPOINT = "http://127.0.0.1:11434/api/tags"
DEFAULT_MODEL = "qwen3:4b-instruct"
DEFAULT_TRANSLATION_RULES_PATH = Path(__file__).with_name(
    "Prompt_dich_v1.3.2_translation_only.txt",
)
GEN_Z_MEME_RULES_PATH = Path(__file__).with_name("Prompt_dich_gen_z_meme_v1.txt")
CONTEXT_CHUNK_MAX_SEGMENTS = 32
CONTEXT_CHUNK_MAX_SOURCE_CHARS = 1800
CONTEXT_MERGE_FAN_IN = 6
FALLBACK_TRANSLATION_RULES = """\
- Understand the complete story, speaker relationships, setup, and punchline first.
- Translate by meaning into idiomatic Vietnamese, not word by word or with Chinese syntax.
- Match the scene tone without forcing slang or jokes that are absent from the source.
- Keep names, numbers, roles, pronouns, and the exact source line count consistent.
- Capitalize the first letter of every Vietnamese output line.
"""

ALWAYS_CENSOR = (
    ("giết chết", "g.i.e.t c.h.e.t"),
    ("đánh chết", "đánh c.h.e.t"),
    ("giết người", "g.i.e.t người"),
    ("bắt cóc", "b.a.t c.o.c"),
    ("tự sát", "t.u s.a.t"),
    ("tự tử", "t.u t.u"),
    ("chết", "c.h.e.t"),
    ("giết", "g.i.e.t"),
)
CONTEXTUAL_VIOLENCE_CENSOR = (
    ("máu", "m.a.u"),
    ("đâm", "d.a.m"),
    ("bắn", "b.a.n"),
    ("súng", "s.u.n.g"),
    ("dao", "d.a.o"),
)
BROAD_REVIEW_TERMS = {
    "self-harm": ("tự hại", "tự vẫn"),
    "sexual": ("hiếp dâm", "ấu dâm", "quan hệ tình dục"),
    "drugs": ("ma túy", "cocaine", "heroin", "thuốc lắc"),
    "gambling": ("cá độ", "đánh bạc", "casino"),
    "harassment": ("đồ súc vật", "đồ khốn", "ngu như"),
}


class OllamaError(ValueError):
    pass


@dataclass
class TranslationResult:
    segment_id: str
    translated_text: str
    safety_categories: list[str]
    safety_action: str
    confidence: str
    needs_review: bool = False
    fallback: bool = False
    safety_changed: bool = False
    segment_role: str = "unspecified"
    naturalness_risk: str = "low"
    line_structure_changed: bool = False


@dataclass
class TranslationSummary:
    results: dict[str, TranslationResult]
    translated_count: int
    fallback_ids: list[str]
    safety_changed_ids: list[str]
    review_ids: list[str]
    cache_hit_count: int
    reviewed_ids: list[str]
    review_failed_ids: list[str]


@dataclass
class StyleDonor:
    material: dict[str, Any]
    segment: dict[str, Any]
    track: dict[str, Any]
    extra_materials: dict[str, list[dict[str, Any]]]


Transport = Callable[[str, str, dict[str, Any] | None, float], dict[str, Any]]


def progress(message: str, *, file: Any = None) -> None:
    print(
        f"[capcut-local] {message}",
        file=file if file is not None else sys.stdout,
        flush=True,
    )


def run_with_heartbeat(
    operation: Callable[[], dict[str, Any]],
    *,
    label: str,
    interval_seconds: float,
) -> dict[str, Any]:
    if interval_seconds <= 0:
        return operation()

    started_at = time.monotonic()
    stopped = threading.Event()

    def report() -> None:
        while not stopped.wait(interval_seconds):
            elapsed = time.monotonic() - started_at
            progress(f"still working: {label} | elapsed={elapsed:.0f}s")

    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    try:
        return operation()
    finally:
        stopped.set()
        reporter.join(timeout=0.2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Translate PaddleOCR timeline text through local Ollama and build "
            "a complete CapCut draft deterministically."
        ),
    )
    parser.add_argument("ocr_json", help="PaddleOCR keyframe timeline JSON.")
    parser.add_argument(
        "draft_json",
        help="Valid original CapCut draft_content.json for the same video.",
    )
    parser.add_argument("--output", required=True, help="New localized draft path.")
    parser.add_argument(
        "--style-draft",
        help="Optional CapCut draft used only as a subtitle style donor.",
    )
    parser.add_argument(
        "--style-material-id",
        help="Exact text material ID to use as the subtitle style donor.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--translation-style",
        choices=("adaptive", "natural", "gen-z-meme"),
        default="adaptive",
        help=(
            "Vietnamese writing profile: adaptive V1.3.2 (default), restrained "
            "natural wording, or freer Gen Z/internet-meme wording."
        ),
    )
    parser.add_argument(
        "--translation-rules",
        default=str(DEFAULT_TRANSLATION_RULES_PATH),
        help=(
            "Translation/style rules file. Only the translation and relationship "
            "sections before the censor section are sent to Ollama."
        ),
    )
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--health-endpoint", default=DEFAULT_HEALTH_ENDPOINT)
    parser.add_argument(
        "--safety-profile",
        choices=("multi-platform", "prompt-v1.3"),
        default="multi-platform",
    )
    parser.add_argument(
        "--review-mode",
        choices=("selective", "all", "off"),
        default="selective",
        help="Naturalize selected risky translations, every translation, or none.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--num-context", type=int, default=8192)
    parser.add_argument(
        "--progress-interval-seconds",
        type=float,
        default=10.0,
        help="Print a heartbeat while waiting for Ollama (0 disables heartbeat).",
    )
    parser.add_argument(
        "--skip-project-context",
        action="store_true",
        help=(
            "Skip the optional whole-project name/relationship summary and "
            "translate using shot batches plus neighboring text only."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        help="Override the default local translation cache directory.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Do not read or write the local translation cache.",
    )
    parser.add_argument(
        "--keep-original-text",
        action="store_true",
        help=(
            "Keep text layers already present in the input draft. By default, "
            "localization replaces all original text layers."
        ),
    )
    parser.add_argument(
        "--background-cover-mode",
        choices=("compact", "ocr", "content"),
        default="compact",
        help=(
            "Use compact zero-padding backgrounds (default), OCR cover "
            "geometry, or keep the style donor's background sizing."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started_at = time.monotonic()
    ocr_path = Path(args.ocr_json).expanduser().resolve()
    draft_path = Path(args.draft_json).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    translation_rules_path = Path(args.translation_rules).expanduser().resolve()
    style_path = (
        Path(args.style_draft).expanduser().resolve()
        if args.style_draft
        else None
    )

    if output_path in {ocr_path, draft_path, style_path}:
        print("--output must not overwrite an input file", file=sys.stderr)
        return 2

    try:
        progress(f"loading OCR JSON: {ocr_path}")
        ocr = load_json(ocr_path)
        progress(f"loading CapCut draft: {draft_path}")
        base_draft = load_json(draft_path)
        style_draft = load_json(style_path) if style_path else None
        translation_rules = load_translation_rules(translation_rules_path)
        translation_style_rules = load_translation_style_rules(
            args.translation_style,
        )
        progress(f"translation rules: {translation_rules_path}")
        progress(f"translation style: {args.translation_style}")
        validate_inputs(ocr, base_draft)
        select_style_donor(
            base_draft,
            style_draft=style_draft,
            material_id=args.style_material_id,
        )
        progress("inputs and CapCut style donor validated")

        cache_dir = (
            Path(args.cache_dir).expanduser().resolve()
            if args.cache_dir
            else default_cache_dir()
        )
        client = OllamaClient(
            endpoint=args.endpoint,
            health_endpoint=args.health_endpoint,
            model=args.model,
            timeout_seconds=max(1.0, args.timeout_seconds),
            num_context=max(2048, args.num_context),
            progress_interval_seconds=max(0.0, args.progress_interval_seconds),
        )
        translation_summary = translate_ocr_segments(
            ocr,
            client,
            safety_profile=args.safety_profile,
            batch_size=max(1, min(32, args.batch_size)),
            retries=max(0, args.retries),
            cache_dir=None if args.no_cache else cache_dir,
            skip_project_context=args.skip_project_context,
            translation_rules=translation_rules,
            translation_style=args.translation_style,
            translation_style_rules=translation_style_rules,
            review_mode=args.review_mode,
        )
        progress("translation complete; building deterministic CapCut layers")
        localized_draft, build_summary = build_localized_draft(
            ocr,
            base_draft,
            translation_summary.results,
            style_draft=style_draft,
            style_material_id=args.style_material_id,
            keep_original_text=args.keep_original_text,
            background_cover_mode=args.background_cover_mode,
        )
        progress(f"writing output: {output_path}")
        atomic_write_json(output_path, localized_draft)
    except KeyboardInterrupt:
        print(
            "CapCut local localization interrupted; completed batches remain cached.",
            file=sys.stderr,
        )
        return 130
    except (
        OSError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
        OllamaError,
    ) as error:
        print(f"CapCut local localization failed: {error}", file=sys.stderr)
        return 2

    progress(
        f"segments={build_summary['localizationSegmentCount']} "
        f"translated={translation_summary.translated_count} "
        f"cache_hits={translation_summary.cache_hit_count} "
        f"censored={len(translation_summary.safety_changed_ids)} "
        f"fallback={len(translation_summary.fallback_ids)} "
        f"review={len(translation_summary.review_ids)} "
        f"naturalized={len(translation_summary.reviewed_ids)} "
        f"review_failed={len(translation_summary.review_failed_ids)} "
        f"removed_original_text={build_summary['removedLocalizationSegmentCount']} "
        f"tracks={build_summary['localizationTrackCount']} "
        f"total_elapsed={time.monotonic() - started_at:.1f}s",
    )
    if translation_summary.fallback_ids:
        print(
            "[capcut-local] Source-text fallback IDs: "
            + ", ".join(translation_summary.fallback_ids),
            file=sys.stderr,
        )
    if translation_summary.review_ids:
        print(
            "[capcut-local] Review recommended for: "
            + ", ".join(translation_summary.review_ids),
            file=sys.stderr,
        )
    if build_summary["edgeFitReviewIds"]:
        print(
            "[capcut-local] Text remains outside the safe area at the 0.5 "
            "font-scale floor: "
            + ", ".join(build_summary["edgeFitReviewIds"]),
            file=sys.stderr,
        )
    progress(f"wrote: {output_path}")
    return 3 if translation_summary.fallback_ids else 0


class OllamaClient:
    def __init__(
        self,
        *,
        endpoint: str = DEFAULT_ENDPOINT,
        health_endpoint: str = DEFAULT_HEALTH_ENDPOINT,
        model: str = DEFAULT_MODEL,
        timeout_seconds: float = 180.0,
        num_context: int = 8192,
        progress_interval_seconds: float = 10.0,
        transport: Transport | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.health_endpoint = health_endpoint
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.num_context = num_context
        self.progress_interval_seconds = progress_interval_seconds
        self.transport = transport or request_json

    def ensure_model(self) -> None:
        try:
            payload = self.transport(
                "GET",
                self.health_endpoint,
                None,
                min(self.timeout_seconds, 10.0),
            )
        except (OSError, ValueError, urllib.error.URLError) as error:
            raise OllamaError(
                f"Ollama is not available at {self.health_endpoint}. "
                f"Start Ollama and pull {self.model}. Details: {error}",
            ) from error
        models = {
            str(item.get("name") or "").strip()
            for item in payload.get("models", [])
            if isinstance(item, dict)
        }
        if not model_name_matches(self.model, models):
            raise OllamaError(
                f"Ollama model {self.model!r} is not installed. Run: "
                f"ollama pull {self.model}",
            )

    def chat(
        self,
        *,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        num_predict: int,
        timeout_seconds: float | None = None,
        num_context: int | None = None,
        progress_label: str = "Ollama request",
    ) -> dict[str, Any]:
        request_payload = {
            "model": self.model,
            "stream": False,
            "format": schema,
            "messages": messages,
            "keep_alive": "30m",
            "options": {
                "temperature": 0,
                "num_ctx": num_context or self.num_context,
                "num_predict": max(128, num_predict),
                "seed": 42,
            },
        }
        try:
            payload = run_with_heartbeat(
                lambda: self.transport(
                    "POST",
                    self.endpoint,
                    request_payload,
                    timeout_seconds or self.timeout_seconds,
                ),
                label=progress_label,
                interval_seconds=self.progress_interval_seconds,
            )
        except (OSError, ValueError, urllib.error.URLError) as error:
            raise OllamaError(f"Ollama request failed: {error}") from error
        content = ((payload.get("message") or {}).get("content") or "").strip()
        if not content:
            raise OllamaError("Ollama returned no message content")
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as error:
            raise OllamaError(
                f"Ollama returned invalid structured JSON: {content[:240]}",
            ) from error
        if not isinstance(parsed, dict):
            raise OllamaError("Ollama structured response must be a JSON object")
        return parsed


def request_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None,
    timeout_seconds: float,
) -> dict[str, Any]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            response_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise OllamaError(f"HTTP {error.code}: {details[:400]}") from error
    value = json.loads(response_body)
    if not isinstance(value, dict):
        raise OllamaError("Ollama endpoint returned a non-object response")
    return value


def model_name_matches(requested: str, available: set[str]) -> bool:
    if requested in available:
        return True
    requested_base = requested.removesuffix(":latest")
    return any(name.removesuffix(":latest") == requested_base for name in available)


def load_translation_rules(path: Path | None = None) -> str:
    rules_path = path or DEFAULT_TRANSLATION_RULES_PATH
    try:
        raw_rules = rules_path.read_text(encoding="utf-8-sig")
    except OSError:
        if path is not None:
            raise
        return FALLBACK_TRANSLATION_RULES.strip()

    translation_rules = extract_translation_rules(raw_rules)
    if not translation_rules:
        raise ValueError(f"Translation rules file is empty: {rules_path}")
    return translation_rules


def extract_translation_rules(raw_rules: str) -> str:
    """Keep translation/register rules while Python owns safety and output schema."""
    text = raw_rules.strip()
    if not text:
        return ""

    adaptive_marker = "3. QUY TẮC DỊCH"
    if adaptive_marker in text:
        text = text[text.index(adaptive_marker) :]
    end_markers = (
        "3A. CENSOR TỪ NHẠY CẢM",
        "1A. CENSOR TỪ NHẠY CẢM",
        "OUTPUT DUY NHẤT",
    )
    end_positions = [
        text.index(marker)
        for marker in end_markers
        if marker in text
    ]
    if end_positions:
        text = text[: min(end_positions)]
    return text.rstrip("= \r\n").strip()


def load_translation_style_rules(translation_style: str) -> str:
    if translation_style == "adaptive":
        return (
            "Follow the V1.3.2 adaptive rules exactly. Decide tone per scene. "
            "Use meme phrasing only when the source, persona, or punchline supports it; "
            "otherwise use fluent contemporary Vietnamese. Never translate word by word. "
            "This local Ollama request has no web search, so follow the no-internet "
            "slang rule and never pretend a phrase is a current trend."
        )
    if translation_style == "natural":
        return (
            "Use fluent, contemporary Vietnamese appropriate to each scene. "
            "Prefer natural phrasing over literal Chinese syntax without forcing "
            "slang, internet catchphrases, or extra jokes."
        )
    if translation_style != "gen-z-meme":
        raise ValueError(f"Unsupported translation style: {translation_style}")
    try:
        rules = GEN_Z_MEME_RULES_PATH.read_text(encoding="utf-8-sig").strip()
    except OSError as error:
        raise ValueError(
            f"Gen Z meme translation rules are unavailable: {GEN_Z_MEME_RULES_PATH}",
        ) from error
    if not rules:
        raise ValueError(
            f"Gen Z meme translation rules file is empty: {GEN_Z_MEME_RULES_PATH}",
        )
    return rules


def translate_ocr_segments(
    ocr: dict[str, Any],
    client: OllamaClient,
    *,
    safety_profile: str,
    batch_size: int,
    retries: int,
    cache_dir: Path | None,
    skip_project_context: bool = False,
    translation_rules: str | None = None,
    translation_style: str = "adaptive",
    translation_style_rules: str | None = None,
    review_mode: str = "selective",
) -> TranslationSummary:
    if review_mode not in {"selective", "all", "off"}:
        raise ValueError(f"Unsupported review mode: {review_mode}")
    effective_rules = translation_rules or load_translation_rules()
    effective_style_rules = (
        translation_style_rules
        if translation_style_rules is not None
        else load_translation_style_rules(translation_style)
    )
    segments = validated_ocr_segments(ocr)
    fingerprint = translation_fingerprint(
        segments,
        model=client.model,
        safety_profile=safety_profile,
        translation_rules=effective_rules,
        translation_style=translation_style,
        translation_style_rules=effective_style_rules,
        review_mode=review_mode,
    )
    cache_path = cache_dir / f"{fingerprint}.json" if cache_dir else None
    cache = load_translation_cache(cache_path, fingerprint)
    progress(
        f"cache: {cache_path}" if cache_path else "cache disabled for this run"
    )
    results: dict[str, TranslationResult] = {}
    reviewed_ids: set[str] = set()
    review_failed_ids: set[str] = set()
    source_hashes = {
        segment["id"]: source_hash(segment) for segment in segments
    }
    for segment in segments:
        cached = (cache.get("translations") or {}).get(segment["id"])
        if not isinstance(cached, dict):
            continue
        if cached.get("sourceHash") != source_hashes[segment["id"]]:
            continue
        try:
            result = TranslationResult(**cached["result"])
        except (KeyError, TypeError):
            continue
        if (
            result.segment_id == segment["id"]
            and result.translated_text.strip()
            and not result.fallback
        ):
            results[result.segment_id] = result

    cache_hit_count = len(results)
    pending = [segment for segment in segments if segment["id"] not in results]
    progress(
        f"translation plan: total={len(segments)} cache_hits={cache_hit_count} "
        f"pending={len(pending)} model={client.model} num_ctx={client.num_context}"
    )
    project_context = cache.get("projectContext")
    if pending:
        progress("checking Ollama and installed model")
        client.ensure_model()
        progress("Ollama is ready")
        if skip_project_context:
            project_context = empty_project_context()
            progress("project context skipped by command-line option")
        elif not isinstance(project_context, dict):
            project_context = request_project_context(
                client,
                segments,
                ocr.get("analysis") or {},
                retries=retries,
                translation_rules=effective_rules,
                translation_style=translation_style,
            )
            if project_context_has_content(project_context):
                cache["projectContext"] = project_context
                save_translation_cache(cache_path, cache)
        else:
            progress("project context loaded from cache")

        ordered = sorted(
            segments,
            key=lambda item: (
                int(item["first_visible_frame"]),
                int(item["last_visible_frame"]),
                item["id"],
            ),
        )
        segment_index = {item["id"]: index for index, item in enumerate(ordered)}
        boundaries = sorted(
            int(value)
            for value in (ocr.get("analysis") or {}).get("shot_boundaries", [])
        )
        batches = build_translation_batches(pending, boundaries, batch_size)
        progress(
            f"translation batches: count={len(batches)} max_batch_size={batch_size}"
        )
        translation_started_at = time.monotonic()
        processed_pending = 0
        for batch_number, batch in enumerate(batches, start=1):
            batch_started_at = time.monotonic()
            expected_ids = [str(item["id"]) for item in batch]
            overall_before = cache_hit_count + processed_pending
            percent_before = (
                overall_before / len(segments) * 100 if segments else 100.0
            )
            progress(
                f"batch {batch_number}/{len(batches)} start: "
                f"segments={len(batch)} overall={overall_before}/{len(segments)} "
                f"({percent_before:.1f}%) ids={','.join(expected_ids)}"
            )
            batch_results = request_translation_batch(
                client,
                batch,
                ordered=ordered,
                segment_index=segment_index,
                project_context=project_context,
                safety_profile=safety_profile,
                retries=retries,
                progress_label=f"batch {batch_number}/{len(batches)}",
                translation_rules=effective_rules,
                translation_style=translation_style,
                translation_style_rules=effective_style_rules,
            )
            candidates = select_naturalization_candidates(
                batch,
                batch_results,
                review_mode=review_mode,
            )
            if candidates:
                revised = request_naturalization_batch(
                    client,
                    candidates,
                    initial_results=batch_results,
                    ordered=ordered,
                    segment_index=segment_index,
                    project_context=project_context,
                    retries=retries,
                    progress_label=f"batch {batch_number}/{len(batches)} review",
                    translation_style=translation_style,
                )
                if revised is None:
                    for item in candidates:
                        segment_id = str(item["id"])
                        review_failed_ids.add(segment_id)
                        if segment_id in batch_results:
                            batch_results[segment_id].needs_review = True
                else:
                    batch_results.update(revised)
                    reviewed_ids.update(revised)
            for segment in batch:
                result = batch_results.get(segment["id"])
                if result is None:
                    result = TranslationResult(
                        segment_id=segment["id"],
                        translated_text=str(segment["text"]),
                        safety_categories=[],
                        safety_action="source-text fallback after local model failure",
                        confidence="low",
                        needs_review=True,
                        fallback=True,
                    )
                elif not result.fallback:
                    result = enforce_safety_policy(result, safety_profile)
                results[segment["id"]] = result
                if result.fallback or segment["id"] in review_failed_ids:
                    cache.setdefault("translations", {}).pop(segment["id"], None)
                else:
                    cache.setdefault("translations", {})[segment["id"]] = {
                        "sourceHash": source_hashes[segment["id"]],
                        "result": asdict(result),
                    }
            save_translation_cache(cache_path, cache)
            processed_pending += len(batch)
            elapsed = time.monotonic() - translation_started_at
            batch_elapsed = time.monotonic() - batch_started_at
            remaining_pending = len(pending) - processed_pending
            seconds_per_segment = elapsed / processed_pending
            estimated_remaining = seconds_per_segment * remaining_pending
            overall_completed = cache_hit_count + processed_pending
            percent_completed = (
                overall_completed / len(segments) * 100 if segments else 100.0
            )
            progress(
                f"batch {batch_number}/{len(batches)} done: "
                f"batch_elapsed={batch_elapsed:.1f}s "
                f"overall={overall_completed}/{len(segments)} "
                f"({percent_completed:.1f}%) eta={estimated_remaining:.0f}s"
            )
    else:
        progress("all translations loaded from cache; no Ollama request needed")

    ordered_results = {segment["id"]: results[segment["id"]] for segment in segments}
    fallback_ids = [
        segment_id for segment_id, result in ordered_results.items() if result.fallback
    ]
    safety_changed_ids = [
        segment_id
        for segment_id, result in ordered_results.items()
        if result.safety_changed
    ]
    review_ids = [
        segment_id
        for segment_id, result in ordered_results.items()
        if result.needs_review
    ]
    return TranslationSummary(
        results=ordered_results,
        translated_count=len(ordered_results) - len(fallback_ids),
        fallback_ids=fallback_ids,
        safety_changed_ids=safety_changed_ids,
        review_ids=review_ids,
        cache_hit_count=cache_hit_count,
        reviewed_ids=sorted(reviewed_ids),
        review_failed_ids=sorted(review_failed_ids),
    )


def project_context_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "projectSummary": {
                "type": "string",
                "maxLength": 500,
            },
            "nameMap": {
                "type": "array",
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "string", "maxLength": 40},
                        "vietnamese": {"type": "string", "maxLength": 40},
                    },
                    "required": ["source", "vietnamese"],
                    "additionalProperties": False,
                },
            },
            "relationshipRules": {
                "type": "array",
                "maxItems": 4,
                "items": {"type": "string", "maxLength": 100},
            },
            "toneRules": {
                "type": "array",
                "maxItems": 2,
                "items": {"type": "string", "maxLength": 80},
            },
        },
        "required": [
            "projectSummary",
            "nameMap",
            "relationshipRules",
            "toneRules",
        ],
        "additionalProperties": False,
    }


def build_project_context_chunks(
    segments: list[dict[str, Any]],
    analysis: dict[str, Any],
    *,
    max_segments: int = CONTEXT_CHUNK_MAX_SEGMENTS,
    max_source_chars: int = CONTEXT_CHUNK_MAX_SOURCE_CHARS,
) -> list[dict[str, Any]]:
    boundaries = sorted(int(value) for value in analysis.get("shot_boundaries", []))
    ordered = sorted(
        segments,
        key=lambda item: (
            int(item["first_visible_frame"]),
            int(item["last_visible_frame"]),
            str(item["id"]),
        ),
    )
    chunks: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    current_chars = 0

    def flush() -> None:
        nonlocal current, current_chars
        if not current:
            return
        shots: list[dict[str, Any]] = []
        for item in current:
            index = shot_index(int(item["first_visible_frame"]), boundaries)
            if not shots or shots[-1]["shotIndex"] != index:
                shots.append({"shotIndex": index, "segments": []})
            shots[-1]["segments"].append(
                {
                    "id": str(item["id"]),
                    "text": str(item["text"]),
                    "firstFrame": int(item["first_visible_frame"]),
                    "lastFrame": int(item["last_visible_frame"]),
                },
            )
        chunks.append(
            {
                "index": len(chunks),
                "segmentIds": [str(item["id"]) for item in current],
                "startFrame": int(current[0]["first_visible_frame"]),
                "endFrame": max(int(item["last_visible_frame"]) for item in current),
                "shots": shots,
            },
        )
        current = []
        current_chars = 0

    for item in ordered:
        text_length = len(str(item["text"]))
        if current and (
            len(current) >= max_segments
            or current_chars + text_length > max_source_chars
        ):
            flush()
        current.append(item)
        current_chars += text_length
    flush()
    return chunks


def deterministic_merge_contexts(
    contexts: list[dict[str, Any]],
) -> dict[str, Any]:
    summaries: list[str] = []
    name_map: list[dict[str, str]] = []
    seen_names: set[str] = set()
    relationships: list[str] = []
    tone_rules: list[str] = []
    for context in contexts:
        summary = str(context.get("projectSummary") or "").strip()
        if summary and summary not in summaries:
            summaries.append(summary)
        for item in context.get("nameMap") or []:
            if not isinstance(item, dict):
                continue
            source = str(item.get("source") or "").strip()
            vietnamese = str(item.get("vietnamese") or "").strip()
            if source and vietnamese and source not in seen_names:
                seen_names.add(source)
                name_map.append({"source": source, "vietnamese": vietnamese})
        for value in context.get("relationshipRules") or []:
            text = str(value).strip()
            if text and text not in relationships:
                relationships.append(text)
        for value in context.get("toneRules") or []:
            text = str(value).strip()
            if text and text not in tone_rules:
                tone_rules.append(text)
    return {
        "projectSummary": " ".join(summaries)[:1200],
        "nameMap": name_map[:8],
        "relationshipRules": relationships[:4],
        "toneRules": tone_rules[:2],
    }


def request_context_call(
    client: OllamaClient,
    *,
    task: str,
    payload: dict[str, Any],
    translation_style: str,
    progress_label: str,
) -> dict[str, Any]:
    messages = [
        {
            "role": "system",
            "content": (
                "Analyze ordered Chinese meme-video OCR as localization context. "
                "Infer story, setup/punchline, names, speaker relationships, forms "
                "of address, and scene-dependent tone cautiously. Distinguish labels "
                "from dialogue and narration. Do not translate every line or invent "
                "facts. For adaptive style, use meme tone only where the source "
                "supports it. Return only the requested structured JSON."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {"task": task, "translationStyle": translation_style, **payload},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        },
    ]
    context = client.chat(
        messages=messages,
        schema=project_context_schema(),
        num_predict=384,
        timeout_seconds=min(client.timeout_seconds, 90.0),
        num_context=min(client.num_context, 8192),
        progress_label=progress_label,
    )
    validate_project_context(context)
    return context


def merge_project_contexts(
    client: OllamaClient,
    contexts: list[dict[str, Any]],
    *,
    translation_style: str,
) -> dict[str, Any]:
    current = contexts or [empty_project_context()]
    level = 1
    while len(current) > 1:
        merged: list[dict[str, Any]] = []
        groups = [
            current[index : index + CONTEXT_MERGE_FAN_IN]
            for index in range(0, len(current), CONTEXT_MERGE_FAN_IN)
        ]
        for group_number, group in enumerate(groups, start=1):
            if len(group) == 1:
                merged.append(group[0])
                continue
            try:
                value = request_context_call(
                    client,
                    task="merge-project-translation-context",
                    payload={"contexts": group},
                    translation_style=translation_style,
                    progress_label=(
                        f"project context merge {level}.{group_number}/{len(groups)}"
                    ),
                )
            except (OllamaError, ValueError) as error:
                progress(
                    f"project context merge fallback: {error}",
                    file=sys.stderr,
                )
                value = deterministic_merge_contexts(group)
            merged.append(value)
        current = merged
        level += 1
    return current[0]


def request_project_context(
    client: OllamaClient,
    segments: list[dict[str, Any]],
    analysis: dict[str, Any],
    *,
    retries: int,
    translation_rules: str | None = None,
    translation_style: str = "adaptive",
) -> dict[str, Any]:
    del retries, translation_rules
    chunks = build_project_context_chunks(segments, analysis)
    progress(f"project context start: chunks={len(chunks)} segments={len(segments)}")
    chunk_contexts: list[dict[str, Any]] = []
    chunk_records: list[dict[str, Any]] = []
    started_at = time.monotonic()
    for chunk_number, chunk in enumerate(chunks, start=1):
        try:
            context = request_context_call(
                client,
                task="build-project-translation-context",
                payload={"shots": chunk["shots"]},
                translation_style=translation_style,
                progress_label=f"project context {chunk_number}/{len(chunks)}",
            )
        except (OllamaError, ValueError) as error:
            progress(
                f"project context chunk {chunk_number} unavailable: {error}",
                file=sys.stderr,
            )
            context = empty_project_context()
        chunk_contexts.append(context)
        chunk_records.append(
            {
                "index": chunk["index"],
                "segmentIds": chunk["segmentIds"],
                "startFrame": chunk["startFrame"],
                "endFrame": chunk["endFrame"],
                "context": context,
            },
        )
    global_context = copy.deepcopy(
        merge_project_contexts(
            client,
            chunk_contexts,
            translation_style=translation_style,
        ),
    )
    global_context["chunks"] = chunk_records
    progress(
        f"project context done: chunks={len(chunks)} "
        f"elapsed={time.monotonic() - started_at:.1f}s"
    )
    return global_context


def request_translation_batch(
    client: OllamaClient,
    batch: list[dict[str, Any]],
    *,
    ordered: list[dict[str, Any]],
    segment_index: dict[str, int],
    project_context: dict[str, Any],
    safety_profile: str,
    retries: int,
    progress_label: str = "translation batch",
    translation_rules: str | None = None,
    translation_style: str = "adaptive",
    translation_style_rules: str | None = None,
) -> dict[str, TranslationResult]:
    expected_ids = [item["id"] for item in batch]
    expected_id_set = set(expected_ids)
    global_context = {
        key: value
        for key, value in project_context.items()
        if key != "chunks"
    }
    local_contexts = [
        record.get("context") or {}
        for record in project_context.get("chunks") or []
        if expected_id_set.intersection(record.get("segmentIds") or [])
    ]
    context_rows: list[dict[str, Any]] = []
    for item in batch:
        index = segment_index[item["id"]]
        context_rows.append(
            {
                "id": item["id"],
                "previous": [
                    {"id": value["id"], "text": value["text"]}
                    for value in ordered[max(0, index - 2) : index]
                ],
                "next": [
                    {"id": value["id"], "text": value["text"]}
                    for value in ordered[index + 1 : index + 3]
                ],
            },
        )
    schema = translation_batch_schema()
    messages = [
        {
            "role": "system",
            "content": translation_system_prompt(
                safety_profile,
                translation_rules=translation_rules,
                translation_style=translation_style,
                translation_style_rules=translation_style_rules,
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "task": "translate-chinese-ocr-to-vietnamese",
                    "translationStyle": translation_style,
                    "projectContext": global_context,
                    "localContexts": local_contexts,
                    "segments": [
                        {
                            "id": item["id"],
                            "sourceText": item["text"],
                            "sourceLines": normalized_nonempty_lines(str(item["text"])),
                            "sourceLineCount": len(
                                normalized_nonempty_lines(str(item["text"]))
                            ),
                            "startTime": item.get("start_time"),
                            "endTime": item.get("end_time"),
                        }
                        for item in batch
                    ],
                    "neighboringContext": context_rows,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        },
    ]
    for attempt in range(retries + 1):
        try:
            payload = client.chat(
                messages=messages,
                schema=schema,
                num_predict=max(384, len(batch) * 160),
                progress_label=(
                    f"{progress_label} request {attempt + 1}/{retries + 1}"
                ),
            )
            return parse_translation_batch(
                payload,
                expected_ids,
                source_text_by_id={
                    str(item["id"]): str(item["text"]) for item in batch
                },
            )
        except (OllamaError, ValueError) as error:
            if attempt >= retries:
                progress(
                    "batch failed; using source text for "
                    f"{', '.join(expected_ids)}: {error}",
                    file=sys.stderr,
                )
                return {}
            progress(
                f"retry batch {attempt + 1}/{retries} "
                f"({', '.join(expected_ids)}): {error}",
                file=sys.stderr,
            )
    raise AssertionError("unreachable")


def translation_system_prompt(
    safety_profile: str,
    *,
    translation_rules: str | None = None,
    translation_style: str = "adaptive",
    translation_style_rules: str | None = None,
) -> str:
    safety = (
        "Make wording suitable for broad social platforms. Preserve meaning, "
        "relationships, and punchlines, but neutrally paraphrase explicit violence, "
        "self-harm, sexual content, drugs, gambling, and targeted harassment."
        if safety_profile == "multi-platform"
        else "Apply only the explicit Vietnamese censor conventions below."
    )
    rules = (translation_rules or load_translation_rules()).strip()
    style_rules = (
        translation_style_rules
        if translation_style_rules is not None
        else load_translation_style_rules(translation_style)
    ).strip()
    return (
        "You localize Chinese meme-video overlays into fluent, idiomatic Vietnamese. "
        "Before writing each result, silently determine its literal meaning, speaker, "
        "listener, relationship, scene tone, setup, and punchline from the complete "
        "project context and neighboring rows. Then rewrite that meaning in natural "
        "Vietnamese word order; never preserve stiff Chinese syntax or translate "
        "word-by-word. Translate each ID exactly once. Do not invent text, merge IDs, "
        "alter names/numbers, or change speaker relationships. Preserve every semantic "
        "unit; do not shorten meaning or pad wording to control visual background size. "
        "Return exactly sourceLineCount lines for each ID and keep semantic line-break "
        "placement aligned with sourceLines. Capitalize the first Vietnamese letter of "
        "every output line. Use scene-appropriate everyday wording: serious scenes stay "
        "natural and serious; meme/teasing scenes may sound playful only when supported "
        "by the source. Do not force slang or overuse Sino-Vietnamese wording. Use "
        "Vietnamese pronouns consistently with the supplied project context. "
        "Classify segmentRole by function in context, not just position or length: "
        "label for names, character roles and relationship tags (including name+role "
        "multiline labels); dialogue for speech, direct address, spoken warnings, "
        "character monologue, inner thoughts and character-attributed autobiographical "
        "storytelling, even without a listener, quotation marks or alternating speakers. "
        "Narration means external editorial story narration, NOT a character telling "
        "their own story. For example, character lines 'I am a transmigrator', "
        "'My father is an official', 'I am quite happy with this life' are dialogue, "
        "while a simultaneous persistent scene-summary banner remains narration/title. "
        "First-person grammar alone is not decisive: editorial teasers may also say I. "
        "Classify each visual text independently; do not inherit the opening banner's "
        "role for the entire introduction. When available, use OCR placement, duration "
        "and simultaneous text as supporting evidence, never fixed time/Y thresholds. "
        "Use title for headings; warning for editorial warning notices; caption for "
        "editorial meme/reaction commentary, not character reactions. "
        "Do not classify a spoken name as a label or an exclamation as a warning. Set "
        "naturalnessRisk to medium/high whenever the proposed Vietnamese still feels "
        "literal, stiff, ambiguous, or uncertain; use low only after it passes a "
        "native Vietnamese wording check. "
        + safety
        + " Censor direct Vietnamese sensitive wording in a readable form: "
        "chết=c.h.e.t, giết=g.i.e.t, bắt cóc=b.a.t c.o.c, tự sát=t.u s.a.t, "
        "tự tử=t.u t.u; contextually censor máu, đâm, bắn, súng, dao when violent. "
        "Use only these safetyCategories labels when applicable: violence, "
        "self-harm, sexual, drugs, gambling, harassment, other. Return exactly "
        "the requested IDs and structured JSON only.\n\n"
        "Project translation rules:\n"
        + rules
        + "\n\nSelected translation style: "
        + translation_style
        + "\n"
        + style_rules
    )


def translation_batch_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "translations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "translatedText": {"type": "string"},
                        "safetyCategories": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": [
                                    "violence",
                                    "self-harm",
                                    "sexual",
                                    "drugs",
                                    "gambling",
                                    "harassment",
                                    "other",
                                ],
                            },
                        },
                        "safetyAction": {"type": "string"},
                        "confidence": {
                            "type": "string",
                            "enum": ["high", "medium", "low"],
                        },
                        "needsReview": {"type": "boolean"},
                        "segmentRole": {
                            "type": "string",
                            "enum": list(SEGMENT_ROLES),
                        },
                        "naturalnessRisk": {
                            "type": "string",
                            "enum": ["low", "medium", "high"],
                        },
                    },
                    "required": [
                        "id",
                        "translatedText",
                        "safetyCategories",
                        "safetyAction",
                        "confidence",
                        "needsReview",
                        "segmentRole",
                        "naturalnessRisk",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["translations"],
        "additionalProperties": False,
    }


def parse_translation_batch(
    payload: dict[str, Any],
    expected_ids: list[str],
    source_text_by_id: dict[str, str] | None = None,
) -> dict[str, TranslationResult]:
    rows = payload.get("translations")
    if not isinstance(rows, list):
        raise ValueError("Translation response has no translations array")
    parsed: dict[str, TranslationResult] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Translation response contains a non-object row")
        segment_id = str(row.get("id") or "").strip()
        raw_translated_text = str(row.get("translatedText") or "")
        translated_text, line_structure_changed = normalize_translated_text(
            raw_translated_text,
            source_text=(source_text_by_id or {}).get(segment_id),
        )
        categories = row.get("safetyCategories")
        confidence = str(row.get("confidence") or "").strip().lower()
        segment_role = str(row.get("segmentRole", "unspecified")).strip().lower()
        naturalness_risk = str(
            row.get("naturalnessRisk") or "low",
        ).strip().lower()
        if not segment_id or not translated_text:
            raise ValueError("Translation response contains an empty id or text")
        if segment_id in parsed:
            raise ValueError(f"Translation response duplicated ID: {segment_id}")
        if not isinstance(categories, list) or not all(
            isinstance(value, str) for value in categories
        ):
            raise ValueError(f"Invalid safetyCategories for {segment_id}")
        if confidence not in {"high", "medium", "low"}:
            raise ValueError(f"Invalid confidence for {segment_id}")
        if segment_role not in SEGMENT_ROLES and not (
            segment_role == "unspecified" and "segmentRole" not in row
        ):
            raise ValueError(f"Invalid segmentRole for {segment_id}")
        if naturalness_risk not in {"low", "medium", "high"}:
            raise ValueError(f"Invalid naturalnessRisk for {segment_id}")
        parsed[segment_id] = TranslationResult(
            segment_id=segment_id,
            translated_text=translated_text,
            safety_categories=sorted(
                {str(value).strip().lower() for value in categories if str(value).strip()},
            ),
            safety_action=str(row.get("safetyAction") or "").strip(),
            confidence=confidence,
            needs_review=(
                bool(row.get("needsReview"))
                or confidence == "low"
                or line_structure_changed
            ),
            segment_role=segment_role,
            naturalness_risk=naturalness_risk,
            line_structure_changed=line_structure_changed,
        )
    if set(parsed) != set(expected_ids) or len(parsed) != len(expected_ids):
        missing = sorted(set(expected_ids) - set(parsed))
        extra = sorted(set(parsed) - set(expected_ids))
        raise ValueError(
            f"Translation ID mismatch; missing={missing or 'none'}, "
            f"extra={extra or 'none'}",
        )
    return {segment_id: parsed[segment_id] for segment_id in expected_ids}


def contains_cjk(value: str) -> bool:
    return bool(re.search(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", value))


def select_naturalization_candidates(
    batch: list[dict[str, Any]],
    results: dict[str, TranslationResult],
    *,
    review_mode: str,
) -> list[dict[str, Any]]:
    if review_mode == "off":
        return []
    selected: list[dict[str, Any]] = []
    for item in batch:
        result = results.get(str(item["id"]))
        if result is None or result.fallback:
            continue
        untranslated = (
            contains_cjk(result.translated_text)
            or normalize_overlay_text(result.translated_text)
            == normalize_overlay_text(str(item["text"]))
        )
        if review_mode == "all":
            selected.append(item)
            continue
        if result.segment_role == "label":
            should_review = (
                untranslated
                or result.confidence == "low"
                or result.line_structure_changed
            )
        else:
            should_review = (
                untranslated
                or result.naturalness_risk in {"medium", "high"}
                or result.confidence != "high"
                or result.needs_review
                or result.line_structure_changed
            )
        if should_review:
            selected.append(item)
    return selected


def naturalization_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "revisions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "translatedText": {"type": "string"},
                        "confidence": {
                            "type": "string",
                            "enum": ["high", "medium", "low"],
                        },
                        "needsReview": {"type": "boolean"},
                    },
                    "required": [
                        "id",
                        "translatedText",
                        "confidence",
                        "needsReview",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["revisions"],
        "additionalProperties": False,
    }


def parse_naturalization_batch(
    payload: dict[str, Any],
    candidates: list[dict[str, Any]],
    initial_results: dict[str, TranslationResult],
) -> dict[str, TranslationResult]:
    rows = payload.get("revisions")
    if not isinstance(rows, list):
        raise ValueError("Naturalization response has no revisions array")
    source_by_id = {str(item["id"]): str(item["text"]) for item in candidates}
    expected_ids = list(source_by_id)
    revised: dict[str, TranslationResult] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Naturalization response contains a non-object row")
        segment_id = str(row.get("id") or "").strip()
        if segment_id not in source_by_id or segment_id in revised:
            raise ValueError(f"Unexpected naturalization ID: {segment_id}")
        translated_text, line_structure_changed = normalize_translated_text(
            str(row.get("translatedText") or ""),
            source_text=source_by_id[segment_id],
        )
        confidence = str(row.get("confidence") or "").strip().lower()
        if not translated_text or confidence not in {"high", "medium", "low"}:
            raise ValueError(f"Invalid naturalization result for {segment_id}")
        initial = initial_results[segment_id]
        revised[segment_id] = TranslationResult(
            segment_id=segment_id,
            translated_text=translated_text,
            safety_categories=list(initial.safety_categories),
            safety_action=initial.safety_action,
            confidence=confidence,
            needs_review=(
                bool(row.get("needsReview"))
                or confidence == "low"
                or line_structure_changed
            ),
            segment_role=initial.segment_role,
            naturalness_risk="low",
            line_structure_changed=line_structure_changed,
        )
    if set(revised) != set(expected_ids):
        raise ValueError("Naturalization response did not return every requested ID")
    return {segment_id: revised[segment_id] for segment_id in expected_ids}


def request_naturalization_batch(
    client: OllamaClient,
    candidates: list[dict[str, Any]],
    *,
    initial_results: dict[str, TranslationResult],
    ordered: list[dict[str, Any]],
    segment_index: dict[str, int],
    project_context: dict[str, Any],
    retries: int,
    progress_label: str,
    translation_style: str,
) -> dict[str, TranslationResult] | None:
    candidate_ids = {str(item["id"]) for item in candidates}
    global_context = {
        key: value for key, value in project_context.items() if key != "chunks"
    }
    local_contexts = [
        record.get("context") or {}
        for record in project_context.get("chunks") or []
        if candidate_ids.intersection(record.get("segmentIds") or [])
    ]
    rows: list[dict[str, Any]] = []
    for item in candidates:
        segment_id = str(item["id"])
        index = segment_index[segment_id]
        initial = initial_results[segment_id]
        rows.append(
            {
                "id": segment_id,
                "sourceText": str(item["text"]),
                "sourceLineCount": len(normalized_nonempty_lines(str(item["text"]))),
                "initialTranslation": initial.translated_text,
                "segmentRole": initial.segment_role,
                "naturalnessRisk": initial.naturalness_risk,
                "previous": [
                    {"id": value["id"], "text": value["text"]}
                    for value in ordered[max(0, index - 2) : index]
                ],
                "next": [
                    {"id": value["id"], "text": value["text"]}
                    for value in ordered[index + 1 : index + 3]
                ],
            },
        )
    messages = [
        {
            "role": "system",
            "content": (
                "You are the final Vietnamese dialogue editor for Chinese meme-video "
                "subtitles. Rewrite only when it improves idiomatic Vietnamese. Remove "
                "word-for-word Chinese syntax, stiffness, and unnatural Sino-Vietnamese "
                "wording while preserving every semantic unit, name, number, speaker "
                "relationship, emotion, and punchline. Keep exactly the source line "
                "count. Do not add jokes or slang unsupported by the source. Character "
                "labels stay concise and must not be meme-rewritten. Adaptive style "
                "means serious scenes stay serious and meme wording is used only when "
                "the scene supports it. Return every requested ID exactly once."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "task": "naturalize-vietnamese-translations",
                    "translationStyle": translation_style,
                    "projectContext": global_context,
                    "localContexts": local_contexts,
                    "candidates": rows,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        },
    ]
    for attempt in range(retries + 1):
        try:
            payload = client.chat(
                messages=messages,
                schema=naturalization_schema(),
                num_predict=max(256, len(candidates) * 128),
                progress_label=f"{progress_label} request {attempt + 1}/{retries + 1}",
            )
            return parse_naturalization_batch(
                payload,
                candidates,
                initial_results,
            )
        except (OllamaError, ValueError) as error:
            if attempt >= retries:
                progress(
                    f"naturalization unavailable; keeping first pass for "
                    f"{', '.join(sorted(candidate_ids))}: {error}",
                    file=sys.stderr,
                )
                return None
            progress(
                f"retry naturalization {attempt + 1}/{retries}: {error}",
                file=sys.stderr,
            )
    raise AssertionError("unreachable")


def enforce_safety_policy(
    result: TranslationResult,
    safety_profile: str,
) -> TranslationResult:
    original = result.translated_text
    text = original
    changes: list[str] = []
    for source, replacement in ALWAYS_CENSOR:
        text, count = replace_vietnamese_phrase(text, source, replacement)
        if count:
            changes.append(source)
    violence_context = bool(
        {"violence", "violent", "weapon", "self-harm"}
        & set(result.safety_categories)
    )
    if violence_context:
        for source, replacement in CONTEXTUAL_VIOLENCE_CENSOR:
            text, count = replace_vietnamese_phrase(text, source, replacement)
            if count:
                changes.append(source)

    needs_review = result.needs_review
    if safety_profile == "multi-platform":
        lowered = text.casefold()
        for terms in BROAD_REVIEW_TERMS.values():
            if any(term.casefold() in lowered for term in terms):
                needs_review = True
                break
    return TranslationResult(
        segment_id=result.segment_id,
        translated_text=capitalize_vietnamese_line_starts(
            normalize_overlay_text(text),
        ),
        safety_categories=result.safety_categories,
        safety_action=(
            "; ".join(filter(None, [result.safety_action, "censored: " + ", ".join(changes)]))
            if changes
            else result.safety_action
        ),
        confidence=result.confidence,
        needs_review=needs_review,
        fallback=result.fallback,
        safety_changed=text != original,
        segment_role=result.segment_role,
        naturalness_risk=result.naturalness_risk,
        line_structure_changed=result.line_structure_changed,
    )


def replace_vietnamese_phrase(
    text: str,
    phrase: str,
    replacement: str,
) -> tuple[str, int]:
    pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)
    return pattern.subn(replacement, text)


def normalize_overlay_text(value: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in value.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


def normalized_nonempty_lines(value: str) -> list[str]:
    return [
        line
        for line in (
            re.sub(r"[ \t]+", " ", raw_line).strip()
            for raw_line in value.splitlines()
        )
        if line
    ] or [value.strip()]


def normalize_translated_text(
    value: str,
    *,
    source_text: str | None = None,
) -> tuple[str, bool]:
    normalized = normalize_overlay_text(value)
    if not normalized:
        return "", False

    line_structure_changed = False
    if source_text is not None:
        source_lines = normalized_nonempty_lines(source_text)
        translated_lines = normalized_nonempty_lines(normalized)
        if len(source_lines) == 1 and len(translated_lines) != 1:
            normalized = " ".join(translated_lines)
            line_structure_changed = True
        elif len(source_lines) > 1 and len(translated_lines) != len(source_lines):
            reflowed = reflow_text_to_source_lines(normalized, source_lines)
            if reflowed is not None:
                normalized = reflowed
            line_structure_changed = True

    return capitalize_vietnamese_line_starts(normalized), line_structure_changed


def reflow_text_to_source_lines(
    translated_text: str,
    source_lines: list[str],
) -> str | None:
    words = " ".join(normalized_nonempty_lines(translated_text)).split()
    line_count = len(source_lines)
    if line_count <= 1:
        return " ".join(words)
    if len(words) < line_count:
        return None

    source_weights = [max(1, len(line)) for line in source_lines]
    total_source_weight = sum(source_weights)
    cumulative_targets: list[float] = []
    cumulative_weight = 0
    for weight in source_weights[:-1]:
        cumulative_weight += weight
        cumulative_targets.append(cumulative_weight / total_source_weight)

    word_lengths = [len(word) + 1 for word in words]
    total_word_length = sum(word_lengths)
    boundaries: list[int] = []
    minimum_index = 1
    for boundary_number, target_ratio in enumerate(cumulative_targets):
        remaining_lines = line_count - boundary_number - 1
        maximum_index = len(words) - remaining_lines
        candidates = range(minimum_index, maximum_index + 1)
        boundary = min(
            candidates,
            key=lambda index: abs(
                sum(word_lengths[:index]) / total_word_length - target_ratio
            ),
        )
        boundaries.append(boundary)
        minimum_index = boundary + 1

    lines: list[str] = []
    start = 0
    for boundary in [*boundaries, len(words)]:
        lines.append(" ".join(words[start:boundary]))
        start = boundary
    return "\n".join(lines)


def capitalize_vietnamese_line_starts(value: str) -> str:
    capitalized_lines: list[str] = []
    for line in value.splitlines():
        characters = list(line)
        for index, character in enumerate(characters):
            if character.isalpha():
                characters[index] = character.upper()
                break
        capitalized_lines.append("".join(characters))
    return "\n".join(capitalized_lines)


def validate_project_context(value: dict[str, Any]) -> None:
    if not isinstance(value.get("projectSummary"), str):
        raise ValueError("Invalid project context summary")
    for key in ("nameMap", "relationshipRules", "toneRules"):
        if not isinstance(value.get(key), list):
            raise ValueError(f"Invalid project context field: {key}")


def project_context_has_content(value: dict[str, Any]) -> bool:
    return bool(
        str(value.get("projectSummary") or "").strip()
        or value.get("nameMap")
        or value.get("relationshipRules")
        or value.get("toneRules")
    )


def empty_project_context() -> dict[str, Any]:
    return {
        "projectSummary": "",
        "nameMap": [],
        "relationshipRules": [],
        "toneRules": [],
    }


def build_translation_batches(
    segments: list[dict[str, Any]],
    boundaries: list[int],
    batch_size: int,
) -> list[list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for segment in sorted(
        segments,
        key=lambda item: (
            int(item["first_visible_frame"]),
            int(item["last_visible_frame"]),
            item["id"],
        ),
    ):
        grouped.setdefault(
            shot_index(int(segment["first_visible_frame"]), boundaries),
            [],
        ).append(segment)
    batches: list[list[dict[str, Any]]] = []
    for values in grouped.values():
        batches.extend(
            values[index : index + batch_size]
            for index in range(0, len(values), batch_size)
        )
    return batches


def shot_index(frame: int, boundaries: list[int]) -> int:
    return bisect.bisect_right(boundaries, frame)


def build_localized_draft(
    ocr: dict[str, Any],
    base_draft: dict[str, Any],
    translations: dict[str, TranslationResult],
    *,
    style_draft: dict[str, Any] | None = None,
    style_material_id: str | None = None,
    keep_original_text: bool = False,
    background_cover_mode: str = "compact",
) -> tuple[dict[str, Any], dict[str, Any]]:
    if background_cover_mode not in {"compact", "ocr", "content"}:
        raise ValueError(f"Unsupported background cover mode: {background_cover_mode}")
    segments = validated_ocr_segments(ocr)
    expected_ids = [item["id"] for item in segments]
    if set(translations) != set(expected_ids):
        raise ValueError("Translations must contain every OCR segment ID exactly once")
    validate_inputs(ocr, base_draft)
    original_root_keys = set(base_draft)
    draft = copy.deepcopy(base_draft)
    donor = select_style_donor(
        draft,
        style_draft=style_draft,
        material_id=style_material_id,
    )
    removed_count = remove_existing_localization(
        draft,
        set(expected_ids),
        remove_all_text=not keep_original_text,
    )
    shared_group_id = f"localize_{uuid.uuid4().hex}"
    fps = float(ocr["video"]["frame_rate"])
    video_width = int(ocr["video"]["width"])
    video_height = int(ocr["video"]["height"])
    canvas = draft.get("canvas_config") or {}
    canvas_width = int(canvas.get("width") or 0)
    canvas_height = int(canvas.get("height") or 0)
    display_rect = infer_video_display_rect(
        draft,
        video_width=video_width,
        video_height=video_height,
        canvas_width=canvas_width,
        canvas_height=canvas_height,
    )

    materials = draft.setdefault("materials", {})
    text_materials = materials.setdefault("texts", [])
    generated: list[tuple[dict[str, Any], dict[str, Any]]] = []
    edge_fit_factors: dict[str, float] = {}
    edge_fit_review_ids: list[str] = []
    unclassified_ids: list[str] = []
    for ocr_segment in segments:
        result = translations[ocr_segment["id"]]
        material, capcut_segment = clone_localization_entry(
            donor,
            draft,
            ocr_segment,
            result.translated_text,
            shared_group_id=shared_group_id,
            source_text=str(ocr_segment["text"]),
            fps=fps,
        )
        normalize_translation_line_breaks(material, ocr_segment)
        if result.segment_role == "unspecified":
            unclassified_ids.append(ocr_segment["id"])
        else:
            apply_segment_role_style(material, result.segment_role)
        edge_fit_factor, needs_edge_review = fit_static_material_to_display(
            material,
            ocr_segment,
            video_width=video_width,
            video_height=video_height,
            display_left=display_rect.left,
            display_top=display_rect.top,
            display_width=display_rect.width,
            display_height=display_rect.height,
            minimum_font_scale=0.5,
        )
        if edge_fit_factor < 1.0 - 1e-6:
            edge_fit_factors[ocr_segment["id"]] = edge_fit_factor
        if needs_edge_review:
            edge_fit_review_ids.append(ocr_segment["id"])
        if background_cover_mode == "ocr":
            apply_ocr_background_cover(
                material,
                ocr_segment,
                video_width=video_width,
                video_height=video_height,
                display_width=display_rect.width,
                display_height=display_rect.height,
            )
        elif background_cover_mode == "compact":
            apply_compact_background(material)
        text_materials.append(material)
        generated.append((ocr_segment, capcut_segment))

    if unclassified_ids:
        progress("No segmentRole; preserving donor colors for: " + ", ".join(unclassified_ids))
    lanes = interval_pack_segments(generated, float(ocr["video"]["frame_rate"]))
    append_localization_tracks(draft, lanes, donor.track)
    config = draft.get("config")
    if isinstance(config, dict):
        config["subtitle_sync"] = False
        config["lyrics_sync"] = True

    validation = repair_draft(
        ocr,
        draft,
        fix_keyframes=True,
        fit_text=False,
        minimum_font_scale=0.75,
    )
    validate_built_draft(
        ocr,
        draft,
        shared_group_id=shared_group_id,
        original_root_keys=original_root_keys,
    )
    return draft, {
        "localizationSegmentCount": len(generated),
        "localizationTrackCount": len(lanes),
        "removedLocalizationSegmentCount": removed_count,
        "sharedSubtitleGroupId": shared_group_id,
        "backgroundCoverMode": background_cover_mode,
        "edgeFitFactors": edge_fit_factors,
        "edgeFitReviewIds": edge_fit_review_ids,
        "unclassifiedStyleIds": unclassified_ids,
        "validator": validation,
    }


def select_style_donor(
    base_draft: dict[str, Any],
    *,
    style_draft: dict[str, Any] | None,
    material_id: str | None,
) -> StyleDonor:
    sources = [base_draft]
    if style_draft is not None:
        sources.append(style_draft)

    candidates: list[tuple[int, StyleDonor]] = []
    for source_index, source in enumerate(sources):
        materials = (source.get("materials") or {}).get("texts") or []
        material_by_id = {
            item.get("id"): item
            for item in materials
            if isinstance(item, dict) and item.get("id")
        }
        for track in source.get("tracks") or []:
            if track.get("type") != "text":
                continue
            for segment in track.get("segments") or []:
                candidate_material = material_by_id.get(segment.get("material_id"))
                if candidate_material is None:
                    continue
                if material_id and candidate_material.get("id") != material_id:
                    continue
                score = 0
                if candidate_material.get("type") == "subtitle":
                    score += 100
                if segment.get("raw_segment_id"):
                    score += 50
                if float(candidate_material.get("background_alpha") or 0) > 0:
                    score += 10
                if int(candidate_material.get("background_style") or 0) > 0:
                    score += 10
                score -= source_index
                candidates.append(
                    (score, make_style_donor(source, candidate_material, segment, track)),
                )
    if not candidates:
        if material_id:
            raise ValueError(
                f"Subtitle style material {material_id!r} is missing or not linked to a text segment",
            )
        raise ValueError(
            "No usable CapCut subtitle style donor was found. Add one subtitle "
            "to the base project or pass --style-draft.",
        )
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def make_style_donor(
    source: dict[str, Any],
    material: dict[str, Any],
    segment: dict[str, Any],
    track: dict[str, Any],
) -> StyleDonor:
    ref_ids = set(segment.get("extra_material_refs") or [])
    extras: dict[str, list[dict[str, Any]]] = {}
    for collection_name, collection in (source.get("materials") or {}).items():
        if not isinstance(collection, list):
            continue
        matches = [
            copy.deepcopy(item)
            for item in collection
            if isinstance(item, dict) and item.get("id") in ref_ids
        ]
        if matches:
            extras[collection_name] = matches
    return StyleDonor(
        material=copy.deepcopy(material),
        segment=copy.deepcopy(segment),
        track=copy.deepcopy(track),
        extra_materials=extras,
    )


def remove_existing_localization(
    draft: dict[str, Any],
    expected_ids: set[str],
    *,
    remove_all_text: bool = False,
) -> int:
    removed_material_ids: set[str] = set()
    removed_extra_ids: set[str] = set()
    removed_count = 0
    kept_tracks: list[dict[str, Any]] = []
    for track in draft.get("tracks") or []:
        if track.get("type") != "text":
            kept_tracks.append(track)
            continue
        kept_segments: list[dict[str, Any]] = []
        removed_from_track = False
        for segment in track.get("segments") or []:
            raw_id = str(segment.get("raw_segment_id") or "")
            is_localization = (
                remove_all_text
                or raw_id in expected_ids
                or raw_id.startswith("ocr_")
            )
            if not is_localization:
                kept_segments.append(segment)
                continue
            removed_count += 1
            removed_from_track = True
            if segment.get("material_id"):
                removed_material_ids.add(segment["material_id"])
            removed_extra_ids.update(segment.get("extra_material_refs") or [])
        if kept_segments or not removed_from_track:
            track["segments"] = kept_segments
            kept_tracks.append(track)
    draft["tracks"] = kept_tracks

    remaining_material_ids = {
        segment.get("material_id")
        for track in kept_tracks
        for segment in track.get("segments") or []
        if segment.get("material_id")
    }
    remaining_extra_ids = {
        value
        for track in kept_tracks
        for segment in track.get("segments") or []
        for value in (segment.get("extra_material_refs") or [])
    }
    materials = draft.get("materials") or {}
    texts = materials.get("texts")
    if isinstance(texts, list):
        if remove_all_text:
            materials["texts"] = [
                item for item in texts if item.get("id") in remaining_material_ids
            ]
        else:
            materials["texts"] = [
                item
                for item in texts
                if item.get("id") not in removed_material_ids
                or item.get("id") in remaining_material_ids
            ]
    removable_extra_ids = removed_extra_ids - remaining_extra_ids
    for name, collection in list(materials.items()):
        if name == "texts" or not isinstance(collection, list):
            continue
        materials[name] = [
            item
            for item in collection
            if not isinstance(item, dict) or item.get("id") not in removable_extra_ids
        ]
    return removed_count


def clone_localization_entry(
    donor: StyleDonor,
    draft: dict[str, Any],
    ocr_segment: dict[str, Any],
    translated_text: str,
    *,
    shared_group_id: str,
    source_text: str,
    fps: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    material = copy.deepcopy(donor.material)
    material_id = new_uuid()
    material["id"] = material_id
    material["type"] = "subtitle"
    material["group_id"] = shared_group_id
    material["add_type"] = 2
    material["sub_type"] = 0
    material["operation_type"] = 0
    material["recognize_type"] = 0
    material["is_lyric_effect"] = False
    material["lyric_group_id"] = ""
    material["translate_original_text"] = source_text
    update_material_text(material, translated_text)

    extra_refs: list[str] = []
    materials = draft.setdefault("materials", {})
    for collection_name, values in donor.extra_materials.items():
        target = materials.setdefault(collection_name, [])
        for value in values:
            cloned = copy.deepcopy(value)
            cloned["id"] = new_uuid()
            target.append(cloned)
            extra_refs.append(cloned["id"])

    segment = copy.deepcopy(donor.segment)
    segment["id"] = new_uuid()
    segment["material_id"] = material_id
    segment["raw_segment_id"] = ocr_segment["id"]
    segment["target_timerange"] = ocr_timerange_for_segment(
        ocr_segment,
        fps,
    )
    segment["source_timerange"] = None
    segment["render_timerange"] = {"start": 0, "duration": 0}
    segment["common_keyframes"] = []
    segment["keyframe_refs"] = []
    segment["group_id"] = ""
    segment["extra_material_refs"] = extra_refs
    clip = segment.setdefault("clip", {})
    clip["scale"] = {"x": 1.0, "y": 1.0}
    clip["rotation"] = 0.0
    clip["transform"] = {"x": 0.0, "y": 0.0}
    clip["alpha"] = 1.0
    return material, segment


def update_material_text(material: dict[str, Any], text: str) -> None:
    normalized = normalize_overlay_text(text)
    if not normalized:
        raise ValueError("Cannot create a CapCut text material with empty text")
    raw_content = material.get("content")
    try:
        content = json.loads(raw_content) if isinstance(raw_content, str) else {}
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid style donor text material content: {material.get('id')}",
        ) from error
    if not isinstance(content, dict):
        raise ValueError("Style donor material content must be a JSON object")
    content["text"] = normalized
    text_length = utf16_length(normalized)
    styles = content.get("styles")
    if not isinstance(styles, list) or not styles:
        styles = [{"range": [0, text_length]}]
        content["styles"] = styles
    for style in styles:
        if isinstance(style, dict):
            style["range"] = [0, text_length]
    material["content"] = json.dumps(
        content,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    material["name"] = ""
    material["recognize_text"] = ""
    material["base_content"] = ""
    material["words"] = {"start_time": [], "end_time": [], "text": []}
    material["current_words"] = {"start_time": [], "end_time": [], "text": []}


def apply_segment_role_style(material: dict[str, Any], role: str) -> None:
    """Set both CapCut material and rich-text colors; geometry is untouched."""
    if role not in SEGMENT_ROLES:
        raise ValueError(f"Invalid segmentRole: {role}")
    shadow = role in {"title", "warning", "narration", "caption"}
    color = "#F4C70F" if shadow else "#0090FF" if role == "dialogue" else "#000000"
    rgb = [int(color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
    content = json.loads(material["content"])
    # Match the native shadow schema in the supplied CapCut s25 draft.
    native_shadow = {
        "content": {"render_type": "solid", "solid": {"color": [0, 0, 0]}},
        "alpha": 0.9, "diffuse": 0.025, "distance": 5.0, "angle": -45.0,
        "thickness_projection_enable": False,
        "thickness_projection_angle": -45.0, "thickness_projection_distance": 0.0,
    }
    for style in content["styles"]:
        style["fill"] = {"content": {"render_type": "solid", "solid": {"color": list(rgb)}}}
        style["useLetterColor"] = True
        style["shadows"] = [copy.deepcopy(native_shadow)] if shadow else []
    material["content"] = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    material["text_color"] = color
    material["text_alpha"] = 1.0
    material["use_effect_default_color"] = False
    material["has_shadow"] = shadow
    material["shadow_thickness_projection_enable"] = False
    if shadow:
        material.update({
            "shadow_color": "#000000", "shadow_alpha": 0.9,
            "shadow_smoothing": 0.45, "shadow_distance": 5.0, "shadow_angle": -45.0,
            "shadow_point": {"x": 0.6363961030678928, "y": -0.6363961030678928},
        })


def apply_ocr_background_cover(
    material: dict[str, Any],
    ocr_segment: dict[str, Any],
    *,
    video_width: int,
    video_height: int,
    display_width: float,
    display_height: float,
) -> None:
    cover_bboxes = ocr_cover_bboxes(ocr_segment)
    source_width = max(float(item["width"]) for item in cover_bboxes)
    source_height = max(float(item["height"]) for item in cover_bboxes)
    target_width = max(1.0, source_width / video_width * display_width)
    target_height = max(1.0, source_height / video_height * display_height)

    measured_width, measured_height = measure_material_or_estimate(material)
    if should_wrap_for_ocr_cover(
        material,
        ocr_segment,
        measured_width=measured_width,
        target_width=target_width,
        display_width=display_width,
    ) and wrap_material_once(material):
        measured_width, measured_height = measure_material_or_estimate(material)

    material["fixed_width"] = max(
        1,
        round(max(target_width, measured_width * 1.08)),
    )
    material["fixed_height"] = max(
        1,
        round(max(target_height, measured_height * 1.05)),
    )
    material["background_width"] = background_padding_for_target(
        current=float(material.get("background_width") or 0),
        content_size=measured_width,
        target_size=target_width,
    )
    material["background_height"] = background_padding_for_target(
        current=float(material.get("background_height") or 0),
        content_size=measured_height,
        target_size=target_height,
    )
    material["background_alpha"] = max(
        1.0,
        float(material.get("background_alpha") or 0),
    )
    material["background_style"] = max(
        1,
        int(material.get("background_style") or 0),
    )


def apply_compact_background(material: dict[str, Any]) -> None:
    material.pop("fixed_width", None)
    material.pop("fixed_height", None)
    material["background_width"] = 0.0
    material["background_height"] = 0.0


def fit_static_material_to_display(
    material: dict[str, Any],
    ocr_segment: dict[str, Any],
    *,
    video_width: int,
    video_height: int,
    display_left: float,
    display_top: float,
    display_width: float,
    display_height: float,
    minimum_font_scale: float,
) -> tuple[float, bool]:
    if ocr_segment.get("bbox_keyframes"):
        return 1.0, False

    bbox = ocr_segment["cover_bbox"]
    center_x = display_left + (
        (float(bbox["x"]) + float(bbox["width"]) / 2) / video_width
    ) * display_width
    center_y = display_top + (
        (float(bbox["y"]) + float(bbox["height"]) / 2) / video_height
    ) * display_height
    safe_left = display_left + 12
    safe_top = display_top + 12
    safe_right = display_left + display_width - 12
    safe_bottom = display_top + display_height - 12
    available_width = max(
        0.0,
        2 * min(center_x - safe_left, safe_right - center_x),
    )
    available_height = max(
        0.0,
        2 * min(center_y - safe_top, safe_bottom - center_y),
    )
    measured_width, measured_height = measure_material_or_estimate(material)
    required_scale = min(
        1.0,
        available_width / max(1.0, measured_width),
        available_height / max(1.0, measured_height),
    )
    applied_scale = max(minimum_font_scale, required_scale)
    if applied_scale < 1.0 - 1e-6:
        scale_material_font(material, applied_scale)
    return applied_scale, required_scale < minimum_font_scale


def ocr_cover_bboxes(segment: dict[str, Any]) -> list[dict[str, Any]]:
    keyframes = segment.get("bbox_keyframes") or []
    if not keyframes:
        return [segment["cover_bbox"]]
    return [
        item.get("motion_cover_bbox")
        if isinstance(item.get("motion_cover_bbox"), dict)
        else item["cover_bbox"]
        for item in keyframes
    ]


def measure_material_or_estimate(material: dict[str, Any]) -> tuple[float, float]:
    try:
        return measure_material(material)
    except (OSError, ValueError):
        try:
            content = json.loads(material.get("content") or "{}")
        except json.JSONDecodeError:
            content = {}
        text = str(content.get("text") or " ")
        lines = text.split("\n") or [" "]
        text_size = max(1.0, float(material.get("text_size") or 30))
        return (
            max(1.0, max(len(line) for line in lines) * text_size * 0.58 + 16),
            max(1.0, len(lines) * text_size * 1.2 + 12),
        )


def normalize_translation_line_breaks(
    material: dict[str, Any],
    ocr_segment: dict[str, Any],
) -> None:
    if "\n" in str(ocr_segment.get("text") or ""):
        return
    try:
        content = json.loads(material.get("content") or "{}")
    except json.JSONDecodeError:
        return
    translated_text = str(content.get("text") or "")
    if "\n" not in translated_text:
        return
    update_material_text(material, " ".join(translated_text.split()))


def should_wrap_for_ocr_cover(
    material: dict[str, Any],
    ocr_segment: dict[str, Any],
    *,
    measured_width: float,
    target_width: float,
    display_width: float,
) -> bool:
    if measured_width <= target_width * 1.08:
        return False
    try:
        content = json.loads(material.get("content") or "{}")
    except json.JSONDecodeError:
        return False
    translated_text = str(content.get("text") or "")
    words = translated_text.split()
    if "\n" in translated_text or len(words) <= 3:
        return False

    source_text = str(ocr_segment.get("text") or "")
    source_is_multiline = "\n" in source_text
    exceeds_canvas_safe_width = measured_width > display_width * 0.9
    return source_is_multiline or exceeds_canvas_safe_width


def background_padding_for_target(
    *,
    current: float,
    content_size: float,
    target_size: float,
) -> float:
    baseline = max(0.14, current)
    if content_size <= 0 or target_size <= content_size:
        return min(1.0, baseline)

    # CapCut stores centered background expansion as ratios in [0, 1].
    required = (target_size / content_size - 1.0) / 2.0
    return min(1.0, max(baseline, required + 0.03))


def wrap_material_once(material: dict[str, Any]) -> bool:
    try:
        content = json.loads(material.get("content") or "{}")
    except json.JSONDecodeError:
        return False
    text = str(content.get("text") or "")
    if "\n" in text or " " not in text:
        return False
    words = text.split()
    if len(words) < 2:
        return False
    split_index = min(
        range(1, len(words)),
        key=lambda index: abs(
            len(" ".join(words[:index])) - len(" ".join(words[index:]))
        ),
    )
    update_material_text(
        material,
        " ".join(words[:split_index]) + "\n" + " ".join(words[split_index:]),
    )
    return True


def utf16_length(value: str) -> int:
    return len(value.encode("utf-16-le")) // 2


def interval_pack_segments(
    generated: list[tuple[dict[str, Any], dict[str, Any]]],
    fps: float,
) -> list[list[dict[str, Any]]]:
    ordered = sorted(
        generated,
        key=lambda item: (
            int(item[0]["first_visible_frame"]),
            int(item[0]["last_visible_frame"]),
            item[0]["id"],
        ),
    )
    lanes: list[list[dict[str, Any]]] = []
    lane_ends: list[int] = []
    for ocr_segment, capcut_segment in ordered:
        start, duration = ocr_timerange_tuple(ocr_segment, fps)
        end = start + duration
        lane_index = next(
            (index for index, lane_end in enumerate(lane_ends) if lane_end <= start),
            len(lanes),
        )
        if lane_index == len(lanes):
            lanes.append([])
            lane_ends.append(0)
        lanes[lane_index].append(capcut_segment)
        lane_ends[lane_index] = end
    return lanes


def append_localization_tracks(
    draft: dict[str, Any],
    lanes: list[list[dict[str, Any]]],
    donor_track: dict[str, Any],
) -> None:
    tracks = draft.setdefault("tracks", [])
    max_render_index = max(
        (
            int(segment.get("render_index") or 0)
            for track in tracks
            for segment in track.get("segments") or []
        ),
        default=0,
    )
    max_track_render_index = max(
        (
            int(segment.get("track_render_index") or 0)
            for track in tracks
            for segment in track.get("segments") or []
        ),
        default=0,
    )
    ordinal = 0
    for lane_index, lane in enumerate(lanes):
        track = copy.deepcopy(donor_track)
        track["id"] = new_uuid()
        track["type"] = "text"
        track["flag"] = 1
        track["attribute"] = 0
        track["segments"] = lane
        for segment in lane:
            ordinal += 1
            segment["render_index"] = max_render_index + ordinal
            segment["track_render_index"] = max_track_render_index + lane_index + 1
        tracks.append(track)


def validate_built_draft(
    ocr: dict[str, Any],
    draft: dict[str, Any],
    *,
    shared_group_id: str,
    original_root_keys: set[str],
) -> None:
    if set(draft) != original_root_keys:
        raise ValueError("CapCut root schema keys changed during localization")
    try:
        validate_platform_identity(draft)
    except ValueError as error:
        raise ValueError(
            "The base CapCut draft is missing local platform identity. Use an "
            "original draft_content.json that already opens on this machine; "
            "a standalone ChatGPT-generated draft cannot be used as the base.",
        ) from error
    expected = {item["id"]: item for item in validated_ocr_segments(ocr)}
    materials = {
        item.get("id"): item
        for item in (draft.get("materials") or {}).get("texts", [])
        if isinstance(item, dict) and item.get("id")
    }
    entries: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for track in draft.get("tracks") or []:
        for segment in track.get("segments") or []:
            raw_id = segment.get("raw_segment_id")
            if raw_id not in expected:
                continue
            if raw_id in entries:
                raise ValueError(f"Duplicate localization raw_segment_id: {raw_id}")
            material = materials.get(segment.get("material_id"))
            if material is None:
                raise ValueError(f"Missing text material for {raw_id}")
            entries[raw_id] = (segment, material)
    if set(entries) != set(expected):
        missing = sorted(set(expected) - set(entries))
        raise ValueError(f"Localized draft is missing OCR IDs: {', '.join(missing)}")
    for raw_id, (segment, material) in entries.items():
        if material.get("type") != "subtitle":
            raise ValueError(f"Localization material is not subtitle: {raw_id}")
        if material.get("group_id") != shared_group_id:
            raise ValueError(f"Localization material has wrong shared group: {raw_id}")
        if segment.get("group_id") not in {None, ""}:
            raise ValueError(f"Localization segment group_id must be empty: {raw_id}")
        groups = segment.get("common_keyframes") or []
        by_type = {group.get("property_type"): group for group in groups}
        ocr_segment = expected[raw_id]
        keyframes = ocr_segment.get("bbox_keyframes") or []
        if ocr_segment.get("tracking") == "keyframed" and len(keyframes) >= 2:
            x_items = (by_type.get(POSITION_X) or {}).get("keyframe_list") or []
            y_items = (by_type.get(POSITION_Y) or {}).get("keyframe_list") or []
            if len(x_items) != len(keyframes) or len(y_items) != len(keyframes):
                raise ValueError(f"Position keyframe count mismatch: {raw_id}")
            if [item.get("time_offset") for item in x_items] != [
                item.get("time_offset") for item in y_items
            ]:
                raise ValueError(f"Position keyframe timestamps mismatch: {raw_id}")
        elif groups:
            raise ValueError(f"Static localization segment has keyframes: {raw_id}")


def validate_inputs(ocr: dict[str, Any], draft: dict[str, Any]) -> None:
    segments = validated_ocr_segments(ocr)
    video = ocr.get("video") or {}
    fps = float(video.get("frame_rate") or 0)
    duration = float(video.get("duration_seconds") or 0)
    width = int(video.get("width") or 0)
    height = int(video.get("height") or 0)
    if fps <= 0 or duration <= 0 or width <= 0 or height <= 0:
        raise ValueError("OCR JSON has invalid video metadata")
    try:
        validate_platform_identity(draft)
    except ValueError as error:
        raise ValueError(
            "The base CapCut draft is missing local platform identity. Use an "
            "original draft_content.json that already opens on this machine; "
            "a standalone ChatGPT-generated draft cannot be used as the base.",
        ) from error
    if not isinstance(draft.get("materials"), dict) or not isinstance(
        draft.get("tracks"),
        list,
    ):
        raise ValueError("CapCut draft is missing materials or tracks")
    canvas = draft.get("canvas_config") or {}
    if int(canvas.get("width") or 0) <= 0 or int(canvas.get("height") or 0) <= 0:
        raise ValueError("CapCut draft has invalid canvas_config")
    draft_fps = float(draft.get("fps") or fps)
    if abs(draft_fps - fps) > 0.01:
        raise ValueError(f"OCR FPS {fps} does not match CapCut FPS {draft_fps}")
    draft_duration = int(draft.get("duration") or 0) / 1_000_000
    if draft_duration and abs(draft_duration - duration) > max(0.1, 2 / fps):
        raise ValueError(
            f"OCR duration {duration:.3f}s does not match CapCut duration {draft_duration:.3f}s",
        )
    infer_video_display_rect(
        draft,
        video_width=width,
        video_height=height,
        canvas_width=int(canvas["width"]),
        canvas_height=int(canvas["height"]),
    )


def validated_ocr_segments(ocr: dict[str, Any]) -> list[dict[str, Any]]:
    segments = ocr.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("OCR JSON has no segments")
    seen: set[str] = set()
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise ValueError(f"OCR segment {index} is not an object")
        segment_id = str(segment.get("id") or "").strip()
        text = str(segment.get("text") or "").strip()
        if not segment_id or not text:
            raise ValueError(f"OCR segment {index} has empty id or text")
        if segment_id in seen:
            raise ValueError(f"Duplicate OCR segment ID: {segment_id}")
        seen.add(segment_id)
        first_frame = int(segment.get("first_visible_frame") or 0)
        last_frame = int(segment.get("last_visible_frame") or 0)
        if first_frame < 0 or last_frame < first_frame:
            raise ValueError(f"Invalid OCR frame range: {segment_id}")
        if not isinstance(segment.get("cover_bbox"), dict):
            raise ValueError(f"OCR segment has no cover_bbox: {segment_id}")
    return segments


def ocr_timerange_for_segment(
    segment: dict[str, Any],
    fps: float,
) -> dict[str, int]:
    start, duration = ocr_timerange_tuple(segment, fps)
    return {"start": start, "duration": duration}


def ocr_timerange_tuple(segment: dict[str, Any], fps: float) -> tuple[int, int]:
    first_frame = int(segment["first_visible_frame"])
    last_frame = int(segment["last_visible_frame"])
    return (
        round(first_frame / fps * 1_000_000),
        round((last_frame - first_frame + 1) / fps * 1_000_000),
    )


def source_hash(segment: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            {
                "id": segment["id"],
                "text": segment["text"],
                "first": segment["first_visible_frame"],
                "last": segment["last_visible_frame"],
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8"),
    ).hexdigest()


def translation_fingerprint(
    segments: list[dict[str, Any]],
    *,
    model: str,
    safety_profile: str,
    translation_rules: str,
    translation_style: str = "adaptive",
    translation_style_rules: str = "",
    review_mode: str = "selective",
) -> str:
    payload = {
        "version": POLICY_VERSION,
        "model": model,
        "safetyProfile": safety_profile,
        "translationStyle": translation_style,
        "translationRulesHash": hashlib.sha256(
            translation_rules.encode("utf-8"),
        ).hexdigest(),
        "translationStyleRulesHash": hashlib.sha256(
            translation_style_rules.encode("utf-8"),
        ).hexdigest(),
        "reviewMode": review_mode,
        "segments": [
            {
                "id": item["id"],
                "text": item["text"],
                "first": item["first_visible_frame"],
                "last": item["last_visible_frame"],
            }
            for item in segments
        ],
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8"),
    ).hexdigest()


def default_cache_dir() -> Path:
    root = os.environ.get("LOCALAPPDATA")
    if root:
        return Path(root) / "OpenReel" / "capcut-localization-cache"
    return Path.home() / ".cache" / "OpenReel" / "capcut-localization-cache"


def load_translation_cache(
    path: Path | None,
    fingerprint: str,
) -> dict[str, Any]:
    empty = {
        "version": CACHE_VERSION,
        "fingerprint": fingerprint,
        "policyVersion": POLICY_VERSION,
        "projectContext": None,
        "translations": {},
    }
    if path is None or not path.exists():
        return empty
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty
    if (
        not isinstance(value, dict)
        or value.get("version") != CACHE_VERSION
        or value.get("fingerprint") != fingerprint
    ):
        return empty
    return value


def save_translation_cache(path: Path | None, value: dict[str, Any]) -> None:
    if path is None:
        return
    atomic_write_json(path, value, indent=2)


def translation_output_payload(
    ocr: dict[str, Any],
    summary: TranslationSummary,
) -> dict[str, Any]:
    segments = validated_ocr_segments(ocr)
    if set(summary.results) != {str(item["id"]) for item in segments}:
        raise ValueError("Translation results do not match every OCR segment")
    translations: list[dict[str, Any]] = []
    for item in segments:
        segment_id = str(item["id"])
        result = summary.results[segment_id]
        action = str(result.safety_action or "").casefold()
        if result.safety_changed or "censor" in action:
            safety_action = "censored"
        elif "paraphras" in action:
            safety_action = "paraphrased"
        else:
            safety_action = "none"
        translated_text, _ = normalize_translated_text(
            result.translated_text,
            source_text=str(item["text"]),
        )
        translations.append(
            {
                "id": segment_id,
                "sourceText": str(item["text"]),
                "translatedText": translated_text,
                "safetyCategories": list(result.safety_categories),
                "safetyAction": safety_action,
                "confidence": "low" if result.fallback else result.confidence,
            },
        )
        if result.segment_role != "unspecified":
            translations[-1]["segmentRole"] = result.segment_role
    video = ocr.get("video") or {}
    filename = str(video.get("filename") or "")
    total_frames = int(video.get("total_frames") or 0)
    if not filename or total_frames <= 0:
        raise ValueError("OCR video metadata is missing filename or total_frames")
    return {
        "type": "openreel-vietnamese-translations-v1",
        "video": {
            "filename": filename,
            "totalFrames": total_frames,
        },
        "translations": translations,
    }


def atomic_write_json(
    path: Path,
    value: dict[str, Any],
    *,
    indent: int | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        temporary.write_text(
            json.dumps(
                value,
                ensure_ascii=False,
                indent=indent,
                separators=None if indent else (",", ":"),
            ),
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def new_uuid() -> str:
    return str(uuid.uuid4()).upper()


if __name__ == "__main__":
    raise SystemExit(main())
