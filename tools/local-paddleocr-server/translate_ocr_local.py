from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from localize_capcut_draft import (
    DEFAULT_ENDPOINT,
    DEFAULT_HEALTH_ENDPOINT,
    DEFAULT_MODEL,
    DEFAULT_TRANSLATION_RULES_PATH,
    OllamaClient,
    OllamaError,
    atomic_write_json,
    default_cache_dir,
    load_json,
    load_translation_rules,
    load_translation_style_rules,
    progress,
    translate_ocr_segments,
    translation_output_payload,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Translate a PaddleOCR timeline locally with Ollama and write only "
            "an OpenReel translation JSON file."
        ),
    )
    parser.add_argument("ocr_json", help="PaddleOCR keyframe timeline JSON.")
    parser.add_argument("--output", required=True, help="Translation-only JSON output.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--translation-style",
        choices=("adaptive", "natural", "gen-z-meme"),
        default="adaptive",
    )
    parser.add_argument(
        "--review-mode",
        choices=("selective", "all", "off"),
        default="selective",
    )
    parser.add_argument(
        "--translation-rules",
        default=str(DEFAULT_TRANSLATION_RULES_PATH),
    )
    parser.add_argument(
        "--safety-profile",
        choices=("multi-platform", "prompt-v1.3"),
        default="multi-platform",
    )
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--health-endpoint", default=DEFAULT_HEALTH_ENDPOINT)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--num-context", type=int, default=8192)
    parser.add_argument("--progress-interval-seconds", type=float, default=10.0)
    parser.add_argument("--skip-project-context", action="store_true")
    parser.add_argument("--cache-dir")
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    started_at = time.monotonic()
    try:
        ocr_path = Path(args.ocr_json).expanduser().resolve()
        output_path = Path(args.output).expanduser().resolve()
        rules_path = Path(args.translation_rules).expanduser().resolve()
        if output_path == ocr_path:
            raise ValueError("--output must not overwrite the OCR input")
        progress(f"loading OCR JSON: {ocr_path}")
        ocr = load_json(ocr_path)
        rules = load_translation_rules(rules_path)
        style_rules = load_translation_style_rules(args.translation_style)
        progress(f"translation rules: {rules_path}")
        progress(
            f"translation style={args.translation_style} "
            f"review_mode={args.review_mode}"
        )
        if args.num_context < 6144:
            progress(
                "warning: num-context below 6144 may truncate the V1.3.2 rules",
                file=sys.stderr,
            )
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
        summary = translate_ocr_segments(
            ocr,
            client,
            safety_profile=args.safety_profile,
            batch_size=max(1, min(32, args.batch_size)),
            retries=max(0, args.retries),
            cache_dir=None if args.no_cache else cache_dir,
            skip_project_context=args.skip_project_context,
            translation_rules=rules,
            translation_style=args.translation_style,
            translation_style_rules=style_rules,
            review_mode=args.review_mode,
        )
        payload = translation_output_payload(ocr, summary)
        progress(f"writing output: {output_path}")
        atomic_write_json(output_path, payload, indent=2)
    except KeyboardInterrupt:
        print(
            "Local OCR translation interrupted; completed batches remain cached.",
            file=sys.stderr,
        )
        return 130
    except (OSError, ValueError, KeyError, json.JSONDecodeError, OllamaError) as error:
        print(f"Local OCR translation failed: {error}", file=sys.stderr)
        return 2

    progress(
        f"segments={len(summary.results)} translated={summary.translated_count} "
        f"cache_hits={summary.cache_hit_count} "
        f"naturalized={len(summary.reviewed_ids)} "
        f"censored={len(summary.safety_changed_ids)} "
        f"fallback={len(summary.fallback_ids)} "
        f"review={len(summary.review_ids)} "
        f"elapsed={time.monotonic() - started_at:.1f}s"
    )
    if summary.fallback_ids:
        print(
            "[capcut-local] Source-text fallback IDs: "
            + ", ".join(summary.fallback_ids),
            file=sys.stderr,
        )
    if summary.review_failed_ids:
        print(
            "[capcut-local] Naturalization retry recommended for: "
            + ", ".join(summary.review_failed_ids),
            file=sys.stderr,
        )
    progress(f"wrote translation-only JSON: {output_path}")
    return 3 if summary.fallback_ids else 0


if __name__ == "__main__":
    raise SystemExit(main())
