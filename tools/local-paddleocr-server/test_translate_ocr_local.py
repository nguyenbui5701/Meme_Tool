import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from localize_capcut_draft import TranslationResult, TranslationSummary
from test_localize_capcut_draft import make_ocr
from translate_ocr_local import main


def make_summary(*, fallback=False):
    return TranslationSummary(
        results={
            "ocr_001": TranslationResult(
                "ocr_001",
                "Xin chao",
                [],
                "none",
                "low" if fallback else "high",
                fallback=fallback,
            ),
            "ocr_002": TranslationResult(
                "ocr_002",
                "Di thoi",
                [],
                "none",
                "high",
            ),
        },
        translated_count=1 if fallback else 2,
        fallback_ids=["ocr_001"] if fallback else [],
        safety_changed_ids=[],
        review_ids=["ocr_001"] if fallback else [],
        cache_hit_count=0,
        reviewed_ids=[],
        review_failed_ids=[],
    )


class TranslationOnlyCliTests(unittest.TestCase):
    def run_cli(self, summary):
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name)
        ocr_path = root / "source.json"
        output_path = root / "source.translations.vi.json"
        ocr_path.write_text(json.dumps(make_ocr()), encoding="utf-8")
        argv = [
            "translate_ocr_local.py",
            str(ocr_path),
            "--output",
            str(output_path),
            "--no-cache",
        ]
        with patch.object(sys, "argv", argv), patch(
            "translate_ocr_local.translate_ocr_segments",
            return_value=summary,
        ) as translate:
            exit_code = main()
        return temporary, output_path, exit_code, translate

    def test_writes_translation_only_schema_without_a_capcut_draft(self):
        temporary, output_path, exit_code, translate = self.run_cli(make_summary())
        try:
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(exit_code, 0)
            self.assertEqual(payload["type"], "openreel-vietnamese-translations-v1")
            self.assertEqual(len(payload["translations"]), 2)
            self.assertEqual(
                [item["sourceText"] for item in payload["translations"]],
                [item["text"] for item in make_ocr()["segments"]],
            )
            kwargs = translate.call_args.kwargs
            self.assertEqual(kwargs["translation_style"], "adaptive")
            self.assertEqual(kwargs["review_mode"], "selective")
            self.assertEqual(kwargs["batch_size"], 4)
        finally:
            temporary.cleanup()

    def test_source_fallback_still_writes_output_and_returns_three(self):
        temporary, output_path, exit_code, _ = self.run_cli(
            make_summary(fallback=True),
        )
        try:
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(exit_code, 3)
            self.assertEqual(payload["translations"][0]["confidence"], "low")
        finally:
            temporary.cleanup()


if __name__ == "__main__":
    unittest.main()
