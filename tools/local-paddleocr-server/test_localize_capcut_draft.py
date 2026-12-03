import copy
import io
import json
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from localize_capcut_draft import (
    OllamaClient,
    OllamaError,
    TranslationResult,
    TranslationSummary,
    build_localized_draft,
    build_project_context_chunks,
    build_translation_batches,
    capitalize_vietnamese_line_starts,
    enforce_safety_policy,
    load_translation_rules,
    normalize_translated_text,
    parse_translation_batch,
    request_project_context,
    select_naturalization_candidates,
    translation_fingerprint,
    translation_output_payload,
    translation_system_prompt,
    translate_ocr_segments,
    validate_inputs,
)


def bbox(x, y, width=20, height=10):
    return {"x": x, "y": y, "width": width, "height": height}


class CapCutLocalTranslationTests(unittest.TestCase):
    def setUp(self):
        self.ocr = make_ocr()

    def test_parses_exact_structured_translation_ids(self):
        parsed = parse_translation_batch(
            {
                "translations": [
                    {
                        "id": "ocr_001",
                        "translatedText": "Xin chào",
                        "safetyCategories": [],
                        "safetyAction": "",
                        "confidence": "high",
                        "needsReview": False,
                    },
                    {
                        "id": "ocr_002",
                        "translatedText": "Đi thôi",
                        "safetyCategories": [],
                        "safetyAction": "",
                        "confidence": "medium",
                        "needsReview": False,
                    },
                ],
            },
            ["ocr_001", "ocr_002"],
        )

        self.assertEqual(list(parsed), ["ocr_001", "ocr_002"])
        self.assertEqual(parsed["ocr_001"].translated_text, "Xin chào")

    def test_rejects_missing_or_extra_translation_ids(self):
        with self.assertRaisesRegex(ValueError, "missing=.*ocr_002"):
            parse_translation_batch(
                {
                    "translations": [
                        {
                            "id": "ocr_001",
                            "translatedText": "Xin chào",
                            "safetyCategories": [],
                            "safetyAction": "",
                            "confidence": "high",
                            "needsReview": False,
                        },
                    ],
                },
                ["ocr_001", "ocr_002"],
            )

    def test_translation_is_capitalized_and_keeps_source_line_count(self):
        parsed = parse_translation_batch(
            {
                "translations": [
                    {
                        "id": "ocr_001",
                        "translatedText": "tôi từng nghĩ ông ấy nho nhã thật ra chỉ vì nghèo",
                        "safetyCategories": [],
                        "safetyAction": "",
                        "confidence": "high",
                        "needsReview": False,
                    },
                ],
            },
            ["ocr_001"],
            source_text_by_id={"ocr_001": "我之前以为他文雅\n原来纯粹是因为穷"},
        )

        lines = parsed["ocr_001"].translated_text.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(line[0].isupper() for line in lines))
        self.assertTrue(parsed["ocr_001"].needs_review)

    def test_capitalizes_first_letter_after_leading_punctuation(self):
        self.assertEqual(
            capitalize_vietnamese_line_starts('“tôi đây”\n- các quan'),
            '“Tôi đây”\n- Các quan',
        )

    def test_single_line_source_removes_model_added_line_break(self):
        text, changed = normalize_translated_text(
            "trương\ntướng hoa",
            source_text="张将华",
        )

        self.assertEqual(text, "Trương tướng hoa")
        self.assertTrue(changed)

    def test_safety_policy_applies_required_and_contextual_censoring(self):
        result = enforce_safety_policy(
            TranslationResult(
                segment_id="ocr_001",
                translated_text="Hắn dùng dao giết người rồi bắn tôi",
                safety_categories=["violence"],
                safety_action="paraphrased",
                confidence="high",
            ),
            "multi-platform",
        )

        self.assertEqual(
            result.translated_text,
            "Hắn dùng d.a.o g.i.e.t người rồi b.a.n tôi",
        )
        self.assertTrue(result.safety_changed)

    def test_contextual_weapon_words_are_not_censored_without_violent_context(self):
        result = enforce_safety_policy(
            TranslationResult(
                segment_id="ocr_001",
                translated_text="Con dao động quanh vị trí cũ",
                safety_categories=[],
                safety_action="",
                confidence="high",
            ),
            "prompt-v1.3",
        )

        self.assertEqual(result.translated_text, "Con dao động quanh vị trí cũ")
        self.assertFalse(result.safety_changed)

    def test_translation_batches_do_not_cross_shot_boundaries(self):
        segments = [
            {"id": "a", "first_visible_frame": 0, "last_visible_frame": 2},
            {"id": "b", "first_visible_frame": 3, "last_visible_frame": 4},
            {"id": "c", "first_visible_frame": 10, "last_visible_frame": 12},
        ]

        batches = build_translation_batches(segments, [10], 8)

        self.assertEqual([[item["id"] for item in batch] for batch in batches], [["a", "b"], ["c"]])

    def test_ollama_chat_prints_heartbeat_while_request_is_running(self):
        def transport(method, url, payload, timeout):
            time.sleep(0.04)
            return {"message": {"content": "{}"}}

        client = OllamaClient(
            transport=transport,
            progress_interval_seconds=0.01,
        )
        output = io.StringIO()

        with redirect_stdout(output):
            client.chat(
                messages=[{"role": "user", "content": "test"}],
                schema={"type": "object"},
                num_predict=128,
                progress_label="test batch",
            )

        self.assertIn("still working: test batch", output.getvalue())

    def test_translation_uses_ollama_structured_output_and_resumes_cache(self):
        calls = []

        def transport(method, url, payload, timeout):
            calls.append((method, url, payload))
            if method == "GET":
                return {"models": [{"name": "qwen3:4b-instruct"}]}
            user_payload = json.loads(payload["messages"][-1]["content"])
            if user_payload["task"] == "build-project-translation-context":
                content = {
                    "projectSummary": "Meme ngắn",
                    "nameMap": [],
                    "relationshipRules": [],
                    "toneRules": ["ngắn gọn"],
                }
            else:
                content = {
                    "translations": [
                        {
                            "id": item["id"],
                            "translatedText": f"Việt {item['id']}",
                            "safetyCategories": [],
                            "safetyAction": "",
                            "confidence": "high",
                            "needsReview": False,
                        }
                        for item in user_payload["segments"]
                    ],
                }
            return {"message": {"content": json.dumps(content, ensure_ascii=False)}}

        with tempfile.TemporaryDirectory() as directory:
            client = OllamaClient(transport=transport)
            first = translate_ocr_segments(
                self.ocr,
                client,
                safety_profile="multi-platform",
                batch_size=8,
                retries=0,
                cache_dir=Path(directory),
            )
            first_call_count = len(calls)

            def unavailable_transport(method, url, payload, timeout):
                raise AssertionError("A complete cache must not call Ollama")

            second = translate_ocr_segments(
                self.ocr,
                OllamaClient(transport=unavailable_transport),
                safety_profile="multi-platform",
                batch_size=8,
                retries=0,
                cache_dir=Path(directory),
            )

        self.assertGreaterEqual(first_call_count, 3)
        self.assertEqual(first.translated_count, 2)
        self.assertEqual(second.cache_hit_count, 2)
        self.assertEqual(second.results["ocr_002"].translated_text, "Việt ocr_002")

    def test_failed_batch_keeps_source_text_for_every_id(self):
        def transport(method, url, payload, timeout):
            if method == "GET":
                return {"models": [{"name": "qwen3:4b-instruct"}]}
            user_payload = json.loads(payload["messages"][-1]["content"])
            if user_payload["task"] == "build-project-translation-context":
                context = {
                    "projectSummary": "",
                    "nameMap": [],
                    "relationshipRules": [],
                    "toneRules": [],
                }
                return {"message": {"content": json.dumps(context)}}
            raise OllamaError("decode failed")

        summary = translate_ocr_segments(
            self.ocr,
            OllamaClient(transport=transport),
            safety_profile="multi-platform",
            batch_size=8,
            retries=0,
            cache_dir=None,
        )

        self.assertEqual(summary.fallback_ids, ["ocr_001", "ocr_002"])
        self.assertEqual(summary.results["ocr_001"].translated_text, "你好")
        self.assertEqual(summary.results["ocr_002"].translated_text, "走吧")

    def test_source_fallback_is_not_cached_as_success(self):
        state = {"fail": True, "translation_calls": 0}

        def transport(method, url, payload, timeout):
            if method == "GET":
                return {"models": [{"name": "qwen3:4b-instruct"}]}
            user_payload = json.loads(payload["messages"][-1]["content"])
            if user_payload["task"] == "build-project-translation-context":
                context = {
                    "projectSummary": "Meme",
                    "nameMap": [],
                    "relationshipRules": [],
                    "toneRules": [],
                }
                return {"message": {"content": json.dumps(context)}}
            state["translation_calls"] += 1
            if state["fail"]:
                raise OllamaError("temporary failure")
            content = {
                "translations": [
                    {
                        "id": item["id"],
                        "translatedText": f"Đã dịch {item['id']}",
                        "safetyCategories": [],
                        "safetyAction": "",
                        "confidence": "high",
                        "needsReview": False,
                    }
                    for item in user_payload["segments"]
                ],
            }
            return {"message": {"content": json.dumps(content, ensure_ascii=False)}}

        with tempfile.TemporaryDirectory() as directory:
            first = translate_ocr_segments(
                self.ocr,
                OllamaClient(transport=transport),
                safety_profile="multi-platform",
                batch_size=8,
                retries=0,
                cache_dir=Path(directory),
            )
            state["fail"] = False
            second = translate_ocr_segments(
                self.ocr,
                OllamaClient(transport=transport),
                safety_profile="multi-platform",
                batch_size=8,
                retries=0,
                cache_dir=Path(directory),
            )

        self.assertEqual(first.fallback_ids, ["ocr_001", "ocr_002"])
        self.assertEqual(second.fallback_ids, [])
        self.assertEqual(second.results["ocr_001"].translated_text, "Đã dịch ocr_001")
        self.assertEqual(state["translation_calls"], 2)

    def test_project_context_timeout_falls_back_without_repeating(self):
        calls = []

        def transport(method, url, payload, timeout):
            calls.append(payload)
            raise TimeoutError("timed out")

        context = request_project_context(
            OllamaClient(transport=transport),
            self.ocr["segments"],
            self.ocr["analysis"],
            retries=2,
        )

        self.assertEqual(context["projectSummary"], "")
        self.assertEqual(len(calls), 1)
        request_payload = json.loads(calls[0]["messages"][-1]["content"])
        self.assertIn("shots", request_payload)
        self.assertNotIn("segments", request_payload)

    def test_can_skip_optional_project_context(self):
        tasks = []

        def transport(method, url, payload, timeout):
            if method == "GET":
                return {"models": [{"name": "qwen3:4b-instruct"}]}
            user_payload = json.loads(payload["messages"][-1]["content"])
            tasks.append(user_payload["task"])
            content = {
                "translations": [
                    {
                        "id": item["id"],
                        "translatedText": f"Việt {item['id']}",
                        "safetyCategories": [],
                        "safetyAction": "",
                        "confidence": "high",
                        "needsReview": False,
                    }
                    for item in user_payload["segments"]
                ],
            }
            return {"message": {"content": json.dumps(content, ensure_ascii=False)}}

        summary = translate_ocr_segments(
            self.ocr,
            OllamaClient(transport=transport),
            safety_profile="multi-platform",
            batch_size=8,
            retries=0,
            cache_dir=None,
            skip_project_context=True,
        )

        self.assertEqual(summary.fallback_ids, [])
        self.assertEqual(tasks, ["translate-chinese-ocr-to-vietnamese"])

    def test_selective_naturalizer_rewrites_only_flagged_dialogue(self):
        tasks = []

        def transport(method, url, payload, timeout):
            if method == "GET":
                return {"models": [{"name": "qwen3:4b-instruct"}]}
            user_payload = json.loads(payload["messages"][-1]["content"])
            task = user_payload["task"]
            tasks.append(task)
            if task == "build-project-translation-context":
                content = {
                    "projectSummary": "Meme",
                    "nameMap": [],
                    "relationshipRules": [],
                    "toneRules": [],
                }
            elif task == "naturalize-vietnamese-translations":
                self.assertEqual(
                    [item["id"] for item in user_payload["candidates"]],
                    ["ocr_002"],
                )
                content = {
                    "revisions": [
                        {
                            "id": "ocr_002",
                            "translatedText": "Di ngay nao",
                            "confidence": "high",
                            "needsReview": False,
                        },
                    ],
                }
            else:
                content = {
                    "translations": [
                        {
                            "id": item["id"],
                            "translatedText": (
                                "Toi" if item["id"] == "ocr_001" else "Tien hanh di"
                            ),
                            "safetyCategories": [],
                            "safetyAction": "none",
                            "confidence": "high",
                            "needsReview": False,
                            "segmentRole": (
                                "label" if item["id"] == "ocr_001" else "dialogue"
                            ),
                            "naturalnessRisk": (
                                "low" if item["id"] == "ocr_001" else "medium"
                            ),
                        }
                        for item in user_payload["segments"]
                    ],
                }
            return {"message": {"content": json.dumps(content)}}

        summary = translate_ocr_segments(
            self.ocr,
            OllamaClient(transport=transport),
            safety_profile="multi-platform",
            batch_size=8,
            retries=0,
            cache_dir=None,
            review_mode="selective",
        )

        self.assertEqual(summary.reviewed_ids, ["ocr_002"])
        self.assertEqual(summary.results["ocr_001"].translated_text, "Toi")
        self.assertEqual(summary.results["ocr_002"].translated_text, "Di ngay nao")
        self.assertIn("naturalize-vietnamese-translations", tasks)

    def test_review_failure_keeps_first_pass_translation(self):
        def transport(method, url, payload, timeout):
            if method == "GET":
                return {"models": [{"name": "qwen3:4b-instruct"}]}
            user_payload = json.loads(payload["messages"][-1]["content"])
            task = user_payload["task"]
            if task == "build-project-translation-context":
                content = {
                    "projectSummary": "",
                    "nameMap": [],
                    "relationshipRules": [],
                    "toneRules": [],
                }
            elif task == "naturalize-vietnamese-translations":
                raise OllamaError("review timed out")
            else:
                content = {
                    "translations": [
                        {
                            "id": item["id"],
                            "translatedText": f"Ban dich {item['id']}",
                            "safetyCategories": [],
                            "safetyAction": "none",
                            "confidence": "medium",
                            "needsReview": True,
                            "segmentRole": "dialogue",
                            "naturalnessRisk": "medium",
                        }
                        for item in user_payload["segments"]
                    ],
                }
            return {"message": {"content": json.dumps(content)}}

        summary = translate_ocr_segments(
            self.ocr,
            OllamaClient(transport=transport),
            safety_profile="multi-platform",
            batch_size=8,
            retries=0,
            cache_dir=None,
            review_mode="selective",
        )

        self.assertEqual(summary.fallback_ids, [])
        self.assertEqual(summary.review_failed_ids, ["ocr_001", "ocr_002"])
        self.assertEqual(summary.results["ocr_001"].translated_text, "Ban dich ocr_001")

    def test_translation_prompt_preserves_meaning_without_visual_padding(self):
        prompt = translation_system_prompt("multi-platform")

        self.assertIn("preserve every semantic unit", prompt.lower())
        self.assertIn("do not shorten meaning or pad wording", prompt)
        self.assertIn("never preserve stiff Chinese syntax", prompt)
        self.assertIn("sourceLineCount", prompt)
        self.assertIn("Capitalize the first Vietnamese letter", prompt)
        self.assertIn("ADAPTIVE VIETNAMESE LOCALIZATION V1.3.2", prompt)
        self.assertIn("3.2.", prompt)
        self.assertNotIn("OUTPUT DUY", prompt)
        self.assertNotIn("Ủa alo", prompt)
        self.assertNotIn("Keep lines concise", prompt)

    def test_gen_z_meme_prompt_allows_controlled_freer_wording(self):
        prompt = translation_system_prompt(
            "multi-platform",
            translation_style="gen-z-meme",
        )

        self.assertIn("Selected translation style: gen-z-meme", prompt)
        self.assertIn("Dịch thoát câu chữ", prompt)
        self.assertIn("Không nhét slang vào mọi câu", prompt)
        self.assertIn("Ủa alo", prompt)
        self.assertIn("không được tự thêm sự kiện", prompt)

    def test_translation_rule_changes_invalidate_cache_fingerprint(self):
        first = translation_fingerprint(
            self.ocr["segments"],
            model="qwen3:4b-instruct",
            safety_profile="multi-platform",
            translation_rules="natural-v1",
        )
        second = translation_fingerprint(
            self.ocr["segments"],
            model="qwen3:4b-instruct",
            safety_profile="multi-platform",
            translation_rules="natural-v2",
        )

        self.assertNotEqual(first, second)

    def test_translation_styles_use_separate_cache_fingerprints(self):
        common = {
            "model": "qwen3:4b-instruct",
            "safety_profile": "multi-platform",
            "translation_rules": "base-rules",
        }
        natural = translation_fingerprint(
            self.ocr["segments"],
            **common,
            translation_style="natural",
            translation_style_rules="natural-rules",
        )
        meme = translation_fingerprint(
            self.ocr["segments"],
            **common,
            translation_style="gen-z-meme",
            translation_style_rules="meme-rules",
        )

        self.assertNotEqual(natural, meme)

    def test_review_modes_use_separate_cache_fingerprints(self):
        common = {
            "model": "qwen3:4b-instruct",
            "safety_profile": "multi-platform",
            "translation_rules": "adaptive-rules",
        }

        selective = translation_fingerprint(
            self.ocr["segments"],
            **common,
            review_mode="selective",
        )
        disabled = translation_fingerprint(
            self.ocr["segments"],
            **common,
            review_mode="off",
        )

        self.assertNotEqual(selective, disabled)

    def test_v132_loader_keeps_translation_sections_only(self):
        rules = load_translation_rules()

        self.assertIn("ADAPTIVE VIETNAMESE LOCALIZATION V1.3.2", rules)
        self.assertIn("3.0.", rules)
        self.assertIn("3.1.", rules)
        self.assertIn("3.2.", rules)
        self.assertNotIn("OUTPUT DUY", rules)
        self.assertNotIn("3A. CENSOR", rules)

    def test_long_project_context_is_bounded_and_complete(self):
        segments = [
            {
                "id": f"ocr_{index:03d}",
                "text": "x" * 80,
                "first_visible_frame": index * 3,
                "last_visible_frame": index * 3 + 2,
            }
            for index in range(1, 311)
        ]

        chunks = build_project_context_chunks(
            segments,
            {"shot_boundaries": list(range(0, 1000, 30))},
        )

        self.assertGreater(len(chunks), 1)
        self.assertEqual(
            [segment_id for chunk in chunks for segment_id in chunk["segmentIds"]],
            [item["id"] for item in segments],
        )
        self.assertTrue(all(len(chunk["segmentIds"]) <= 32 for chunk in chunks))
        self.assertTrue(
            all(
                sum(
                    len(segment["text"])
                    for shot in chunk["shots"]
                    for segment in shot["segments"]
                )
                <= 1800
                for chunk in chunks
            ),
        )

    def test_long_project_context_is_hierarchically_merged_and_serializable(self):
        segments = [
            {
                "id": f"ocr_{index:03d}",
                "text": "x" * 80,
                "first_visible_frame": index * 3,
                "last_visible_frame": index * 3 + 2,
            }
            for index in range(1, 311)
        ]
        tasks = []

        def transport(method, url, payload, timeout):
            user_payload = json.loads(payload["messages"][-1]["content"])
            tasks.append(user_payload["task"])
            content = {
                "projectSummary": "summary",
                "nameMap": [],
                "relationshipRules": [],
                "toneRules": [],
            }
            return {"message": {"content": json.dumps(content)}}

        context = request_project_context(
            OllamaClient(transport=transport, progress_interval_seconds=0),
            segments,
            {"shot_boundaries": list(range(0, 1000, 30))},
            retries=0,
        )

        self.assertEqual(len(context["chunks"]), 15)
        self.assertEqual(tasks.count("build-project-translation-context"), 15)
        self.assertEqual(tasks.count("merge-project-translation-context"), 4)
        json.dumps(context)

    def test_selective_review_skips_good_label_and_selects_stiff_dialogue(self):
        batch = [
            {"id": "label", "text": "\u6211"},
            {"id": "dialogue", "text": "\u4f60\u5e72\u4ec0\u4e48"},
        ]
        results = {
            "label": TranslationResult(
                "label", "Toi", [], "none", "high", segment_role="label",
            ),
            "dialogue": TranslationResult(
                "dialogue",
                "Ban lam gi",
                [],
                "none",
                "high",
                segment_role="dialogue",
                naturalness_risk="medium",
            ),
        }

        selected = select_naturalization_candidates(
            batch,
            results,
            review_mode="selective",
        )

        self.assertEqual([item["id"] for item in selected], ["dialogue"])

    def test_translation_only_payload_preserves_every_source_id(self):
        summary = TranslationSummary(
            results={
                "ocr_001": TranslationResult(
                    "ocr_001", "xin chao", [], "none", "high",
                ),
                "ocr_002": TranslationResult(
                    "ocr_002", "di thoi", [], "none", "high",
                ),
            },
            translated_count=2,
            fallback_ids=[],
            safety_changed_ids=[],
            review_ids=[],
            cache_hit_count=0,
            reviewed_ids=[],
            review_failed_ids=[],
        )

        payload = translation_output_payload(self.ocr, summary)

        self.assertEqual(payload["type"], "openreel-vietnamese-translations-v1")
        self.assertEqual(payload["video"]["filename"], "source.mp4")
        self.assertEqual(
            [item["id"] for item in payload["translations"]],
            ["ocr_001", "ocr_002"],
        )
        self.assertEqual(
            [item["sourceText"] for item in payload["translations"]],
            [item["text"] for item in self.ocr["segments"]],
        )
        self.assertTrue(
            all(item["translatedText"][0].isupper() for item in payload["translations"]),
        )


class DeterministicCapCutBuilderTests(unittest.TestCase):
    def setUp(self):
        self.ocr = make_ocr()
        self.base = make_draft()
        self.translations = {
            "ocr_001": TranslationResult(
                "ocr_001", "Xin chào", [], "", "high",
            ),
            "ocr_002": TranslationResult(
                "ocr_002", "Đi thôi", [], "", "high",
            ),
        }

    def test_builds_every_layer_with_shared_subtitle_group_and_exact_keyframes(self):
        original = copy.deepcopy(self.base)

        output, summary = build_localized_draft(
            self.ocr,
            self.base,
            self.translations,
        )

        self.assertEqual(summary["localizationSegmentCount"], 2)
        self.assertEqual(summary["localizationTrackCount"], 2)
        self.assertEqual(summary["removedLocalizationSegmentCount"], 2)
        self.assertEqual(self.base, original)
        self.assertEqual(set(output), set(original))
        self.assertEqual(output["platform"], original["platform"])
        entries = localization_entries(output)
        self.assertEqual(set(entries), {"ocr_001", "ocr_002"})
        groups = {material["group_id"] for _, material in entries.values()}
        self.assertEqual(len(groups), 1)
        self.assertNotIn("old-shared-group", groups)
        for segment, material in entries.values():
            self.assertEqual(material["type"], "subtitle")
            self.assertEqual(segment["group_id"], "")
            self.assertEqual(segment["clip"]["scale"], {"x": 1.0, "y": 1.0})

        static_segment = entries["ocr_001"][0]
        moving_segment = entries["ocr_002"][0]
        self.assertEqual(static_segment["common_keyframes"], [])
        motion_groups = {
            group["property_type"]: group
            for group in moving_segment["common_keyframes"]
        }
        self.assertEqual(
            len(motion_groups["KFTypePositionX"]["keyframe_list"]),
            2,
        )
        self.assertEqual(
            [
                item["time_offset"]
                for item in motion_groups["KFTypePositionY"]["keyframe_list"]
            ],
            [0, 500000],
        )
        self.assertFalse(
            any(
                segment.get("raw_segment_id") == ""
                for track in output["tracks"]
                for segment in track.get("segments") or []
            ),
        )
        self.assertFalse(
            any(
                segment.get("raw_segment_id") == "ocr_old"
                for track in output["tracks"]
                for segment in track.get("segments") or []
            ),
        )

    def test_can_keep_unrelated_original_text_when_explicitly_requested(self):
        output, summary = build_localized_draft(
            self.ocr,
            self.base,
            self.translations,
            keep_original_text=True,
        )

        self.assertEqual(summary["removedLocalizationSegmentCount"], 1)
        self.assertTrue(
            any(
                segment.get("id") == "donor-segment"
                for track in output["tracks"]
                for segment in track.get("segments") or []
            ),
        )
        self.assertFalse(
            any(
                segment.get("id") == "old-segment"
                for track in output["tracks"]
                for segment in track.get("segments") or []
            ),
        )

    def test_uses_style_draft_when_base_has_no_text_donor(self):
        base = make_draft(include_text=False)
        style = make_draft()

        output, _ = build_localized_draft(
            self.ocr,
            base,
            self.translations,
            style_draft=style,
        )

        entries = localization_entries(output)
        self.assertEqual(set(entries), {"ocr_001", "ocr_002"})
        self.assertTrue(
            all(material["background_style"] == 1 for _, material in entries.values()),
        )

    def test_rejects_base_draft_without_platform_identity(self):
        draft = make_draft()
        draft.pop("platform")

        with self.assertRaisesRegex(ValueError, "platform identity"):
            validate_inputs(self.ocr, draft)

    def test_rejects_different_video_duration(self):
        draft = make_draft()
        draft["duration"] = 2_000_000

        with self.assertRaisesRegex(ValueError, "duration"):
            validate_inputs(self.ocr, draft)

    def test_default_compact_background_has_zero_padding_and_no_fixed_sizing(self):
        output, summary = build_localized_draft(
            self.ocr,
            self.base,
            self.translations,
        )

        entries = localization_entries(output)
        material = entries["ocr_001"][1]
        self.assertEqual(material["background_width"], 0.0)
        self.assertEqual(material["background_height"], 0.0)
        self.assertNotIn("fixed_width", material)
        self.assertNotIn("fixed_height", material)
        self.assertEqual(summary["backgroundCoverMode"], "compact")

    def test_ocr_background_cover_is_not_smaller_than_ocr_geometry(self):
        output, summary = build_localized_draft(
            self.ocr,
            self.base,
            self.translations,
            background_cover_mode="ocr",
        )

        material = localization_entries(output)["ocr_001"][1]
        self.assertGreaterEqual(material["fixed_width"], 200)
        self.assertGreaterEqual(material["fixed_height"], 100)
        self.assertGreater(material["background_width"], 0.14)
        self.assertGreater(material["background_height"], 0.14)
        self.assertEqual(summary["backgroundCoverMode"], "ocr")

    def test_short_character_name_stays_on_one_line(self):
        self.ocr["segments"][0]["text"] = "character-name"
        self.ocr["segments"][0]["cover_bbox"] = bbox(10, 20, 8, 10)
        translations = dict(self.translations)
        translations["ocr_001"] = TranslationResult(
            "ocr_001", "Truong\nTuong Hua", [], "", "high",
        )

        output, _ = build_localized_draft(
            self.ocr,
            self.base,
            translations,
            background_cover_mode="ocr",
        )

        material = localization_entries(output)["ocr_001"][1]
        content = json.loads(material["content"])
        self.assertEqual(content["text"], "Truong Tuong Hua")
        self.assertGreater(material["fixed_width"], 0)

    def test_single_line_source_is_not_wrapped_only_to_match_ocr_width(self):
        self.ocr["segments"][0]["text"] = "single-line-caption"
        self.ocr["segments"][0]["cover_bbox"] = bbox(10, 20, 20, 10)
        translations = dict(self.translations)
        translations["ocr_001"] = TranslationResult(
            "ocr_001",
            "Day la mot cau dai hon bbox OCR",
            [],
            "",
            "high",
        )

        output, _ = build_localized_draft(
            self.ocr,
            self.base,
            translations,
        )

        material = localization_entries(output)["ocr_001"][1]
        self.assertNotIn("\n", json.loads(material["content"])["text"])

    def test_static_edge_text_is_scaled_without_wrapping_or_moving(self):
        self.ocr["segments"][0]["text"] = "single-line-caption"
        self.ocr["segments"][0]["cover_bbox"] = bbox(5, 20, 40, 10)
        translations = dict(self.translations)
        translations["ocr_001"] = TranslationResult(
            "ocr_001",
            "Day la mot cau rat dai o sat mep trai",
            [],
            "",
            "high",
        )

        output, summary = build_localized_draft(
            self.ocr,
            self.base,
            translations,
        )

        segment, material = localization_entries(output)["ocr_001"]
        self.assertLess(material["text_size"], 30)
        self.assertGreaterEqual(material["text_size"], 15)
        self.assertNotIn("\n", json.loads(material["content"])["text"])
        self.assertEqual(segment["common_keyframes"], [])
        self.assertIn("ocr_001", summary["edgeFitFactors"])

    def test_multiline_source_can_keep_two_translation_lines(self):
        self.ocr["segments"][0]["text"] = "line-one\nline-two"
        translations = dict(self.translations)
        translations["ocr_001"] = TranslationResult(
            "ocr_001", "Dong mot\nDong hai", [], "", "high",
        )

        output, _ = build_localized_draft(
            self.ocr,
            self.base,
            translations,
        )

        material = localization_entries(output)["ocr_001"][1]
        self.assertEqual(
            json.loads(material["content"])["text"],
            "Dong mot\nDong hai",
        )

    def test_content_background_mode_preserves_donor_sizing(self):
        output, summary = build_localized_draft(
            self.ocr,
            self.base,
            self.translations,
            background_cover_mode="content",
        )

        material = localization_entries(output)["ocr_001"][1]
        self.assertNotIn("fixed_width", material)
        self.assertNotIn("fixed_height", material)
        self.assertEqual(summary["backgroundCoverMode"], "content")

    def test_motion_bbox_drives_position_and_background_with_legacy_fallback(self):
        self.ocr["segments"][1]["bbox_keyframes"] = [
            {
                "frame": 2,
                "cover_bbox": bbox(0, 60),
                "motion_cover_bbox": bbox(-10, 60, 30, 10),
            },
            {
                "frame": 7,
                "cover_bbox": bbox(0, 60),
                "motion_cover_bbox": bbox(-30, 60, 30, 10),
            },
        ]

        output, _ = build_localized_draft(
            self.ocr,
            self.base,
            self.translations,
            background_cover_mode="ocr",
        )

        segment, material = localization_entries(output)["ocr_002"]
        self.assertLess(segment["clip"]["transform"]["x"], -1.0)
        self.assertGreaterEqual(material["fixed_width"], 300)


def make_ocr():
    return {
        "video": {
            "filename": "source.mp4",
            "width": 100,
            "height": 100,
            "duration_seconds": 1.0,
            "frame_rate": 10.0,
            "total_frames": 10,
        },
        "analysis": {"shot_boundaries": [6]},
        "segments": [
            {
                "id": "ocr_001",
                "text": "你好",
                "first_visible_frame": 0,
                "last_visible_frame": 5,
                "start_time": 0.0,
                "end_time": 0.6,
                "tracking": "static",
                "cover_bbox": bbox(10, 20),
                "bbox_keyframes": [],
            },
            {
                "id": "ocr_002",
                "text": "走吧",
                "first_visible_frame": 2,
                "last_visible_frame": 7,
                "start_time": 0.2,
                "end_time": 0.8,
                "tracking": "keyframed",
                "cover_bbox": bbox(20, 60),
                "bbox_keyframes": [
                    {"frame": 2, "cover_bbox": bbox(20, 60)},
                    {"frame": 7, "cover_bbox": bbox(50, 60)},
                ],
            },
        ],
    }


def make_draft(include_text=True):
    video_material = {
        "id": "video-material",
        "path": "C:/video/source.mp4",
        "width": 100,
        "height": 100,
        "duration": 1_000_000,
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
    }
    draft = {
        "id": "draft-id",
        "duration": 1_000_000,
        "fps": 10.0,
        "config": {"subtitle_sync": True, "lyrics_sync": False},
        "canvas_config": {"width": 1000, "height": 1000},
        "platform": {"app_version": "9.3.0", "device_id": "device"},
        "last_modified_platform": {
            "app_version": "9.3.0",
            "device_id": "device",
        },
        "materials": {
            "videos": [video_material],
            "texts": [],
            "material_animations": [],
        },
        "tracks": [
            {
                "id": "video-track",
                "type": "video",
                "segments": [
                    {
                        "id": "video-segment",
                        "material_id": "video-material",
                        "target_timerange": {"start": 0, "duration": 1_000_000},
                        "clip": {
                            "scale": {"x": 1.0, "y": 1.0},
                            "rotation": 0.0,
                            "transform": {"x": 0.0, "y": 0.0},
                        },
                    },
                ],
            },
        ],
    }
    if not include_text:
        return draft

    donor_material = make_text_material("donor-material", "Mẫu", "normal-group")
    old_material = make_text_material("old-material", "Cũ", "old-shared-group")
    donor_segment = make_text_segment("donor-segment", "donor-material", "")
    old_segment = make_text_segment("old-segment", "old-material", "ocr_old")
    draft["materials"]["texts"] = [donor_material, old_material]
    draft["materials"]["material_animations"] = [
        {"id": "donor-animation", "type": "sticker_animation", "animations": []},
    ]
    donor_segment["extra_material_refs"] = ["donor-animation"]
    draft["tracks"].append(
        {
            "id": "normal-text-track",
            "type": "text",
            "flag": 1,
            "attribute": 0,
            "name": "",
            "is_default_name": True,
            "segments": [donor_segment],
        },
    )
    draft["tracks"].append(
        {
            "id": "old-localization-track",
            "type": "text",
            "flag": 1,
            "attribute": 0,
            "name": "",
            "is_default_name": True,
            "segments": [old_segment],
        },
    )
    return draft


def make_text_material(material_id, text, group_id):
    return {
        "id": material_id,
        "type": "subtitle",
        "content": json.dumps(
            {
                "text": text,
                "styles": [{"size": 9, "range": [0, len(text)]}],
            },
            ensure_ascii=False,
        ),
        "font_size": 9.0,
        "text_size": 30.0,
        "background_color": "#000000",
        "background_alpha": 1.0,
        "background_style": 1,
        "group_id": group_id,
    }


def make_text_segment(segment_id, material_id, raw_id):
    return {
        "id": segment_id,
        "material_id": material_id,
        "raw_segment_id": raw_id,
        "target_timerange": {"start": 0, "duration": 100_000},
        "render_timerange": {"start": 0, "duration": 0},
        "clip": {
            "scale": {"x": 1.0, "y": 1.0},
            "rotation": 0.0,
            "transform": {"x": 0.0, "y": 0.0},
        },
        "common_keyframes": [],
        "keyframe_refs": [],
        "extra_material_refs": [],
        "group_id": "",
        "render_index": 1,
        "track_render_index": 1,
    }


def localization_entries(draft):
    materials = {item["id"]: item for item in draft["materials"]["texts"]}
    result = {}
    for track in draft["tracks"]:
        for segment in track.get("segments") or []:
            raw_id = segment.get("raw_segment_id")
            if raw_id in {"ocr_001", "ocr_002"}:
                result[raw_id] = (segment, materials[segment["material_id"]])
    return result


if __name__ == "__main__":
    unittest.main()
