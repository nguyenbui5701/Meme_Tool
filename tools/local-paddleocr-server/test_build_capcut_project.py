import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from build_capcut_project import (
    TRANSLATION_SCHEMA,
    VideoProbe,
    install_project,
    load_chatgpt_translations,
    sanitize_project_name,
    validate_video_against_ocr,
)
from localize_capcut_draft import TranslationResult
from test_localize_capcut_draft import make_draft, make_ocr


def make_translations_payload(ocr):
    return {
        "type": TRANSLATION_SCHEMA,
        "video": {
            "filename": ocr["video"]["filename"],
            "totalFrames": ocr["video"]["total_frames"],
        },
        "translations": [
            {
                "id": segment["id"],
                "sourceText": segment["text"],
                "translatedText": f"ban dich {index}",
                "safetyCategories": [],
                "safetyAction": "none",
                "confidence": "high",
            }
            for index, segment in enumerate(ocr["segments"], start=1)
        ],
    }


def make_meta():
    return {
        "draft_id": "old-project-id",
        "draft_name": "template",
        "draft_fold_path": "C:/template",
        "draft_root_path": "C:/projects",
        "draft_cover": "draft_cover.jpg",
        "draft_materials": [
            {
                "type": 0,
                "value": [
                    {
                        "id": "old-meta-video",
                        "duration": 2_000_000,
                        "extra_info": "old.mp4",
                        "file_Path": "C:/video/old.mp4",
                        "height": 100,
                        "width": 100,
                        "roughcut_time_range": {"start": 0, "duration": 2_000_000},
                    },
                ],
            },
            {"type": 1, "value": [{"id": "old-audio"}]},
            {"type": 2, "value": [{"id": "old-subtitle-file"}]},
        ],
        "draft_segment_extra_info": [
            {
                "extra_mask_aspect_ratio_locked": False,
                "extra_segmend_id": "old-segment",
            },
        ],
        "cloud_draft_sync": True,
        "draft_cloud_template_id": "cloud-template",
        "tm_draft_cloud_entry_id": 123,
        "tm_draft_cloud_parent_entry_id": 456,
        "tm_duration": 2_000_000,
    }


def add_timeline_skeleton(template, draft):
    timeline_id = str(draft["id"])
    timelines = template / "Timelines"
    timeline = timelines / timeline_id
    (timeline / "attachment" / "patch").mkdir(parents=True)
    (timeline / "common_attachment").mkdir(parents=True)
    content = json.dumps(draft)
    (timeline / "draft_content.json").write_text(content, encoding="utf-8")
    (timeline / "draft_content.json.bak").write_text(content, encoding="utf-8")
    (timeline / "template-2.tmp").write_text("old timeline autosave", encoding="utf-8")
    (timeline / "template.json").write_text("old timeline template", encoding="utf-8")
    (timeline / "draft_cover.jpg").write_bytes(b"old-cover")
    (timeline / "attachment" / "patch" / "mini_draft.json").write_text(
        json.dumps({"old": True}),
        encoding="utf-8",
    )
    (timeline / "attachment_editing.json").write_text(
        json.dumps(
            {
                "editing_draft": {
                    "paste_segment_list": ["old-segment"],
                    "cover_extra_info": {
                        "draft_id": "old-project-id",
                        "select_segment_id": "old-segment",
                    },
                },
            },
        ),
        encoding="utf-8",
    )
    (timeline / "common_attachment" / "attachment_id_mapping.json").write_text(
        json.dumps(
            {
                "id_mapping": {
                    "mapping": [{"short_id": "1000", "uuid": "old-segment"}],
                    "next_index": 1001,
                    "version": "1.0.0",
                },
            },
        ),
        encoding="utf-8",
    )
    project = {
        "config": {"color_space": -1},
        "id": "old-timeline-project",
        "main_timeline_id": timeline_id,
        "timelines": [{"id": timeline_id, "name": "Timeline 01"}],
        "version": 0,
    }
    (timelines / "project.json").write_text(json.dumps(project), encoding="utf-8")
    (timelines / "project.json.bak").write_text(json.dumps(project), encoding="utf-8")


class TranslationImportTests(unittest.TestCase):
    def setUp(self):
        self.ocr = make_ocr()

    def test_loads_all_translations_and_runs_local_normalization(self):
        payload = make_translations_payload(self.ocr)
        payload["translations"][0]["translatedText"] = "xin chao"

        results = load_chatgpt_translations(
            self.ocr,
            payload,
            safety_profile="multi-platform",
        )

        self.assertEqual(set(results), {"ocr_001", "ocr_002"})
        self.assertEqual(results["ocr_001"].translated_text, "Xin chao")

    def test_rejects_source_text_mismatch(self):
        payload = make_translations_payload(self.ocr)
        payload["translations"][0]["sourceText"] = "wrong source"

        with self.assertRaisesRegex(ValueError, "sourceText.*ocr_001"):
            load_chatgpt_translations(
                self.ocr,
                payload,
                safety_profile="multi-platform",
            )

    def test_rejects_wrong_video_or_duplicate_id(self):
        payload = make_translations_payload(self.ocr)
        payload["video"]["totalFrames"] = 999
        with self.assertRaisesRegex(ValueError, "frame count"):
            load_chatgpt_translations(
                self.ocr,
                payload,
                safety_profile="multi-platform",
            )

        payload = make_translations_payload(self.ocr)
        payload["translations"][1]["id"] = "ocr_001"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_chatgpt_translations(
                self.ocr,
                payload,
                safety_profile="multi-platform",
            )


class VideoValidationTests(unittest.TestCase):
    def test_allows_one_frame_duration_tolerance(self):
        ocr = make_ocr()
        probe = VideoProbe(Path("target.mp4"), 100, 100, 10.0, 10, 1.05, 0, True)
        validate_video_against_ocr(ocr, probe)

    def test_rejects_wrong_dimensions_and_frame_count(self):
        ocr = make_ocr()
        with self.assertRaisesRegex(ValueError, "dimensions"):
            validate_video_against_ocr(
                ocr,
                VideoProbe(Path("target.mp4"), 200, 100, 10.0, 10, 1.0, 0, True),
            )
        with self.assertRaisesRegex(ValueError, "frame count"):
            validate_video_against_ocr(
                ocr,
                VideoProbe(Path("target.mp4"), 100, 100, 10.0, 20, 1.0, 0, True),
            )


class ProjectInstallTests(unittest.TestCase):
    def setUp(self):
        self.ocr = make_ocr()
        self.translations = {
            segment["id"]: TranslationResult(
                segment["id"],
                f"Ban dich {index}",
                [],
                "none",
                "high",
            )
            for index, segment in enumerate(self.ocr["segments"], start=1)
        }

    def test_installs_atomic_project_and_keeps_template_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template = root / "template"
            projects = root / "projects"
            template.mkdir()
            projects.mkdir()
            video = root / "target.mp4"
            video.write_bytes(b"test-video")
            draft = make_draft()
            draft["tracks"].append(
                {"id": "old-effect-track", "type": "effect", "segments": []},
            )
            (template / "draft_content.json").write_text(
                json.dumps(draft),
                encoding="utf-8",
            )
            (template / "draft_content.json.bak").write_text("old backup", encoding="utf-8")
            (template / "template-2.tmp").write_text("old autosave", encoding="utf-8")
            (template / "draft_meta_info.json").write_text(
                json.dumps(make_meta()),
                encoding="utf-8",
            )
            (template / "key_value.json").write_text(
                json.dumps({"sharing": {"draft_id": "old-project-id"}}),
                encoding="utf-8",
            )
            (template / "draft_virtual_store.json").write_text(
                json.dumps({"draft_materials": ["old-video"]}),
                encoding="utf-8",
            )
            (template / "attachment_editing.json").write_text(
                json.dumps(
                    {
                        "editing_draft": {
                            "paste_segment_list": ["old-segment"],
                            "cover_extra_info": {
                                "draft_id": "old-project-id",
                                "select_segment_id": "old-segment",
                            },
                        },
                    },
                ),
                encoding="utf-8",
            )
            add_timeline_skeleton(template, draft)
            original_draft = (template / "draft_content.json").read_bytes()
            original_meta = (template / "draft_meta_info.json").read_bytes()
            probe = VideoProbe(video.resolve(), 100, 100, 10.0, 10, 1.0, 0, True)

            def fake_cover(_video, output):
                output.write_bytes(b"jpeg")

            with patch("build_capcut_project.write_project_cover", side_effect=fake_cover):
                destination = install_project(
                    self.ocr,
                    self.translations,
                    probe,
                    template_project=template,
                    project_root=projects,
                    project_name="target-localized",
                    style_material_id=None,
                    background_cover_mode="compact",
                )

            self.assertEqual((template / "draft_content.json").read_bytes(), original_draft)
            self.assertEqual((template / "draft_meta_info.json").read_bytes(), original_meta)
            output = json.loads((destination / "draft_content.json").read_text(encoding="utf-8"))
            meta = json.loads((destination / "draft_meta_info.json").read_text(encoding="utf-8"))
            self.assertEqual([track["type"] for track in output["tracks"]].count("video"), 1)
            self.assertNotIn("effect", [track["type"] for track in output["tracks"]])
            self.assertEqual(output["materials"]["videos"][0]["path"], video.resolve().as_posix())
            self.assertEqual(len(output["materials"]["videos"]), 1)
            self.assertEqual(meta["draft_materials"][0]["value"][0]["file_Path"], video.resolve().as_posix())
            self.assertEqual(meta["draft_materials"][1]["value"], [])
            video_segment = next(
                track for track in output["tracks"] if track["type"] == "video"
            )["segments"][0]
            self.assertEqual(
                meta["draft_segment_extra_info"][0]["extra_segmend_id"],
                video_segment["id"],
            )
            self.assertFalse(meta["cloud_draft_sync"])
            self.assertEqual(meta["tm_draft_cloud_entry_id"], -1)
            timeline = destination / "Timelines" / output["id"] / "draft_content.json"
            self.assertEqual(timeline.read_bytes(), (destination / "draft_content.json").read_bytes())
            registry = json.loads(
                (destination / "Timelines" / "project.json").read_text(encoding="utf-8"),
            )
            self.assertEqual(registry["main_timeline_id"], output["id"])
            self.assertEqual([item["id"] for item in registry["timelines"]], [output["id"]])
            timeline_root = timeline.parent
            self.assertFalse(
                (timeline_root / "attachment" / "patch" / "mini_draft.json").exists(),
            )
            self.assertEqual(
                json.loads(
                    (timeline_root / "attachment" / "patch" / "patch.json").read_text(
                        encoding="utf-8",
                    ),
                ),
                {"patch_data": []},
            )
            mapping = json.loads(
                (
                    timeline_root
                    / "common_attachment"
                    / "attachment_id_mapping.json"
                ).read_text(encoding="utf-8"),
            )["id_mapping"]["mapping"]
            expected_segment_ids = {
                segment["id"]
                for track in output["tracks"]
                for segment in track.get("segments") or []
            }
            self.assertEqual({item["uuid"] for item in mapping}, expected_segment_ids)
            self.assertEqual((timeline_root / "draft_cover.jpg").read_bytes(), b"jpeg")
            self.assertEqual(
                (destination / "draft_content.json.bak").read_bytes(),
                (destination / "draft_content.json").read_bytes(),
            )
            self.assertEqual(
                (destination / "template-2.tmp").read_bytes(),
                (destination / "draft_content.json").read_bytes(),
            )
            self.assertEqual(
                json.loads((destination / "key_value.json").read_text(encoding="utf-8")),
                {},
            )
            virtual_store = json.loads(
                (destination / "draft_virtual_store.json").read_text(encoding="utf-8"),
            )
            self.assertNotIn("old-video", json.dumps(virtual_store))
            attachment = json.loads(
                (destination / "attachment_editing.json").read_text(encoding="utf-8"),
            )
            self.assertEqual(attachment["editing_draft"]["paste_segment_list"], [])
            self.assertFalse(any(path.name.startswith(".openreel-") for path in projects.iterdir()))

    def test_refuses_to_overwrite_existing_project(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template = root / "template"
            projects = root / "projects"
            destination = projects / "existing"
            template.mkdir()
            destination.mkdir(parents=True)
            (template / "draft_content.json").write_text(json.dumps(make_draft()), encoding="utf-8")
            (template / "draft_meta_info.json").write_text(json.dumps(make_meta()), encoding="utf-8")
            video = root / "target.mp4"
            video.write_bytes(b"test-video")

            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                install_project(
                    self.ocr,
                    self.translations,
                    VideoProbe(video, 100, 100, 10.0, 10, 1.0, 0, True),
                    template_project=template,
                    project_root=projects,
                    project_name="existing",
                    style_material_id=None,
                    background_cover_mode="compact",
                )

    def test_sanitizes_windows_project_name(self):
        self.assertEqual(sanitize_project_name('video:01?'), "video_01_")
        with self.assertRaises(ValueError):
            sanitize_project_name("...")


if __name__ == "__main__":
    unittest.main()
