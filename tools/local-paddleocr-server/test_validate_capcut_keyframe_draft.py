import copy
import json
import unittest
from unittest.mock import patch

from validate_capcut_keyframe_draft import (
    hydrate_draft_from_reference,
    repair_draft,
)


def bbox(x: int, y: int, width: int = 10, height: int = 10):
    return {"x": x, "y": y, "width": width, "height": height}


class CapCutDraftValidatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ocr = {
            "video": {
                "width": 100,
                "height": 100,
                "frame_rate": 10.0,
            },
            "segments": [
                {
                    "id": "ocr_001",
                    "text": "moving",
                    "first_visible_frame": 0,
                    "last_visible_frame": 5,
                    "start_time": 0.0,
                    "end_time": 0.6,
                    "tracking": "keyframed",
                    "cover_bbox": bbox(0, 40),
                    "bbox_keyframes": [
                        {"frame": 0, "cover_bbox": bbox(0, 40)},
                        {"frame": 2, "cover_bbox": bbox(20, 40)},
                        {"frame": 5, "cover_bbox": bbox(50, 40)},
                    ],
                },
            ],
        }
        self.draft = self.make_draft([self.make_text_segment("ocr_001")])

    def make_draft(self, text_segments):
        materials = [item[1] for item in text_segments]
        segments = [item[0] for item in text_segments]
        return {
            "canvas_config": {"width": 1000, "height": 1000},
            "platform": {"app_version": "9.3.0", "device_id": "device"},
            "last_modified_platform": {
                "app_version": "9.3.0",
                "device_id": "device",
            },
            "materials": {
                "videos": [
                    {
                        "id": "video-material",
                        "width": 100,
                        "height": 100,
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
                ],
                "texts": materials,
            },
            "tracks": [
                {
                    "type": "video",
                    "segments": [
                        {
                            "material_id": "video-material",
                            "clip": {
                                "scale": {"x": 1.0, "y": 1.0},
                                "rotation": 0.0,
                                "transform": {"x": 0.0, "y": 0.0},
                            },
                        },
                    ],
                },
                {"type": "text", "segments": segments},
            ],
        }

    def make_text_segment(self, raw_segment_id: str, suffix: str = ""):
        material_id = f"text-material{suffix}"
        content = {
            "text": "Translated text",
            "styles": [{"size": 9.0, "range": [0, 15], "font": {"path": "unused.ttf"}}],
        }
        segment = {
            "id": f"text-segment{suffix}",
            "material_id": material_id,
            "raw_segment_id": raw_segment_id,
            "target_timerange": {"start": 0, "duration": 600000},
            "clip": {"transform": {"x": 0.55, "y": 0.0}},
            "common_keyframes": [
                {
                    "id": "old-x",
                    "property_type": "KFTypePositionX",
                    "keyframe_list": [{"time_offset": 0, "values": [0.0]}],
                },
            ],
            "keyframe_refs": [],
        }
        material = {
            "id": material_id,
            "content": json.dumps(content),
            "font_size": 9.0,
            "text_size": 30.0,
            "line_spacing": 0.0,
        }
        return segment, material

    def test_restores_exact_position_keyframe_count_and_final_transform(self) -> None:
        report = repair_draft(
            self.ocr,
            self.draft,
            fix_keyframes=True,
            fit_text=False,
            minimum_font_scale=0.75,
        )

        segment = self.draft["tracks"][1]["segments"][0]
        groups = {item["property_type"]: item for item in segment["common_keyframes"]}
        self.assertEqual(len(groups["KFTypePositionX"]["keyframe_list"]), 3)
        self.assertEqual(len(groups["KFTypePositionY"]["keyframe_list"]), 3)
        self.assertEqual(
            [item["time_offset"] for item in groups["KFTypePositionX"]["keyframe_list"]],
            [0, 200000, 500000],
        )
        self.assertAlmostEqual(segment["clip"]["transform"]["x"], 0.1)
        self.assertEqual(report["keyframesFixedCount"], 1)

    def test_legacy_draft_maps_by_timeline_and_position(self) -> None:
        self.draft["tracks"][1]["segments"][0]["raw_segment_id"] = ""

        repair_draft(
            self.ocr,
            self.draft,
            fix_keyframes=True,
            fit_text=False,
            minimum_font_scale=0.75,
        )

        self.assertEqual(
            self.draft["tracks"][1]["segments"][0]["raw_segment_id"],
            "ocr_001",
        )

    def test_raw_segment_id_with_wrong_timeline_fails(self) -> None:
        self.draft["tracks"][1]["segments"][0]["target_timerange"]["start"] = 100000

        with self.assertRaisesRegex(ValueError, "Timeline mismatch"):
            repair_draft(
                self.ocr,
                self.draft,
                fix_keyframes=True,
                fit_text=False,
                minimum_font_scale=0.75,
            )

    def test_reference_restores_missing_platform_and_top_level_schema(self) -> None:
        draft = copy.deepcopy(self.draft)
        draft.pop("platform")
        draft.pop("last_modified_platform")
        reference = copy.deepcopy(self.draft)
        reference["keyframes"] = {"texts": []}
        original_tracks = copy.deepcopy(draft["tracks"])

        hydrated = hydrate_draft_from_reference(draft, reference)

        self.assertIn("platform", hydrated)
        self.assertIn("last_modified_platform", hydrated)
        self.assertIn("keyframes", hydrated)
        self.assertEqual(draft["tracks"], original_tracks)

    def test_missing_platform_requires_reference_draft(self) -> None:
        self.draft.pop("platform")

        with self.assertRaisesRegex(ValueError, "Pass --reference-draft"):
            repair_draft(
                self.ocr,
                self.draft,
                fix_keyframes=False,
                fit_text=False,
                minimum_font_scale=0.75,
            )

    def test_missing_layers_are_aggregated_or_explicitly_allowed(self) -> None:
        missing = copy.deepcopy(self.ocr["segments"][0])
        missing["id"] = "ocr_002"
        missing["first_visible_frame"] = 10
        missing["last_visible_frame"] = 12
        missing["start_time"] = 1.0
        missing["end_time"] = 1.3
        missing["tracking"] = "static"
        missing["bbox_keyframes"] = []
        self.ocr["segments"].append(missing)

        with self.assertRaisesRegex(ValueError, "missing 1 OCR segment layer"):
            repair_draft(
                self.ocr,
                self.draft,
                fix_keyframes=False,
                fit_text=False,
                minimum_font_scale=0.75,
            )

        report = repair_draft(
            self.ocr,
            self.draft,
            fix_keyframes=False,
            fit_text=False,
            minimum_font_scale=0.75,
            allow_missing_segments=True,
        )
        self.assertEqual(report["matchedSegmentCount"], 1)
        self.assertEqual(report["missingSegmentIds"], ["ocr_002"])

    def test_ambiguous_legacy_mapping_fails(self) -> None:
        first = self.make_text_segment("", "-a")
        second = self.make_text_segment("", "-b")
        first[0]["clip"]["transform"] = {"x": 0.1, "y": 0.0}
        second[0]["clip"]["transform"] = {"x": 0.1, "y": 0.0}
        draft = self.make_draft([first, second])

        with self.assertRaisesRegex(ValueError, "Ambiguous legacy draft mapping"):
            repair_draft(
                self.ocr,
                draft,
                fix_keyframes=False,
                fit_text=False,
                minimum_font_scale=0.75,
            )

    @patch("validate_capcut_keyframe_draft.try_wrap_material", return_value=False)
    @patch("validate_capcut_keyframe_draft.measure_material", return_value=(100.0, 20.0))
    def test_text_fit_changes_font_only_and_preserves_motion_center(
        self,
        _measure,
        _wrap,
    ) -> None:
        before = copy.deepcopy(self.draft["tracks"][1]["segments"][0]["clip"])

        report = repair_draft(
            self.ocr,
            self.draft,
            fix_keyframes=False,
            fit_text=True,
            minimum_font_scale=0.75,
        )

        material = self.draft["materials"]["texts"][0]
        segment = self.draft["tracks"][1]["segments"][0]
        self.assertLess(material["text_size"], 30.0)
        self.assertEqual(segment["clip"], before)
        self.assertNotIn("KFTypeScaleX", json.dumps(segment["common_keyframes"]))
        self.assertEqual(report["textFittedCount"], 1)


if __name__ == "__main__":
    unittest.main()
