import copy
import unittest

from align_ocr_translations import align_translations
from build_capcut_project import load_chatgpt_translations


def inputs(sources, rows):
    ocr = {
        "video": {"filename": "sample.mp4", "total_frames": 30},
        "segments": [{"id": f"ocr_{index:03d}", "text": text,
                      "cover_bbox": {"x": 0, "y": 0, "width": 100, "height": 40}}
                     for index, text in enumerate(sources, 1)],
    }
    payload = {
        "type": "openreel-vietnamese-translations-v1",
        "video": {"filename": "sample.mp4", "totalFrames": 30},
        "translations": [
            {"id": f"ocr_{index:03d}", "sourceText": source,
             "translatedText": target, "safetyCategories": [], "safetyAction": "none",
             "confidence": "high"}
            for index, (source, target) in enumerate(rows, 1)
        ],
    }
    return ocr, payload


class AlignmentTests(unittest.TestCase):
    def test_remaps_old_ids_and_keeps_builder_source_validation(self):
        ocr, old = inputs(["一", "二", "三"], [("一", "Mot"), ("三", "Ba"), ("二", "Hai")])
        saved = copy.deepcopy(old)
        result, report = align_translations(ocr, old)
        self.assertEqual([row["translatedText"] for row in result["translations"]],
                         ["Mot", "Hai", "Ba"])
        self.assertEqual(len(report["remapped"]), 2)
        self.assertEqual(old, saved)
        self.assertEqual(set(load_chatgpt_translations(ocr, result, safety_profile="multi-platform")),
                         {"ocr_001", "ocr_002", "ocr_003"})

    def test_formatting_marker_and_missing_source_are_reported(self):
        ocr, old = inputs(["江序\n（反派）", "*我", "米"],
                          [("江序 (反派)", "Giang Tu\n(Phan dien)"), ("我", "Toi")])
        result, report = align_translations(ocr, old)
        self.assertEqual([row["sourceText"] for row in result["translations"]],
                         [item["text"] for item in ocr["segments"]])
        self.assertEqual(result["translations"][1]["translatedText"], "*Toi")
        self.assertEqual(report["fallback"], ["ocr_003"])
        self.assertEqual(result["translations"][2]["confidence"], "low")
        self.assertTrue(result["translations"][2]["needsReview"])
        load_chatgpt_translations(ocr, result, safety_profile="multi-platform")

    def test_repeated_text_prefers_same_id_and_does_not_reuse_rows(self):
        ocr, old = inputs(["我", "我"], [("我", "Toi dau"), ("我", "Toi sau")])
        result, report = align_translations(ocr, old)
        self.assertEqual([row["translatedText"] for row in result["translations"]],
                         ["Toi dau", "Toi sau"])
        self.assertEqual(report["matched"], 2)
        self.assertEqual(report["unused"], [])

    def test_rejects_wrong_video_and_duplicate_ids(self):
        ocr, old = inputs(["我"], [("我", "Toi")])
        old["video"]["totalFrames"] = 31
        with self.assertRaisesRegex(ValueError, "frame count"):
            align_translations(ocr, old)
        old["video"]["totalFrames"] = 30
        old["translations"].append(copy.deepcopy(old["translations"][0]))
        with self.assertRaisesRegex(ValueError, "duplicated"):
            align_translations(ocr, old)


if __name__ == "__main__":
    unittest.main()
