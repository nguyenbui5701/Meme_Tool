"""Replay recorded Paddle detections without loading Paddle or using a GPU."""
import inspect
import json
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


PROBE = json.loads((Path(__file__).parent / "fixtures/ocr_kf6_probe.json").read_text(encoding="utf-8"))


def detection(text, x, y, w, h, confidence=0.95, frame=0):
    return ocr.Detection(text, ocr.PixelBBox(x, y, w, h), confidence, frame, 0)


def replay(item, canonical=True):
    raw = [ocr.Detection(**{**d, "bbox": ocr.PixelBBox(**d["bbox"])}) for d in item["detections"]]
    frame = np.full((item["height"], item["width"], 3), 128, dtype=np.uint8)
    if item["height"] == 1440:
        frame[:315] = 0
        frame[1125:] = 0
    kwargs = {name: PROBE["settings"][name]
              for name in inspect.signature(ocr.run_ocr_on_frame).parameters if name in PROBE["settings"]}
    kwargs.update(ocr=Mock(), frame=frame, frame_index=item["frame"], shot_index=0,
                  width=item["width"], height=item["height"], canonical_captions=canonical,
                  rotated_label_recovery=False)
    with patch.object(ocr, "normalize_ocr_results", return_value=raw), \
            patch.object(ocr, "run_small_text_roi_pass", return_value=[]), \
            patch.object(ocr, "region_contrast", return_value=100):
        return ocr.run_ocr_on_frame(**kwargs)


def probe(video, frame):
    return next(item for item in PROBE["frames"] if item["video"] == f"vd{video}_test_v5.mp4" and item["frame"] == frame)


class ProbeRegressionTests(unittest.TestCase):
    def test_static_postprocessing_is_unchanged_for_all_23_frames(self):
        for item in PROBE["frames"]:
            with self.subTest(video=item["video"], frame=item["frame"]):
                result = replay(item, canonical=False)
                self.assertEqual([d.text for d in result], [d["text"] for d in item["old_final"]])

    def test_complete_caption_wins_over_confident_crop(self):
        for video, frame, expected in [
            (3, 0, "\u542c\u8bf4\u4f60\u5f53\u5e74\u80cc\u53db\u8fc7\n\u5988\u5988\u4e00\u6b21"),
            (1, 252, "\u52a0\u6211\u4e00\u4e2a\u5427\n\u54b1\u4eec\u4ec1\u597d\u597d\u8fc7\u65e5\u5b50"),
            (1, 280, "\u52a0\u6211\u4e00\u4e2a\u5427\n\u54b1\u4eec\u4ec1\u597d\u597d\u8fc7\u65e5\u5b50"),
        ]:
            with self.subTest(video=video, frame=frame):
                self.assertIn(expected, [d.text for d in replay(probe(video, frame))])

    def test_partial_same_row_caption_is_not_lost(self):
        result = replay(probe(1, 120))
        self.assertIn("\u89c1\u89c1\uff0c\u6211\u559c\u6b22\u4f60", [d.text for d in result])

    def test_three_rows_are_one_caption(self):
        for frame in (60, 90):
            text = "\u6211\u67e5\u67e5\u5979\u5728\u54ea\n\u505a\u4e2a\u4eb2\u5b50\u9274\u5b9a\n\u518d\u9a82\u6211\u4e5f\u4e0d\u8fdf\u554a"
            result = replay(probe(3, frame))
            self.assertIn(text, [d.text for d in result])

    def test_readable_names_and_roles_survive_ui_filter(self):
        for frame, expected in [(0, "\uff08\u9f50\u5983\uff09"), (202, "*\u6211"),
                                (267, "\u5b9c\u4fee"), (348, "\uff08\u534e\u5983\uff09"), (400, "\u5b9c\u4fee")]:
            with self.subTest(frame=frame):
                self.assertTrue(any(expected in d.text.splitlines() for d in replay(probe(2, frame))))

    def test_name_role_is_one_box(self):
        result = replay(probe(1, 118))
        self.assertIn("\u987e\u660e\u89c1\n\uff08\u7537\u4e3b\uff09", [d.text for d in result])

    def test_internal_missing_character_and_embedded_glyph(self):
        result = replay(probe(3, 0))
        self.assertIn("\u5c0f\u513f\u5b50", [d.text for d in result])
        self.assertNotIn("\u5c0f\u5b50", [d.text for d in result])
        self.assertNotIn("\u529b", [d.text for d in replay(probe(1, 252))])


class CanonicalCaptionTests(unittest.TestCase):
    def segment(self, text, first, last, y=800, height=100):
        meta = ocr.VideoMetadata("test.mp4", 1080, 1440, 30, 100, 100 / 30)
        segment = ocr.new_segment_draft(detection(text, 300, y, 180, height, frame=first),
                                        segment_index=first + 1, cover_padding_px=8, metadata=meta)
        segment.last_frame = last
        observations = [ocr.BBoxObservation(f, segment.anchor_bbox, 0.95) for f in range(first, last + 1)]
        ocr.replace_segment_observations(segment, observations)
        return segment, meta

    def group(self, items):
        return ocr.group_nearby_multiline_blocks(
            items, frame_width=1080, frame_height=1440,
            block_vertical_gap_factor=1.35, min_horizontal_overlap=0.18,
            max_block_width_ratio=0.72, canonical_captions=True,
        )

    def test_four_rows_and_separate_lanes(self):
        rows = [detection("\u6211\u4eec\u53bb\u770b\u770b", x, 400 + i * 55, 220, 50)
                for x in (100, 650) for i in range(4)]
        grouped = self.group(rows)
        self.assertEqual(len(grouped), 2)
        self.assertTrue(all(d.text.count("\n") == 3 for d in grouped))

    def test_two_actors_keep_separate_name_role_blocks(self):
        rows = [detection("\u6c5f\u5e8f", x, 900, 110, 50) for x in (100, 400)]
        rows += [detection("(\u53cd\u6d3e)", x - 15, 954, 140, 50) for x in (100, 400)]
        self.assertEqual(len(self.group(rows)), 2)
        self.assertTrue(all(d.text.count("\n") == 1 for d in self.group(rows)))

    def test_wide_composite_does_not_dominate_independent_label(self):
        a = detection("\u5f20\u4e09\u674e\u56db", 50, 400, 600, 40)
        b = detection("\u5f20\u4e09", 50, 400, 80, 40)
        self.assertFalse(ocr.complete_detection_dominates(a, b))

    def test_tiny_ui_and_watermark_not_protected(self):
        items = [detection("\u70b9\u8d5e", 1020, 800, 40, 14),
                 detection("@\u6d0b\u8471meme", 400, 900, 120, 35)]
        for item in items:
            self.assertFalse(ocr.is_readable_story_label(item, ocr.PixelBBox(0, 315, 1080, 810)))
        self.assertEqual(ocr.suppress_contextual_tiny_ui_detections(
            items[:1], frame_width=1080, frame_height=1440, max_height_ratio=0.07,
            active_rect=ocr.PixelBBox(0, 315, 1080, 810)), [])

    def test_short_role_and_number_changes_do_not_vote_together(self):
        for a, b in [("(\u7537\u4e3b)", "(\u5973\u4e3b)"),
                     ("\u5f20\u4e09", "\u674e\u4e09"), ("\u7b2c1\u6b21", "\u7b2c2\u6b21")]:
            self.assertTrue(ocr.short_label_content_conflicts(a, b))
        self.assertFalse(ocr.short_label_content_conflicts("(\u7537\u4e3b)", "\uff08\u7537\u4e3b\uff09"))

    def test_canonical_merge_splits_role_changes(self):
        meta = ocr.VideoMetadata("test.mp4", 1080, 1440, 30, 20, 20 / 30)
        items = [detection("(\u7537\u4e3b)" if i < 5 else "(\u5973\u4e3b)", 400, 900, 140, 55, frame=i) for i in range(10)]
        result = ocr.merge_detections(items, metadata=meta, tracking_mode="keyframes", canonical_captions=True,
                                     sample_step_frames=1, max_gap_frames=2, text_similarity_threshold=0.5,
                                     iou_threshold=0.2, exposure_threshold=0.2, slow_motion_split_px=10,
                                     slow_motion_min_detections=3, slow_motion_window=5, cover_padding_px=8)
        ocr.apply_temporal_text_voting(result, metadata=meta, max_gap_frames=5,
                                      cover_padding_px=8, protect_short_labels=True)
        self.assertEqual([(s.text, s.first_frame, s.last_frame) for s in result],
                         [("(\u7537\u4e3b)", 0, 4), ("(\u5973\u4e3b)", 5, 9)])

    def test_refresh_does_not_reuse_suspect_first_read_for_whole_caption(self):
        items = [detection("\u542c\u8bf4", 200, 400, 100, 50)]
        self.assertEqual(ocr.ocr_refresh_interval(items, uncertain=True, first_read=False), 3)
        self.assertEqual(ocr.ocr_refresh_interval(items, uncertain=False, first_read=True), 3)
        self.assertEqual(ocr.ocr_refresh_interval(items, uncertain=False, first_read=False), 30)

    def test_role_disappearance_does_not_expand_later_name(self):
        parent, meta = self.segment("\u4e54\u5e0c\n(\u5973\u4e3b)", 0, 9)
        name, _ = self.segment("\u4e54\u5e0c", 10, 19, height=50)
        segments = [parent, name]
        ocr.stabilize_contained_text_fragments(segments, metadata=meta, cover_padding_px=8,
                                             max_gap_frames=4, preserve_membership=True)
        ocr.apply_temporal_text_voting(segments, metadata=meta, cover_padding_px=8,
                                      max_gap_frames=90, protect_short_labels=True)
        segments = ocr.coalesce_canonical_caption_layouts(segments, metadata=meta, cover_padding_px=8,
                                                         preserve_membership=True)
        segments = ocr.resolve_temporal_segment_conflicts(segments, max_gap_frames=4, preserve_membership=True)
        self.assertEqual([(s.text, s.first_frame, s.last_frame) for s in segments],
                         [("\u4e54\u5e0c\n(\u5973\u4e3b)", 0, 9), ("\u4e54\u5e0c", 10, 19)])

    def test_duplicate_child_retains_both_nonoverlapping_ends(self):
        parent, _ = self.segment("\u4e54\u5e0c\n(\u5973\u4e3b)", 5, 14)
        child, _ = self.segment("\u4e54\u5e0c", 0, 19, height=50)
        segments = ocr.suppress_duplicate_segments([parent, child], preserve_membership=True)
        result = ocr.trim_multiline_child_duplicates(segments)
        self.assertEqual([(s.first_frame, s.last_frame) for s in result], [(0, 4), (5, 14), (15, 19)])
        self.assertEqual((parent.first_frame, parent.last_frame), (5, 14))
        self.assertEqual((child.first_frame, child.last_frame), (0, 19))
        for segment in result:
            self.assertTrue(all(segment.first_frame <= o.frame <= segment.last_frame for o in segment.observations))

    def test_same_text_child_on_another_actor_is_not_removed(self):
        parent, _ = self.segment("\u4e54\u5e0c\n(\u5973\u4e3b)", 0, 19)
        child, _ = self.segment("\u4e54\u5e0c", 0, 19, height=50)
        child.observations = [replace(o, bbox=replace(o.bbox, x=650)) for o in child.observations]
        self.assertEqual(len(ocr.trim_multiline_child_duplicates([parent, child])), 2)

    def test_multiline_box_not_replaced_by_confident_child_detection(self):
        parent = detection("\u4e54\u5e0c\n(\u5973\u4e3b)", 300, 800, 180, 100, confidence=0.94)
        child = detection("\u4e54\u5e0c", 315, 800, 150, 50, confidence=0.99)
        self.assertEqual(ocr.dedupe_detections([parent, child], prefer_complete=True), [parent])

    def test_reuse_does_not_outvote_repeated_direct_reads(self):
        bad, _ = self.segment("\u6211\u4eec\u660e\u5929\u53bb\u5317\u4eac", 0, 19)
        good, _ = self.segment("\u6211\u4eec\u660e\u5929\u53bb\u5357\u4eac", 20, 25)
        bad.observations = [replace(o, source="reuse" if i else "ocr") for i, o in enumerate(bad.observations)]
        self.assertEqual(ocr.choose_temporal_vote_text([bad, good], protect_short_labels=True), good.text)

    def test_black_bars_do_not_dilute_a_cut(self):
        a = np.zeros((54, 96), dtype=np.uint8)
        b = a.copy()
        a[14:40] = 50
        b[14:40] = 110
        self.assertFalse(np.mean(abs(b.astype(float) - a)) >= 38)
        self.assertTrue(ocr.active_scene_changed(a, b, threshold=38))
        self.assertFalse(ocr.active_scene_changed(a, a + 1, threshold=38))

    def test_local_caption_change_does_not_cut_whole_shot(self):
        a = np.full((54, 96), 80, dtype=np.uint8)
        b = a.copy()
        b[20:25, 30:65] = 220
        self.assertFalse(ocr.active_scene_changed(a, b, threshold=38, baseline=0.1))


class CollectorIntegrationTests(unittest.TestCase):
    def collect(self, smooth):
        metadata = ocr.VideoMetadata("mock.mp4", 96, 54, 30, 65, 65 / 30)
        cap = Mock()
        cap.read.return_value = (True, np.full((54, 96, 3), 128, dtype=np.uint8))
        calls = []

        def read_frame(**kwargs):
            calls.append(kwargs["frame_index"])
            self.assertEqual(kwargs["canonical_captions"], smooth)
            kwargs["diagnostics"]["uncertain"] = False
            return [detection("\u540c\u4e00\u53e5\u8bdd", 20, 20, 50, 15, frame=kwargs["frame_index"])]

        kwargs = {name: PROBE["settings"][name] for name in inspect.signature(ocr.collect_video_detections).parameters
                  if name in PROBE["settings"]}
        kwargs.update(video_path=Path("mock.mp4"), metadata=metadata, ocr=Mock(), start_frame=0,
                      end_frame=65, edge_change_veto=smooth)
        with patch.object(ocr.cv2, "VideoCapture", return_value=cap), patch.object(ocr, "run_ocr_on_frame", side_effect=read_frame):
            detections, cuts = ocr.collect_video_detections(**kwargs)
        self.assertEqual(len(detections), 65)
        self.assertEqual(cuts, [])
        cap.release.assert_called_once()
        return calls

    def test_smooth_rechecks_but_still_reuses_most_frames(self):
        self.assertEqual(self.collect(True), [0, 3, 33, 63])

    def test_static_reuse_schedule_is_unchanged(self):
        self.assertEqual(self.collect(False), [0])


if __name__ == "__main__":
    unittest.main()
