import json
import math
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr
from test_ocr_kf6 import detection, replay


FIXTURE = json.loads((Path(__file__).parent / "fixtures/ocr_kf7_probe.json").read_text(encoding="utf-8"))


def tilted(text, center, angle, w=150, h=40):
    t = math.radians(angle)
    rotation = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    points = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) @ rotation.T + center
    low, high = np.floor(points.min(axis=0)), np.ceil(points.max(axis=0))
    return ocr.Detection(text, ocr.PixelBBox(int(low[0]), int(low[1]), int(high[0] - low[0]), int(high[1] - low[1])),
                         0.96, 0, 0, polygon=tuple(map(tuple, points)))


class TiltedRowTests(unittest.TestCase):
    def test_recorded_tilted_name_role_remains_one_box(self):
        for f in FIXTURE['frames']:
            if f['video'].startswith('vd1') and f['frame'] in (185, 191, 192, 196):
                with self.subTest(frame=f['frame']):
                    rows = [d.text for d in replay(f)]
                    self.assertIn('\u987e\u660e\u89c1\n\uff08\u7537\u4e3b\uff09', rows)
                    self.assertNotIn('\u987e\u660e\u89c1', rows)
                    self.assertNotIn('\uff08\u7537\u4e3b\uff09', rows)

    def test_recorded_role_with_misread_bracket_survives(self):
        for f in FIXTURE['frames']:
            if f['video'].startswith('vd2'):
                with self.subTest(frame=f['frame']):
                    self.assertIn('\u674e\u4fa7\u798f\u664b\n\uff08\u9f50\u5983\uff09', [d.text for d in replay(f)])

    def test_tilted_name_role_uses_local_axes(self):
        for angle in (-25, -12, 12, 25):
            t = math.radians(angle)
            a = tilted('\u987e\u660e\u89c1', (500, 900), angle)
            b = tilted('(\u7537\u4e3b)', np.array([500, 900]) + np.array([-math.sin(t), math.cos(t)]) * 48, angle)
            self.assertTrue(ocr.oriented_multiline_continuation(a, b, frame_height=1440))
            shifted = replace(b, polygon=tuple((x + 250, y) for x, y in b.polygon))
            self.assertFalse(ocr.oriented_multiline_continuation(a, shifted, frame_height=1440))

    def test_different_orientation_does_not_merge(self):
        a = tilted('\u987e\u660e\u89c1', (500, 900), -20)
        b = tilted('(\u7537\u4e3b)', (500, 950), 20)
        self.assertFalse(ocr.oriented_multiline_continuation(a, b, frame_height=1440))

    def test_polygon_scales_and_offsets_without_changing_bbox_contract(self):
        raw = [[([[20, 30], [100, 40], [96, 80], [16, 70]], ('\u6211', 0.98))]]
        d = ocr.normalize_ocr_results(raw, frame_index=4, shot_index=2, width=1080, height=1440,
                                      coordinate_scale=2, offset_x=100, offset_y=200)[0]
        self.assertEqual(d.polygon[0], (110, 215))
        self.assertEqual(d.bbox, ocr.PixelBBox(108, 215, 42, 25))

    def test_bracket_correction_requires_name_context(self):
        role = detection('\u300a\u9f50\u5983\uff09', 186, 968, 114, 47, confidence=0.84)
        self.assertEqual(ocr.normalize_contextual_role_brackets([role]), [role])
        name = detection('\u674e\u4fa7\u798f\u664b', 167, 926, 160, 49, confidence=0.97)
        self.assertEqual(ocr.normalize_contextual_role_brackets([name, role])[1].text, '\uff08\u9f50\u5983\uff09')
        title = replace(role, text='\u300a\u9f50\u5983\u300b')
        self.assertEqual(ocr.normalize_contextual_role_brackets([name, title])[1], title)


class RotatedRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.previous = detection('*\u6211', 180, 185, 40, 30, confidence=0.96, frame=10)
        self.frame = np.full((400, 400, 3), 128, dtype=np.uint8)
        self.engine = Mock()
        self.engine.ocr.return_value = [[([[120, 130], [200, 130], [200, 190], [120, 190]], ('\u6211', 0.96))]]

    def recover(self, **kwargs):
        defaults = dict(ocr=self.engine, frame=self.frame, detections=[], history=[self.previous], frame_index=11, shot_index=0)
        defaults.update(kwargs)
        return ocr.recover_rotated_labels(**defaults)

    def test_fresh_crop_ocr_is_mapped_back_to_source(self):
        result = self.recover()
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].bbox, self.previous.bbox)
        self.assertEqual(result[0].frame, 11)
        self.assertEqual(result[0].source, 'ocr_recovery')
        self.assertEqual(result[0].text, '*\u6211')
        self.assertEqual(self.engine.ocr.call_count, 1)

    def test_unrecognized_or_disappeared_text_is_not_extrapolated(self):
        self.engine.ocr.return_value = []
        self.assertEqual(self.recover(), [])
        self.assertLessEqual(self.engine.ocr.call_count, 6)

    def test_upside_down_glyph_gets_explicit_opposite_polarity_retry(self):
        raw = self.engine.ocr.return_value
        self.engine.ocr.side_effect = [[], raw]
        result = self.recover()
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].text, '*\u6211')
        self.assertEqual(result[0].bbox, self.previous.bbox)
        self.assertEqual(self.engine.ocr.call_count, 2)

    def test_marker_loss_does_not_duplicate_a_fast_moving_label(self):
        # Recorded trajectory around V1 f320: older bboxes are far behind.
        history = [detection('*\u6211', x, y, w, h, frame=f) for f, x, y, w, h in (
            (314, 732, 976, 92, 73), (315, 689, 976, 137, 79),
            (316, 657, 947, 99, 88), (317, 640, 902, 97, 96),
            (318, 616, 825, 115, 119), (319, 650, 784, 79, 82),
        )]
        current = detection('\u6211', 686, 721, 72, 75, frame=320)
        stable = ocr.stabilize_label_markers([current], history, 320, 0)
        self.assertEqual(stable[0].text, '*\u6211')
        self.assertEqual(stable[0].bbox, current.bbox)
        self.assertEqual(current.text, '\u6211')
        self.assertEqual(len(ocr.recent_label_instances(history, 320, 0)), 1)
        result = self.recover(history=history, detections=stable, frame_index=320,
                              frame=np.zeros((1440, 1080, 3), dtype=np.uint8))
        self.assertEqual(result, [])
        self.engine.ocr.assert_not_called()

    def test_marker_reconciliation_keeps_independent_instances_and_meaning(self):
        old = self.previous
        far = replace(old, bbox=ocr.PixelBBox(800, 185, 40, 30))
        self.assertEqual(len(ocr.recent_label_instances([old, far], 11, 0)), 2)
        current = replace(old, text='2\u6211', frame=11)
        self.assertEqual(ocr.stabilize_label_markers([current], [old], 11, 0), [current])
        plain = replace(current, text='\u6211')
        self.assertEqual(ocr.stabilize_label_markers([plain], [old], 11, 1), [plain])
        self.assertEqual(ocr.stabilize_label_markers([plain], [old], 14, 0), [plain])

    def test_recovery_cannot_drop_a_number_to_match_another_label(self):
        self.assertEqual(self.recover(history=[replace(self.previous, text='2\u6211')]), [])

    def test_verified_recovery_beats_a_lagging_background_template(self):
        raw = ocr.BBoxObservation(323, ocr.PixelBBox(878, 575, 99, 92), 0.981, 'ocr_recovery')
        kwargs = dict(frame_index=323, raw=raw,
                      matched_bbox=ocr.PixelBBox(734, 644, 99, 92), match_score=0.99,
                      previous_bbox=ocr.PixelBBox(723, 627, 120, 126), velocity=np.zeros(2),
                      metadata=ocr.VideoMetadata('probe.mp4', 1080, 1440, 30, 391, 391 / 30),
                      match_threshold=0.6)
        self.assertEqual(ocr.select_tracked_observation(**kwargs), raw)
        # The priority is limited to smooth tracking; legacy selection is intact.
        self.assertEqual(ocr.select_tracked_observation(**kwargs, prefer_direct_ocr=False).source, 'tracker')

    def test_recorded_recovery_path_spans_one_missing_read_without_new_layer(self):
        samples = (
            (314, 732, 976, 92, 73, 'ocr'), (315, 689, 976, 137, 79, 'ocr'),
            (316, 657, 947, 99, 88, 'ocr'), (317, 640, 902, 97, 96, 'ocr_recovery'),
            (318, 616, 825, 115, 119, 'ocr_recovery'), (319, 650, 784, 79, 82, 'ocr_recovery'),
            (320, 686, 721, 72, 75, 'ocr'), (321, 723, 627, 120, 126, 'ocr_recovery'),
            (323, 878, 575, 99, 92, 'ocr_recovery'), (324, 961, 571, 118, 94, 'ocr_recovery'),
        )
        detections = [replace(detection('*\u6211', x, y, w, h, frame=f), source=source)
                      for f, x, y, w, h, source in samples]
        metadata = ocr.VideoMetadata('probe.mp4', 1080, 1440, 30, 391, 391 / 30)
        segments = ocr.merge_detections(
            detections, metadata=metadata, tracking_mode='keyframes', canonical_captions=True,
            sample_step_frames=1, max_gap_frames=4, text_similarity_threshold=0.8,
            iou_threshold=0.12, exposure_threshold=0.3, slow_motion_split_px=10,
            slow_motion_min_detections=5, slow_motion_window=5, cover_padding_px=8,
        )
        segments = ocr.coalesce_motion_track_segments(
            segments, metadata=metadata, sample_step_frames=1, max_gap_frames=4, cover_padding_px=8,
        )
        ocr.finalize_motion_tracking(segments, metadata=metadata, cover_padding_px=8, motion_profile='smooth')
        self.assertEqual(len(segments), 1)
        segment = segments[0]
        self.assertEqual((segment.first_frame, segment.last_frame), (314, 324))
        self.assertEqual(segment.tracking, 'keyframed')
        self.assertEqual(segment.bbox_keyframes[-1].frame, 324)
        self.assertGreater(ocr.keyframe_motion_center(segment.bbox_keyframes[-1])[0], 1000)

    def test_wrong_content_not_substituted(self):
        self.engine.ocr.return_value = [[([[120, 130], [200, 130], [200, 190], [120, 190]], ('\u4f60', 0.99))]]
        self.assertEqual(self.recover(), [])

    def test_stale_history_and_scene_cut_do_not_trigger_recovery(self):
        self.assertEqual(self.recover(frame_index=14), [])
        self.assertEqual(self.recover(shot_index=1), [])
        self.engine.ocr.assert_not_called()

    def test_existing_detection_is_not_replaced(self):
        current = replace(self.previous, frame=11)
        self.assertEqual(self.recover(detections=[current]), [])
        self.engine.ocr.assert_not_called()

    def test_inverse_rotation_preserves_source_points(self):
        for angle in (-45, 20, 90, 180):
            crop = np.zeros((80, 120, 3), dtype=np.uint8)
            _, inverse = ocr.rotate_ocr_crop(crop, angle)
            forward = cv2.invertAffineTransform(inverse)
            points = np.array([[30, 20, 1], [70, 50, 1]], dtype=float)
            transformed = points @ forward.T
            restored = np.column_stack([transformed, np.ones(2)]) @ inverse.T
            np.testing.assert_allclose(restored, points[:, :2], atol=1e-6)


if __name__ == '__main__':
    unittest.main()
