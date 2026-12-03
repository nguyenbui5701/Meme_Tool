import unittest
import json
import copy
from pathlib import Path
from dataclasses import replace
from unittest.mock import Mock

import numpy as np

import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr
from test_ocr_kf6 import detection, replay


class ShortCaptionTailTests(unittest.TestCase):
    def group(self, rows, canonical=True):
        return ocr.group_nearby_multiline_blocks(
            rows, block_vertical_gap_factor=1.35, min_horizontal_overlap=.18,
            frame_width=1440, frame_height=1080, max_block_width_ratio=.72,
            canonical_captions=canonical,
        )

    def test_long_caption_with_three_character_tail_is_one_block(self):
        rows = [detection('\u8c01\u5bb6\u597d\u4eba\u5927\u665a\u4e0a\u7684\u51fa\u6765', 645, 897, 705, 85),
                detection('\u6563\u6b65\u554a', 888, 980, 221, 89)]
        grouped = self.group(rows)
        self.assertEqual(len(grouped), 1)
        self.assertEqual(grouped[0].text, rows[0].text + '\n' + rows[1].text)
        self.assertEqual(len(self.group(rows, canonical=False)), 2)

    def test_separate_label_spacing_or_font_size_does_not_merge(self):
        upper = detection('\u8c01\u5bb6\u597d\u4eba\u5927\u665a\u4e0a\u7684\u51fa\u6765', 645, 897, 705, 85)
        for lower in (detection('\u5f20\u6000\u6c11', 888, 1020, 221, 89),
                      detection('\u5f20\u6000\u6c11', 910, 980, 140, 55),
                      detection('\u6563\u6b65\u554a', 700, 980, 221, 89)):
            with self.subTest(lower=lower.bbox):
                self.assertEqual(len(self.group([upper, lower])), 2)


class BannerAndSymbolTests(unittest.TestCase):
    def group(self, rows, canonical=True):
        return ocr.group_nearby_line_detections(
            rows, line_gap_factor=.8, max_line_gap_height_ratio=.8,
            frame_width=1440, frame_height=1080, max_line_width_ratio=.68,
            canonical_captions=canonical,
        )

    def test_quoted_top_heading_keeps_one_line(self):
        rows = [detection('\u534a\u591c\u627e\u6000\u6c11', 255, 18, 453, 110),
                detection('\u53d9\u53d9\u65e7', 785, 25, 279, 99)]
        self.assertEqual(len(self.group(rows)), 1)
        self.assertEqual(len(self.group(rows, canonical=False)), 2)
        far = replace(rows[1], bbox=ocr.PixelBBox(920, 25, 279, 99))
        self.assertEqual(len(self.group([rows[0], far])), 2)

    def test_symbol_caption_survives_but_creator_handle_is_removed(self):
        caption = detection('\u82cf\u4e1c\u5761\u6211@#\uffe5%\uffe5%', 200, 100, 900, 120)
        handle = detection('@\u6d0b\u8471meme', 1100, 800, 100, 30)
        kwargs = dict(frame=np.zeros((1080, 1440, 3), np.uint8), ocr=Mock(), frame_index=0, shot_index=0)
        self.assertEqual(ocr.exclude_watermark_handles([caption, handle], prefer_complete=True, **kwargs), [caption])
        self.assertEqual(ocr.exclude_watermark_handles([caption, handle], prefer_complete=False, **kwargs), [])
        self.assertFalse(ocr.is_symbol_censored_caption('\u8c22\u8c22@\u6d0b\u8471meme'))


class RepeatedCaptionTests(unittest.TestCase):
    def test_full_run_suppresses_contained_partial_only(self):
        full = detection('\u5bc4\u5bc4', 484, 859, 270, 190)
        part = detection('\u5bc4', 490, 884, 127, 136, confidence=.99)
        separate = detection('\u5bc4', 1050, 859, 127, 136)
        self.assertEqual(ocr.dedupe_detections([part, full, separate], prefer_complete=True), [full, separate])
        self.assertIn(part, ocr.dedupe_detections([part, full, separate], prefer_complete=False))

    def test_new_repeat_count_is_a_content_change_even_above_four(self):
        self.assertTrue(ocr.short_label_content_conflicts('\u6025' * 5, '\u6025' * 6))
        self.assertFalse(ocr.short_label_content_conflicts('\u6025' * 5, '\u6025' * 5))

    def test_overlap_trim_keeps_child_before_and_after_growing_caption(self):
        metadata = ocr.VideoMetadata('test.mp4', 1440, 1080, 30, 30, 1)

        def segment(text, first, last, width):
            result = ocr.new_segment_draft(detection(text, 100, 800, width, 100, frame=first),
                                           segment_index=first + len(text), cover_padding_px=8, metadata=metadata)
            result.last_frame = last
            ocr.replace_segment_observations(result, [
                ocr.BBoxObservation(frame, result.anchor_bbox, .95) for frame in range(first, last + 1)
            ])
            return result

        child = segment('\u6025', 0, 20, 100)
        parent = segment('\u6025\u6025', 5, 15, 210)
        result = ocr.trim_multiline_child_duplicates([child, parent], include_repeated_runs=True)
        self.assertEqual([(s.first_frame, s.last_frame) for s in result if s.text == '\u6025'], [(0, 4), (16, 20)])
        self.assertIn(parent, result)


class RecordedProbeTests(unittest.TestCase):
    def test_full_frame_and_roi_results_preserve_captions(self):
        fixture = json.loads((Path(__file__).parent / 'fixtures/ocr_kf8_probe.json').read_text(encoding='utf-8'))
        expected = {
            74: '\u5199\u8bd7', 78: '\u82cf\u8f7c', 99: '\u8bb0' * 3,
            154: '\u5bc4' * 2, 164: '\u5bc4' * 3, 390: '\u6025' * 4,
            **{frame: '\u534a\u591c\u627e\u6000\u6c11\u53d9\u53d9\u65e7' for frame in (208, 240, 270, 298)},
            **{frame: '\u8c01\u5bb6\u597d\u4eba\u5927\u665a\u4e0a\u7684\u51fa\u6765\n\u6563\u6b65\u554a'
               for frame in (318, 330, 361)},
        }
        for item in fixture['frames']:
            with self.subTest(frame=item['frame']):
                result = replay(item)
                self.assertIn(expected[item['frame']], [d.text for d in result])
                if item['frame'] == 164:
                    self.assertEqual([d.text for d in result if '\u5bc4' in d.text], ['\u5bc4' * 3])
                if item['frame'] == 154:
                    self.assertFalse(any('\nM' in d.text for d in result))


class FreshRotatedLabelTests(unittest.TestCase):
    def setUp(self):
        self.seed = detection('M\u8ecd', 599, 121, 128, 196, confidence=.79, frame=154)
        self.frame = np.zeros((1080, 1440, 3), dtype=np.uint8)
        self.engine = Mock()
        self.raw = [[([[98, 98], [490, 98], [490, 354], [98, 354]], ('\u60e0\u5dde', .997))]]
        self.engine.ocr.return_value = self.raw

    def test_fresh_rotation_recovers_name_without_history_and_maps_polygon(self):
        result = ocr.reread_suspect_rotated_labels([self.seed], ocr=self.engine, frame=self.frame)
        self.assertEqual(result[0].text, '\u60e0\u5dde')
        self.assertEqual(result[0].bbox, self.seed.bbox)
        self.assertEqual(result[0].frame, 154)
        self.assertEqual(result[0].source, 'ocr_recovery')
        self.assertGreater(abs(ocr.row_orientation(result[0])[1]), 1.5)
        self.assertTrue(ocr.is_recoverable_label(result[0], 1440, 1080))
        self.assertEqual(self.engine.ocr.call_count, 1)

    def test_empty_or_low_confidence_reread_never_replaces_original(self):
        for response in ([], [[(self.raw[0][0][0], ('\u60e0\u5dde', .85))]]):
            self.engine.reset_mock()
            self.engine.ocr.return_value = response
            self.assertEqual(ocr.reread_suspect_rotated_labels([self.seed], ocr=self.engine, frame=self.frame), [self.seed])
            self.assertEqual(self.engine.ocr.call_count, 2)

    def test_confident_or_horizontal_labels_do_not_trigger_extra_ocr(self):
        seeds = [replace(self.seed, confidence=.99), detection('\u82cf\u8f7c', 300, 200, 190, 120, confidence=.8)]
        self.assertEqual(ocr.reread_suspect_rotated_labels(seeds, ocr=self.engine, frame=self.frame), seeds)
        self.engine.ocr.assert_not_called()

    def test_attempt_budget_and_unrelated_crop_text(self):
        self.engine.ocr.return_value = []
        seeds = [replace(self.seed, bbox=ocr.PixelBBox(100 + i * 260, 200, 100, 150)) for i in range(4)]
        self.assertEqual(ocr.reread_suspect_rotated_labels(seeds, ocr=self.engine, frame=self.frame), seeds)
        self.assertEqual(self.engine.ocr.call_count, 4)
        self.engine.ocr.return_value = [[([[0, 0], [200, 0], [200, 100], [0, 100]], ('\u60e0\u5dde', .99))]]
        self.assertEqual(ocr.reread_suspect_rotated_labels([self.seed], ocr=self.engine, frame=self.frame), [self.seed])


class SymbolOrientationTests(unittest.TestCase):
    expected = '\u82cf\u4e1c\u5761\u6211@#\uffe5%\uffe5%'

    def test_recorded_classifier_disabled_reads_restore_complete_sentence(self):
        fixture = json.loads((Path(__file__).parent / 'fixtures/ocr_kf8_symbol_probe.json').read_text(encoding='utf-8'))
        frame = np.zeros((1080, 1440, 3), dtype=np.uint8)
        for item in fixture['frames']:
            with self.subTest(frame=item['frame']):
                seed = ocr.Detection(**{**item['seed'], 'bbox': ocr.PixelBBox(**item['seed']['bbox'])})
                read = item['crop_read']
                margin = ocr.round_int(seed.bbox.height * .3)
                left, top = seed.bbox.x - margin, seed.bbox.y - margin
                raw = copy.deepcopy(read['raw'])
                # Rebase recorded crop coordinates to the adaptive crop origin.
                for page in raw:
                    for entry in page:
                        for point in entry[0]:
                            point[0] += 2 * (read['crop'][0] - left)
                            point[1] += 2 * (read['crop'][1] - top)
                engine = Mock()
                engine.ocr.return_value = raw
                result = ocr.reread_symbol_heavy_captions([seed], ocr=engine, frame=frame)
                self.assertEqual(result[0].text, self.expected)
                self.assertEqual(result[0].source, 'ocr_recovery')
                self.assertGreater(ocr.bbox_iou(result[0].bbox, seed.bbox), .7)
                self.assertFalse(engine.ocr.call_args.kwargs['cls'])
                kept = ocr.exclude_watermark_handles(result, ocr=engine, frame=frame,
                    frame_index=item['frame'], shot_index=0, prefer_complete=True)
                self.assertEqual(kept, result)

    def test_regular_caption_and_creator_handle_do_not_trigger_reread(self):
        seeds = [detection(self.expected, 200, 100, 900, 120, confidence=.98),
                 detection('@\u6d0b\u8471meme', 200, 100, 900, 120, confidence=.7),
                 detection('\u6211\u7761\u4e0d\u7740', 200, 100, 900, 120, confidence=.7)]
        engine = Mock()
        self.assertEqual(ocr.reread_symbol_heavy_captions(seeds, ocr=engine,
                          frame=np.zeros((1080, 1440, 3), dtype=np.uint8)), seeds)
        engine.ocr.assert_not_called()

    def test_failed_symbol_read_keeps_original_and_caps_attempts(self):
        seeds = [detection('%\u5927%\u5927#', 100, y, 500, 60, confidence=.7)
                 for y in (100, 300, 500)]
        engine = Mock()
        engine.ocr.return_value = []
        self.assertEqual(ocr.reread_symbol_heavy_captions(seeds, ocr=engine,
                          frame=np.zeros((1080, 1440, 3), dtype=np.uint8)), seeds)
        self.assertEqual(engine.ocr.call_count, 2)


class EdgeProjectionTests(unittest.TestCase):
    metadata = ocr.VideoMetadata('test.mp4', 1440, 1080, 30, 504, 16.8)

    def segment(self, text, observations, shot=0):
        first = observations[0]
        seed = replace(detection(text, *[getattr(first.bbox, k) for k in ('x', 'y', 'width', 'height')],
                                 confidence=first.confidence, frame=first.frame), shot_index=shot)
        segment = ocr.new_segment_draft(seed, segment_index=first.frame, cover_padding_px=8, metadata=self.metadata)
        segment.last_frame = observations[-1].frame
        ocr.replace_segment_observations(segment, observations)
        return segment

    def test_right_edge_name_stops_with_visible_fragment(self):
        full = self.segment('\u5f20\u6000\u6c11', [
            ocr.BBoxObservation(f, ocr.PixelBBox(980 + (f - 208) * 22, 560, 309, 140), .99)
            for f in range(208, 225)
        ])
        fragment = self.segment('\u5f20', [
            ocr.BBoxObservation(f, ocr.PixelBBox(1334, 574, 105, 153), .97)
            for f in range(225, 304)
        ])
        projected = ocr.project_fragment_onto_canonical_track(full, fragment, metadata=self.metadata)
        tail = [o for o in projected if o.frame >= 240]
        self.assertTrue(all(abs(o.bbox.x - 1334) <= 1 for o in tail))
        self.assertTrue(all(o.bbox.width == 309 for o in tail))
        self.assertEqual(projected[-1].frame, 303)
        full.last_frame = fragment.last_frame
        ocr.replace_segment_observations(full, projected)
        ocr.finalize_motion_tracking([full], metadata=self.metadata, cover_padding_px=8)
        self.assertEqual(full.tracking, 'keyframed')
        self.assertLess(abs(full.bbox_keyframes[-1].motion_cover_bbox.x - 1326), 3)
        self.assertEqual(full.bbox_keyframes[-1].frame, 303)

    def test_left_edge_stop_and_overlap(self):
        full = self.segment('\u5f20\u6000\u6c11', [
            ocr.BBoxObservation(f, ocr.PixelBBox(300 - f * 20, 560, 309, 140), .99)
            for f in range(21)
        ])
        fragment = self.segment('\u6c11', [
            ocr.BBoxObservation(f, ocr.PixelBBox(0, 560, 209, 140), .97)
            for f in range(20, 81)
        ])
        projected = ocr.project_fragment_onto_canonical_track(full, fragment, metadata=self.metadata)
        self.assertTrue(all(o.bbox.x == -100 for o in projected if o.frame > 20))

    def test_reuse_only_short_label_requires_independent_nearby_evidence(self):
        def label(start, end, x=600, text='\u82cf\u8f7c', direct=True, shot=0):
            return self.segment(text, [ocr.BBoxObservation(
                f, ocr.PixelBBox(x, 213, 194, 122), .99,
                source='ocr' if direct and f == start else 'reuse',
            ) for f in range(start, end + 1)], shot=shot)
        a, b = label(74, 81), label(82, 89, shot=1)
        kwargs = dict(metadata=self.metadata, sample_step_frames=1, single_char_min_evidence_ratio=.45,
                      keep_low_evidence_single_char=False, short_label_min_duration_frames=12,
                      short_label_min_evidence_ratio=.6, corroborate_short_labels=True)
        self.assertEqual(ocr.filter_keyframe_artifacts([a, b], **kwargs), [a, b])
        self.assertEqual(ocr.filter_keyframe_artifacts([a, b], **{**kwargs, 'corroborate_short_labels': False}), [])
        for other in (label(82, 89, x=1000), label(82, 89, direct=False), label(85, 92),
                      label(82, 89, text='\u5199\u8bd7')):
            self.assertFalse(ocr.short_label_has_nearby_evidence(a, [a, other]))


if __name__ == '__main__':
    unittest.main()
