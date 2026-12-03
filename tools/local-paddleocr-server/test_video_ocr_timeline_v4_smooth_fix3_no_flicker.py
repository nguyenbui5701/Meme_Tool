import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from video_ocr_timeline_v4_smooth_fix3_no_flicker import (
    BBoxKeyframe,
    BBoxObservation,
    Detection,
    PixelBBox,
    SegmentDraft,
    VideoMetadata,
    absorb_overlapping_motion_fragments,
    build_openreel_complete_ai_payload,
    build_ocr_timeline_payload,
    bridge_verified_stationary_dropouts,
    coalesce_canonical_caption_layouts,
    coalesce_continuous_static_overlays_across_shots,
    coalesce_edge_clipped_motion_fragments,
    coalesce_motion_track_segments,
    coalesce_persistent_static_overlays,
    coalesce_stationary_overlay_segments,
    build_inpaint_bbox_mask,
    export_inpaint_assets_zip,
    exclude_watermark_handles,
    edge_regions_changed,
    filter_keyframe_artifacts,
    finalize_motion_tracking,
    group_nearby_line_detections,
    group_nearby_multiline_blocks,
    merge_detections,
    is_watermark_handle,
    keyframe_path_error,
    raw_observations_show_motion,
    select_tracked_observation,
    segment_cover_bbox_at_frame,
    serialize_ocr_timeline_segment,
    simplify_bbox_keyframes,
    stabilize_transition_observation_prefixes,
    suppress_contextual_tiny_ui_detections,
    text_regions_changed,
)


def detection(text: str, x: int, y: int, width: int, height: int) -> Detection:
    return Detection(
        text=text,
        bbox=PixelBBox(x, y, width, height),
        confidence=0.95,
        frame=0,
        shot_index=0,
    )


class WatermarkAndCaptionTests(unittest.TestCase):
    def test_handle_variants_are_excluded_without_blocking_normal_mixed_text(self) -> None:
        for text in ("@\u6d0b\u8471meme", "\uff20\u6d0b\u8471", "a\u6d0b\u8471mg", "*\u51fa\u8840@\u6d0b\u8471", "\u6d0b\u8471mene", "\u8471meme\u5e74"):
            with self.subTest(text=text):
                self.assertTrue(is_watermark_handle(text))
        for text in ("\u6211", "\u66f4\u75db\u4e86", "\u6211\u7528iPhone", "\u7b2c2\u6b21", "Hello"):
            with self.subTest(text=text):
                self.assertFalse(is_watermark_handle(text))

    def test_faint_handle_does_not_become_a_segment_or_trigger_extra_ocr(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.putText(frame, "@meme", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 50, 50), 1)
        handle = detection("@\u6d0b\u8471meme", 10, 120, 160, 40)
        caption = detection("\u66f4\u75db\u4e86", 100, 40, 100, 30)
        engine = Mock()

        result = exclude_watermark_handles(
            [handle, caption], frame=frame, ocr=engine, frame_index=0, shot_index=0,
        )

        self.assertEqual(result, [caption])
        engine.ocr.assert_not_called()

    def test_caption_overlapping_handle_is_recovered_in_source_coordinates(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.putText(frame, "AB", (105, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        handle = detection("*\u51fa\u8840@\u6d0b\u8471", 100, 80, 150, 40)
        engine = Mock()
        engine.ocr.return_value = [[(
            [[10, 10], [55, 10], [55, 40], [10, 40]], ("*\u51fa\u8840", 0.97),
        )]]

        result = exclude_watermark_handles(
            [handle], frame=frame, ocr=engine, frame_index=403, shot_index=2,
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].text, "*\u51fa\u8840")
        self.assertEqual(result[0].bbox, PixelBBox(102, 82, 45, 30))
        self.assertEqual((result[0].frame, result[0].shot_index), (403, 2))
        engine.ocr.assert_called_once()

    def test_centered_dialogue_and_second_line_survive_nearby_small_labels(self) -> None:
        caption = detection("\u66f4\u75db\u4e86", 632, 415, 169, 62)
        second_line = detection("\u90e8\u843d\u770b\u770b\u5427", 855, 442, 290, 51)
        labels = [detection("@\u6d0b\u8471", 665, 510, 180, 50),
                  detection("\u51fa\u8840", 470, 580, 109, 58)]

        result = suppress_contextual_tiny_ui_detections(
            [caption, second_line, *labels], frame_width=1440, frame_height=1080,
            max_height_ratio=0.07,
        )

        self.assertIn(caption, result)
        self.assertIn(second_line, result)

    def test_tiny_edge_ui_is_still_filtered(self) -> None:
        tiny = detection("\u70b9\u8d5e", 1370, 430, 40, 14)
        result = suppress_contextual_tiny_ui_detections(
            [tiny], frame_width=1440, frame_height=1080, max_height_ratio=0.07,
        )
        self.assertEqual(result, [])


class InpaintAssetExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.metadata = VideoMetadata(
            filename="source.avi",
            width=64,
            height=48,
            fps=30.0,
            frame_count=3,
            duration_seconds=0.1,
        )
        self.segment = SegmentDraft(
            id="ocr_001",
            text="text",
            shot_index=0,
            first_frame=1,
            last_frame=1,
            anchor_bbox=PixelBBox(20, 15, 12, 8),
            cover_bbox=PixelBBox(18, 13, 16, 12),
            confidence_sum=0.9,
            detection_count=1,
        )

    def test_mask_is_black_without_text_and_white_for_padded_bbox(self) -> None:
        empty, empty_ids = build_inpaint_bbox_mask(
            metadata=self.metadata,
            segments=[self.segment],
            frame=0,
            extra_padding_px=2,
        )
        active, active_ids = build_inpaint_bbox_mask(
            metadata=self.metadata,
            segments=[self.segment],
            frame=1,
            extra_padding_px=2,
        )

        self.assertFalse(np.any(empty))
        self.assertEqual(empty_ids, [])
        self.assertEqual(active_ids, ["ocr_001"])
        self.assertEqual(int(active[11, 16]), 255)
        self.assertEqual(int(active[24, 35]), 255)
        self.assertEqual(int(active[0, 0]), 0)

    def test_motion_bbox_is_interpolated_per_frame(self) -> None:
        self.segment.first_frame = 0
        self.segment.last_frame = 2
        self.segment.bbox_keyframes = [
            BBoxKeyframe(
                frame=0,
                text_bbox=PixelBBox(0, 10, 10, 8),
                cover_bbox=PixelBBox(0, 8, 14, 12),
                confidence=0.9,
                motion_cover_bbox=PixelBBox(-4, 8, 18, 12),
            ),
            BBoxKeyframe(
                frame=2,
                text_bbox=PixelBBox(20, 10, 10, 8),
                cover_bbox=PixelBBox(18, 8, 14, 12),
                confidence=0.9,
                motion_cover_bbox=PixelBBox(16, 8, 18, 12),
            ),
        ]

        self.assertEqual(
            segment_cover_bbox_at_frame(self.segment, 1),
            PixelBBox(6, 8, 18, 12),
        )

    def test_fully_offscreen_bbox_does_not_leave_an_edge_mask(self) -> None:
        self.segment.first_frame = 0
        self.segment.last_frame = 0
        self.segment.cover_bbox = PixelBBox(-30, 10, 10, 8)

        mask, active_ids = build_inpaint_bbox_mask(
            metadata=self.metadata,
            segments=[self.segment],
            frame=0,
            extra_padding_px=2,
        )

        self.assertFalse(np.any(mask))
        self.assertEqual(active_ids, [])

    def test_zip_contains_relative_frames_masks_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video_path = root / "source.avi"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                30.0,
                (64, 48),
            )
            if not writer.isOpened():
                self.skipTest("OpenCV MJPG writer is unavailable")
            for value in (20, 80, 140):
                writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
            writer.release()
            zip_path = root / "assets.zip"

            export_inpaint_assets_zip(
                video_path=video_path,
                output_path=zip_path,
                metadata=self.metadata,
                segments=[self.segment],
                start_frame=0,
                end_frame=3,
                frame_format="jpg",
                jpeg_quality=95,
                extra_padding_px=2,
                progress_every_frames=100,
            )

            with zipfile.ZipFile(zip_path, "r") as archive:
                names = set(archive.namelist())
                manifest = json.loads(archive.read("manifest.json"))
                mask_0 = cv2.imdecode(
                    np.frombuffer(archive.read("masks/0000.png"), dtype=np.uint8),
                    cv2.IMREAD_GRAYSCALE,
                )
                mask_1 = cv2.imdecode(
                    np.frombuffer(archive.read("masks/0001.png"), dtype=np.uint8),
                    cv2.IMREAD_GRAYSCALE,
                )

        self.assertIn("frames/0000.jpg", names)
        self.assertIn("frames/0002.jpg", names)
        self.assertIn("masks/0002.png", names)
        self.assertEqual(manifest["range"]["source_start_frame"], 0)
        self.assertEqual(manifest["range"]["source_end_frame_exclusive"], 3)
        self.assertFalse(np.any(mask_0))
        self.assertTrue(np.any(mask_1))


class OcrGroupingRegressionTests(unittest.TestCase):
    def test_merges_adjacent_top_banner_pieces_beyond_normal_width_limit(self) -> None:
        grouped = group_nearby_line_detections(
            [
                detection("野钓时，", 30, 16, 138, 50),
                detection("我钓到了一个装有人民碎片的行李箱", 170, 22, 565, 38),
            ],
            line_gap_factor=0.8,
            max_line_gap_height_ratio=0.8,
            frame_width=768,
            frame_height=576,
            max_line_width_ratio=0.68,
        )

        self.assertEqual(len(grouped), 1)
        self.assertEqual(
            grouped[0].text,
            "野钓时，我钓到了一个装有人民碎片的行李箱",
        )
        self.assertEqual(grouped[0].bbox, PixelBBox(30, 16, 705, 50))

    def test_merges_centered_wrapped_caption_across_top_region_boundary(self) -> None:
        grouped = group_nearby_multiline_blocks(
            [
                detection("清汤大老爷呀", 98, 74, 183, 34),
                detection("我就想钓条鱼喝汤", 69, 105, 241, 34),
            ],
            block_vertical_gap_factor=1.35,
            min_horizontal_overlap=0.18,
            frame_width=768,
            frame_height=576,
            max_block_width_ratio=0.72,
        )

        self.assertEqual(len(grouped), 1)
        self.assertEqual(grouped[0].text, "清汤大老爷呀\n我就想钓条鱼喝汤")
        self.assertEqual(grouped[0].bbox, PixelBBox(69, 74, 241, 65))

    def test_keeps_compact_lower_character_labels_separate(self) -> None:
        grouped = group_nearby_line_detections(
            [
                detection("女生", 360, 500, 70, 45),
                detection("女生", 438, 500, 70, 45),
            ],
            line_gap_factor=0.8,
            max_line_gap_height_ratio=0.8,
            frame_width=768,
            frame_height=576,
            max_line_width_ratio=0.68,
        )

        self.assertEqual(len(grouped), 2)


class MotionKeyframeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.metadata = VideoMetadata(
            filename="test.mp4",
            width=640,
            height=360,
            fps=30.0,
            frame_count=300,
            duration_seconds=10.0,
        )

    def merge(self, detections: list[Detection], tracking_mode: str = "static"):
        return merge_detections(
            detections,
            metadata=self.metadata,
            tracking_mode=tracking_mode,
            sample_step_frames=1,
            max_gap_frames=2,
            text_similarity_threshold=0.8,
            iou_threshold=0.12,
            exposure_threshold=0.3,
            slow_motion_split_px=10.0,
            slow_motion_min_detections=3,
            slow_motion_window=3,
            cover_padding_px=8,
        )

    def moving_detections(self) -> list[Detection]:
        return [
            Detection(
                text="moving",
                bbox=PixelBBox(80 + frame * 12, 120, 60, 24),
                confidence=0.95,
                frame=frame,
                shot_index=0,
            )
            for frame in range(6)
        ]

    def test_static_mode_keeps_existing_motion_splitting(self) -> None:
        segments = self.merge(self.moving_detections())

        self.assertGreater(len(segments), 1)
        self.assertTrue(all(segment.tracking == "static" for segment in segments))
        openreel_segments = build_openreel_complete_ai_payload(
            self.metadata,
            segments,
        )["segments"]
        self.assertTrue(all("motionSampleCount" not in item for item in openreel_segments))

        payload = build_ocr_timeline_payload(
            self.metadata,
            segments,
            sample_step_frames=1,
            shot_boundaries=[],
            tracking_mode="static",
        )
        self.assertNotIn("motion_profile", payload["analysis"])

    def test_timeline_payload_includes_capcut_source_metadata(self) -> None:
        metadata = VideoMetadata(
            filename="source.mp4",
            width=640,
            height=360,
            fps=30.0,
            frame_count=300,
            duration_seconds=10.0,
            source_path="D:/video/source.mp4",
            source_file_size_bytes=123456,
        )

        payload = build_ocr_timeline_payload(
            metadata,
            [],
            sample_step_frames=1,
            shot_boundaries=[],
        )

        self.assertEqual(payload["video"]["source_path"], "D:/video/source.mp4")
        self.assertEqual(payload["video"]["source_file_size_bytes"], 123456)
        self.assertEqual(payload["video"]["duration_microseconds"], 10_000_000)

    def test_keyframe_mode_keeps_continuous_motion_in_one_segment(self) -> None:
        segments = self.merge(self.moving_detections(), tracking_mode="keyframes")
        finalize_motion_tracking(
            segments,
            metadata=self.metadata,
            cover_padding_px=8,
        )

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].tracking, "keyframed")
        self.assertEqual(segments[0].bbox_keyframes[0].frame, 0)
        self.assertEqual(segments[0].bbox_keyframes[-1].frame, 5)

        payload = serialize_ocr_timeline_segment(segments[0], self.metadata)
        self.assertEqual(payload["tracking"], "keyframed")
        self.assertEqual(payload["bbox_keyframes"][0]["time"], 0.0)
        self.assertEqual(payload["bbox_keyframes"][-1]["time"], 0.166667)

    def test_serialized_evidence_weights_reused_frames(self) -> None:
        observations = [
            BBoxObservation(0, PixelBBox(100, 100, 60, 24), 0.95, "ocr"),
            *[
                BBoxObservation(frame, PixelBBox(100, 100, 60, 24), 0.95, "reuse")
                for frame in range(1, 10)
            ],
        ]
        segment = self.segment(0, 9, observations)

        payload = serialize_ocr_timeline_segment(
            segment,
            self.metadata,
            sample_step_frames=1,
        )

        self.assertEqual(payload["observation_source_counts"], {"ocr": 1, "reuse": 9})
        self.assertEqual(payload["evidence_ratio"], 0.55)
        self.assertEqual(payload["status"], "verified")

    def test_bbox_jitter_below_threshold_stays_static(self) -> None:
        positions = [100, 104, 98, 103, 101, 102]
        detections = [
            Detection(
                text="stable",
                bbox=PixelBBox(x, 100, 70, 28),
                confidence=0.94,
                frame=frame,
                shot_index=0,
            )
            for frame, x in enumerate(positions)
        ]
        segments = self.merge(detections, tracking_mode="keyframes")
        finalize_motion_tracking(
            segments,
            metadata=self.metadata,
            cover_padding_px=8,
        )

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].tracking, "static")
        self.assertEqual(segments[0].bbox_keyframes, [])

    def test_directionless_medium_jitter_stays_static_in_smooth_profile(self) -> None:
        positions = [100, 121, 99, 119, 101, 120, 100]
        segment = self.segment(
            0,
            6,
            [
                BBoxObservation(frame, PixelBBox(x, 100, 70, 28), 0.94)
                for frame, x in enumerate(positions)
            ],
        )

        finalize_motion_tracking(
            [segment],
            metadata=self.metadata,
            cover_padding_px=8,
            motion_profile="smooth",
        )

        self.assertEqual(segment.tracking, "static")

    def test_directional_medium_motion_remains_keyframed(self) -> None:
        segment = self.segment(
            0,
            6,
            [
                BBoxObservation(frame, PixelBBox(100 + frame * 5, 100, 70, 28), 0.94)
                for frame in range(7)
            ],
        )

        finalize_motion_tracking(
            [segment],
            metadata=self.metadata,
            cover_padding_px=8,
            motion_profile="smooth",
        )

        self.assertEqual(segment.tracking, "keyframed")
        self.assertEqual(segment.bbox_keyframes[0].frame, 0)
        self.assertEqual(segment.bbox_keyframes[-1].frame, 6)

    def test_sustained_return_motion_is_not_discarded_for_low_net_efficiency(self) -> None:
        positions = [300, 270, 230, 190, 190, 230, 270, 310, 350]
        segment = self.segment(
            0,
            len(positions) - 1,
            [
                BBoxObservation(frame, PixelBBox(x, 100, 70, 28), 0.94)
                for frame, x in enumerate(positions)
            ],
        )

        finalize_motion_tracking(
            [segment],
            metadata=self.metadata,
            cover_padding_px=8,
            motion_profile="smooth",
        )

        self.assertEqual(segment.tracking, "keyframed")

    def test_large_random_jitter_stays_static(self) -> None:
        positions = [300, 220, 340, 240, 320, 230, 330, 250, 300]
        segment = self.segment(0, len(positions) - 1, [
            BBoxObservation(frame, PixelBBox(x, 100, 70, 28), 0.94)
            for frame, x in enumerate(positions)
        ])
        finalize_motion_tracking([segment], metadata=self.metadata, cover_padding_px=8)
        self.assertEqual(segment.tracking, "static")

    def test_long_hold_with_brief_return_excursion_remains_keyframed(self) -> None:
        positions = [100] * 200 + [100 + index * 12 for index in range(10)]
        positions += [208 - index * 12 for index in range(10)] + [100] * 200
        observations = [
            BBoxObservation(frame, PixelBBox(x, 100, 70, 28), 0.96)
            for frame, x in enumerate(positions)
        ]
        segment = self.segment(0, len(positions) - 1, observations)

        self.assertTrue(raw_observations_show_motion(observations))
        finalize_motion_tracking([segment], metadata=self.metadata, cover_padding_px=8)

        self.assertEqual(segment.tracking, "keyframed")
        self.assertGreater(max(k.text_bbox.x for k in segment.bbox_keyframes), 190)
        self.assertEqual(segment.bbox_keyframes[0].frame, 0)
        self.assertEqual(segment.bbox_keyframes[-1].frame, len(positions) - 1)

    def test_slow_path_simplification_keeps_error_budget_beyond_ten_keyframes(self) -> None:
        observations = [
            BBoxObservation(frame, PixelBBox(80 + frame * 2, 120 + round(20 * np.sin(frame / 8)), 70, 28), 0.96)
            for frame in range(200)
        ]
        adaptive = self.segment(0, 199, observations)
        dense = self.segment(0, 199, observations)
        finalize_motion_tracking([adaptive], metadata=self.metadata, cover_padding_px=8)
        finalize_motion_tracking([dense], metadata=self.metadata, cover_padding_px=8,
                                 keyframe_density="every-frame")

        self.assertEqual(adaptive.tracking, "keyframed")
        self.assertGreater(len(adaptive.bbox_keyframes), 10)
        self.assertLessEqual(keyframe_path_error(dense.bbox_keyframes, adaptive.bbox_keyframes), 3.0)

    def test_large_net_motion_with_long_stationary_period_remains_keyframed(self) -> None:
        positions = [20, 20, 80, 80, 80, 80, 80, 80, 140, 140]
        segment = self.segment(
            0,
            8,
            [
                BBoxObservation(frame, PixelBBox(x, 100, 70, 28), 0.94)
                for frame, x in enumerate(positions)
            ],
        )

        finalize_motion_tracking(
            [segment],
            metadata=self.metadata,
            cover_padding_px=8,
            motion_profile="smooth",
        )

        self.assertEqual(segment.tracking, "keyframed")

    def test_single_frame_position_outlier_does_not_create_motion(self) -> None:
        positions = [100, 102, 104, 150, 108, 110, 112]
        segment = self.segment(
            0,
            6,
            [
                BBoxObservation(frame, PixelBBox(x, 100, 70, 28), 0.94)
                for frame, x in enumerate(positions)
            ],
        )

        finalize_motion_tracking(
            [segment],
            metadata=self.metadata,
            cover_padding_px=8,
            motion_profile="smooth",
        )

        self.assertEqual(segment.tracking, "static")

    def test_linear_simplification_keeps_endpoints_and_turn(self) -> None:
        straight = [
            self.keyframe(frame, x)
            for frame, x in ((0, 10), (5, 20), (10, 30))
        ]
        turning = [
            self.keyframe(frame, x)
            for frame, x in ((0, 10), (5, 40), (10, 10))
        ]

        self.assertEqual(
            [item.frame for item in simplify_bbox_keyframes(straight, 3.0)],
            [0, 10],
        )
        self.assertEqual(
            [item.frame for item in simplify_bbox_keyframes(turning, 3.0)],
            [0, 5, 10],
        )

    def test_finalize_adds_segment_end_keyframe(self) -> None:
        segment = self.segment(
            first_frame=10,
            last_frame=15,
            observations=[
                BBoxObservation(10, PixelBBox(20, 80, 50, 20), 0.9),
                BBoxObservation(14, PixelBBox(60, 80, 50, 20), 0.9),
            ],
        )
        finalize_motion_tracking(
            [segment],
            metadata=self.metadata,
            cover_padding_px=8,
        )

        self.assertEqual(segment.tracking, "keyframed")
        self.assertEqual(segment.bbox_keyframes[0].frame, 10)
        self.assertEqual(segment.bbox_keyframes[-1].frame, 15)

    def test_scene_cut_and_long_dropout_remain_separate(self) -> None:
        scene_cut = self.merge(
            [
                Detection("same", PixelBBox(20, 20, 50, 20), 0.9, 0, 0),
                Detection("same", PixelBBox(25, 20, 50, 20), 0.9, 1, 0),
                Detection("same", PixelBBox(30, 20, 50, 20), 0.9, 2, 1),
            ],
            tracking_mode="keyframes",
        )
        long_gap = self.merge(
            [
                Detection("same", PixelBBox(20, 20, 50, 20), 0.9, 0, 0),
                Detection("same", PixelBBox(25, 20, 50, 20), 0.9, 1, 0),
                Detection("same", PixelBBox(30, 20, 50, 20), 0.9, 10, 0),
            ],
            tracking_mode="keyframes",
        )

        self.assertEqual(len(scene_cut), 2)
        self.assertEqual(len(long_gap), 2)

    def test_concurrent_identical_text_instances_remain_separate(self) -> None:
        segments = self.merge(
            [
                Detection("same", PixelBBox(20, 20, 50, 20), 0.9, 0, 0),
                Detection("same", PixelBBox(300, 20, 50, 20), 0.9, 0, 0),
                Detection("same", PixelBBox(25, 20, 50, 20), 0.9, 1, 0),
                Detection("same", PixelBBox(305, 20, 50, 20), 0.9, 1, 0),
            ],
            tracking_mode="keyframes",
        )

        self.assertEqual(len(segments), 2)
        self.assertTrue(
            all(segment.first_frame == 0 and segment.last_frame == 1 for segment in segments),
        )

    def test_bridge_observations_join_adjacent_motion_fragments(self) -> None:
        first = self.segment(
            0,
            1,
            [
                BBoxObservation(0, PixelBBox(20, 80, 50, 20), 0.9),
                BBoxObservation(1, PixelBBox(30, 80, 50, 20), 0.9),
            ],
        )
        bridge = self.segment(
            2,
            3,
            [
                BBoxObservation(2, PixelBBox(40, 80, 50, 20), 0.8, "bridge"),
                BBoxObservation(3, PixelBBox(50, 80, 50, 20), 0.8, "bridge"),
            ],
            source="bridge",
        )
        last = self.segment(
            4,
            5,
            [
                BBoxObservation(4, PixelBBox(60, 80, 50, 20), 0.9),
                BBoxObservation(5, PixelBBox(70, 80, 50, 20), 0.9),
            ],
        )

        merged = coalesce_motion_track_segments(
            [first, bridge, last],
            metadata=self.metadata,
            sample_step_frames=1,
            max_gap_frames=2,
            cover_padding_px=8,
        )

        self.assertEqual(len(merged), 1)
        self.assertEqual([item.frame for item in merged[0].observations], list(range(6)))
        self.assertTrue(any(item.source == "bridge" for item in merged[0].observations))

    def test_overlapping_motion_satellites_are_absorbed_and_extend_track(self) -> None:
        dominant = self.segment(
            2,
            8,
            [
                BBoxObservation(frame, PixelBBox(20 + frame * 10, 80, 50, 20), 0.9)
                for frame in range(2, 9)
            ],
        )
        prefix = self.segment(
            0,
            3,
            [
                BBoxObservation(frame, PixelBBox(20 + frame * 10, 80, 48, 20), 0.88)
                for frame in range(4)
            ],
        )
        suffix = self.segment(
            7,
            10,
            [
                BBoxObservation(frame, PixelBBox(20 + frame * 10, 80, 52, 20), 0.87)
                for frame in range(7, 11)
            ],
        )

        merged = absorb_overlapping_motion_fragments(
            [prefix, dominant, suffix],
            metadata=self.metadata,
            cover_padding_px=8,
        )

        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].first_frame, merged[0].last_frame), (0, 10))
        self.assertEqual([item.frame for item in merged[0].observations], list(range(11)))

    def test_spatially_separate_same_text_is_not_absorbed(self) -> None:
        left = self.segment(
            0,
            5,
            [BBoxObservation(frame, PixelBBox(100, 80, 40, 20), 0.9) for frame in range(6)],
        )
        right = self.segment(
            0,
            5,
            [BBoxObservation(frame, PixelBBox(170, 80, 40, 20), 0.9) for frame in range(6)],
        )

        merged = absorb_overlapping_motion_fragments(
            [left, right],
            metadata=self.metadata,
            cover_padding_px=8,
        )

        self.assertEqual(len(merged), 2)

    def test_edge_clipped_suffix_fragments_join_one_track(self) -> None:
        full = self.segment(
            0,
            3,
            [
                BBoxObservation(frame, PixelBBox(150 - frame * 50, 80, 180, 30), 0.92)
                for frame in range(4)
            ],
        )
        full.text = "\u54aa\u54aa\u662f\u4ec0\u4e48\u9b3c\u554a\u54c8\u53f6"
        suffix = self.segment(
            4,
            6,
            [
                BBoxObservation(frame, PixelBBox(max(0, 30 - (frame - 4) * 20), 82, 120, 30), 0.94)
                for frame in range(4, 7)
            ],
        )
        suffix.text = "\u7c73\u54aa\u662f\u4ec0\u4e48\u9b3c\u554a\u54c8\u54c8\u54c8\u54c8"

        merged = coalesce_edge_clipped_motion_fragments(
            [full, suffix],
            metadata=self.metadata,
            sample_step_frames=1,
            cover_padding_px=8,
        )

        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].first_frame, merged[0].last_frame), (0, 6))
        self.assertEqual(merged[0].text, suffix.text)

    def test_edge_coalescing_keeps_different_y_lanes_separate(self) -> None:
        top = self.segment(
            0,
            2,
            [BBoxObservation(frame, PixelBBox(40 - frame * 20, 40, 100, 24), 0.9) for frame in range(3)],
        )
        bottom = self.segment(
            3,
            5,
            [BBoxObservation(frame, PixelBBox(0, 160, 80, 24), 0.9) for frame in range(3, 6)],
        )
        top.text = "\u54aa\u54aa\u662f\u4ec0\u4e48"
        bottom.text = "\u54aa\u662f\u4ec0\u4e48"

        merged = coalesce_edge_clipped_motion_fragments(
            [top, bottom],
            metadata=self.metadata,
            sample_step_frames=1,
            cover_padding_px=8,
        )

        self.assertEqual(len(merged), 2)

    def test_edge_coalescing_does_not_join_centered_caption_replacement(self) -> None:
        first = self.segment(
            0,
            3,
            [BBoxObservation(frame, PixelBBox(220, 80, 100, 30), 0.94) for frame in range(4)],
        )
        following = self.segment(
            4,
            8,
            [BBoxObservation(frame, PixelBBox(190, 80, 160, 30), 0.94) for frame in range(4, 9)],
        )
        first.text = "\u4ec0\u4e48"
        following.text = "\u53eb\u4ec0\u4e48"

        merged = coalesce_edge_clipped_motion_fragments(
            [first, following],
            metadata=self.metadata,
            sample_step_frames=1,
            cover_padding_px=8,
        )

        self.assertEqual(len(merged), 2)

    def test_alternating_multiline_and_child_boxes_form_one_caption(self) -> None:
        parent_before = self.segment(
            0,
            1,
            [BBoxObservation(frame, PixelBBox(120, 70, 260, 70), 0.95) for frame in range(2)],
        )
        parent_before.text = "\u5c0f\u7070\u7070\u7a81\u7136\n\u8dd1\u8fdb\u6765\u627e\u6211"
        first_line = self.segment(
            2,
            4,
            [BBoxObservation(frame, PixelBBox(130, 72, 230, 28), 0.94) for frame in range(2, 5)],
        )
        first_line.text = "\u5c0f\u7070\u7070\u7a81\u7136"
        second_line = self.segment(
            2,
            4,
            [BBoxObservation(frame, PixelBBox(145, 108, 200, 28), 0.93) for frame in range(2, 5)],
        )
        second_line.text = "\u8dd1\u8fdb\u6765\u627e\u6211"
        parent_after = self.segment(
            5,
            7,
            [BBoxObservation(frame, PixelBBox(121, 70, 260, 70), 0.96) for frame in range(5, 8)],
        )
        parent_after.text = parent_before.text

        merged = coalesce_canonical_caption_layouts(
            [parent_before, first_line, second_line, parent_after],
            metadata=self.metadata,
            cover_padding_px=8,
        )

        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].first_frame, merged[0].last_frame), (0, 7))
        self.assertEqual(merged[0].text, parent_before.text)
        self.assertEqual([item.frame for item in merged[0].observations], list(range(8)))

    def test_edge_prefix_with_twelve_frame_dropout_joins_full_track(self) -> None:
        prefix = self.segment(
            0,
            2,
            [BBoxObservation(frame, PixelBBox(530, 90, 110, 30), 0.92) for frame in range(3)],
        )
        prefix.text = "\u5367\u69fd\u649e"
        full = self.segment(
            14,
            20,
            [
                BBoxObservation(frame, PixelBBox(480 - (frame - 14) * 35, 88, 240, 62), 0.95)
                for frame in range(14, 21)
            ],
        )
        full.text = "\u5367\u69fd\u649e\u5230\u4eba\u4e86\n\u8c22\u82b7\u5b8c\u4e86\u54c8\u54c8"

        legacy = coalesce_edge_clipped_motion_fragments(
            [prefix, full],
            metadata=self.metadata,
            sample_step_frames=1,
            cover_padding_px=8,
            max_gap_frames=12,
            canonical_motion=False,
        )
        self.assertEqual(len(legacy), 2)

        merged = coalesce_edge_clipped_motion_fragments(
            [prefix, full],
            metadata=self.metadata,
            sample_step_frames=1,
            cover_padding_px=8,
            max_gap_frames=12,
        )

        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].first_frame, merged[0].last_frame), (0, 20))
        self.assertEqual([item.frame for item in merged[0].observations], list(range(21)))
        self.assertEqual(merged[0].text, full.text)

    def test_short_misread_edge_tail_uses_existing_caption_track(self) -> None:
        full = self.segment(
            0,
            4,
            [
                BBoxObservation(frame, PixelBBox(160 - frame * 45, 90, 220, 30), 0.96)
                for frame in range(5)
            ],
        )
        full.text = "\u4ed6\u521a\u521a\u662f\u8bf4\u62631\u590d\u6d3b\u6211"
        tail = self.segment(
            5,
            7,
            [BBoxObservation(frame, PixelBBox(0, 90, 90, 30), 0.76) for frame in range(5, 8)],
        )
        tail.text = "\u62a2\u98df\u6d3b\u6211\u5bf9\u5427"

        merged = coalesce_edge_clipped_motion_fragments(
            [full, tail],
            metadata=self.metadata,
            sample_step_frames=1,
            cover_padding_px=8,
            max_gap_frames=12,
        )

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].text, full.text)
        self.assertEqual((merged[0].first_frame, merged[0].last_frame), (0, 7))

    def test_artifact_filter_removes_low_evidence_single_character(self) -> None:
        artifact = self.segment(
            0,
            9,
            [
                BBoxObservation(0, PixelBBox(250, 180, 40, 30), 0.62),
                BBoxObservation(5, PixelBBox(252, 180, 40, 30), 0.61),
            ],
        )
        artifact.text = "\u95e8"

        filtered = filter_keyframe_artifacts(
            [artifact],
            metadata=self.metadata,
            sample_step_frames=1,
            single_char_min_evidence_ratio=0.45,
            keep_low_evidence_single_char=False,
        )

        self.assertEqual(filtered, [])

    def test_artifact_filter_keeps_high_confidence_single_character(self) -> None:
        label = self.segment(
            0,
            9,
            [BBoxObservation(0, PixelBBox(250, 180, 40, 30), 0.9)],
        )
        label.text = "\u5973"

        filtered = filter_keyframe_artifacts(
            [label],
            metadata=self.metadata,
            sample_step_frames=1,
            single_char_min_evidence_ratio=0.45,
            keep_low_evidence_single_char=False,
        )

        self.assertEqual(filtered, [label])

    def test_artifact_filter_removes_short_isolated_character_at_frame_edge(self) -> None:
        artifact = self.segment(
            10,
            11,
            [
                BBoxObservation(frame, PixelBBox(540, 260, 100, 100), 0.99)
                for frame in range(10, 12)
            ],
        )
        artifact.text = "\u8d22"

        filtered = filter_keyframe_artifacts(
            [artifact],
            metadata=self.metadata,
            sample_step_frames=1,
            single_char_min_evidence_ratio=0.45,
            single_char_min_duration_frames=9,
            keep_low_evidence_single_char=False,
        )

        self.assertEqual(filtered, [])

    def test_artifact_filter_removes_two_frame_transient_composite(self) -> None:
        composite = self.segment(
            10,
            11,
            [BBoxObservation(frame, PixelBBox(20, 50, 500, 100), 0.9) for frame in (10, 11)],
        )
        composite.text = "\u6211\u770b\u4f60\u662f\u7ed9\u8138\u4e0d\u8981\u8138\u54b8\u9c7c\u5c0f\u59d0\u7b11\u6b7b\u4e86"
        upper = self.segment(
            12,
            20,
            [BBoxObservation(frame, PixelBBox(30, 50, 470, 40), 0.9) for frame in range(12, 21)],
        )
        upper.text = "\u6211\u770b\u4f60\u662f\u7ed9\u8138\u4e0d\u8981\u8138"
        lower = self.segment(
            12,
            20,
            [BBoxObservation(frame, PixelBBox(40, 100, 420, 40), 0.9) for frame in range(12, 21)],
        )
        lower.text = "\u54b8\u9c7c\u5c0f\u59d0\u7b11\u6b7b\u4e86"

        filtered = filter_keyframe_artifacts(
            [composite, upper, lower],
            metadata=self.metadata,
            sample_step_frames=1,
            single_char_min_evidence_ratio=0.45,
            keep_low_evidence_single_char=False,
        )

        self.assertEqual(filtered, [upper, lower])

    def test_artifact_filter_removes_low_evidence_short_label(self) -> None:
        artifact = self.segment(
            10,
            14,
            [
                BBoxObservation(10, PixelBBox(250, 180, 60, 36), 0.96),
                BBoxObservation(14, PixelBBox(268, 178, 60, 36), 0.91),
            ],
        )
        artifact.text = "\u8d3c3"

        filtered = filter_keyframe_artifacts(
            [artifact],
            metadata=self.metadata,
            sample_step_frames=1,
            single_char_min_evidence_ratio=0.45,
            keep_low_evidence_single_char=False,
            short_label_min_duration_frames=12,
            short_label_min_evidence_ratio=0.60,
        )

        self.assertEqual(filtered, [])

    def test_artifact_filter_keeps_dense_short_label(self) -> None:
        label = self.segment(
            10,
            14,
            [
                BBoxObservation(frame, PixelBBox(250 + frame, 180, 60, 36), 0.92)
                for frame in range(10, 15)
            ],
        )
        label.text = "\u8d3c3"

        filtered = filter_keyframe_artifacts(
            [label],
            metadata=self.metadata,
            sample_step_frames=1,
            single_char_min_evidence_ratio=0.45,
            keep_low_evidence_single_char=False,
            short_label_min_duration_frames=12,
            short_label_min_evidence_ratio=0.60,
        )

        self.assertEqual(filtered, [label])

    def test_motion_cover_can_leave_frame_while_openreel_bbox_stays_clamped(self) -> None:
        segment = self.segment(
            0,
            5,
            [
                BBoxObservation(0, PixelBBox(120, 100, 100, 28), 0.94),
                BBoxObservation(1, PixelBBox(90, 100, 100, 28), 0.94),
                BBoxObservation(2, PixelBBox(60, 100, 100, 28), 0.94),
                BBoxObservation(3, PixelBBox(30, 100, 100, 28), 0.94),
                BBoxObservation(4, PixelBBox(0, 100, 80, 28), 0.94),
                BBoxObservation(5, PixelBBox(0, 100, 40, 28), 0.94),
            ],
        )

        finalize_motion_tracking(
            [segment],
            metadata=self.metadata,
            cover_padding_px=8,
            motion_profile="smooth",
        )

        self.assertEqual(segment.tracking, "keyframed")
        self.assertLess(segment.bbox_keyframes[-1].motion_cover_bbox.x, 0)
        self.assertEqual(segment.bbox_keyframes[-1].cover_bbox.x, 0)
        payload = build_openreel_complete_ai_payload(self.metadata, [segment])
        self.assertTrue(
            all(
                0 <= value <= 1
                for sample in payload["segments"][0]["motionSamples"]
                for value in sample["bbox"].values()
            ),
        )

    def test_horizontal_jitter_is_smoothed_to_compact_monotonic_path(self) -> None:
        positions = [620, 590, 560, 535, 500, 465, 430, 395, 415, 360, 382, 325, 345, 290, 310, 255,
                     275, 220, 240, 185, 205, 150, 170, 115, 130, 95, 80, 60, 45, 30, 15, 0]
        segment = self.segment(
            0,
            len(positions) - 1,
            [
                BBoxObservation(frame, PixelBBox(x, 100, 100, 28), 0.94)
                for frame, x in enumerate(positions)
            ],
        )

        finalize_motion_tracking(
            [segment],
            metadata=self.metadata,
            cover_padding_px=8,
            motion_profile="smooth",
        )

        centers = [
            item.motion_cover_bbox.x + item.motion_cover_bbox.width / 2
            for item in segment.bbox_keyframes
        ]
        self.assertLess(len(segment.bbox_keyframes), len(positions))
        self.assertTrue(all(current <= previous for previous, current in zip(centers, centers[1:])))

    def test_fast_motion_preserves_endpoints_and_interpolation_accuracy(self) -> None:
        positions = [100 + frame * frame * 2 for frame in range(13)]
        segment = self.segment(
            0,
            len(positions) - 1,
            [
                BBoxObservation(frame, PixelBBox(x, 100, 70, 28), 0.96)
                for frame, x in enumerate(positions)
            ],
        )

        finalize_motion_tracking(
            [segment],
            metadata=self.metadata,
            cover_padding_px=8,
            motion_profile="smooth",
        )

        self.assertEqual(segment.tracking, "keyframed")
        keyframes = segment.bbox_keyframes
        first_center = keyframes[0].motion_cover_bbox.x + keyframes[0].motion_cover_bbox.width / 2
        last_center = keyframes[-1].motion_cover_bbox.x + keyframes[-1].motion_cover_bbox.width / 2
        self.assertAlmostEqual(first_center, positions[0] + 35, delta=0.5)
        self.assertAlmostEqual(last_center, positions[-1] + 35, delta=0.5)

        for frame, x in enumerate(positions):
            previous = max(
                (item for item in keyframes if item.frame <= frame),
                key=lambda item: item.frame,
            )
            following = min(
                (item for item in keyframes if item.frame >= frame),
                key=lambda item: item.frame,
            )
            previous_center = previous.motion_cover_bbox.x + previous.motion_cover_bbox.width / 2
            following_center = following.motion_cover_bbox.x + following.motion_cover_bbox.width / 2
            progress = (frame - previous.frame) / max(1, following.frame - previous.frame)
            interpolated = previous_center + (following_center - previous_center) * progress
            self.assertAlmostEqual(interpolated, x + 35, delta=2.0)

    def test_every_frame_density_emits_each_visible_frame(self) -> None:
        positions = [80 + frame * frame * 2 for frame in range(13)]
        segment = self.segment(
            0,
            12,
            [
                BBoxObservation(frame, PixelBBox(x, 100, 70, 28), 0.96)
                for frame, x in enumerate(positions)
            ],
        )

        finalize_motion_tracking(
            [segment],
            metadata=self.metadata,
            cover_padding_px=8,
            motion_profile="smooth",
            keyframe_density="every-frame",
        )

        self.assertEqual(
            [item.frame for item in segment.bbox_keyframes],
            list(range(13)),
        )

    def test_transition_prefix_is_stabilized_after_multi_frame_cut(self) -> None:
        observations = [
            BBoxObservation(10, PixelBBox(260, 210, 100, 40), 0.98),
            BBoxObservation(11, PixelBBox(220, 175, 100, 40), 0.98),
            BBoxObservation(12, PixelBBox(160, 130, 100, 40), 0.98),
            *[
                BBoxObservation(frame, PixelBBox(100, 100, 100, 40), 0.98)
                for frame in range(13, 18)
            ],
        ]
        segment = self.segment(10, 17, observations)

        stabilize_transition_observation_prefixes(
            [segment],
            shot_boundaries=[9, 10],
            settle_frames=3,
            metadata=self.metadata,
        )

        prefix = segment.observations[:3]
        self.assertTrue(all(item.bbox.x == 100 for item in prefix))
        self.assertTrue(all(item.source == "transition_stabilized" for item in prefix))

    def test_tracker_prefers_pixel_match_over_isolated_ocr_jump(self) -> None:
        selected = select_tracked_observation(
            frame_index=11,
            raw=BBoxObservation(11, PixelBBox(280, 100, 60, 30), 0.98),
            matched_bbox=PixelBBox(90, 100, 60, 30),
            match_score=0.92,
            previous_bbox=PixelBBox(80, 100, 60, 30),
            velocity=np.array([10.0, 0.0]),
            metadata=self.metadata,
            match_threshold=0.60,
        )

        self.assertIsNotNone(selected)
        self.assertEqual(selected.bbox, PixelBBox(90, 100, 60, 30))
        self.assertEqual(selected.source, "tracker")

    def test_tracker_does_not_blend_plausible_high_confidence_ocr(self) -> None:
        raw = BBoxObservation(11, PixelBBox(92, 100, 60, 30), 0.98)
        selected = select_tracked_observation(
            frame_index=11,
            raw=raw,
            matched_bbox=PixelBBox(84, 100, 60, 30),
            match_score=0.95,
            previous_bbox=PixelBBox(80, 100, 60, 30),
            velocity=np.array([10.0, 0.0]),
            metadata=self.metadata,
            match_threshold=0.60,
        )

        self.assertEqual(selected, raw)

    def test_text_roi_change_forces_fresh_ocr(self) -> None:
        previous = np.zeros((54, 96), dtype=np.uint8)
        current = previous.copy()
        current[20:27, 35:44] = 100
        detection = Detection("\u6211", PixelBBox(220, 110, 80, 50), 0.95, 0, 0)

        self.assertFalse(
            text_regions_changed(
                previous,
                previous.copy(),
                [detection],
                frame_width=640,
                frame_height=360,
                threshold=6.0,
            ),
        )
        self.assertTrue(
            text_regions_changed(
                previous,
                current,
                [detection],
                frame_width=640,
                frame_height=360,
                threshold=6.0,
            ),
        )

    def test_edge_change_veto_detects_new_text_outside_previous_rois(self) -> None:
        previous = np.zeros((54, 96), dtype=np.uint8)
        current = previous.copy()
        current[18:32, :8] = 80

        self.assertFalse(edge_regions_changed(previous, previous.copy(), threshold=6.0))
        self.assertTrue(edge_regions_changed(previous, current, threshold=6.0))

    def test_adjacent_static_overlay_joins_across_one_scene_boundary(self) -> None:
        first = self.segment(
            0,
            20,
            [BBoxObservation(frame, PixelBBox(80, 30, 300, 40), 0.95) for frame in range(21)],
        )
        second = self.segment(
            21,
            40,
            [BBoxObservation(frame, PixelBBox(82, 31, 298, 40), 0.95) for frame in range(21, 41)],
        )
        first.text = second.text = "\u5c0f\u7070\u7070\u7a81\u7136\u8dd1\u8fdb\u6765\u627e\u6211"
        second.shot_index = 1

        merged = coalesce_continuous_static_overlays_across_shots(
            [first, second],
            metadata=self.metadata,
            cover_padding_px=8,
        )

        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].first_frame, merged[0].last_frame), (0, 40))
        self.assertEqual(merged[0].tracking, "static")

    def test_motion_fragment_allows_two_frame_ocr_lag(self) -> None:
        dominant = self.segment(
            0,
            5,
            [
                BBoxObservation(frame, PixelBBox(20 + frame * 30, 80, 50, 20), 0.9)
                for frame in range(6)
            ],
        )
        lagging_fragment = self.segment(
            2,
            3,
            [
                BBoxObservation(frame, PixelBBox(20 + (frame - 2) * 30, 80, 50, 20), 0.85)
                for frame in range(2, 4)
            ],
        )

        merged = absorb_overlapping_motion_fragments(
            [dominant, lagging_fragment],
            metadata=self.metadata,
            cover_padding_px=8,
        )

        self.assertEqual(len(merged), 1)

    def verified_dropout(self, *, hidden_frame=None, shot=0, gap=10, text="\u51fa\u8840", flat_template=False):
        bbox = PixelBBox(100, 100, 70, 28)
        first = self.segment(0, 4, [BBoxObservation(f, bbox, 0.96) for f in range(5)])
        start = 5 + gap
        second = self.segment(start, start + 4, [
            BBoxObservation(f, bbox, 0.96) for f in range(start, start + 5)
        ])
        first.text = "*\u51fa\u8840"
        second.text = text
        second.shot_index = shot
        image = np.zeros((self.metadata.height, self.metadata.width, 3), np.uint8)
        cv2.putText(image, "AB", (102, 122), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2)
        if flat_template:
            image[100:128, 100:170] = (0, 255, 255)
        module = "video_ocr_timeline_v4_smooth_fix3_no_flicker"
        with patch(module + ".cv2.VideoCapture"), patch(module + ".read_frame") as read:
            read.side_effect = lambda cap, frame: np.zeros_like(image) if frame == hidden_frame else image
            return bridge_verified_stationary_dropouts(
                [first, second], video_path=Path("unused.mp4"), metadata=self.metadata,
                max_gap_frames=12, cover_padding_px=8,
            )

    def test_stationary_gap_is_bridged_only_after_every_frame_is_verified(self) -> None:
        segments = self.verified_dropout()
        self.assertEqual(len(segments), 1)
        self.assertEqual((segments[0].first_frame, segments[0].last_frame), (0, 19))
        self.assertEqual([o.frame for o in segments[0].observations if o.source == "bridge"], list(range(5, 15)))

    def test_stationary_gap_does_not_bridge_a_fully_hidden_frame(self) -> None:
        self.assertEqual(len(self.verified_dropout(hidden_frame=10)), 2)

    def test_uniform_color_box_is_not_valid_template_evidence(self) -> None:
        self.assertEqual(len(self.verified_dropout(flat_template=True)), 2)

    def test_verified_dropout_respects_scene_cut_gap_and_text_changes(self) -> None:
        self.assertEqual(len(self.verified_dropout(shot=1)), 2)
        self.assertEqual(len(self.verified_dropout(gap=13)), 2)
        self.assertEqual(len(self.verified_dropout(text="\u51fa\u88402")), 2)

    def test_long_stationary_banner_closes_short_dropout_within_shot(self) -> None:
        first = self.segment(
            0,
            10,
            [BBoxObservation(0, PixelBBox(40, 20, 400, 40), 0.9)],
        )
        first.text = "long stable banner"
        following = self.segment(
            16,
            20,
            [BBoxObservation(16, PixelBBox(41, 20, 400, 40), 0.9)],
        )
        following.text = first.text

        merged = coalesce_stationary_overlay_segments(
            [first, following],
            metadata=self.metadata,
            max_gap_frames=8,
            max_center_shift_px=5,
            min_bbox_coverage=0.78,
            cover_padding_px=8,
        )

        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].first_frame, merged[0].last_frame), (0, 20))

    def test_stationary_banner_does_not_join_across_scene_cut(self) -> None:
        first = self.segment(
            0,
            10,
            [BBoxObservation(0, PixelBBox(40, 20, 400, 40), 0.9)],
        )
        following = self.segment(
            16,
            20,
            [BBoxObservation(16, PixelBBox(40, 20, 400, 40), 0.9)],
        )
        first.text = following.text = "long stable banner"
        following.shot_index = 1

        merged = coalesce_stationary_overlay_segments(
            [first, following],
            metadata=self.metadata,
            max_gap_frames=8,
            max_center_shift_px=5,
            min_bbox_coverage=0.78,
            cover_padding_px=8,
        )

        self.assertEqual(len(merged), 2)

    def test_persistent_banner_joins_across_scene_cuts(self) -> None:
        fragments = []
        for shot_index, first, last, x in (
            (0, 0, 89, 40),
            (1, 93, 199, 42),
            (2, 202, 299, 41),
        ):
            fragment = self.segment(
                first,
                last,
                [
                    BBoxObservation(frame, PixelBBox(x, 20, 400, 40), 0.95)
                    for frame in range(first, last + 1)
                ],
            )
            fragment.text = "persistent banner"
            fragment.shot_index = shot_index
            fragments.append(fragment)

        merged = coalesce_persistent_static_overlays(
            fragments,
            metadata=self.metadata,
            cover_padding_px=8,
        )

        self.assertEqual(len(merged), 1)
        self.assertEqual((merged[0].first_frame, merged[0].last_frame), (0, 299))
        self.assertEqual(merged[0].tracking, "static")

    def test_repeated_dialogue_at_different_positions_is_not_persistent(self) -> None:
        first = self.segment(
            0,
            149,
            [
                BBoxObservation(frame, PixelBBox(40, 20, 180, 40), 0.95)
                for frame in range(150)
            ],
        )
        following = self.segment(
            151,
            299,
            [
                BBoxObservation(frame, PixelBBox(360, 220, 180, 40), 0.95)
                for frame in range(151, 300)
            ],
        )
        first.text = following.text = "repeated dialogue"
        following.shot_index = 1

        merged = coalesce_persistent_static_overlays(
            [first, following],
            metadata=self.metadata,
            cover_padding_px=8,
        )

        self.assertEqual(len(merged), 2)

    def test_openreel_payload_contains_normalized_motion_samples(self) -> None:
        segments = self.merge(self.moving_detections(), tracking_mode="keyframes")
        finalize_motion_tracking(
            segments,
            metadata=self.metadata,
            cover_padding_px=8,
        )

        segment = build_openreel_complete_ai_payload(
            self.metadata,
            segments,
        )["segments"][0]
        self.assertEqual(segment["motionStatus"], "moving")
        self.assertGreaterEqual(segment["motionSampleCount"], 2)
        self.assertTrue(
            all(
                0 <= value <= 1
                for sample in segment["motionSamples"]
                for value in sample["bbox"].values()
            ),
        )

    def keyframe(self, frame: int, x: int) -> BBoxKeyframe:
        bbox = PixelBBox(x, 40, 20, 10)
        return BBoxKeyframe(frame, bbox, bbox, 0.9)

    def segment(
        self,
        first_frame: int,
        last_frame: int,
        observations: list[BBoxObservation],
        source: str = "ocr",
    ) -> SegmentDraft:
        bbox = observations[0].bbox
        return SegmentDraft(
            id="segment",
            text="moving",
            shot_index=0,
            first_frame=first_frame,
            last_frame=last_frame,
            anchor_bbox=bbox,
            cover_bbox=bbox,
            confidence_sum=sum(item.confidence for item in observations),
            detection_count=len(observations),
            source=source,
            observed_bboxes=[item.bbox for item in observations],
            observations=observations,
        )


if __name__ == "__main__":
    unittest.main()
