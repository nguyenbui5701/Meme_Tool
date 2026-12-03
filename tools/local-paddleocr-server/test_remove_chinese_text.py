import argparse
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import remove_chinese_text as clean


def bbox(x, y, width, height):
    return clean.BBox(float(x), float(y), float(width), float(height))


def segment(
    segment_id="ocr_001",
    first=0,
    last=9,
    box=None,
    keyframes=(),
):
    return clean.OCRSegment(
        segment_id=segment_id,
        text="测试",
        first_frame=first,
        last_frame=last,
        cover_bbox=box or bbox(10, 20, 50, 20),
        keyframes=tuple(keyframes),
    )


class GeometryTests(unittest.TestCase):
    def test_balanced_performance_profile_is_default(self):
        args = clean.parse_args(["input.mp4", "timeline.json", "--output", "output.mp4"])
        self.assertEqual(args.performance_profile, "balanced")
        self.assertTrue(args.persistent_propainter)
        self.assertEqual(args.chunk_frames, 48)
        self.assertEqual(args.max_model_pixels, 76_800)
        self.assertEqual(args.raft_iterations, 20)
        self.assertTrue(args.coalesce_rois)
        self.assertEqual(args.preset, "veryfast")

    def test_explicit_performance_values_override_fast_profile(self):
        args = clean.parse_args(
            [
                "input.mp4",
                "timeline.json",
                "--output",
                "output.mp4",
                "--performance-profile",
                "fast",
                "--chunk-frames",
                "40",
                "--max-model-pixels",
                "60000",
                "--raft-iterations",
                "16",
            ]
        )
        self.assertEqual(args.chunk_frames, 40)
        self.assertEqual(args.max_model_pixels, 60_000)
        self.assertEqual(args.raft_iterations, 16)

    def test_keyframe_bbox_interpolates_and_prefers_endpoints(self):
        value = segment(
            keyframes=(
                clean.BBoxKeyframe(0, bbox(-10, 20, 40, 20)),
                clean.BBoxKeyframe(10, bbox(90, 40, 60, 30)),
            ),
            last=10,
        )
        middle = value.bbox_at(5)
        self.assertEqual(middle, bbox(40, 30, 50, 25))
        self.assertEqual(value.bbox_at(0), bbox(-10, 20, 40, 20))
        self.assertIsNone(value.bbox_at(11))

    def test_model_size_stays_aligned_and_within_pixel_budget(self):
        width, height = clean.model_size_for_crop(900, 180, 76_800)
        self.assertEqual(width % 8, 0)
        self.assertEqual(height % 8, 0)
        self.assertLessEqual(width * height, 76_800)
        self.assertGreater(width, height)

    def test_shot_boundaries_split_a_persistent_segment(self):
        spec = clean.VideoSpec(200, 100, 30.0, 30, (10, 20))
        tasks = clean.build_region_tasks(spec, [segment(first=0, last=29)])
        self.assertEqual([(item.first_frame, item.last_frame) for item in tasks], [(0, 9), (10, 19), (20, 29)])

    def test_benchmark_range_keeps_full_shot_as_temporal_context(self):
        spec = clean.VideoSpec(200, 100, 30.0, 20, (10,))

        tasks = clean.build_region_tasks(
            spec,
            [segment(first=0, last=19)],
            range_start=12,
            range_end=14,
        )

        self.assertEqual(len(tasks), 1)
        self.assertEqual((tasks[0].first_frame, tasks[0].last_frame), (12, 14))
        self.assertEqual((tasks[0].shot_start, tasks[0].shot_end), (10, 19))

    def test_task_timing_padding_stops_at_range_and_shot_edges(self):
        task = clean.RegionTask(1, 12, 14, 10, 19, [segment(first=12, last=14)])

        tasks = clean.pad_region_task_timing(
            [task],
            padding_frames=3,
            range_start=11,
            range_end=16,
        )

        self.assertEqual((tasks[0].first_frame, tasks[0].last_frame), (11, 16))

    def test_legacy_grouping_keeps_near_tracks_together(self):
        spec = clean.VideoSpec(500, 300, 30.0, 20, ())
        values = [
            segment("a", box=bbox(20, 20, 80, 30)),
            segment("b", box=bbox(98, 25, 60, 30)),
            segment("c", box=bbox(350, 220, 60, 30)),
        ]
        tasks = clean.build_region_tasks(spec, values, isolate_segment_rois=False)
        self.assertEqual(len(tasks), 2)
        self.assertEqual(sorted(len(item.segments) for item in tasks), [1, 2])

    def test_distinct_static_tracks_are_isolated_by_default(self):
        spec = clean.VideoSpec(500, 300, 30.0, 20, ())
        values = [
            segment("a", box=bbox(20, 20, 80, 30)),
            segment("b", box=bbox(98, 25, 60, 30)),
        ]

        tasks = clean.build_region_tasks(spec, values)

        self.assertEqual(len(tasks), 2)
        self.assertTrue(all(len(item.segments) == 1 for item in tasks))

    def test_distinct_motion_tracks_are_isolated_by_default(self):
        spec = clean.VideoSpec(500, 300, 30.0, 20, ())
        values = [
            segment(
                "a",
                keyframes=(
                    clean.BBoxKeyframe(0, bbox(20, 20, 80, 30)),
                    clean.BBoxKeyframe(9, bbox(80, 20, 80, 30)),
                ),
            ),
            segment(
                "b",
                keyframes=(
                    clean.BBoxKeyframe(0, bbox(98, 25, 60, 30)),
                    clean.BBoxKeyframe(9, bbox(158, 25, 60, 30)),
                ),
            ),
        ]

        tasks = clean.build_region_tasks(spec, values)

        self.assertEqual(len(tasks), 2)

    def test_sequential_captions_in_same_lane_are_coalesced(self):
        spec = clean.VideoSpec(500, 300, 30.0, 30, ())
        tasks = clean.build_region_tasks(
            spec,
            [
                segment("a", first=0, last=9, box=bbox(50, 80, 120, 30)),
                segment("b", first=12, last=20, box=bbox(70, 82, 140, 32)),
            ],
        )

        merged = clean.coalesce_region_tasks(
            tasks,
            spec=spec,
            enabled=True,
            max_gap_frames=3,
            max_model_pixels=76_800,
            min_model_text_height=24,
            context_ratio=1.0,
            motion_width_padding_ratio=0.16,
            static_width_padding_ratio=0.16,
        )

        self.assertEqual(len(merged), 1)
        self.assertEqual([item.segment_id for item in merged[0].segments], ["a", "b"])

    def test_sequential_captions_in_different_vertical_lanes_remain_separate(self):
        spec = clean.VideoSpec(500, 300, 30.0, 30, ())
        tasks = clean.build_region_tasks(
            spec,
            [
                segment("a", first=0, last=9, box=bbox(50, 20, 120, 30)),
                segment("b", first=10, last=20, box=bbox(70, 220, 140, 32)),
            ],
        )

        merged = clean.coalesce_region_tasks(
            tasks,
            spec=spec,
            enabled=True,
            max_gap_frames=12,
            max_model_pixels=76_800,
            min_model_text_height=24,
            context_ratio=1.0,
            motion_width_padding_ratio=0.16,
            static_width_padding_ratio=0.16,
        )

        self.assertEqual(len(merged), 2)

    def test_persistent_overlays_in_different_lanes_can_share_one_crop(self):
        spec = clean.VideoSpec(500, 300, 30.0, 30, ())
        tasks = clean.build_region_tasks(
            spec,
            [
                segment("a", first=0, last=20, box=bbox(50, 20, 120, 30)),
                segment("b", first=0, last=20, box=bbox(70, 220, 140, 32)),
            ],
        )

        merged = clean.coalesce_region_tasks(
            tasks,
            spec=spec,
            enabled=True,
            max_gap_frames=12,
            max_model_pixels=76_800,
            min_model_text_height=20,
            context_ratio=1.0,
            motion_width_padding_ratio=0.16,
            static_width_padding_ratio=0.16,
        )

        self.assertEqual(len(merged), 1)

    def test_coalescing_rejects_crop_that_makes_text_too_small(self):
        spec = clean.VideoSpec(1920, 1080, 30.0, 30, ())
        tasks = clean.build_region_tasks(
            spec,
            [
                segment("a", first=0, last=20, box=bbox(0, 100, 80, 24)),
                segment("b", first=0, last=20, box=bbox(1840, 102, 80, 24)),
            ],
        )

        merged = clean.coalesce_region_tasks(
            tasks,
            spec=spec,
            enabled=True,
            max_gap_frames=12,
            max_model_pixels=76_800,
            min_model_text_height=24,
            context_ratio=1.0,
            motion_width_padding_ratio=0.16,
            static_width_padding_ratio=0.16,
        )

        self.assertEqual(len(merged), 2)
        self.assertTrue(all(len(item.segments) == 1 for item in tasks))

    def test_long_motion_track_is_split_into_bounded_moving_tiles(self):
        spec = clean.VideoSpec(1440, 1080, 30.0, 20, ())
        moving = segment(
            last=19,
            box=bbox(100, 200, 1200, 100),
            keyframes=(
                clean.BBoxKeyframe(0, bbox(100, 200, 1200, 100)),
                clean.BBoxKeyframe(19, bbox(-100, 200, 1200, 100)),
            ),
        )
        tasks = clean.split_wide_region_tasks(
            clean.build_region_tasks(spec, [moving]),
            spec=spec,
            max_roi_width=720,
            context_ratio=1.0,
        )

        self.assertEqual(len(tasks), 3)
        self.assertEqual([item.tile_index for item in tasks], [0, 1, 2])
        self.assertTrue(all(item.tile_count == 3 for item in tasks))
        for task in tasks:
            crop_width, _, _ = clean.compute_crop_geometry(task, [0, 19], spec, 1.0)
            self.assertLessEqual(crop_width, 720)

    def test_long_static_track_stays_in_one_roi_by_default(self):
        spec = clean.VideoSpec(1440, 1080, 30.0, 20, ())
        static = segment(last=19, box=bbox(100, 200, 1200, 100))

        tasks = clean.split_wide_region_tasks(
            clean.build_region_tasks(spec, [static]),
            spec=spec,
            max_roi_width=720,
            context_ratio=1.0,
        )

        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].tile_count, 1)

    def test_offscreen_tile_uses_nearest_visible_crop_without_faking_a_mask(self):
        spec = clean.VideoSpec(200, 100, 30.0, 3, ())
        moving = segment(
            first=0,
            last=2,
            keyframes=(
                clean.BBoxKeyframe(0, bbox(20, 20, 120, 20)),
                clean.BBoxKeyframe(2, bbox(-160, 20, 120, 20)),
            ),
        )
        task = clean.RegionTask(
            1,
            0,
            2,
            0,
            2,
            [moving],
            x_fraction_start=0.0,
            x_fraction_end=0.5,
            tile_index=0,
            tile_count=2,
        )

        fallback = clean.nearest_bbox_union(task, 2, spec.width, spec.height)

        self.assertIsNotNone(fallback)
        self.assertEqual(clean.active_bboxes(task, 2, spec.width, spec.height), [])

    def test_static_and_moving_boxes_produce_dynamic_crop_origins(self):
        spec = clean.VideoSpec(500, 300, 30.0, 11, ())
        moving = segment(
            last=10,
            keyframes=(
                clean.BBoxKeyframe(0, bbox(20, 100, 60, 20)),
                clean.BBoxKeyframe(10, bbox(300, 100, 60, 20)),
            ),
        )
        task = clean.build_region_tasks(spec, [moving])[0]
        crop_width, _, origins = clean.compute_crop_geometry(task, list(range(11)), spec, 1.0)
        self.assertLess(crop_width, 200)
        self.assertLess(origins[0][0], origins[-1][0])


class MaskTests(unittest.TestCase):
    def test_adaptive_mask_uses_pixels_for_clear_text(self):
        image = np.full((80, 240, 3), 70, dtype=np.uint8)
        cv2.putText(image, "TEXT", (30, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        mask, fallback = clean.adaptive_text_mask(
            image,
            bbox(20, 15, 150, 50),
            dilation_ratio=0.05,
        )
        coverage = np.count_nonzero(mask) / (150 * 50)
        self.assertFalse(fallback)
        self.assertGreater(coverage, 0.05)
        self.assertLess(coverage, 0.9)

    def test_uniform_region_falls_back_to_bbox(self):
        image = np.full((50, 100, 3), 127, dtype=np.uint8)
        mask, fallback = clean.adaptive_text_mask(
            image,
            bbox(10, 10, 40, 20),
            dilation_ratio=0.0,
        )
        self.assertTrue(fallback)
        self.assertEqual(int(mask[15, 20]), 255)

    def test_hybrid_mask_expands_clear_glyphs_without_filling_bbox(self):
        image = np.full((80, 240, 3), 70, dtype=np.uint8)
        cv2.putText(image, "TEXT", (30, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        adaptive, _ = clean.adaptive_text_mask(
            image,
            bbox(20, 15, 150, 50),
            dilation_ratio=0.05,
        )
        hybrid, fallback = clean.hybrid_text_mask(
            image,
            bbox(20, 15, 150, 50),
            dilation_ratio=0.05,
        )

        self.assertFalse(fallback)
        self.assertGreater(np.count_nonzero(hybrid), np.count_nonzero(adaptive))
        self.assertLess(np.count_nonzero(hybrid), 150 * 50)

    def test_archived_mask_is_gated_to_the_current_tile(self):
        task = clean.RegionTask(
            1,
            0,
            0,
            0,
            0,
            [segment(box=bbox(10, 10, 80, 20), first=0, last=0)],
            x_fraction_start=0.0,
            x_fraction_end=0.5,
            tile_index=0,
            tile_count=2,
        )
        archived = np.zeros((60, 120), dtype=np.uint8)
        archived[10:30, 10:90] = 255

        gated = clean.gate_archived_masks_to_task(
            task,
            [0],
            [archived],
            [(0, 0)],
            video_width=120,
            video_height=60,
            padding=0,
        )[0]

        self.assertEqual(int(gated[15, 20]), 255)
        self.assertEqual(int(gated[15, 70]), 0)

    def test_archived_mask_dilation_covers_outline_outside_source_mask(self):
        archived = np.zeros((30, 60), dtype=np.uint8)
        archived[10:20, 20:40] = 255

        expanded = clean.dilate_archived_masks([archived], 4)[0]

        self.assertEqual(int(expanded[15, 16]), 255)
        self.assertEqual(int(expanded[5, 20]), 0)

    def test_motion_lookahead_unions_current_and_future_position(self):
        moving = segment(
            first=0,
            last=3,
            keyframes=(
                clean.BBoxKeyframe(0, bbox(50, 10, 20, 10)),
                clean.BBoxKeyframe(3, bbox(20, 10, 20, 10)),
            ),
        )
        task = clean.RegionTask(1, 0, 3, 0, 3, [moving])

        mask = clean.tracking_safety_masks(
            task,
            [0],
            [(0, 0)],
            crop_width=100,
            crop_height=40,
            video_width=100,
            video_height=40,
            lookahead_frames=3,
            motion_width_padding_ratio=0.25,
        )[0]

        self.assertEqual(int(mask[15, 15]), 255)
        self.assertEqual(int(mask[15, 25]), 255)
        self.assertEqual(int(mask[15, 45]), 255)
        self.assertEqual(int(mask[15, 65]), 255)
        self.assertEqual(int(mask[15, 10]), 0)

    def test_motion_lookbehind_covers_trailing_edge(self):
        moving = segment(
            first=0,
            last=3,
            keyframes=(
                clean.BBoxKeyframe(0, bbox(60, 10, 20, 10)),
                clean.BBoxKeyframe(3, bbox(20, 10, 20, 10)),
            ),
        )
        task = clean.RegionTask(1, 0, 3, 0, 3, [moving])

        mask = clean.tracking_safety_masks(
            task,
            [2],
            [(0, 0)],
            crop_width=100,
            crop_height=40,
            video_width=100,
            video_height=40,
            lookahead_frames=0,
            lookbehind_frames=2,
        )[0]

        self.assertEqual(int(mask[15, 75]), 255)
        self.assertEqual(int(mask[15, 35]), 255)
        self.assertEqual(int(mask[15, 25]), 0)

    def test_crop_contains_tracking_safety_bbox(self):
        moving = segment(
            first=0,
            last=3,
            keyframes=(
                clean.BBoxKeyframe(0, bbox(60, 10, 20, 10)),
                clean.BBoxKeyframe(3, bbox(20, 10, 20, 10)),
            ),
        )
        task = clean.RegionTask(1, 0, 3, 0, 3, [moving])
        spec = clean.VideoSpec(
            width=100,
            height=40,
            fps=30.0,
            total_frames=4,
            shot_boundaries=(),
        )

        crop_width, _, origins = clean.compute_crop_geometry(
            task,
            [2],
            spec,
            0.0,
            motion_lookbehind_frames=2,
        )

        self.assertLessEqual(origins[0][0], 33)
        self.assertGreaterEqual(origins[0][0] + crop_width, 80)

    def test_static_safety_mask_expands_underestimated_width(self):
        value = segment(first=0, last=0, box=bbox(20, 10, 40, 10))
        task = clean.RegionTask(1, 0, 0, 0, 0, [value])

        mask = clean.tracking_safety_masks(
            task,
            [0],
            [(0, 0)],
            crop_width=100,
            crop_height=40,
            video_width=100,
            video_height=40,
            lookahead_frames=3,
            static_width_padding_ratio=0.25,
        )[0]

        self.assertEqual(int(mask[15, 10]), 255)
        self.assertEqual(int(mask[15, 69]), 255)
        self.assertEqual(int(mask[15, 5]), 0)

    def test_backend_safety_mask_can_extend_geometry_into_context_frames(self):
        value = segment(first=5, last=9, box=bbox(20, 10, 40, 10))
        task = clean.RegionTask(1, 5, 9, 0, 12, [value])
        kwargs = dict(
            task=task,
            global_frames=[3],
            origins=[(0, 0)],
            crop_width=100,
            crop_height=40,
            video_width=100,
            video_height=40,
            lookahead_frames=3,
            static_width_padding_ratio=0.25,
        )

        alpha_mask = clean.tracking_safety_masks(**kwargs)[0]
        backend_mask = clean.tracking_safety_masks(**kwargs, extend_timing=True)[0]

        self.assertFalse(np.any(alpha_mask))
        self.assertEqual(int(backend_mask[15, 20]), 255)

    def test_alpha_safety_mask_can_pad_late_segment_start(self):
        value = segment(first=5, last=9, box=bbox(20, 10, 40, 10))
        task = clean.RegionTask(1, 5, 9, 0, 12, [value])

        mask = clean.tracking_safety_masks(
            task,
            [3],
            [(0, 0)],
            crop_width=100,
            crop_height=40,
            video_width=100,
            video_height=40,
            lookahead_frames=3,
            static_width_padding_ratio=0.25,
            timing_padding_frames=2,
        )[0]

        self.assertEqual(int(mask[15, 20]), 255)

    def test_temporal_union_respects_shifted_crop_origin(self):
        left = np.zeros((20, 40), dtype=np.uint8)
        right = np.zeros_like(left)
        left[8:12, 10:14] = 255
        right[8:12, 8:12] = 255
        stable = clean.stabilize_masks([left, right], [(0, 0), (2, 0)], [True, True])
        self.assertEqual(int(stable[0][9, 10]), 255)
        self.assertEqual(int(stable[1][9, 8]), 255)

    def test_temporal_union_does_not_extend_inactive_timing(self):
        active = np.full((10, 10), 255, dtype=np.uint8)
        empty = np.zeros_like(active)
        stable = clean.stabilize_masks([active, empty], [(0, 0), (0, 0)], [True, False])
        self.assertFalse(np.any(stable[1]))


class BackendOutputTests(unittest.TestCase):
    def test_apply_patch_skips_backend_image_when_mask_is_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask_path = root / "mask.png"
            cv2.imwrite(str(mask_path), np.zeros((20, 40), dtype=np.uint8))
            frame = np.zeros((30, 50, 3), dtype=np.uint8)
            operation = clean.PatchOperation(
                frame=0,
                image_path=root / "missing.png",
                mask_path=mask_path,
                origin_x=5,
                origin_y=5,
                crop_width=40,
                crop_height=20,
            )

            clean.apply_patch(frame, operation)

        self.assertFalse(np.any(frame))

    def test_apply_patch_blends_only_nonzero_alpha_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "model.png"
            mask_path = root / "mask.png"
            cv2.imwrite(str(image_path), np.full((10, 20, 3), 120, dtype=np.uint8))
            mask = np.zeros((20, 40), dtype=np.uint8)
            mask[4:10, 7:18] = 255
            cv2.imwrite(str(mask_path), mask)
            frame = np.zeros((30, 50, 3), dtype=np.uint8)
            operation = clean.PatchOperation(
                frame=0,
                image_path=image_path,
                mask_path=mask_path,
                origin_x=5,
                origin_y=5,
                crop_width=40,
                crop_height=20,
            )

            clean.apply_patch(frame, operation)

        self.assertAlmostEqual(float(frame[9:15, 12:23].mean()), 120.0, delta=1.0)
        self.assertFalse(np.any(frame[:9]))
        self.assertFalse(np.any(frame[:, :12]))

    def test_apply_patch_resizes_worker_frame_in_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "model.png"
            mask_path = root / "mask.png"
            cv2.imwrite(str(image_path), np.full((10, 20, 3), 120, dtype=np.uint8))
            cv2.imwrite(str(mask_path), np.full((20, 40), 255, dtype=np.uint8))
            frame = np.zeros((30, 50, 3), dtype=np.uint8)
            operation = clean.PatchOperation(
                frame=0,
                image_path=image_path,
                mask_path=mask_path,
                origin_x=5,
                origin_y=5,
                crop_width=40,
                crop_height=20,
            )

            clean.apply_patch(frame, operation)

        self.assertAlmostEqual(float(frame[5:25, 5:45].mean()), 120.0, delta=1.0)
        self.assertEqual(int(frame[0, 0, 0]), 0)

    def test_run_propainter_uses_persistent_session_when_available(self):
        class FakeSession:
            def __init__(self):
                self.request = None

            def run_job(self, **kwargs):
                self.request = kwargs
                kwargs["result_dir"].mkdir(parents=True)
                return kwargs["result_dir"]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "inference_propainter.py").write_text("# fixture", encoding="utf-8")
            frame_dir = root / "input"
            mask_dir = root / "masks"
            frame_dir.mkdir()
            mask_dir.mkdir()
            session = FakeSession()
            result = clean.run_propainter(
                frame_dir,
                mask_dir,
                root / "output",
                root=root,
                python=Path("python"),
                device="cuda:0",
                fp16=True,
                model_width=320,
                model_height=192,
                neighbor_length=5,
                ref_stride=15,
                subvideo_length=20,
                raft_iterations=20,
                fps=30.0,
                session=session,
            )

        self.assertEqual(result.name, "frames")
        self.assertEqual(session.request["width"], 320)
        self.assertEqual(session.request["subvideo_length"], 20)

    def test_propainter_four_digit_frame_names_are_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(3):
                (root / f"{index:04d}.png").write_bytes(b"png")
            frames = clean.list_backend_frames(root, 3)
        self.assertEqual([path.name for path in frames], ["0000.png", "0001.png", "0002.png"])

    def test_missing_backend_frame_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "0000.png").write_bytes(b"png")
            (root / "0002.png").write_bytes(b"png")
            with self.assertRaises(clean.BackendError):
                clean.list_backend_frames(root, 3)

    def test_model_sized_backend_frame_is_restored_to_crop_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "0000.png"
            cv2.imwrite(str(path), np.full((12, 16, 3), 100, dtype=np.uint8))

            restored = clean.load_backend_frame(path, 40, 30)

        self.assertEqual(restored.shape, (30, 40, 3))
        self.assertAlmostEqual(float(restored.mean()), 100.0, delta=1.0)


class InpaintArchiveTests(unittest.TestCase):
    @staticmethod
    def write_archive(path, manifest, masks=()):
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("manifest.json", json.dumps(manifest))
            for index, mask in enumerate(masks):
                archive.writestr(
                    f"masks/{index:04d}.png",
                    cv2.imencode(".png", mask)[1].tobytes(),
                )

    def test_archive_masks_map_relative_indexes_to_source_frames(self):
        manifest = {
            "type": "openreel-inpaint-assets-v1",
            "video": {
                "width": 20,
                "height": 10,
                "frame_rate": 30.0,
                "total_frames": 20,
            },
            "range": {
                "source_start_frame": 10,
                "source_end_frame_exclusive": 12,
                "archive_frame_count": 2,
            },
            "layout": {"mask_pattern": "masks/%04d.png"},
        }
        first = np.zeros((10, 20), dtype=np.uint8)
        second = np.zeros_like(first)
        second[2:6, 8:14] = 255
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "assets.zip"
            self.write_archive(path, manifest, (first, second))
            spec = clean.VideoSpec(20, 10, 30.0, 20, ())
            assets = clean.load_inpaint_assets(path, spec)
            masks, active = clean.read_archived_crop_masks(
                assets,
                [10, 11],
                [(5, 0), (5, 0)],
                10,
                10,
            )

        self.assertEqual(active, [False, True])
        self.assertFalse(np.any(masks[0]))
        self.assertEqual(int(masks[1][3, 4]), 255)

    def test_archive_from_a_different_video_is_rejected(self):
        manifest = {
            "type": "openreel-inpaint-assets-v1",
            "video": {
                "width": 20,
                "height": 10,
                "frame_rate": 25.0,
                "total_frames": 20,
            },
            "range": {
                "source_start_frame": 0,
                "source_end_frame_exclusive": 1,
                "archive_frame_count": 1,
            },
            "layout": {"mask_pattern": "masks/%04d.png"},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "assets.zip"
            self.write_archive(path, manifest)
            spec = clean.VideoSpec(20, 10, 30.0, 20, ())

            with self.assertRaisesRegex(clean.CleanVideoError, "frame count/FPS"):
                clean.load_inpaint_assets(path, spec)


class TimelineLoadingTests(unittest.TestCase):
    def test_motion_cover_bbox_has_priority(self):
        payload = {
            "video": {"width": 100, "height": 80, "frame_rate": 25, "total_frames": 10},
            "analysis": {"shot_boundaries": []},
            "segments": [
                {
                    "id": "ocr_001",
                    "text": "字",
                    "first_visible_frame": 0,
                    "last_visible_frame": 9,
                    "cover_bbox": {"x": 0, "y": 10, "width": 20, "height": 10},
                    "bbox_keyframes": [
                        {
                            "frame": 0,
                            "cover_bbox": {"x": 0, "y": 10, "width": 20, "height": 10},
                            "motion_cover_bbox": {"x": -20, "y": 10, "width": 40, "height": 10},
                        },
                        {
                            "frame": 9,
                            "cover_bbox": {"x": 80, "y": 10, "width": 20, "height": 10},
                            "motion_cover_bbox": {"x": 80, "y": 10, "width": 40, "height": 10},
                        },
                    ],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "timeline.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            _, values = clean.load_timeline(path)
        self.assertEqual(values[0].bbox_at(0), bbox(-20, 10, 40, 10))


class RetryTests(unittest.TestCase):
    def test_none_disables_automatic_fallback(self):
        args = argparse.Namespace(engine="propainter", fallback_engine="none")
        self.assertEqual(clean.fallback_backends(args), ["propainter"])

    def test_missing_backend_executable_is_reported_as_backend_error(self):
        with self.assertRaises(clean.BackendError):
            clean.stream_subprocess(["definitely-missing-openreel-command"], cwd=None)

    def test_propainter_oom_splits_large_core_chunk(self):
        args = argparse.Namespace(
            engine="propainter",
            fallback_engine="lama",
            retry_model_pixels=57_600,
            max_model_pixels=76_800,
            retry_chunk_frames=12,
        )
        task = clean.RegionTask(1, 0, 19, 0, 30, [segment(last=19)])
        spec = clean.VideoSpec(100, 80, 30.0, 31, ())
        stats = clean.RunStats()
        calls = []

        def fake_once(**kwargs):
            calls.append((kwargs["core_start"], kwargs["core_end"], kwargs["backend"]))
            if len(calls) == 1:
                raise clean.BackendError("CUDA out of memory", out_of_memory=True)
            return []

        with mock.patch.object(clean, "process_chunk_once", side_effect=fake_once):
            result = clean.process_chunk_with_retry(
                args=args,
                task=task,
                core_start=0,
                core_end=19,
                spec=spec,
                workspace=Path("work"),
                patch_root=Path("patches"),
                stats=stats,
            )
        self.assertEqual(result, [])
        self.assertEqual(calls, [(0, 19, "propainter"), (0, 9, "propainter"), (10, 19, "propainter")])
        self.assertEqual(stats.oom_retries, 1)


if __name__ == "__main__":
    unittest.main()
