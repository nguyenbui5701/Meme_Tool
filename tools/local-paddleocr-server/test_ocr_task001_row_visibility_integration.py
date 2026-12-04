"""Synthetic media/model inputs; the actual canonical CLI and downstream run."""

from contextlib import ExitStack
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr
from task001_row_visibility import RowVisibility
from build_capcut_project import install_project, load_chatgpt_translations, VideoProbe
from localize_capcut_draft import ocr_timerange_tuple, validated_ocr_segments
from validate_capcut_keyframe_draft import repair_draft
from test_build_capcut_project import make_meta, make_translations_payload
from test_ocr_frame_reader import Capture
from test_localize_capcut_draft import make_draft
from test_ocr_task001_row_visibility import UPPER, LOWER, preblock


TOTAL = 24
ONSET = 8
MIX = 10
SPLIT_WITNESS = tuple(preblock(1546)[i] for i in (1, 2))
GROUP_WITNESS = tuple(preblock(1548)[i] for i in (1, 2))
FIXTURE_ARGS = (
    "--ocr-scale", "1.0", "--sample-step-frames", "1", "--no-rotated-label-recovery", "--no-small-text-roi-pass",
    "--no-bridge-missing-text-gaps", "--no-motion-template-tracking", "--min-region-contrast", "0",
)


class PipelineHold(AssertionError):
    def __init__(self, status, trace, message):
        super().__init__(f"Canonical CLI exited {status}: {message}")
        self.trace = trace


def run_fixture(readings, changed, *, tracking="keyframes", extra=(), cuts=()):
    geometry = (1440, 1080)
    frames = []
    for f in range(TOTAL):
        level = 60 + 4 * sum(point <= f for point in changed) + 60 * sum(point <= f for point in cuts)
        pixels = np.full((geometry[1], geometry[0], 3), level, np.uint8)
        pixels[-1, -1] = f  # Sent to the mocked OCR, outside the caption region.
        frames.append(pixels)
    capture = Capture(frames)
    calls = []
    trace = {}

    def recognize(rgb, *, cls):
        f = int(rgb[-1, -1, 0])
        calls.append(f)
        return [[(d.polygon, (d.text, d.confidence)) for d in readings(f)]]

    def watch(name):
        original = getattr(ocr, name)

        def observed(*args, **kwargs):
            output = original(*args, **kwargs)
            if name == "group_nearby_multiline_blocks":
                trace.setdefault(name, []).append([(d.frame, d.text, d.bbox) for d in output])
            elif name == "collect_video_detections":
                trace[name] = [(d.frame, d.text, d.source, d.bbox) for d in output[0]]
            else:
                trace[name] = [(d.text, d.first_frame, d.last_frame, d.anchor_bbox) for d in output]
            return output
        return observed

    with TemporaryDirectory() as temp, ExitStack() as setup:
        source = Path(temp) / "synthetic.mp4"
        source.touch()
        output = Path(temp) / "timeline.json"
        metadata = ocr.VideoMetadata(source.name, *geometry, 30, TOTAL, TOTAL / 30)
        setup.enter_context(patch.object(sys, "argv", [
            "ocr", str(source), "--output", str(output), "--tracking-mode", tracking,
            "--motion-profile", "smooth", *FIXTURE_ARGS, *extra,
        ]))
        model = SimpleNamespace(ocr=recognize)
        setup.enter_context(patch.dict(sys.modules, {"paddleocr": SimpleNamespace(PaddleOCR=lambda **_: model)}))
        setup.enter_context(patch.object(ocr, "read_video_metadata", return_value=metadata))
        setup.enter_context(patch.object(ocr.cv2, "VideoCapture", return_value=capture))
        setup.enter_context(patch("sys.stdout", io.StringIO()))
        err = setup.enter_context(patch("sys.stderr", io.StringIO()))
        for stage in ("group_nearby_multiline_blocks", "collect_video_detections", "merge_detections",
                      "coalesce_canonical_caption_layouts", "coalesce_stationary_overlay_segments",
                      "coalesce_persistent_static_overlays",
                      "trim_multiline_child_duplicates"):
            setup.enter_context(patch.object(ocr, stage, side_effect=watch(stage)))
        status = ocr.main()
        if status != 0:
            raise PipelineHold(status, trace, err.getvalue())
        timeline = json.loads(output.read_text(encoding="utf-8"))
    return timeline, calls, trace


def late_group(frame):
    if frame < ONSET:
        return SPLIT_WITNESS[:1]
    return SPLIT_WITNESS if frame < MIX else GROUP_WITNESS


def moving_rows(frame):
    source = late_group(frame)
    if len(source) == 1:
        return source
    upper, lower = source
    dx = 6 * (frame - ONSET)
    return upper, replace(lower, polygon=tuple((x + dx, y) for x, y in lower.polygon))


def real_gap(frame):
    return SPLIT_WITNESS[:1] if 14 <= frame < 20 else late_group(frame)


def active_rows(timeline, frame):
    return sorted(row for d in timeline["segments"]
                  if d["first_visible_frame"] <= frame <= d["last_visible_frame"]
                  for row in d["text"].splitlines())


class RowVisibilityIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.timeline, cls.calls, cls.trace = run_fixture(late_group, (ONSET, MIX, 16))

    def test_archived_geometry_reaches_proposed_group_and_actual_reuse(self):
        proposals = self.trace["group_nearby_multiline_blocks"]
        self.assertEqual([t for f, t, _ in next(items for items in proposals if items[0][0] == ONSET)],
                         [UPPER, LOWER])
        self.assertEqual([t for f, t, _ in next(items for items in proposals if items[0][0] == MIX)],
                         [UPPER + "\n" + LOWER])
        self.assertEqual(self.calls, [0, 3, ONSET, MIX, 16])
        collected = self.trace["collect_video_detections"]
        self.assertTrue(any(f == MIX + 1 and src == "reuse" for f, _, src, _ in collected))

    def test_late_row_never_takes_the_established_rows_lifetime_or_bbox(self):
        timeline = self.timeline
        for f in range(TOTAL):
            expected = [UPPER] if f < ONSET else sorted((UPPER, LOWER))
            self.assertEqual(active_rows(timeline, f), expected, f"active rows at {f}")
        segments = {segment["text"]: segment for segment in timeline["segments"]}
        self.assertEqual(set(segments), {UPPER, LOWER})
        self.assertEqual((segments[UPPER]["first_visible_frame"], segments[UPPER]["last_visible_frame"]),
                         (0, TOTAL - 1))
        self.assertEqual((segments[LOWER]["first_visible_frame"], segments[LOWER]["last_visible_frame"]),
                         (ONSET, TOTAL - 1))
        self.assertLess(segments[UPPER]["text_bbox"]["y"] + segments[UPPER]["text_bbox"]["height"],
                        segments[LOWER]["text_bbox"]["y"])

    def test_coextensive_layout_remains_one_translation_unit(self):
        timeline, calls, _ = run_fixture(lambda _: GROUP_WITNESS, (MIX, 16))
        self.assertEqual(calls, [0, 3, MIX, 16])
        self.assertEqual([(d["text"], d["first_visible_frame"], d["last_visible_frame"])
                          for d in timeline["segments"]], [(UPPER + "\n" + LOWER, 0, TOTAL - 1)])

    def test_canonical_run_is_deterministic(self):
        other, calls, _ = run_fixture(late_group, (ONSET, MIX, 16))
        self.assertEqual(other, self.timeline)
        self.assertEqual(calls, self.calls)

    def test_late_grouped_row_can_be_a_staged_reveal(self):
        timeline, _, _ = run_fixture(lambda f: SPLIT_WITNESS[:1] if f < ONSET else GROUP_WITNESS,
                                     (ONSET, MIX, 16))
        self.assertEqual([(d["text"], d["first_visible_frame"], d["last_visible_frame"])
                          for d in timeline["segments"]], [(UPPER, 0, 23), (LOWER, ONSET, 23)])

    def test_parent_dual_child_parent_and_one_frame_dropout(self):
        for hole in (False, True):
            with self.subTest(temporary_missing_row=hole):
                def observe(f):
                    if f == ONSET and hole:
                        return SPLIT_WITNESS[:1]
                    return SPLIT_WITNESS if ONSET <= f < 14 and not hole else GROUP_WITNESS
                timeline, _, _ = run_fixture(observe, (ONSET, ONSET + 1, 14, 16))
                self.assertEqual([(d["text"], d["first_visible_frame"], d["last_visible_frame"])
                                  for d in timeline["segments"]], [(UPPER + "\n" + LOWER, 0, 23)])

    def test_real_gap_in_protected_lower_row_is_not_filled(self):
        timeline, _, trace = run_fixture(real_gap, (ONSET, MIX, 14, 20))
        for f in range(TOTAL):
            self.assertEqual(active_rows(timeline, f),
                             sorted((UPPER, LOWER)) if ONSET <= f < 14 or f >= 20 else [UPPER])
        self.assertEqual([(a, b) for text, a, b, _ in trace["merge_detections"] if text == LOWER],
                         [(8, 13), (20, 23)])

    def test_new_shot_starts_a_new_coextensive_layout(self):
        timeline, _, _ = run_fixture(late_group, (ONSET, MIX), cuts=(16,))
        self.assertEqual([(d["text"], d["first_visible_frame"], d["last_visible_frame"])
                          for d in timeline["segments"]],
                         [(UPPER, 0, 15), (LOWER, 8, 15), (UPPER + "\n" + LOWER, 16, 23)])

    def test_noncanonical_collector_still_uses_original_layout(self):
        _, calls, trace = run_fixture(late_group, (ONSET, MIX, 16), tracking="static")
        collected = trace["collect_video_detections"]
        self.assertIn(UPPER + "\n" + LOWER, [t for f, t, _, _ in collected if f == MIX + 1])
        self.assertTrue(calls)

    def test_same_text_speaker_at_another_position_is_preserved(self):
        alternate = replace(SPLIT_WITNESS[0], polygon=((120, 550), (630, 550), (630, 620), (120, 620)))
        timeline, _, _ = run_fixture(lambda f: (*late_group(f), alternate), (ONSET, MIX, 16))
        upper = [d for d in timeline["segments"] if d["text"] == UPPER]
        self.assertEqual([(d["first_visible_frame"], d["last_visible_frame"]) for d in upper],
                         [(0, 23), (0, 23)])
        self.assertGreater(abs(upper[0]["text_bbox"]["y"] - upper[1]["text_bbox"]["y"]), 450)

    def test_moving_rows_pass_exact_source_capcut_contract(self):
        timeline, calls, _ = run_fixture(moving_rows, range(1, 21))
        self.assertEqual(calls, list(range(21)))
        rows = validated_ocr_segments(timeline)
        self.assertEqual(len(rows), 2)
        lower = next(d for d in rows if d["text"] == LOWER)
        self.assertEqual(lower["first_visible_frame"], ONSET)
        self.assertGreaterEqual(len(lower["bbox_keyframes"]), 2)
        payload = make_translations_payload(timeline)
        invalid = json.loads(json.dumps(payload))
        next(r for r in invalid["translations"] if r["id"] == lower["id"])["sourceText"] = UPPER + "\n" + LOWER
        with self.assertRaisesRegex(ValueError, "sourceText does not match"):
            load_chatgpt_translations(timeline, invalid, safety_profile="multi-platform")
        translations = load_chatgpt_translations(timeline, payload, safety_profile="multi-platform")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            template, projects = root / "template", root / "projects"
            template.mkdir()
            projects.mkdir()
            video = root / timeline["video"]["filename"]
            video.write_bytes(b"synthetic")
            (template / "draft_content.json").write_text(json.dumps(make_draft()), encoding="utf-8")
            (template / "draft_meta_info.json").write_text(json.dumps(make_meta()), encoding="utf-8")
            with patch("build_capcut_project.write_project_cover", side_effect=lambda _, dest: dest.write_bytes(b"jpeg")):
                project = install_project(timeline, translations, VideoProbe(video, 1440, 1080, 30, 24, .8, 0, True),
                                          template_project=template, project_root=projects, project_name="fixture",
                                          style_material_id=None, background_cover_mode="ocr")
            draft = json.loads((project / "draft_content.json").read_text(encoding="utf-8"))
        localized = [d for track in draft["tracks"] for d in track["segments"] if d.get("raw_segment_id")]
        self.assertCountEqual([d["raw_segment_id"] for d in localized], [d["id"] for d in rows])
        target = next(d for d in localized if d["raw_segment_id"] == lower["id"])
        interval = target["target_timerange"]
        self.assertEqual((interval["start"], interval["duration"]), ocr_timerange_tuple(lower, 30))
        self.assertEqual(interval["start"], 266667)
        self.assertTrue(target["common_keyframes"])
        validation = repair_draft(timeline, draft, fix_keyframes=False, fit_text=False, minimum_font_scale=.75)
        self.assertEqual(validation["matchedSegmentCount"], 2)
        self.assertEqual(validation["missingSegmentCount"], 0)

    def test_ambiguous_and_unlinked_reuse_do_not_create_row_support(self):
        state = RowVisibility(metadata=ocr.VideoMetadata("synthetic.mp4", 1440, 1080, 30, 24, .8),
                              sample_step=1, max_gap=4, text_key=ocr.normalize_text,
                              iou=ocr.bbox_iou, min_iou=.12)
        first = replace(SPLIT_WITNESS[0], frame=0)
        state.fresh([first], [(first, (first,))], 0, 1)
        faithful = replace(first, frame=1, source="reuse", polygon=())
        state.reuse([faithful], 1, 1)
        support, = state.support.values()
        self.assertEqual((support[-1].predecessor, support[-1].provenance), (0, "reuse"))
        self.assertIs(support[-1].row, first)
        state.reuse([replace(faithful, frame=2, confidence=.55)], 2, 1)
        self.assertEqual(len(support), 2)
        ambiguous = [replace(first, frame=3), replace(first, frame=3, confidence=.97)]
        state.fresh(ambiguous, [(item, (item,)) for item in ambiguous], 3, 1)
        self.assertEqual(len(state.support), 1)
        self.assertEqual(len(state.proposals[3]), 2)


if __name__ == "__main__":
    unittest.main()
