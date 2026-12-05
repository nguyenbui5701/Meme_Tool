"""Offline observer checks with synthetic inputs and the actual canonical stages."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from diagnostics import task001_b3_runtime_receipt as receipt
from test_ocr_task001_row_visibility_integration import MIX, ONSET, TOTAL, late_group, run_fixture
from test_ocr_task001_track_protection import M7, LEFT, RIGHT, edge, obs, track
import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


class PassiveB3ReceiptTests(unittest.TestCase):
    def test_actual_synthetic_pipeline_keeps_output_calls_and_state(self):
        baseline, baseline_calls, baseline_trace = run_fixture(late_group, (ONSET, MIX, 16))
        entries, frames, errors = [], [], []
        with receipt.observe(receipt.CANONICAL, receipt.HELPER, entries.append,
                             lambda number, pixels: frames.append(int(pixels[-1, -1, 0])), errors):
            current, calls, trace = run_fixture(late_group, (ONSET, MIX, 16))
        self.assertEqual(errors, [])
        self.assertEqual(calls, baseline_calls)
        self.assertEqual(current, baseline)
        self.assertEqual(trace, baseline_trace)
        self.assertEqual(frames, list(range(TOTAL)))
        self.assertEqual([r["frame"] for r in entries if r["kind"] == "ordinary_ocr_frame"], calls)
        self.assertEqual([r["frame"] for r in entries if r["kind"] == "frame_output"], frames)
        self.assertTrue(any(r["kind"] == "frame_input" and r["mode"] == "reuse" for r in entries))
        exported = [r for r in entries if r["kind"] == "serialized"]
        self.assertEqual(exported, [{"kind": "serialized", "payload": baseline}])
        self.assertEqual(sum(r["kind"] == "validator" for r in entries), 1)

    def test_actual_edge_verdict_and_projection_observed_without_extra_calls(self):
        full = track("full", LEFT + RIGHT, 12, 17, (14, 90, 150, 32), [
            obs(f, (14 + (f - 12) * 14, 90, 150, 32)) for f in range(12, 18)
        ])
        part = track("part", RIGHT, 9, 11, (0, 90, 75, 32), [
            obs(f, (0, 90, 75 + (f - 9) * 14, 32)) for f in range(9, 12)
        ])
        for specimen, verdict in ((part, True), (deepcopy(part), False)):
            if not verdict:
                specimen.observations = [
                    obs(o.frame, (0, 90, 75, 32), source="fragment_projection") for o in specimen.observations
                ]
            inputs = [specimen, full]
            expected = edge(deepcopy(inputs), M7)
            entries, errors = [], []
            original = ocr.project_fragment_onto_canonical_track
            with receipt.observe(receipt.CANONICAL, receipt.HELPER, entries.append, lambda *_: None, errors):
                result = edge(deepcopy(inputs), M7)
            self.assertIs(ocr.project_fragment_onto_canonical_track, original)
            self.assertEqual(result, expected)
            self.assertEqual(errors, [])
            votes = [r["result"] for r in entries if r.get("gate") == "supports_transition"]
            self.assertTrue(votes)
            self.assertEqual(set(votes), {verdict})
            projections = [r for r in entries if r.get("gate") == "project_fragment_onto_canonical_track"]
            self.assertEqual(len(projections), int(verdict))

    def test_launch_preserves_arguments_return_and_exception_identity(self):
        original_argv = sys.argv
        argv = ["canonical", "--example"]
        sentinel = object()
        exception = SystemExit(7)
        for reject in (False, True):
            calls = []

            def run(path, *, run_name):
                self.assertIs(sys.argv, argv)
                calls.append((path, run_name))
                if reject:
                    raise exception
                return sentinel

            with patch.object(receipt, "CANONICAL", Path(__file__)):
                if reject:
                    with self.assertRaises(SystemExit) as raised:
                        receipt.launch(receipt.CANONICAL, receipt.HELPER, argv, lambda _: None,
                                       lambda *_: None, [], run=run)
                    self.assertIs(raised.exception, exception)
                else:
                    self.assertIs(receipt.launch(receipt.CANONICAL, receipt.HELPER, argv, lambda _: None,
                                                  lambda *_: None, [], run=run), sentinel)
                self.assertEqual(calls, [(str(receipt.CANONICAL), "__main__")])
            self.assertIs(sys.argv, original_argv)
            self.assertIsNone(sys.getprofile())

    def test_sink_failure_is_reported_without_mutating_pipeline(self):
        errors = []

        def fail(_):
            raise OSError("synthetic sink error")

        with receipt.observe(receipt.CANONICAL, receipt.HELPER, fail, lambda *_: None, errors):
            actual, calls, _ = run_fixture(late_group, (ONSET, MIX, 16))
        normal, normal_calls, _ = run_fixture(late_group, (ONSET, MIX, 16))
        self.assertEqual(actual, normal)
        self.assertEqual(calls, normal_calls)
        self.assertTrue(any("synthetic sink error" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
