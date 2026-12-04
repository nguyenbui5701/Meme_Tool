"""Offline tests for the passive receipt. No real decoder or OCR model runs."""

import sys
import unittest
from unittest.mock import patch

from diagnostics import task001_export_ownership_receipt as diag
from task001_row_visibility import RowVisibility
from test_ocr_task001_export_ownership import LOWER, META, NEAR, UPPER, cross_shot, draft, fresh, simultaneous, visibility
from test_ocr_task001_row_visibility_integration import ONSET, MIX, late_group, run_fixture
import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


def observe(original=RowVisibility.validate, emit=None):
    records = []
    run = {"validator_calls": 0, "ledger_writes": 0, "capture_errors": []}
    wrapped = diag.receipt_wrapper(original, RowVisibility._validate_owned_interval,
                                   records.append if emit is None else emit, run)
    return wrapped, records, run


class PassiveOwnershipReceiptTests(unittest.TestCase):
    def test_actual_validator_keeps_pass_inputs_and_geometry_call_sequence(self):
        state, _, exported = simultaneous()
        calls = []

        def bbox(segment, frame):
            calls.append((id(segment), frame))
            return ocr.segment_cover_bbox_at_frame(segment, frame)

        baseline = RowVisibility.validate(state, exported, bbox)
        expected_calls = calls[:]
        calls.clear()
        before = diag.state_digest(state, exported)
        wrapped, records, run = observe()
        self.assertIs(wrapped(state, exported, bbox), baseline)
        self.assertEqual(expected_calls, calls)
        self.assertEqual(before, diag.state_digest(state, exported))
        self.assertEqual(run, {"validator_calls": 1, "ledger_writes": 1, "capture_errors": []})
        result, = records
        self.assertTrue(result["unchanged"])
        self.assertEqual(result["profile_errors"], [])
        self.assertEqual(result["bbox_evaluations"], len(calls))
        self.assertEqual(result["verdict"]["outcome"], "ACCEPT")
        self.assertEqual(result["families"], [[1, 2]])
        self.assertEqual(result["ownership"]["0"]["2"]["token"], 1)
        self.assertEqual(result["ownership"]["1"]["2"]["token"], 2)
        self.assertEqual(result["intervals"]["1"]["native"], [2])

    def test_actual_rejection_keeps_exception_verdict_and_state(self):
        state, collapsed, _ = simultaneous()
        for state, segments in ((state, collapsed), cross_shot()[:2]):
            with self.assertRaises(ValueError) as baseline:
                RowVisibility.validate(state, segments, ocr.segment_cover_bbox_at_frame)
            wrapped, records, run = observe()
            with self.assertRaises(ValueError) as observed:
                wrapped(state, segments, ocr.segment_cover_bbox_at_frame)
            self.assertEqual(str(baseline.exception), str(observed.exception))
            result, = records
            self.assertTrue(result["unchanged"])
            self.assertEqual(result["profile_errors"], [])
            self.assertEqual(result["verdict"]["outcome"], "REJECT")
            self.assertEqual(result["verdict"]["message"], str(observed.exception))
            self.assertEqual(run["validator_calls"], 1)

    def test_arguments_return_identity_and_io_error_do_not_change_outcome(self):
        state, _, exported = simultaneous()
        calls = []
        sentinel = object()
        failure = ValueError("original validator error")

        def original(visibility, segments, bbox_at):
            calls.append((visibility, segments, bbox_at))
            if len(calls) == 2:
                raise failure
            return sentinel

        def no_write(_):
            raise OSError("diagnostic write failed")

        wrapped, _, run = observe(original, no_write)
        self.assertIs(wrapped(state, exported, ocr.segment_cover_bbox_at_frame), sentinel)
        with self.assertRaises(ValueError) as actual:
            wrapped(state, exported, ocr.segment_cover_bbox_at_frame)
        self.assertIs(actual.exception, failure)
        self.assertEqual(len(calls), 2)
        for visibility, segments, bbox_at in calls:
            self.assertIs(visibility, state)
            self.assertIs(segments, exported)
            self.assertIs(bbox_at, ocr.segment_cover_bbox_at_frame)
        self.assertEqual(run["validator_calls"], 2)
        self.assertEqual(run["ledger_writes"], 0)
        self.assertEqual(len(run["capture_errors"]), 2)
        self.assertIsNone(sys.getprofile())

    def test_canonical_synthetic_output_and_mock_ocr_calls_are_identical(self):
        base, baseline_calls, _ = run_fixture(late_group, (ONSET, MIX, 16))
        wrapped, records, run = observe()
        with patch.object(RowVisibility, "validate", new=wrapped):
            instrumented, calls, _ = run_fixture(late_group, (ONSET, MIX, 16))
        self.assertEqual(diag.wire(base), diag.wire(instrumented))
        self.assertEqual(calls, baseline_calls)
        self.assertEqual(calls, [0, 3, 8, 10, 16])
        self.assertEqual(run["validator_calls"], 1)
        self.assertEqual(run["ledger_writes"], 1)
        result, = records
        self.assertTrue(result["unchanged"])
        self.assertEqual(result["profile_errors"], [])
        self.assertTrue(result["families"])
        self.assertEqual(set(result["intervals"]), set(result["ownership"]))

    def test_native_handoff_ledger_has_both_accepted_token_runs(self):
        state = visibility()
        earlier = [fresh(state, f, ("X", UPPER))[0] for f in (0, 1)]
        later = [fresh(state, f, ("X", NEAR), shot=1)[0] for f in (2, 3)]
        a, b = fresh(state, 4, ("X", NEAR), ("Y", LOWER), shot=1)
        exports = [
            draft("X", UPPER, 0, 1, evidence=earlier),
            draft("X", NEAR, 2, 4, shot=1, number=2, evidence=[*later, a]),
            draft("Y", LOWER, 4, 4, shot=1, number=3, evidence=[b]),
        ]
        native = ocr.coalesce_continuous_static_overlays_across_shots(exports, metadata=META,
                                                                     cover_padding_px=0)
        wrapped, records, run = observe()
        self.assertIsNone(wrapped(state, native, ocr.segment_cover_bbox_at_frame))
        result, = records
        self.assertEqual(run["validator_calls"], 1)
        self.assertEqual(result["profile_errors"], [])
        runs = result["intervals"]["0"]["runs"]
        self.assertEqual([(a["token"], a["frame"], b["frame"], n) for a, b, n in runs],
                         [(1, 0, 1, 2), (2, 2, 4, 3)])
        self.assertIsNone(runs[1][0]["predecessor"])


if __name__ == "__main__":
    unittest.main()
