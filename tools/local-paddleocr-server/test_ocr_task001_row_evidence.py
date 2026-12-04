"""Predeclared B2R2-S expectations; no media/model fixtures."""

import unittest
from dataclasses import FrozenInstanceError, replace

from diagnostics import task001_row_evidence as shadow


def row(frame, text="alpha", x=100, y=45, *, key="a", source="ocr", lineage=None):
    return shadow.RowObservation(
        text, (x, y, 100, 24), (), .96, source, f"{frame}:{key}", lineage,
    )


def take(history, frame, *rows, shot=1, complete=True, space="source"):
    return history.observe(shadow.FrameObservation(frame, shot, tuple(rows), complete, space))


def by_ref(record, ref):
    return next(r for r in record.rows if r.observation.ref == ref)


def pair_history(*, diverge=False):
    history = shadow.RowHistory("pair")
    take(history, 0, row(0))
    for frame in range(1, 4):
        take(history, frame, row(frame), row(frame, "beta", 100 + (frame - 1) * (8 if diverge else 0),
                                                    77, key="b"))
    return history


def pair(history):
    upper, lower = history.records[-1].rows
    return upper.token, lower.token


def witness(kind):
    return shadow.PairWitness(kind, ("3:a", "3:b"), "reviewed-crop:3")


class RowEvidenceTests(unittest.TestCase):
    def test_independent_motion_and_anchors_support_distinct(self):
        history = pair_history(diverge=True)
        decision = history.membership(*pair(history), (witness(shadow.WitnessKind.DISTINCT_ANCHORS),))
        self.assertEqual(decision.status, shadow.Membership.DISTINCT_SUPPORTED)
        self.assertIn("reviewed-crop:3", decision.evidence_refs)
        self.assertIn("independent_motion", decision.reasons)

    def test_staged_reveal_with_verified_layout_is_same_but_not_backfilled(self):
        history = pair_history()
        upper, lower = pair(history)
        decision = history.membership(upper, lower, (witness(shadow.WitnessKind.COMMON_LAYOUT),))
        self.assertEqual(decision.status, shadow.Membership.SAME_SUPPORTED)
        self.assertEqual(history.visibility(upper, 0), shadow.Visibility.OBSERVED)
        self.assertEqual(history.visibility(lower, 0), shadow.Visibility.UNKNOWN)
        checked = shadow.AbsenceWitness(lower, 0, "reviewed-full-frame:0")
        self.assertEqual(history.visibility(lower, 0, checked), shadow.Visibility.VERIFIED_ABSENT)

    def test_same_observables_cannot_distinguish_counterexample_worlds(self):
        independent_overlay = pair_history()
        deliberately_wrapped = pair_history()
        first = independent_overlay.membership(*pair(independent_overlay))
        second = deliberately_wrapped.membership(*pair(deliberately_wrapped))
        self.assertEqual(independent_overlay.records, deliberately_wrapped.records)
        self.assertEqual(first, second)
        self.assertEqual(first.status, shadow.Membership.UNKNOWN)

    def test_motion_or_anchor_alone_is_insufficient_and_conflicts_stay_unknown(self):
        moving = pair_history(diverge=True)
        stationary = pair_history()
        distinct = witness(shadow.WitnessKind.DISTINCT_ANCHORS)
        common = witness(shadow.WitnessKind.COMMON_LAYOUT)
        for circumstances in (moving.membership(*pair(moving)),
                              stationary.membership(*pair(stationary), (distinct,)),
                              moving.membership(*pair(moving), (distinct, common))):
            self.assertEqual(circumstances.status, shadow.Membership.UNKNOWN)
        self.assertIn("conflicting_cues", moving.membership(*pair(moving), (distinct, common)).reasons)

    def test_unlinked_visual_witness_cannot_decide_membership(self):
        history = pair_history()
        unlinked = replace(witness(shadow.WitnessKind.COMMON_LAYOUT), row_refs=("3:a", "1:b"))
        self.assertEqual(history.membership(*pair(history), (unlinked,)).status, shadow.Membership.UNKNOWN)

    def test_parallel_same_text_and_order_independent_tokens(self):
        def collect(reverse):
            history = shadow.RowHistory("speakers")
            for f in range(4):
                rows = [row(f, x=120 + 6 * f), row(f, x=430 - 6 * f, key="b")]
                take(history, f, *(reversed(rows) if reverse else rows))
            return history.records
        records = collect(False)
        self.assertEqual(records, collect(True))
        self.assertEqual(len({by_ref(r, f"{r.frame}:a").token for r in records}), 1)
        self.assertEqual(len({by_ref(r, f"{r.frame}:b").token for r in records}), 1)
        self.assertEqual(len({item.token for item in records[-1].rows}), 2)

    def test_moving_row_reacquired_without_inventing_missing_observation(self):
        history = shadow.RowHistory("motion")
        token = take(history, 0, row(0)).rows[0].token
        take(history, 1, row(1, x=108))
        resumed = take(history, 3, row(3, x=124), complete=False)
        self.assertEqual(resumed.rows[0].token, token)
        self.assertEqual(resumed.rows[0].gap, 1)
        self.assertEqual(resumed.unwatched_gap, (2, 2))
        self.assertEqual(resumed.rows[0].motion_residual, 0)
        self.assertEqual(history.visibility(token, 2), shadow.Visibility.UNKNOWN)
        self.assertEqual([r.frame for r in history.records], [0, 1, 3])

    def test_shot_and_window_isolation(self):
        history = shadow.RowHistory("first-window")
        old = take(history, 0, row(0)).rows[0].token
        reset = take(history, 1, row(1), shot=2)
        self.assertEqual(len(history.records), 1)
        self.assertNotEqual(old, reset.rows[0].token)
        isolated = take(shadow.RowHistory("next-window"), 1, row(1), shot=2)
        self.assertNotEqual(reset.rows[0].token, isolated.rows[0].token)
        self.assertEqual(history.visibility(old, 1), shadow.Visibility.UNKNOWN)

    def test_unseen_partial_or_empty_ocr_is_not_verified_absence(self):
        history = shadow.RowHistory("partial")
        token = take(history, 0, row(0)).rows[0].token
        take(history, 1, complete=False)
        take(history, 2)
        for frame in (1, 2, 3):
            self.assertEqual(history.visibility(token, frame), shadow.Visibility.UNKNOWN)
        conflicting = shadow.AbsenceWitness(token, 0, "conflicting-image")
        self.assertEqual(history.visibility(token, 0, conflicting), shadow.Visibility.UNKNOWN)

    def test_reuse_requires_exact_lineage_and_never_votes(self):
        history = shadow.RowHistory("reuse")
        seed = take(history, 0, row(0)).rows[0]
        kept = take(history, 1, row(1, source="reuse", lineage="0:a")).rows[0]
        self.assertEqual(kept.token, seed.token)
        self.assertTrue(seed.recognition_vote)
        self.assertFalse(kept.recognition_vote)
        self.assertEqual(kept.fresh_root, "0:a")
        stale = take(history, 3, row(3, source="reuse", lineage="1:a")).rows[0]
        self.assertIsNone(stale.token)
        self.assertFalse(stale.recognition_vote)

    def test_one_lineage_cannot_assign_duplicate_reuse_to_a_token(self):
        history = shadow.RowHistory("reuse-duplicates")
        take(history, 0, row(0))
        record = take(history, 1, row(1, source="reuse", lineage="0:a"),
                      row(1, key="b", source="reuse", lineage="0:a"))
        self.assertTrue(all(item.token is None and not item.recognition_vote for item in record.rows))

    def test_derived_unlinked_reuse_and_invalid_geometry_are_not_seeds(self):
        bad = replace(row(0, key="bad", x=320), polygon=((0, 0), (8, 8), (0, 8), (8, 0)))
        missing = replace(row(0, key="missing"), bbox=None)
        history = shadow.RowHistory("invalid")
        record = take(history, 0, row(0, key="r", source="reuse"), bad, missing,
                      row(0, key="d", source="layout_union"))
        self.assertTrue(all(item.token is None and not item.recognition_vote for item in record.rows))
        self.assertEqual(by_ref(record, "0:bad").reason, "invalid_geometry")
        self.assertEqual(by_ref(record, "0:d").provenance, shadow.Provenance.DERIVED)

    def test_duplicate_or_multiline_observation_is_ambiguous(self):
        history = shadow.RowHistory("duplicates")
        record = take(history, 0, row(0), row(0, key="duplicate"),
                      row(0, "alpha\nbeta", x=500, key="group"))
        self.assertTrue(all(item.token is None for item in record.rows))

    def test_tied_candidates_are_recorded_not_arbitrarily_resolved(self):
        history = shadow.RowHistory("ties")
        take(history, 0, row(0, x=90), row(0, x=110, key="b"))
        observed = take(history, 1, row(1, x=100)).rows[0]
        self.assertIsNone(observed.token)
        self.assertEqual(len(observed.alternatives), 2)

    def test_unmapped_roi_is_recorded_but_not_associated(self):
        history = shadow.RowHistory("roi")
        record = take(history, 0, row(0), space="roi")
        self.assertEqual(record.space, "roi")
        self.assertIsNone(record.rows[0].token)
        self.assertEqual(record.rows[0].reason, "unmapped_coordinates")

    def test_history_is_bounded_and_rejects_input_over_capacity_atomically(self):
        history = shadow.RowHistory("bounded", history_frames=5, max_rows=2)
        for frame in range(1000):
            take(history, frame, row(frame), row(frame, "beta", x=400, key="b"))
            self.assertLessEqual(sum(len(r.rows) for r in history.records), 10)
        self.assertEqual([r.frame for r in history.records], list(range(995, 1000)))
        snapshot = history.records
        with self.assertRaises(ValueError):
            take(history, 1000, row(1000), row(1000, key="b"), row(1000, key="c"))
        with self.assertRaises(ValueError):
            take(history, 999, row(999))
        self.assertEqual(history.records, snapshot)

    def test_supplied_rows_and_evidence_are_immutable(self):
        obs = row(0)
        original = replace(obs)
        result = take(shadow.RowHistory("immutable"), 0, obs)
        self.assertEqual(obs, original)
        self.assertIs(result.rows[0].observation, obs)
        with self.assertRaises(FrozenInstanceError):
            result.rows[0].recognition_vote = False


if __name__ == "__main__":
    unittest.main()
