"""Native conflict ownership and uncovered-pixel regressions."""

from copy import deepcopy
from dataclasses import replace
import unittest

import video_ocr_timeline_v4_smooth_fix3_no_flicker as o
from test_ocr_task001_shared_reveal_protection import fixture as paired


class IndependentConflicts(unittest.TestCase):
    def test_shared_native_evidence_guards_both_absorption_routes(self):
        for stage in (o.absorb_stable_contained_fragments, o.absorb_fragments_covered_by_composite_chains,
                      o.resolve_temporal_segment_conflicts):
            for order in (False, True):
                with self.subTest(stage=stage.__name__, reverse=order):
                    left, right, seed = paired()
                    # Keep the R3/R6 bracketed evidence but make the synthetic
                    # composite rank high enough to qualify either absorber.
                    seed.detection_count = 15
                    seed.confidence_sum = .98 * 15
                    seed.first_frame = 3
                    alternate = replace(deepcopy(seed), id="alternate", text=seed.text[:-1] + "\u4e00")
                    rows = [left, right, seed, alternate]
                    result = stage(deepcopy(rows[::-1] if order else rows), max_gap_frames=3,
                                   preserve_membership=True)
                    for part in (left, right):
                        self.assertEqual(next((x for x in result if x.id == part.id), None), part)
                    self.assertIn(seed, result)

    def test_same_fragment_may_still_be_absorbed_without_independent_natives(self):
        for stage in (o.absorb_stable_contained_fragments, o.absorb_fragments_covered_by_composite_chains,
                      o.resolve_temporal_segment_conflicts):
            for native_side in ("reuse", "shot"):
                with self.subTest(stage=stage.__name__, native_side=native_side):
                    left, right, seed = paired()
                    seed.detection_count = 15
                    seed.confidence_sum = .98 * 15
                    seed.first_frame = 3
                    if native_side == "reuse":
                        right.observations = [replace(x, source="reuse") for x in right.observations]
                    else:
                        right.shot_index += 1
                    result = stage([left, right, seed], max_gap_frames=3, preserve_membership=True)
                    self.assertNotIn(left, result)


if __name__ == "__main__":
    unittest.main()
