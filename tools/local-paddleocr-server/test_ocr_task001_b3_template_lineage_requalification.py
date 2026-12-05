"""Govern the offline evidence comparison in the R5-R1 CPU adapter."""

import unittest

from diagnostics import task001_b3_template_lineage_requalification as replay


class TemplateReplayTests(unittest.TestCase):
    def test_requires_all_58_ordered_checkpoints_including_template_output(self):
        labels = [f"stage_{i}" for i in range(28)] + ["refine_motion_observations_with_template_tracking"]
        rows = [{"kind": "stage", "name": label, "event": event, "rows": [{"it": i}]}
                for i, label in enumerate(labels) for event in ("call", "return")]
        with self.assertRaisesRegex(ValueError, "R5 stage checkpoints"):
            replay.checkpoints(rows[:-1])
        expected = replay.checkpoints(rows)
        matched = set()
        for key, actual in list(expected.items())[:-1]:
            replay.r5.check_boundary(expected, matched, key, actual)
        last = next(reversed(expected))
        with self.assertRaisesRegex(ValueError, "sealed stage rows identical"):
            replay.r5.check_boundary(expected, matched, last, [])
        replay.r5.check_boundary(expected, matched, last, expected[last])
        self.assertEqual(set(expected), matched)


if __name__ == "__main__":
    unittest.main()
