"""Pre-suppression comparison rules without opening media."""

import unittest

from diagnostics import task001_b3_ownership_requalification as replay


class RequalificationTests(unittest.TestCase):
    def test_compare_every_prefix_checkpoint_in_order_and_stop_at_call(self):
        rows = [{"id": "single"}]
        expected = replay.prefix([
            {"name": "merge", "event": "return", "rows": rows},
            {"name": "suppress_duplicate_segments", "event": "call", "rows": rows},
            {"name": "suppress_duplicate_segments", "event": "return", "rows": []},
        ])
        matched = set()
        with self.assertRaisesRegex(ValueError, "next sealed stage"):
            replay.check_boundary(expected, matched, replay.SUPPRESS, rows)
        with self.assertRaisesRegex(ValueError, "sealed stage rows identical"):
            replay.check_boundary(expected, matched, ("merge", "return", 0), [])
        self.assertFalse(matched)
        replay.check_boundary(expected, matched, ("merge", "return", 0), rows)
        replay.check_boundary(expected, matched, replay.SUPPRESS, rows)
        self.assertEqual(matched, set(expected))
        replay.check_boundary(expected, matched, ("suppress_duplicate_segments", "return", 0), rows)

    def test_missing_boundary_cannot_authorize_run(self):
        with self.assertRaisesRegex(ValueError, "No sealed"):
            replay.prefix([])


if __name__ == "__main__":
    unittest.main()
