"""Exercise passive tracing without video, Paddle or model calls."""

from pathlib import Path
import sys
import unittest

from diagnostics import task001_b3_native_recovery_runtime_receipt as receipt


class NativeRecoveryReceiptTests(unittest.TestCase):
    def test_passive_recovery_records_result_and_exception_without_mutation(self):
        path = Path("canonical.py")
        code = compile(
            "def _recover_independent_composite(frame_index, shot_index, rows, fail):\n"
            "    reason = 'sentinel'\n"
            "    if fail:\n"
            "        raise RuntimeError('original')\n"
            "    return rows\n", str(path), "exec")
        scope = {}
        exec(code, scope)
        calls = scope["_recover_independent_composite"]
        rows, ledger, errors = [object()], [], []
        original = sys.getprofile()
        with receipt.observe_recovery(path, Path("helper.py"), ledger.append, lambda *_: None, errors):
            self.assertIs(calls(3, 2, rows, False), rows)
            with self.assertRaisesRegex(RuntimeError, "original"):
                calls(4, 2, rows, True)
        self.assertIs(sys.getprofile(), original)
        self.assertFalse(errors)
        self.assertEqual([x["kind"] for x in ledger], ["native_recovery", "native_recovery", "passive_totals"])
        self.assertIs(ledger[0]["accepted"], rows)
        self.assertIsNone(ledger[1]["accepted"])

    def test_corrected_media_pin_and_expected_budget(self):
        self.assertEqual(len(receipt.MEDIA["m10"]), 64)
        self.assertEqual(sum(v[3][1] - v[3][0] for v in receipt.previous.WINDOWS.values()), 1356)


if __name__ == "__main__":
    unittest.main()
