"""Field-exact, fail-closed comparison controls for the corrected CPU replay."""

from copy import deepcopy
import unittest

from diagnostics import task001_b3_recorded_cpu_replay as diag


def row(text, frame, mode="ocr", polygon=None):
    return dict(text=text, frame=frame, shot_index=1, source=mode, confidence=.98,
                bbox=dict(x=100, y=100, width=40, height=20),
                polygon=[[100,100], [140,100], [140,120], [100,120]] if polygon is None else polygon)


def fixtures():
    old = {f: [] for f in range(diag.FIRST, diag.LAST)}
    inputs = {}
    changes = []
    expected = deepcopy(old)
    for f in (1064, 1065, 1066, 1085):
        parent = row("joined", f, polygon=[])
        children = [row("left", f), row("right", f)]
        old[f] = [parent] if f != 1085 else children
        expected[f] = children
        inputs[f] = dict(frame=f, mode="fresh", shot=1, proposals=[[parent, children]], detections=[parent])
        changes.append(dict(frame=f, parent=parent, inputs=children, outputs=children))
    for f in (1086,1087):
        inputs[f] = dict(frame=f, mode="reuse", shot=1, detections=[row("joined", f, "reuse", [])])
        old[f] = [row("left", f, "reuse"), row("right", f, "reuse")]
        expected[f] = [row("left", f, "reuse", []), row("right", f, "reuse", [])]
    return tuple(map(deepcopy, (old, expected, inputs, changes, {1086:1085,1087:1085})))


class StrictComparisonTests(unittest.TestCase):
    def test_accepts_only_documented_outputs(self):
        old, actual, inputs, changes, reuse = fixtures()
        original = deepcopy((old, actual, inputs, changes, reuse))
        result = diag.compare_corrected(old, actual, inputs, changes, reuse)
        self.assertEqual(sorted(f for f, delta in result.items() if delta), [1064,1065,1066,1086,1087])
        self.assertEqual((old, actual, inputs, changes, reuse), original)

    def test_rejects_unexpected_fields_or_missing_polygon_change(self):
        for field, value in (("text","other"), ("bbox",{}), ("confidence",.96), ("source","ocr"),
                             ("frame",1087), ("shot_index",2), ("polygon",[[0,0]])):
            with self.subTest(field=field):
                old, actual, inputs, changes, reuse = fixtures()
                actual[1086][0][field] = value
                with self.assertRaises(ValueError):
                    diag.compare_corrected(old, actual, inputs, changes, reuse)
        old, actual, inputs, changes, reuse = fixtures()
        actual[1087] = deepcopy(old[1087])
        with self.assertRaises(ValueError):
            diag.compare_corrected(old, actual, inputs, changes, reuse)

    def test_rejects_parent_order_multiplicity_and_ambiguous_identity(self):
        for corruption in ("parent", "order", "many", "ambiguous", "predecessor", "fresh_polygon"):
            with self.subTest(corruption=corruption):
                old, actual, inputs, changes, reuse = deepcopy(fixtures())
                if corruption == "parent":
                    changes[-1]["parent"] = row("other",1085,polygon=[])
                elif corruption == "order":
                    actual[1064].reverse()
                elif corruption == "many":
                    actual[1086].append(actual[1086][0])
                elif corruption == "ambiguous":
                    inputs[1085]["detections"] *= 2
                elif corruption == "predecessor":
                    reuse[1087] = 1084
                else:
                    actual[1085] = [dict(x, polygon=[]) for x in actual[1085]]
                with self.assertRaises(ValueError):
                    diag.compare_corrected(old, actual, inputs, changes, reuse)

    def test_rejects_historical_status_without_verified_identity(self):
        with self.assertRaises(ValueError):
            diag.bind_historical({"verdict":"HISTORICAL_PASS"}, [], [], {})
