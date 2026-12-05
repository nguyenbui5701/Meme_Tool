"""One-call native composite recovery using controlled OCR responses."""

from dataclasses import replace
import unittest
from unittest.mock import Mock

import numpy as np

import video_ocr_timeline_v4_smooth_fix3_no_flicker as o

LEFT, RIGHT = "\u7532\u4e59\u4e19", "\u4e01\u620a\u5df1"


def row(text, x, w, frame, source="ocr"):
    y, h = 36, 24
    return o.Detection(text, o.PixelBBox(x, y, w, h), .98, frame, 0, source,
                       ((x, y), (x + w, y), (x + w, y + h), (x, y + h)))


def fixture():
    archive = [r for f in (1, 2) for r in (row(LEFT, 30, 65, f), row(RIGHT, 117, 65, f))]
    parent = row(LEFT + RIGHT, 28, 156, 3)
    sibling = row(RIGHT, 117, 65, 3, "ocr_recovery")
    pixels = np.zeros((160, 320, 3), np.uint8)
    return pixels, [parent, sibling], [(parent, (parent,))], archive


def response(text=LEFT, score=.99, points=None):
    return [[(points or [(2, 0), (67, 0), (67, 24), (2, 24)], (text, score))]]


def recover(ocr, args, *, frame=3, shot=0):
    image, rows, proposals, history = args
    return o._recover_independent_composite(ocr=ocr, frame=image, detections=rows, proposals=proposals,
                                           history=history, frame_index=frame, shot_index=shot)


class NativeCompositeRecoveryTests(unittest.TestCase):
    def test_one_call_preserves_raw_parent_and_emits_exact_model_observation(self):
        args = fixture()
        model = Mock()
        model.ocr.return_value = response()
        raw, sibling = args[1]
        recovered = recover(model, args)
        model.ocr.assert_called_once()
        self.assertEqual(recovered, replace(row(LEFT, 30, 65, 3, "ocr_recovery"), confidence=.99))
        self.assertIs(args[1][0], recovered)
        self.assertIs(args[1][1], sibling)
        self.assertIs(args[2][0][0], raw)
        self.assertIs(args[2][-1][0], recovered)
        self.assertIs(args[2][-1][1][0], recovered)

    def test_rejects_wrong_partial_low_invalid_overlap_extra_rows_and_exception(self):
        for out in (response(RIGHT), response(LEFT[1:]), response(score=.70),
                    response(points=[(2, 0), (2, 0), (67, 24), (2, 24)]),
                    response(points=[(65, 0), (110, 0), (110, 24), (65, 24)]),
                    [response()[0] * 2], RuntimeError("no response")):
            with self.subTest(out=out):
                args = fixture()
                before = args[1][:], args[2][:]
                model = Mock()
                if isinstance(out, Exception):
                    model.ocr.side_effect = out
                else:
                    model.ocr.return_value = out
                self.assertIsNone(recover(model, args))
                model.ocr.assert_called_once()
                self.assertEqual(before, (args[1], args[2]))

    def test_rejects_unmatched_visible_glyph_after_one_call(self):
        args = fixture()
        args[0][40:55, 101:113] = 255
        ocr = Mock()
        ocr.ocr.return_value = response()
        self.assertIsNone(recover(ocr, args))
        ocr.ocr.assert_called_once()
        self.assertEqual(len(args[2]), 1)

    def test_noneligible_cases_do_not_call_model(self):
        for case in ("wrong shot", "wrong frame", "missing history", "reuse only", "no sibling",
                     "competing owner", "multiline", "identical", "continuous", "clipped", "projected parent"):
            with self.subTest(case=case):
                pixels, rows, proposals, history = fixture()
                kwargs = {}
                if case == "wrong shot":
                    kwargs["shot"] = 1
                elif case == "wrong frame":
                    kwargs["frame"] = 4
                elif case == "missing history":
                    history = history[:2]
                elif case == "reuse only":
                    history = [replace(d, source="reuse") for d in history]
                elif case in {"no sibling", "continuous"}:
                    rows.pop()
                elif case == "competing owner":
                    rows.append(row(LEFT, 31, 65, 3))
                elif case == "multiline":
                    proposals[0] = rows[0], (rows[0], rows[1])
                elif case == "identical":
                    rows[0] = replace(rows[0], text=LEFT + LEFT)
                    rows[1] = replace(rows[1], text=LEFT)
                    proposals[0] = rows[0], (rows[0],)
                elif case == "clipped":
                    rows[1] = row(RIGHT, 155, 65, 3)
                else:
                    rows[0] = replace(rows[0], source="fragment_projection")
                    proposals[0] = rows[0], (rows[0],)
                ocr = Mock()
                self.assertIsNone(recover(ocr, (pixels, rows, proposals, history), **kwargs))
                ocr.ocr.assert_not_called()

    def test_accepted_children_remain_the_reuse_identity(self):
        from task001_row_visibility import RowVisibility
        args = fixture()
        ocr = Mock()
        ocr.ocr.return_value = response()
        recover(ocr, args)
        state = RowVisibility(metadata=o.VideoMetadata("fixture", 320, 160, 30, 5, 1),
                              sample_step=1, max_gap=1, text_key=o.normalize_text, iou=o.bbox_iou, min_iou=.12)
        self.assertEqual(state.fresh(args[1], args[2], 3, 0), args[1])
        reused = [replace(d, frame=4, source="reuse", polygon=()) for d in args[1]]
        self.assertEqual(state.reuse(reused, 4, 0), reused)
        self.assertEqual(state.reused_from, {4: 3})
        self.assertEqual({s.row.text for h in state.support.values() for s in h}, {LEFT, RIGHT})
        state.validate([], o.segment_cover_bbox_at_frame)


if __name__ == "__main__":
    unittest.main()
