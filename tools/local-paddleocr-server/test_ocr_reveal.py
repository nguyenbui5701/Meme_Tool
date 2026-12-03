"""Pixel-verified internal-occlusion regressions; no Paddle/GPU required."""
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


class VerifiedRevealTests(unittest.TestCase):
    metadata = ocr.VideoMetadata('test.mp4',800,400,30,100,100/30)
    text = '\u6c88\u603b\u5979\u8fd8\u90a3\u5c0f'

    def fixture(self, offset=100, gap=1, hidden=None, shot=0, lane=150):
        rows = []
        part_rows = []
        for frame in range(3):
            part_rows.append(ocr.Detection(self.text[-1],ocr.PixelBBox(offset+frame*10+250,lane,50,50),.98,frame,shot))
        for frame in range(3+gap,11):
            rows.append(ocr.Detection(self.text,ocr.PixelBBox(offset+frame*10,150,300,50),.98,frame,0))
        def segment(readings):
            s = ocr.new_segment_draft(readings[0],segment_index=1,cover_padding_px=8,metadata=self.metadata)
            s.last_frame = readings[-1].frame
            ocr.replace_segment_observations(s,[ocr.BBoxObservation(d.frame,d.bbox,d.confidence,d.source) for d in readings])
            return s
        frames = {}
        for index in range(11):
            image = np.zeros((400,800,3),np.uint8)
            if index != hidden:
                cv2.putText(image,'Q',(offset+index*10+255,lane+38),cv2.FONT_HERSHEY_SIMPLEX,1.1,(255,255,255),3)
            frames[index] = image
        return [segment(part_rows),segment(rows)],part_rows+rows,frames

    def run_pass(self,segments,rows,frames):
        cap = Mock()
        cap.isOpened.return_value = True
        with patch.object(ocr.cv2,'VideoCapture',return_value=cap), \
                patch.object(ocr,'read_frame',side_effect=lambda c,f:frames.get(f)):
            result = ocr.coalesce_pixel_verified_reveals(segments,detections=rows,video_path=Path('test.mp4'),
                        metadata=self.metadata,cover_padding_px=8)
        return result

    def test_full_sentence_from_first_glyph_and_verified_gap(self):
        result = self.run_pass(*self.fixture())
        self.assertEqual(len(result),1)
        s = result[0]
        self.assertEqual((s.first_frame,s.last_frame,s.text),(0,10,self.text))
        self.assertEqual([o.frame for o in s.observations],list(range(11)))
        self.assertEqual(s.observations[0].bbox,ocr.PixelBBox(100,150,300,50))
        self.assertEqual(s.observations[3].source,'fragment_projection')
        self.assertTrue(all(o.bbox.width==300 for o in s.observations))

    def test_hidden_frame_missing_decode_scene_cut_lane_and_long_gap_are_not_joined(self):
        for params in ({'hidden':3},{'shot':1},{'lane':270},{'gap':3}):
            with self.subTest(params=params):
                self.assertEqual(len(self.run_pass(*self.fixture(**params))),2)
        segments,rows,frames = self.fixture()
        del frames[3]
        self.assertEqual(len(self.run_pass(segments,rows,frames)),2)

    def test_projection_can_extend_outside_canvas(self):
        result = self.run_pass(*self.fixture(offset=-100))
        self.assertEqual(len(result),1)
        self.assertEqual(result[0].observations[0].bbox.x,-100)
        self.assertGreaterEqual(result[0].cover_bbox.x,0)

    def test_full_text_requires_two_direct_readings(self):
        segments,rows,frames = self.fixture()
        rows = [replace(d,source='reuse') if d.frame>=5 else d for d in rows]
        self.assertEqual(len(self.run_pass(segments,rows,frames)),2)

    def test_unknown_content_does_not_merge(self):
        segments,rows,frames = self.fixture()
        segments[0].text='\u6211'
        self.assertEqual(len(self.run_pass(segments,rows,frames)),2)

    def test_clipped_parent_geometry_uses_full_readings_not_initial_box(self):
        segments,rows,frames = self.fixture()
        rows = [replace(d,text=self.text[-3:],bbox=ocr.PixelBBox(d.bbox.x+150,150,150,50))
                if d.frame in (4,5) else d for d in rows]
        parent = segments[1]
        ocr.replace_segment_observations(parent,[replace(o,bbox=next(d.bbox for d in rows if d.frame==o.frame))
                                                for o in parent.observations])
        result = self.run_pass(segments,rows,frames)
        self.assertEqual(len(result),1)
        self.assertEqual(next(o.bbox.x for o in result[0].observations if o.frame==4),140)

    def test_progressive_chain_fills_only_verified_gaps(self):
        segments,rows,frames = self.fixture()
        parent = segments[1]
        parent.first_frame = 7
        ocr.replace_segment_observations(parent,[o for o in parent.observations if o.frame>=7])
        middle_rows = [ocr.Detection(self.text[-2:],ocr.PixelBBox(300+f*10,150,100,50),.98,f,0) for f in (4,5)]
        middle = ocr.new_segment_draft(middle_rows[0],segment_index=3,cover_padding_px=8,metadata=self.metadata)
        middle.last_frame = 5
        ocr.replace_segment_observations(middle,[ocr.BBoxObservation(d.frame,d.bbox,d.confidence) for d in middle_rows])
        rows = [d for d in rows if d.frame<3 or d.frame>=7]+middle_rows
        result = self.run_pass([segments[0],middle,parent],rows,frames)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0].text,self.text)
        self.assertEqual([o.frame for o in result[0].observations],list(range(11)))

    def test_short_role_can_start_from_one_visible_character(self):
        segments,rows,frames = self.fixture()
        full_text='\u7ba1\u5bb6'
        segments[0].text=full_text[-1]
        segments[1].text=full_text
        for s in segments:
            if s is segments[1]:
                ocr.replace_segment_observations(s,[replace(o,bbox=ocr.PixelBBox(o.bbox.x+200,150,100,50))
                                                   for o in s.observations])
        rows = [replace(d,text=full_text[-1]) if d.frame<3 else
                replace(d,text=full_text,bbox=ocr.PixelBBox(d.bbox.x+200,150,100,50)) for d in rows]
        result = self.run_pass(segments,rows,frames)
        self.assertEqual(len(result),1)
        self.assertEqual((result[0].text,result[0].first_frame),(full_text,0))

    def test_prefix_reveal_moving_left_keeps_full_text(self):
        segments,rows,frames = self.fixture()
        segments[0].text=self.text[0]
        rows = [replace(d,text=self.text[0] if d.frame<3 else self.text,
                        bbox=ocr.PixelBBox(480-d.frame*10,150,50 if d.frame<3 else 300,50)) for d in rows]
        for s in segments:
            ocr.replace_segment_observations(s,[replace(o,bbox=next(d.bbox for d in rows if d.frame==o.frame))
                                               for o in s.observations])
        for frame,image in frames.items():
            image[:]=0
            cv2.putText(image,'Q',(485-frame*10,188),cv2.FONT_HERSHEY_SIMPLEX,1.1,(255,255,255),3)
        result = self.run_pass(segments,rows,frames)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0].text,self.text)
        self.assertEqual(result[0].observations[0].bbox.x,480)
        self.assertEqual(result[0].observations[-1].bbox.x,380)

    def test_partial_and_complete_tracks_can_overlap_before_handoff(self):
        segments,rows,frames = self.fixture()
        partial = segments[0]
        partial.last_frame=6
        extra = [ocr.Detection(self.text[-1],ocr.PixelBBox(350+f*10,150,50,50),.98,f,0) for f in range(3,7)]
        rows += extra
        ocr.replace_segment_observations(partial,partial.observations +
            [ocr.BBoxObservation(d.frame,d.bbox,d.confidence) for d in extra])
        result = self.run_pass(segments,rows,frames)
        self.assertEqual(len(result),1)
        self.assertEqual((result[0].first_frame,result[0].last_frame,result[0].text),(0,10,self.text))
        self.assertEqual(len({o.frame for o in result[0].observations}),11)

    def test_overlap_must_agree_not_just_last_frame(self):
        segments,rows,frames = self.fixture()
        partial = segments[0]
        partial.last_frame=6
        extra = [ocr.BBoxObservation(f,ocr.PixelBBox(350+f*10+(80 if f<6 else 0),150,50,50),.98)
                 for f in range(3,7)]
        ocr.replace_segment_observations(partial,partial.observations+extra)
        self.assertEqual(len(self.run_pass(segments,rows,frames)),2)


if __name__=='__main__':
    unittest.main()
