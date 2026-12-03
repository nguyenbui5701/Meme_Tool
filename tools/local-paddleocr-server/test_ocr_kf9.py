"""Regressions for small credits and compact label membership."""
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


def detection(text, x, y, w, h, confidence=.97):
    return ocr.Detection(text, ocr.PixelBBox(x, y, w, h), confidence, 0, 0)


def group(items, canonical=True):
    return ocr.group_nearby_multiline_blocks(
        items, block_vertical_gap_factor=1.35, min_horizontal_overlap=.18,
        frame_width=1440, frame_height=1080, max_block_width_ratio=.72,
        canonical_captions=canonical,
    )


class LabelMembershipTests(unittest.TestCase):
    def test_weak_vertical_crop_crossing_two_clear_rows_is_rejected(self):
        name = detection('\u6797\u5c1a\u4e66',728,903,189,85)
        role = detection('\uff08\u6211\u7239\uff09',731,981,182,80)
        junk = detection('\u6797\u4f0a',722,897,84,167,.60)
        self.assertEqual(ocr.suppress_cross_row_crop_artifacts([name,role,junk]),[name,role])
        self.assertIn(junk,ocr.suppress_cross_row_crop_artifacts([name,junk]))
        strong = replace(junk,confidence=.95)
        self.assertIn(strong,ocr.suppress_cross_row_crop_artifacts([name,role,strong]))
    def test_inflated_single_glyph_crop_cannot_replace_full_caption(self):
        full = detection('\u4e22\u51fa\u53bb\u662f\u5f88\u5371\u9669\u7684',160,661,369,41,.995)
        crop = detection('\u7684',475,651,62,62,.999)
        self.assertEqual(ocr.dedupe_detections([full,crop],prefer_complete=True),[full])
        far = replace(crop,bbox=replace(crop.bbox,y=710))
        self.assertFalse(ocr.complete_detection_dominates(full,far))

    def test_crop_with_stray_book_bracket_does_not_override_complete_sentence(self):
        full = detection('\u6211\u600e\u4e48\u53ef\u80fd\u4f1a\u6709\u8fd9\u4e48\u5c0f\u7684\u5b69\u5b50',403,558,554,46,.993)
        crop = detection('\u4e48\u53ef\u80fd\u4f1a\u6709\u8fd9\u4e48\u5c0f\u7684\u5b69\u5b50\u300b',475,554,505,56,.994)
        self.assertEqual(ocr.dedupe_detections([full,crop],prefer_complete=True),[full])

    def test_overlapping_comma_boundary_remains_one_sentence(self):
        left = detection('\u6c88\u603b\uff0c',236,679,160,53,.996)
        right = detection('\u5979\u8fd8\u90a3\u4e48\u5c0f',373,678,229,55,.997)
        result = ocr.group_nearby_line_detections(
            [left,right],line_gap_factor=.4,max_line_gap_height_ratio=.65,
            frame_width=1080,frame_height=1440,max_line_width_ratio=.68,canonical_captions=True)
        self.assertEqual([d.text for d in result],['\u6c88\u603b\uff0c\u5979\u8fd8\u90a3\u4e48\u5c0f'])

    def test_missing_open_role_bracket_is_repaired_only_next_to_name(self):
        name = detection('\u6797\u5c1a\u4e66', 851, 908, 184, 77)
        role = detection('\u6211\u7239\uff09', 871, 985, 145, 75)
        rows = ocr.normalize_contextual_role_brackets([name, role])
        self.assertEqual(rows[1].text, '\uff08\u6211\u7239\uff09')
        self.assertEqual([d.text for d in group(rows)], ['\u6797\u5c1a\u4e66\n\uff08\u6211\u7239\uff09'])
        self.assertEqual(ocr.normalize_contextual_role_brackets([role]), [role])
        far_name = replace(name, bbox=replace(name.bbox, x=200))
        self.assertEqual(ocr.normalize_contextual_role_brackets([far_name, role])[1], role)

    def test_missing_close_bracket_and_low_confidence_name(self):
        name = detection('\u6797\u5c1a\u4e66', 851, 908, 184, 77)
        role = detection('(\u6211\u7239', 871, 985, 145, 75)
        self.assertEqual(ocr.normalize_contextual_role_brackets([name, role])[1].text, '\uff08\u6211\u7239\uff09')
        self.assertEqual(ocr.normalize_contextual_role_brackets([replace(name, confidence=.6), role])[1], role)

    def test_tightly_stacked_title_is_one_label(self):
        top = detection('\u62a4\u56fd', 729, 753, 139, 90)
        bottom = detection('\u5c06\u519b', 729, 834, 142, 89)
        self.assertEqual([d.text for d in group([top, bottom])], ['\u62a4\u56fd\n\u5c06\u519b'])
        self.assertEqual(len(group([top, bottom], canonical=False)), 2)
        self.assertEqual(len(group([top, replace(bottom, bbox=replace(bottom.bbox,x=900))])), 2)
        self.assertEqual(len(group([top, replace(bottom, bbox=replace(bottom.bbox,y=870))])), 2)


class SmallCreditTests(unittest.TestCase):
    def test_credit_crop_cannot_swallow_real_name(self):
        name = detection('\u6c88\u95fd\u6e05',192,1048,167,60,.999)
        credit = detection('\u300a\u661f\u6d77',89,1056,120,63,.977)
        mixed = detection(credit.text+name.text,83,1039,283,83,.898)
        self.assertEqual(ocr.suppress_mixed_credit_crops([name,credit,mixed],width=1080,height=1440),[name,credit])
        self.assertEqual(ocr.suppress_mixed_credit_crops([mixed],width=1080,height=1440),[mixed])
        unrelated = replace(name,bbox=replace(name.bbox,x=800))
        self.assertIn(mixed,ocr.suppress_mixed_credit_crops([unrelated,credit,mixed],width=1080,height=1440))

    def test_short_credit_and_inflated_closed_title(self):
        self.assertTrue(ocr.is_small_title_watermark(detection('\u300a\u661f',76,722,76,52),1080,1440))
        self.assertTrue(ocr.is_small_title_watermark(detection('\u300a\u661f\u6c9f\u5c14\u9178\u300b',65,581,245,75),1080,1440))

    def test_moving_small_titles_and_vertical_adaptation_credit(self):
        for text in ('\u300a\u661f\u6d77\u5c0f\u6696\u300b', '\u5c0f\u6696\u300b', '\u300a\u9668\u77f3\u751c\u751c\u300b'):
            self.assertTrue(ocr.is_small_title_watermark(detection(text, 750, 600, 220, 45),1080,1440))
        self.assertTrue(ocr.is_small_title_watermark(
            detection('\u6539\u7f16\u81ea\u300a\u55b5\u55b5\u74dc\u7530\u300b',22,8,35,249),1440,1080))

    def test_large_opening_title_dialogue_and_roles_are_kept(self):
        for item in (
            detection('\u300a\u661f\u6d77\u5c0f\u6696\u300b\n\u7b2c1-18\u96c6',235,602,607,242),
            detection('\u300a\u661f\u6d77\u5c0f\u6696\u300b',235,602,607,120),
            detection('\u4f60\u770b\u8fc7\u300a\u661f\u6d77\u5c0f\u6696\u300b\u5417',180,500,600,50),
            detection('\uff08\u6211\u7239\uff09',870,985,145,75),
            detection('\u300a\u9f50\u5983\uff09',186,968,114,47),
        ):
            self.assertFalse(ocr.is_small_title_watermark(item,1080,1440))


class TemporalRoleTests(unittest.TestCase):
    def setUp(self):
        self.name = detection('\u6797\u5c1a\u4e66',851,908,184,77)
        self.role = detection('\u6211\u7239',871,985,145,75)
        self.parent = detection('\u6797\u5c1a\u4e66\n\uff08\u6211\u7239\uff09',851,908,184,152)

    def repair(self, items):
        return ocr.repair_contextual_name_role_rows(items,max_witness_gap_frames=60)

    def test_both_lost_brackets_use_complete_label_evidence(self):
        rows = [replace(self.parent,frame=5),replace(self.name,frame=40),replace(self.role,frame=40)]
        result = self.repair(rows)
        self.assertEqual(len(result),2)
        self.assertEqual(result[-1].text,self.parent.text)
        self.assertEqual(result[-1].bbox,self.parent.bbox)
        self.assertEqual(result[-1].frame,40)

    def test_bare_role_duplicate_inside_parent_is_removed_not_other_instance(self):
        self.assertEqual(self.repair([self.parent,self.role]),[self.parent])
        far = replace(self.role,bbox=replace(self.role.bbox,x=100))
        self.assertEqual(len(self.repair([self.parent,far])),2)

    def test_future_witness_is_allowed_without_changing_frame_membership(self):
        rows = [replace(self.parent,frame=50),replace(self.name,frame=40),replace(self.role,frame=40)]
        self.assertEqual([r.frame for r in self.repair(rows)],[40,50])
        self.assertEqual(self.repair(rows)[0].text,self.parent.text)

    def test_missing_or_changed_role_is_not_restored(self):
        for extra in ([],[replace(self.role,text='\u6211\u54e5',frame=40)]):
            rows = [replace(self.parent,frame=5),replace(self.name,frame=40),*extra]
            self.assertEqual(len(self.repair(rows)),len(rows))
            self.assertIn(replace(self.name,frame=40),self.repair(rows))

    def test_remote_scene_stale_low_confidence_or_reused_witness_does_not_repair(self):
        rows = [replace(self.name,frame=100),replace(self.role,frame=100)]
        for witness in (replace(self.parent,frame=100,shot_index=1),
                        replace(self.parent,frame=39),
                        replace(self.parent,frame=99,confidence=.8),
                        replace(self.parent,frame=99,source='reuse'),
                        replace(self.parent,frame=99,bbox=ocr.PixelBBox(100,908,184,152))):
            self.assertEqual(len(self.repair([witness,*rows])),3)

    def test_ambiguous_names_and_unwitnessed_pair_stay_separate(self):
        self.assertEqual(len(self.repair([self.name,self.role])),2)
        rows = [replace(self.parent,frame=1),replace(self.parent,frame=1,text='\u674e\u5c1a\u4e66\n\uff08\u6211\u7239\uff09'),
                self.name,replace(self.name,text='\u674e\u5c1a\u4e66'),self.role]
        self.assertEqual(len(self.repair(rows)),5)


class RevealedCaptionTests(unittest.TestCase):
    metadata = ocr.VideoMetadata('test.mp4',1080,1440,30,100,100/30)

    def segment(self,text,first,last,x,width=400,shot=0,y=650):
        box = ocr.PixelBBox(x,y,width,50)
        s = ocr.SegmentDraft(text,text,shot,first,last,box,box,0,0)
        ocr.replace_segment_observations(s,[ocr.BBoxObservation(f,replace(box,x=x+(f-first)*5),.97)
                                           for f in range(first,last+1)])
        return s

    def merge(self,segments):
        return ocr.coalesce_revealed_caption_fragments(segments,metadata=self.metadata,cover_padding_px=8)

    def test_suffix_reveal_inside_canvas_keeps_full_caption_and_motion(self):
        full = self.segment('\u6c88\u603b\u5979\u8fd8\u90a3\u4e48\u5c0f',10,20,200)
        tail = self.segment('\u4e48\u5c0f',6,12,466,width=114)
        result = self.merge([tail,full])
        self.assertEqual(len(result),1)
        self.assertEqual((result[0].first_frame,result[0].last_frame),(6,20))
        self.assertEqual(result[0].text,full.text)
        self.assertEqual(result[0].observations[0].bbox.x,180)
        self.assertEqual(result[0].observations[-1].bbox.x,250)

    def test_gap_scene_cut_and_other_lane_are_not_joined(self):
        for first,last,shot,y in ((3,8,0,650),(6,12,1,650),(6,12,0,850)):
            with self.subTest(first=first,shot=shot,y=y):
                full = self.segment('\u6c88\u603b\u5979\u8fd8\u90a3\u4e48\u5c0f',10,20,200)
                tail = self.segment('\u4e48\u5c0f',first,last,466,width=114,shot=shot,y=y)
                self.assertEqual(len(self.merge([tail,full])),2)

    def test_stationary_sequential_sentences_with_suffix_are_not_joined(self):
        full = self.segment('\u6c88\u603b\u5979\u8fd8\u90a3\u4e48\u5c0f',10,20,200)
        full.observations = [replace(o,bbox=full.anchor_bbox) for o in full.observations]
        tail = self.segment('\u4e48\u5c0f',6,9,466,width=114)
        self.assertEqual(len(self.merge([tail,full])),2)

    def test_partially_occluded_name_requires_overlapping_visible_evidence(self):
        full_text = '\u6c88\u95fd\u6e05'
        for first,shot,y,confidence,expected in ((694,0,1002,.99,1),(702,0,1002,.99,2),
                                               (694,1,1002,.99,2),(694,0,1150,.99,2),
                                               (694,0,1002,.8,2)):
            full = self.segment(full_text,677,701,238,width=166,y=1006)
            part = self.segment(full_text[:2],first,769,235,width=112,shot=shot,y=y)
            for segment,height in ((full,60),(part,68)):
                box = replace(segment.anchor_bbox,height=height)
                ocr.replace_segment_observations(segment,[replace(o,bbox=box,confidence=confidence)
                                                         for o in segment.observations])
            result = self.merge([full,part])
            self.assertEqual(len(result),expected)
            if expected == 1:
                self.assertEqual((result[0].first_frame,result[0].last_frame),(677,769))
                self.assertEqual(result[0].text,full_text)
                self.assertEqual(result[0].observations[-1].bbox.width,166)

    def test_long_dropout_requires_edge_evidence_on_every_frame(self):
        for failure in (False,True):
            first = self.segment('\u7238\u7238\u661f\u661f\u9192\u4e86',0,2,100)
            last = self.segment(first.text,21,24,100)
            for s in (first,last):
                ocr.replace_segment_observations(s,[replace(o,bbox=s.anchor_bbox) for o in s.observations])
            frame = np.random.default_rng(1).integers(0,256,(1440,1080,3),dtype=np.uint8)
            edge_calls = []
            def match(**kwargs):
                if kwargs.get('feature_mode') == 'edges':
                    edge_calls.append(1)
                    if failure and len(edge_calls)==8:
                        return kwargs['predicted'],.2
                return kwargs['predicted'],.99
            with patch.object(ocr.cv2,'VideoCapture',return_value=Mock()), \
                    patch.object(ocr,'read_frame',return_value=frame), \
                    patch.object(ocr,'match_template_bbox',side_effect=match):
                result = ocr.bridge_verified_stationary_dropouts([first,last],video_path=Path('test.mp4'),
                          metadata=self.metadata,max_gap_frames=24,cover_padding_px=8)
            self.assertEqual(len(result),2 if failure else 1)
            if not failure:
                self.assertEqual(len(edge_calls),18)


class ResidualCropAndTextTests(unittest.TestCase):
    def test_low_confidence_glyph_inside_clear_name_is_not_an_extra_layer(self):
        name = detection('\u6c88\u95fd\u6e05',284,1096,239,86,.999)
        crop = detection('\u9752',475,1095,51,91,.857)
        self.assertEqual(ocr.suppress_weak_glyph_crops([name,crop]),[name])
        self.assertEqual(ocr.suppress_weak_glyph_crops([crop]),[crop])
        for other in (replace(crop,confidence=.96),replace(crop,bbox=replace(crop.bbox,y=1200))):
            self.assertEqual(len(ocr.suppress_weak_glyph_crops([name,other])),2)

    def test_question_boundary_overlap_stays_one_line(self):
        rows = [detection('\u4f60\u662f\u8c01\uff1f',92,653,238,59,.99),
                detection('\u600e\u4e48\u5728\u6211\u5bb6',300,659,266,48,.994)]
        kwargs = dict(line_gap_factor=.4,max_line_gap_height_ratio=.65,frame_width=1080,
                      frame_height=1440,max_line_width_ratio=.68)
        self.assertEqual(len(ocr.group_nearby_line_detections(rows,canonical_captions=True,**kwargs)),1)
        self.assertEqual(len(ocr.group_nearby_line_detections(rows,canonical_captions=False,**kwargs)),2)

    def merge_readings(self,readings,canonical=True):
        return ocr.merge_detections(readings,metadata=RevealedCaptionTests.metadata,tracking_mode='keyframes',
                 canonical_captions=canonical,sample_step_frames=1,max_gap_frames=3,text_similarity_threshold=.75,
                 iou_threshold=.2,exposure_threshold=.3,slow_motion_split_px=12,
                 slow_motion_min_detections=3,slow_motion_window=5,cover_padding_px=8)

    def test_track_promotes_full_caption_but_not_reuse_or_single_bad_read(self):
        short = '\u603b\uff0c\u5979\u8fd8\u90a3\u4e48\u5c0f'
        full = '\u6c88' + short
        readings = [replace(detection(short,200+i*5,650,370,58),frame=i) for i in range(5)]
        readings += [replace(detection(full,225+i*5,650,400,58),frame=5+i) for i in range(3)]
        result = self.merge_readings(readings)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0].text,full)
        self.assertEqual(len(result[0].observations),8)
        self.assertEqual(self.merge_readings(readings,canonical=False)[0].text,short)
        self.assertEqual(self.merge_readings(readings[:6])[0].text,short)
        reused = readings[:5]+[replace(d,source='reuse') for d in readings[5:]]
        self.assertEqual(self.merge_readings(reused)[0].text,short)

    def test_stationary_caption_corrects_initial_missing_character_from_direct_votes(self):
        wrong = '\u6211\u4e3a\u6211\u5728\u671d\u5802\u8c0b\u4e86\u4e2a\u5dee\u4e8b'
        correct = '\u6211\u7239\u4e3a\u6211\u5728\u671d\u5802\u8c0b\u4e86\u4e2a\u5dee\u4e8b'
        rows = [replace(detection(wrong if i==0 else correct,100,20,900,80),frame=i) for i in range(4)]
        result = self.merge_readings(rows)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0].text,correct)
        self.assertEqual((result[0].first_frame,result[0].last_frame),(0,3))
        self.assertTrue(all(o.bbox==rows[0].bbox for o in result[0].observations))
        self.assertEqual(self.merge_readings(rows,canonical=False)[0].text,wrong)

    def test_consensus_does_not_count_tracker_reuse_or_ambiguous_votes(self):
        a = '\u5b9e\u7136\u6709\u4e00\u5929\u7cfb\u7edf\u51fa\u73b0\u4e86'
        b = '\u7a81' + a[1:]
        for source in ('reuse','tracker','ocr_tracker','bridge'):
            rows = [detection(a,100,20,800,80)] + [replace(detection(b,100,20,800,80),frame=i,source=source)
                                                   for i in range(1,8)]
            self.assertEqual(self.merge_readings(rows)[0].text,a)
        tied = [replace(detection(a if i%2==0 else b,100,20,800,80),frame=i) for i in range(6)]
        self.assertEqual(self.merge_readings(tied)[0].text,a)

    def test_consensus_deduplicates_readings_from_one_frame(self):
        a = '\u5b9e\u7136\u6709\u4e00\u5929\u7cfb\u7edf\u51fa\u73b0\u4e86'
        b = '\u7a81' + a[1:]
        segment = RevealedCaptionTests().segment(a,0,10,100)
        ocr.choose_direct_caption_consensus(segment,[detection(b,100,20,800,80)]*6)
        self.assertEqual(segment.text,a)

    def test_consensus_keeps_existing_brackets_when_only_punctuation_differs(self):
        original = '\u7238\u7238\u771f\u5e05\u554a\u53ef\uff08\u68a6\u8bdd\uff09'
        clipped = original.replace('\uff08','')
        rows = [detection(original,100,20,800,80,.95)]
        rows += [replace(detection(clipped,100,20,800,80,.99),frame=i) for i in range(1,5)]
        self.assertEqual(self.merge_readings(rows)[0].text,original)


if __name__ == '__main__':
    unittest.main()
