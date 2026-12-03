import copy
import json
import unittest
from pathlib import Path

import localize_capcut_draft as local
from build_capcut_project import load_chatgpt_translations
from test_localize_capcut_draft import make_draft, make_ocr, localization_entries
from test_translate_ocr_local import make_summary


class CapCutRoleColorTests(unittest.TestCase):
    def test_all_roles_set_native_and_rich_text_color_and_shadow(self):
        for role in local.SEGMENT_ROLES:
            with self.subTest(role=role):
                material = make_draft()['materials']['texts'][0]
                content = json.loads(material['content'])
                content['styles'] *= 2
                material['content'] = json.dumps(content)
                original = copy.deepcopy(material)
                local.apply_segment_role_style(material, role)
                shadow = role not in ('dialogue', 'label')
                expected = '#F4C70F' if shadow else '#0090FF' if role == 'dialogue' else '#000000'
                self.assertEqual(material['text_color'], expected)
                self.assertEqual(material['has_shadow'], shadow)
                result = json.loads(material['content'])
                self.assertEqual(result['text'], content['text'])
                for style in result['styles']:
                    self.assertEqual(style['fill']['content']['solid']['color'],
                                     [int(expected[i:i+2], 16)/255 for i in (1, 3, 5)])
                    self.assertEqual(style['size'], content['styles'][0]['size'])
                    self.assertEqual(style['range'], content['styles'][0]['range'])
                    self.assertEqual(len(style['shadows']), int(shadow))
                    if shadow:
                        self.assertEqual(style['shadows'][0]['content']['solid']['color'], [0, 0, 0])
                for key in ('font_size', 'text_size', 'background_color', 'background_alpha', 'group_id'):
                    self.assertEqual(material[key], original[key])

    def test_donor_shadow_is_removed_for_dialogue_and_label(self):
        material = make_draft()['materials']['texts'][0]
        for role in ('dialogue', 'label'):
            local.apply_segment_role_style(material, 'title')
            local.apply_segment_role_style(material, role)
            self.assertFalse(material['has_shadow'])
            self.assertEqual(json.loads(material['content'])['styles'][0]['shadows'], [])

    def test_local_output_role_survives_builder_validation_and_safety(self):
        summary = make_summary()
        summary.results['ocr_001'].segment_role = 'label'
        summary.results['ocr_002'].segment_role = 'warning'
        payload = local.translation_output_payload(make_ocr(), summary)
        self.assertEqual([r['segmentRole'] for r in payload['translations']], ['label', 'warning'])
        loaded = load_chatgpt_translations(make_ocr(), payload, safety_profile='multi-platform')
        self.assertEqual([r.segment_role for r in loaded.values()], ['label', 'warning'])

    def test_invalid_explicit_role_fails_but_legacy_is_not_guessed(self):
        payload = local.translation_output_payload(make_ocr(), make_summary())
        loaded = load_chatgpt_translations(make_ocr(), payload, safety_profile='multi-platform')
        self.assertEqual(loaded['ocr_001'].segment_role, 'unspecified')
        for invalid in ('blue', '', None, 'unspecified'):
            payload['translations'][0]['segmentRole'] = invalid
            with self.assertRaisesRegex(ValueError, 'Invalid segmentRole'):
                load_chatgpt_translations(make_ocr(), payload, safety_profile='multi-platform')

    def test_builder_colors_do_not_change_geometry_timing_or_background(self):
        ocr, base, summary = make_ocr(), make_draft(), make_summary()
        original = copy.deepcopy(base)
        legacy, info = local.build_localized_draft(ocr, base, summary.results)
        self.assertEqual(info['unclassifiedStyleIds'], ['ocr_001', 'ocr_002'])
        summary.results['ocr_001'].segment_role = 'narration'
        summary.results['ocr_002'].segment_role = 'dialogue'
        styled, info = local.build_localized_draft(ocr, base, summary.results)
        self.assertEqual(base, original)
        self.assertEqual(info['unclassifiedStyleIds'], [])
        a, b = localization_entries(legacy), localization_entries(styled)
        for key in a:
            old_seg, old_mat = a[key]
            seg, mat = b[key]
            for field in ('target_timerange', 'raw_segment_id', 'clip', 'keyframe_refs'):
                self.assertEqual(seg[field], old_seg[field])
            def paths(segment):
                return [(g['property_type'], [(k['time_offset'], k['values']) for k in g['keyframe_list']])
                        for g in segment['common_keyframes']]
            self.assertEqual(paths(seg), paths(old_seg))
            for field in ('font_size', 'text_size', 'background_color', 'background_width', 'background_height'):
                self.assertEqual(mat[field], old_mat[field])
        self.assertEqual(b['ocr_001'][1]['text_color'], '#F4C70F')
        self.assertEqual(b['ocr_002'][1]['text_color'], '#0090FF')
        self.assertEqual(styled['materials']['videos'], base['materials']['videos'])
        self.assertEqual(styled['platform'], base['platform'])

    def test_prompt_and_structured_schema_require_roles(self):
        schema = local.translation_batch_schema()['properties']['translations']['items']
        self.assertIn('segmentRole', schema['required'])
        self.assertEqual(set(schema['properties']['segmentRole']['enum']), set(local.SEGMENT_ROLES))
        for version in ('1.3.2', '1.3.3'):
            path = Path(__file__).with_name(f'Prompt_dich_v{version}_translation_only.txt')
            rules = local.load_translation_rules(path)
            self.assertIn('segmentRole', rules)
            self.assertIn('#0090FF', rules)
            self.assertIn('#F4C70F', rules)
            self.assertNotIn('OUTPUT DUY', rules)

    def test_character_monologue_is_dialogue_not_editorial_narration(self):
        prompt = local.translation_system_prompt('multi-platform')
        self.assertIn('character monologue, inner thoughts', prompt)
        self.assertIn('NOT a character telling', prompt)
        self.assertIn('First-person grammar alone is not decisive', prompt)
        for version in ('1.3.2', '1.3.3'):
            rules = local.load_translation_rules(Path(__file__).with_name(
                f'Prompt_dich_v{version}_translation_only.txt'))
            self.assertIn('HARD CHECK:', rules)
            self.assertIn('banner teaser', rules.lower())



if __name__ == '__main__':
    unittest.main()
