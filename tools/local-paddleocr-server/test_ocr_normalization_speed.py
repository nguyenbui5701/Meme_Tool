import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import profile_ocr_kf8 as profile
import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


class NormalizeImage:
    def __init__(self, mean=(.485, .456, .406), std=(.229, .224, .225)):
        self.scale = np.float32(1 / 255)
        self.mean = np.array(mean, np.float32).reshape(1, 1, 3)
        self.std = np.array(std, np.float32).reshape(1, 1, 3)

    def __call__(self, data):
        data['image'] = (np.asarray(data['image']).astype('float32') * self.scale - self.mean) / self.std
        return data


NormalizeImage.__module__ = 'ppocr.data.imaug.operators'


class NormalizationTests(unittest.TestCase):
    def assert_exact(self, operator, image):
        wrapper = ocr.Uint8DetectorNormalization(operator)
        before = np.asarray(image).copy()
        expected = operator({'image': image, 'shape': (1, 2)})
        data = {'image': image, 'shape': (1, 2)}
        actual = wrapper(data)
        self.assertIs(actual, data)
        self.assertEqual(actual['shape'], (1, 2))
        self.assertEqual(actual['image'].dtype, expected['image'].dtype)
        self.assertEqual(actual['image'].tobytes(), expected['image'].tobytes())
        np.testing.assert_array_equal(np.asarray(image), before)

    def test_all_byte_values_each_channel_and_custom_constants(self):
        ramp = np.arange(256, dtype=np.uint8)
        image = np.stack([ramp, np.roll(ramp, 15), ramp[::-1]], axis=-1)[:, None, :]
        for operator in (NormalizeImage(), NormalizeImage((.1, .2, .3), (1, .5, .9))):
            self.assert_exact(operator, image)

    def test_noncontiguous_rotated_reversed_roi_and_readonly(self):
        image = np.random.default_rng(5).integers(0, 256, (100, 80, 3), dtype=np.uint8)
        image.flags.writeable = False
        for sample in (image, image[::2, 3:60], image[:, ::-1], np.rot90(image)):
            self.assert_exact(NormalizeImage(), sample)

    def test_float_and_pil_use_original_operator(self):
        for image in (np.ones((4, 5, 3), np.float32) * 77.5, Image.new('RGB', (4, 5), 'red')):
            self.assert_exact(NormalizeImage(), image)

    def test_install_is_instance_local_and_idempotent(self):
        original = NormalizeImage()
        sentinel = object()
        first = SimpleNamespace(text_detector=SimpleNamespace(preprocess_op=[sentinel, original]))
        second = SimpleNamespace(text_detector=SimpleNamespace(preprocess_op=[original]))
        self.assertEqual(ocr.install_detector_normalization_lookup(first), 1)
        self.assertIs(first.text_detector.preprocess_op[0], sentinel)
        self.assertIs(second.text_detector.preprocess_op[0], original)
        self.assertEqual(ocr.install_detector_normalization_lookup(first), 0)
        self.assertEqual(ocr.install_detector_normalization_lookup(SimpleNamespace()), 0)

    def test_unknown_operator_and_chw_are_not_replaced(self):
        chw = NormalizeImage()
        chw.mean = chw.mean.reshape(3, 1, 1)
        engine = SimpleNamespace(text_detector=SimpleNamespace(preprocess_op=[object(), chw]))
        self.assertEqual(ocr.install_detector_normalization_lookup(engine), 0)

    def test_actual_installed_paddle_operator_without_loading_gpu(self):
        try:
            path = importlib.metadata.distribution('paddleocr').locate_file('paddleocr/ppocr/data/imaug/operators.py')
        except importlib.metadata.PackageNotFoundError:
            self.skipTest('PaddleOCR is not installed')
        if not path.is_file():
            self.skipTest('PaddleOCR 2.x operator source is unavailable')
        spec = importlib.util.spec_from_file_location('ppocr.data.imaug.operators', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        image = np.random.default_rng(12).integers(0, 256, (120, 160, 3), dtype=np.uint8)
        self.assert_exact(module.NormalizeImage(order='hwc'), image)

    def test_original_stays_default(self):
        with patch.object(ocr.sys, 'argv', ['ocr', 'test.mp4', '--output', 'test.json']):
            self.assertEqual(ocr.parse_args().det_normalization, 'original')


class NormalizationProfileTests(unittest.TestCase):
    def test_comparison_launches_two_workers_and_checks_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / 'video.mp4'
            video.touch()
            output = root / 'reports'
            commands = []

            def run(command):
                commands.append(command)
                mode = command[command.index('--mode') + 1]
                profile.write_json(output / f'{mode}.profile.json', {'wall_seconds': 2 if mode == 'original' else 1})
                profile.write_json(output / f'{mode}.timeline.json', {'segments': []})
                return 0

            argv = ['profile', str(video), '--output-dir', str(output), '--mode', 'compare-normalization']
            with patch.object(profile.sys, 'argv', argv), patch.object(profile.subprocess, 'call', side_effect=run):
                self.assertEqual(profile.main(), 0)
            self.assertEqual(len(commands), 2)
            result = json.loads((output / 'comparison.json').read_text())
            self.assertTrue(result['exact_json_match'])
            self.assertEqual(result['profiled_speedup'], 2)

    def test_worker_uses_sequential_reader_and_explicit_normalization(self):
        with tempfile.TemporaryDirectory() as temporary:
            for mode in ('original', 'lut'):
                args = argparse.Namespace(output_dir=Path(temporary), video=Path('video.mp4'), mode=mode,
                                          start_time=0, duration=60, full_video=False)

                def main():
                    argv = list(profile.sys.argv)
                    self.assertEqual(argv[argv.index('--frame-read-mode') + 1], 'sequential')
                    self.assertEqual(argv[argv.index('--det-normalization') + 1], mode)
                    return 0

                with patch.object(profile.sys, 'argv', []), patch.object(ocr, 'main', side_effect=main):
                    self.assertEqual(profile.worker(args), 0)


if __name__ == '__main__':
    unittest.main()
