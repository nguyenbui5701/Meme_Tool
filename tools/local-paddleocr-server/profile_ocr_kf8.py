"""Profile KF8 decoding or detector normalization with exact JSON comparison."""
from __future__ import annotations

import argparse
import cProfile
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import pstats
import subprocess
import sys
from time import perf_counter


PIPELINE = 'video_ocr_timeline_v4_smooth_fix3_no_flicker'
STAGES = {
    'collect_video_detections', 'run_ocr_on_frame', 'run_small_text_roi_pass',
    'recover_rotated_labels', 'reread_suspect_rotated_labels', 'reread_symbol_heavy_captions',
    'merge_detections', 'apply_temporal_text_voting', 'bridge_missing_text_gaps',
    'coalesce_canonical_caption_layouts', 'coalesce_edge_clipped_motion_fragments',
    'coalesce_motion_track_segments', 'absorb_overlapping_motion_fragments',
    'bridge_verified_stationary_dropouts', 'refine_motion_observations_with_template_tracking',
    'finalize_motion_tracking', 'export_inpaint_assets_zip',
    'normalize_uint8_cpu',
}


def write_json(path: Path, value: dict) -> None:
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def worker(args: argparse.Namespace) -> int:
    import video_ocr_timeline_v4_smooth_fix3_no_flicker as pipeline

    output = args.output_dir / f'{args.mode}.timeline.json'
    if output.exists():
        raise ValueError(f'Refusing to overwrite {output}')
    reader = args.mode if args.mode in ('seek', 'sequential') else 'sequential'
    sys.argv = [PIPELINE, str(args.video), '--output', str(output),
                '--tracking-mode', 'keyframes', '--motion-profile', 'smooth',
                '--sample-step-frames', '1', '--ocr-scale', '1.0',
                '--frame-read-mode', reader, '--start-time', str(args.start_time)]
    if args.mode in ('original', 'lut'):
        sys.argv.extend(['--det-normalization', args.mode])
    if not args.full_video:
        sys.argv.extend(['--end-time', str(args.start_time + args.duration)])
    profiler = cProfile.Profile()
    started, code = perf_counter(), 2
    try:
        code = profiler.runcall(pipeline.main)
        return code
    except KeyboardInterrupt:
        code = 130
        return code
    finally:
        elapsed = perf_counter() - started
        profiler.dump_stats(str(args.output_dir / f'{args.mode}.pstats'))
        stats = pstats.Stats(profiler).stats
        stages, capture_times = [], {}
        for (filename, line, name), (_, calls, own, inclusive, _) in stats.items():
            if (name in STAGES and Path(filename).stem == PIPELINE) or (name == 'ocr' and Path(filename).name == 'paddleocr.py'):
                stages.append({'function': name, 'calls': calls, 'inclusive_seconds': inclusive,
                               'own_seconds': own})
            if name == '__call__' and Path(filename).name == 'operators.py':
                stages.append({'function': f'operators.py:{line}.__call__', 'calls': calls,
                               'inclusive_seconds': inclusive, 'own_seconds': own})
            if 'VideoCapture' in name and ("'set'" in name or "'read'" in name):
                capture_times[name] = {'calls': calls, 'seconds': inclusive}
        report = {
            'video': str(args.video), 'mode': args.mode, 'exit_code': code,
            'wall_seconds': elapsed, 'python': platform.python_version(),
            'pipeline_sha256': hashlib.sha256(Path(pipeline.__file__).read_bytes()).hexdigest(),
            'note': 'Profiled timings include instrumentation overhead. Nested inclusive times must not be added.',
            'arguments': sys.argv[1:], 'capture_operations_all_stages': capture_times,
            'stages': sorted(stages, key=lambda item: item['inclusive_seconds'], reverse=True),
        }
        write_json(args.output_dir / f'{args.mode}.profile.json', report)
        print(f'[ocr-profile] {args.mode}: {elapsed:.1f}s, exit={code}', flush=True)


def first_difference(a, b, path='$') -> str | None:
    if type(a) is not type(b):
        return path
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return path + ' (keys)'
        for key in a:
            found = first_difference(a[key], b[key], path + '.' + key)
            if found:
                return found
    elif isinstance(a, list):
        if len(a) != len(b):
            return path + ' (length)'
        for index, (left, right) in enumerate(zip(a, b)):
            found = first_difference(left, right, f'{path}[{index}]')
            if found:
                return found
    elif a != b:
        return path
    return None


def load_baseline(directory: Path, args: argparse.Namespace) -> tuple[dict, dict]:
    report = json.loads((directory / 'sequential.profile.json').read_text(encoding='utf-8'))
    timeline = json.loads((directory / 'sequential.timeline.json').read_text(encoding='utf-8'))
    expected = [str(args.video), '--tracking-mode', 'keyframes', '--motion-profile', 'smooth',
                '--sample-step-frames', '1', '--ocr-scale', '1.0',
                '--frame-read-mode', 'sequential', '--start-time', str(args.start_time)]
    if not args.full_video:
        expected.extend(['--end-time', str(args.start_time + args.duration)])
    actual = list(report['arguments'])
    output_index = actual.index('--output')
    del actual[output_index:output_index + 2]
    # argparse's integer defaults and the worker's parsed floats serialize
    # differently (0 vs 0.0). Compare numeric values, not their spelling.
    for arguments in (actual, expected):
        for index in range(1, len(arguments)):
            if arguments[index - 1] in {
                '--start-time', '--end-time', '--sample-step-frames', '--ocr-scale',
            }:
                arguments[index] = float(arguments[index])
    if report['exit_code'] != 0 or actual != expected:
        raise ValueError('Baseline video/range/settings do not match this run.')
    return report, timeline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--duration', type=float, default=60)
    parser.add_argument('--start-time', type=float, default=0)
    parser.add_argument('--full-video', action='store_true')
    parser.add_argument('--mode', choices=('compare', 'seek', 'sequential', 'compare-normalization', 'original', 'lut'), default='compare')
    parser.add_argument('--baseline-dir', type=Path,
                        help='Compare one new sequential run with a saved sequential profile/timeline.')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.video = args.video.resolve()
    if not args.video.is_file() or args.duration <= 0 or args.start_time < 0:
        parser.error('Provide an existing video, positive duration, and non-negative start time.')
    baseline = None
    if args.baseline_dir:
        if args.mode != 'sequential' or args.worker:
            parser.error('--baseline-dir requires --mode sequential (parent process).')
        try:
            baseline = load_baseline(args.baseline_dir, args)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f'Invalid baseline: {exc}')
    if args.worker:
        if args.mode in ('compare', 'compare-normalization') or args.output_dir is None:
            parser.error('Invalid worker invocation.')
        return worker(args)

    root = (args.output_dir or args.video.parent / 'audit_speed_kf8' /
            datetime.now().strftime('%Y%m%d-%H%M%S-%f')).resolve()
    root.mkdir(parents=True, exist_ok=False)
    print(f'[ocr-profile] reports: {root}', flush=True)
    pairs = {'compare': ('seek', 'sequential'), 'compare-normalization': ('original', 'lut')}
    modes = pairs.get(args.mode, (args.mode,))
    for index, mode in enumerate(modes, 1):
        print(f'[ocr-profile] run {index}/{len(modes)}: {mode}', flush=True)
        command = [sys.executable, '-u', str(Path(__file__).resolve()), str(args.video),
                   '--output-dir', str(root), '--duration', str(args.duration),
                   '--start-time', str(args.start_time), '--mode', mode, '--worker']
        if args.full_video:
            command.append('--full-video')
        try:
            code = subprocess.call(command)
        except KeyboardInterrupt:
            return 130
        if code:
            print(f'[ocr-profile] run failed, exit={code}; diagnostic files: {root}', flush=True)
            return code if code > 0 else 2
    if args.mode in pairs:
        timelines = {mode: json.loads((root / f'{mode}.timeline.json').read_text(encoding='utf-8')) for mode in modes}
        reports = {mode: json.loads((root / f'{mode}.profile.json').read_text(encoding='utf-8')) for mode in modes}
        before, after = modes
        difference = first_difference(timelines[before], timelines[after])
        summary = {
            'video': str(args.video), 'exact_json_match': difference is None,
            'first_difference': difference,
            f'{before}_wall_seconds': reports[before]['wall_seconds'],
            f'{after}_wall_seconds': reports[after]['wall_seconds'],
            'profiled_speedup': reports[before]['wall_seconds'] / max(.001, reports[after]['wall_seconds']),
            'note': 'Two separate processes, one experimental setting differs. Compare covers the requested time range only.',
        }
        write_json(root / 'comparison.json', summary)
        print(f"[ocr-profile] exact JSON match: {summary['exact_json_match']}; "
              f"profiled speedup: {summary['profiled_speedup']:.2f}x", flush=True)
        if difference:
            print(f'[ocr-profile] inspect first difference at: {difference}', flush=True)
            return 3
    if baseline is not None:
        old_report, old_timeline = baseline
        new_report = json.loads((root / 'sequential.profile.json').read_text(encoding='utf-8'))
        new_timeline = json.loads((root / 'sequential.timeline.json').read_text(encoding='utf-8'))
        difference = first_difference(old_timeline, new_timeline)
        summary = {
            'baseline_dir': str(args.baseline_dir.resolve()),
            'exact_json_match': difference is None, 'first_difference': difference,
            'baseline_wall_seconds': old_report['wall_seconds'],
            'current_wall_seconds': new_report['wall_seconds'],
            'profiled_speedup': old_report['wall_seconds'] / max(.001, new_report['wall_seconds']),
            'note': 'Historical baseline; machine load and GPU state may differ. Same requested settings.',
        }
        write_json(root / 'comparison.json', summary)
        print(f"[ocr-profile] baseline exact JSON match: {difference is None}; "
              f"profiled speedup: {summary['profiled_speedup']:.2f}x", flush=True)
        if difference:
            print(f'[ocr-profile] inspect first difference at: {difference}', flush=True)
            return 3
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
