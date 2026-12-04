"""One-window TASK-001 diagnostic entry. Observe the final validator, never replay it."""

import argparse
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from functools import wraps
import hashlib
import json
from pathlib import Path
import runpy
import sys


TOOL = Path(__file__).resolve().parents[1]
CANONICAL = TOOL / "video_ocr_timeline_v4_smooth_fix3_no_flicker.py"
SOURCE_BLOBS = {
    CANONICAL.name: "4fb3af34fbfc85b8386b365fc99f6cbcaab7e929",
    "task001_row_visibility.py": "08e9405161f3bc11931b6ac1c0759b71eb256ad3",
}
INPUT_HASHES = {
    "video": "89eb25eb79ccf74b3b40316c98d68a5823f259e7c2569cb64cbbd9503157d38b",
    "reference": "33743c8c4cdfbe5986012ed22e90d454db6da05813a19bd3e14934b6c2038565",
    "phase_a": "6793e58db3af4077b1139edd27ce5d174e1633e62502d64d39ffcd3acf214354",
}
OPTIONS = (
    "--tracking-mode", "keyframes", "--motion-profile", "smooth",
    "--motion-keyframe-density", "adaptive", "--sample-step-frames", "1",
    "--ocr-scale", "1.0", "--det-normalization", "lut", "--frame-read-mode",
    "sequential", "--start-time", "46", "--end-time", "54.2", "--progress-every-frames", "150",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob(path):
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode("ascii") + data).hexdigest()


def detached(value):
    """Serialize immutable values and copy containers without editing originals."""
    if is_dataclass(value):
        return {field.name: detached(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(k): detached(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [detached(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((detached(v) for v in value), key=wire)
    if callable(value):
        return {"callable": value.__qualname__}
    return value


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def state_digest(visibility, segments):
    return hashlib.sha256(wire(detached([vars(visibility), segments]))).hexdigest()


def write_new(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def receipt_wrapper(original, interval_method, emit, run):
    """Forward the same objects exactly once; diagnostic failure cannot mask a verdict."""
    @wraps(original)
    def validate(visibility, segments, bbox_at):
        run["validator_calls"] += 1
        result = {"outcome": "ACCEPT"}
        previous_profiler = sys.getprofile()
        record = {"evaluated_boxes": {}, "bbox_evaluations": 0, "intervals": {}, "profile_errors": []}
        errors = record["profile_errors"]
        try:
            positions = {id(draft): index for index, draft in enumerate(segments)}
            box_code = bbox_at.__code__
            segment_arg, frame_arg = box_code.co_varnames[:2]
            record.update({
                "before_sha256": state_digest(visibility, segments),
                "support": detached(visibility.support),
                "families": detached(visibility.families),
                "reuse_source": detached(visibility.reused_from),
                "sample_step": visibility.step,
                "min_iou": visibility.min_iou,
                "drafts": detached(segments),
                "validator": {"file": original.__code__.co_filename,
                              "first_line": original.__code__.co_firstlineno},
            })
        except Exception as exc:
            errors.append(f"snapshot: {type(exc).__name__}: {exc}")

        def observe(frame, event, value):
            if event != "return":
                return
            try:
                if frame.f_code is box_code:
                    variables = frame.f_locals
                    index = str(positions[id(variables[segment_arg])])
                    number = str(variables[frame_arg])
                    boxes = record["evaluated_boxes"].setdefault(index, {})
                    one = detached(value)
                    if number in boxes and boxes[number] != one:
                        errors.append(f"inconsistent bbox result at draft {index}, frame {number}")
                    boxes[number] = one
                    record["bbox_evaluations"] += 1
                elif frame.f_code is interval_method.__code__:
                    variables = frame.f_locals
                    index = str(positions[id(variables["segment"])])
                    record["intervals"][index] = detached({
                        key: variables[key] for key in ("samples", "native", "runs", "frame")
                        if key in variables
                    })
                elif frame.f_code is original.__code__:
                    record["ownership"] = detached(frame.f_locals.get("ownership", {}))
            except Exception as exc:
                errors.append(f"profile: {type(exc).__name__}: {exc}")

        profiling = not errors and previous_profiler is None
        if profiling:
            sys.setprofile(observe)
        elif previous_profiler is not None:
            errors.append("a profiler was already active")
        try:
            return original(visibility, segments, bbox_at)
        except BaseException as exc:
            result = {"outcome": "REJECT", "type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            if profiling:
                sys.setprofile(previous_profiler)
            record["verdict"] = result
            try:
                record["after_sha256"] = state_digest(visibility, segments)
                record["unchanged"] = record.get("before_sha256") == record["after_sha256"]
                emit(record)
                run["ledger_writes"] += 1
            except Exception as exc:
                run["capture_errors"].append(f"{type(exc).__name__}: {exc}")

    return validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--phase-a", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--executed-sha", required=True)
    args = parser.parse_args()
    verified_blobs = {name: git_blob(TOOL / name) for name in SOURCE_BLOBS}
    hashes = {name: sha256_file(getattr(args, name)) for name in INPUT_HASHES}
    if (verified_blobs != SOURCE_BLOBS or hashes != INPUT_HASHES or args.video.name != "m8.mp4"
            or sys.getprofile() is not None):
        parser.error("Runtime source, inputs, video identity, or profiler differs from the approved run")

    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    original_argv = sys.argv
    canonical_argv = [str(CANONICAL), str(args.video.resolve()),
                      "--output", str(run_dir / "candidate.json"), *OPTIONS]
    run = {"executed_sha": args.executed_sha, "source_blobs": verified_blobs, "input_hashes": hashes,
           "canonical_argv": canonical_argv, "frame_interval": [1380, 1626],
           "validator_calls": 0, "ledger_writes": 0, "capture_errors": []}
    sys.path.insert(0, str(TOOL))
    from task001_row_visibility import RowVisibility

    original = RowVisibility.validate
    RowVisibility.validate = receipt_wrapper(
        original, RowVisibility._validate_owned_interval,
        lambda record: write_new(run_dir / "validation-ledger.json", record), run,
    )
    status = 1
    try:
        sys.argv = canonical_argv
        runpy.run_path(str(CANONICAL), run_name="__main__")
        status = 0
    except SystemExit as exc:
        status = exc.code
        raise
    finally:
        RowVisibility.validate = original
        sys.argv = original_argv
        sys.path.pop(0)
        run["exit"] = status
        try:
            write_new(run_dir / "execution.json", run)
        except (OSError, ValueError) as exc:
            print(f"Cannot write execution receipt: {exc}", file=sys.stderr)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
