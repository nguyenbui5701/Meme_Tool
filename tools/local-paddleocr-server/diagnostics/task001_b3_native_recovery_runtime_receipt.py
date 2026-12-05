"""Passive receipt for one ordinary TASK-001 native recovery GPU window."""

import argparse
from collections import Counter
from contextlib import contextmanager
from importlib.metadata import version
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from time import perf_counter

if __package__:
    from . import task001_b3_runtime_receipt as previous
else:
    import task001_b3_runtime_receipt as previous


TOOL = Path(__file__).resolve().parents[1]
CANONICAL = TOOL / previous.CANONICAL.name
HELPER = TOOL / previous.HELPER.name
MEDIA = {**previous.MEDIA, "m10": "b73246beaed2a027fbbd62ffaebc4c2e85f782e4e9b10f9be538df2d8b7ed29b"}
HELPER_BLOB = "7d6dd65d1719aecd9c704c6fb98b50d4ac6c2860"
MODEL_PATHS = {"det": "det/ch/ch_PP-OCRv4_det_infer", "rec": "rec/ch/ch_PP-OCRv4_rec_infer",
               "cls": "cls/ch_ppocr_mobile_v2.0_cls_infer"}
L1_WITNESSES = (1202, 1203, 1204, 1205, 1206, 1207, 1208, 1209, 1210, 1211, 1212,
                1213, 1214, 1215, 1216, 1220, 1221, 1222, 1223, 1224)


def must(condition, message):
    if not condition:
        raise ValueError(message)


def preflight(args):
    gate = previous.WINDOWS[args.gate]
    video, _, _, _, reference, _ = gate

    def git(*argv):
        return subprocess.check_output(["git", *argv], cwd=TOOL, text=True).strip()

    must(git("status", "--porcelain") == "", "candidate worktree is not clean")
    must(git("rev-parse", "HEAD") == args.revision, "unexpected source revision")
    must(previous.git_blob(CANONICAL) == args.canonical_blob, "unexpected canonical source blob")
    must(previous.git_blob(HELPER) == HELPER_BLOB, "unchanged row helper required")
    must(args.video.name == video + ".mp4" and previous.sha256_file(args.video) == MEDIA[video],
         "source video SHA256 mismatch")
    must(previous.sha256_file(args.reference) == reference, "reference SHA256 mismatch")
    import paddle
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip()
    cuda = os.environ.get("CUDA_PATH", "")
    env = dict(python=sys.version.split()[0], paddle_gpu=version("paddlepaddle-gpu"),
               paddleocr=version("paddleocr"), cuda_path=cuda, driver=driver,
               compiled_cuda=paddle.is_compiled_with_cuda(), visible=paddle.device.cuda.device_count(),
               device=paddle.device.get_device())
    must((env["python"], env["paddle_gpu"], env["paddleocr"], Path(cuda).name) ==
         ("3.10.5", "2.6.1", "2.9.1", "v11.8"), "pinned Python/Paddle/CUDA packages differ")
    must(env["compiled_cuda"] and env["visible"] == 1 and env["device"] == "gpu:0"
         and driver == "NVIDIA GeForce RTX 3050 Ti Laptop GPU, 565.90, 4096 MiB", "pinned actual GPU unavailable")
    cache = Path.home() / ".paddleocr" / "whl"
    models = {mode: {file: previous.sha256_file(cache / relative / file)
                     for file in ("inference.pdmodel", "inference.pdiparams")}
              for mode, relative in MODEL_PATHS.items()}
    return env, cache, models


@contextmanager
def observe_recovery(canonical, helper, emit, save_frame, errors):
    """Extend the old passive observation protocol, not its source/hash guard."""
    with previous.observe(canonical, helper, emit, save_frame, errors):
        baseline = sys.getprofile()
        calls = Counter()
        decode = Counter()

        def profile(frame, event, result):
            baseline(frame, event, result)
            code = frame.f_code
            source = code.co_filename
            parent = frame.f_back
            try:
                if event == "call" and code.co_name == "ocr" and frame.f_globals.get("__name__") == "paddleocr.paddleocr":
                    origin = parent.f_code.co_name if parent is not None else None
                    kind = "targeted" if origin == "_recover_independent_composite" else "ordinary"
                    calls[kind] += 1
                    emit(dict(kind="model_call", scope=kind, origin=origin,
                              frame=parent.f_locals.get("frame_index") if parent else None))
                elif (event == "return" and code.co_name == "create_predictor"
                      and frame.f_globals.get("__name__", "").endswith("infer.utility") and result is not None):
                    loc = frame.f_locals
                    config = loc["config"]
                    emit(dict(kind="predictor", mode=loc["mode"], directory=loc["model_dir"],
                              gpu=config.use_gpu(), device=config.gpu_device_id()))
                elif event == "return" and code.co_name == "_recover_independent_composite" and source == str(canonical):
                    loc = frame.f_locals
                    emit(dict(kind="native_recovery", frame=loc["frame_index"], shot=loc["shot_index"], accepted=result,
                              **{k: loc.get(k) for k in ("reason", "eligible", "roi", "raw")}))
                elif event == "return" and source == str(helper) and code.co_name == "_validate_owned_interval":
                    loc = frame.f_locals
                    emit(dict(kind="interval", draft=loc["segment"].id, support=loc["samples"],
                              native=sorted(loc["native"]), variants=loc["verified_variants"]))
                elif event == "return" and source == str(helper) and code.co_name == "validate":
                    state = frame.f_locals["self"]
                    emit(dict(kind="template_lineage", accepted=[dict(draft=d.id, bindings=list(b.values()))
                              for d, b in state._template_lineage.values()], rejected=dict(state._template_rejected)))
                elif event == "c_call" and source == str(canonical) and getattr(result, "__name__", "") in {"read", "set"}:
                    if type(getattr(result, "__self__", None)).__name__ == "VideoCapture":
                        decode[(code.co_name, result.__name__)] += 1
            except Exception as exc:
                if len(errors) < 20:
                    errors.append(f"{code.co_name}:{event}: {type(exc).__name__}: {exc}")

        sys.setprofile(profile)
        try:
            yield
        finally:
            sys.setprofile(baseline)
            emit(dict(kind="passive_totals", calls=dict(calls),
                      decoder={f"{name}:{op}": n for (name, op), n in decode.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", required=True, choices=previous.WINDOWS)
    for flag in ("video", "reference", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for flag in ("revision", "canonical-blob"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--preflight", action="store_true")
    a = parser.parse_args()
    try:
        env, cache, models = preflight(a)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    a.out.mkdir(exist_ok=False)
    if a.preflight:
        previous.write_new(a.out / "preflight.json", dict(environment=env, models=models, revision=a.revision))
        return 0
    video, start, end, frames, reference, witnesses = previous.WINDOWS[a.gate]
    if a.gate == "l1":
        witnesses = (*witnesses, *L1_WITNESSES)
    argv = [str(CANONICAL), str(a.video.resolve()), "--output", str(a.out.resolve() / "candidate.json"),
            *previous.OPTIONS, "--start-time", start, "--end-time", end]
    errors = []
    counts = Counter()

    def save_frame(index, pixels):
        if index in witnesses:
            import cv2
            ok, image = cv2.imencode(".png", pixels)
            must(ok, "could not encode observed frame")
            with (a.out / f"frame-{index}.png").open("xb") as f:
                f.write(image.tobytes())

    original = sys.argv
    status = 1
    started = perf_counter()
    with (a.out / "ledger.jsonl").open("x", encoding="utf8") as ledger:
        def emit(record):
            ledger.write(json.dumps(previous.detached(record), ensure_ascii=False, separators=(",", ":")) + "\n")
            counts[record["kind"]] += 1

        try:
            sys.argv = argv
            sys.path.insert(0, str(TOOL))
            with observe_recovery(CANONICAL, HELPER, emit, save_frame, errors):
                runpy.run_path(str(CANONICAL), run_name="__main__")
            status = 0
        except SystemExit as exc:
            status = exc.code
        finally:
            sys.argv = original
            sys.path.pop(0)
            previous.write_new(a.out / "execution.json", dict(
                revision=a.revision, canonical=a.canonical_blob, environment=env, models=models,
                cache=cache.as_posix(), argv=argv, frames=frames, exit=status, capture_errors=errors,
                counts=dict(counts), seconds=perf_counter() - started))
    return status or (2 if errors else 0)


if __name__ == "__main__":
    raise SystemExit(main())
