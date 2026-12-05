"""TASK-001 R5: one corrected downstream CPU pass on sealed recorded inputs."""

import argparse
from collections import Counter
import importlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

if __package__:
    from . import task001_b3_recorded_cpu_replay as old
else:
    import task001_b3_recorded_cpu_replay as old


CANDIDATE = "4547c387cc20bc2419db7db10f8bf85c02681bff"
SOURCE_BLOB = "cea2de41dd45662b1658ade7d1569d25fb2cadbd"
HELPER_BLOB = "9041d4bebd49d4ef8bd25b376354f4a71aef8422"
R4R1 = "29f8c462fe7d480471b15c132827bfe4be1973087921b41790ea0ebf7fbc6090"
MANIFEST = "f4241855384163da6cbbc50941932e18bc3708a8500aebbd645d4caaaebcf008"
SUPPRESS = ("suppress_duplicate_segments", "call", 0)


def prefix(stages):
    seen = Counter()
    expected = {}
    for event in stages:
        label = event["name"], event["event"]
        key = (*label, seen[label])
        seen[label] += 1
        expected[key] = event["rows"]
        if key == SUPPRESS:
            return expected
    raise ValueError("No sealed duplicate suppression boundary")


def check_boundary(expected, matched, key, actual):
    if len(matched) == len(expected):
        return
    next_key = list(expected)[len(matched)]
    old.require(next_key, key, "next sealed stage")
    old.require(True, expected[key] == actual, f"{key} sealed stage rows identical")
    matched.add(key)


def events(contents):
    return [json.loads(line) for line in contents.splitlines()]


def archived(reports, media, reference):
    old.require(old.MEDIA_SHA, old.sha256_file(media), "media SHA256")
    old.require(old.REF_SHA, old.sha256_file(reference), "reference SHA256")
    runtime = old.bundle(reports / "task001-b3-r-20261205-private.zip", "runtime",
                         ("l1/execution.json", "l1/ledger.jsonl"))
    prior = old.bundle(reports / "task001-b3-o-r4-20261205-private.zip", "r4",
                       ("historical/status.json", "historical/ledger.jsonl", "historical-command.json"))
    r3 = old.bundle(reports / "task001-b3-o-r3-20261205-private.zip", "r3", ("combined-qualified.json",))
    old_path = reports / "task001-b3-o-r4-r1-20261205-private.zip"
    old.require(R4R1, old.sha256_file(old_path), "R4-R1 bundle")
    with ZipFile(old_path) as z:
        names = {n.replace("\\", "/"): n for n in z.namelist()}
        manifest = z.read(names["SHA256SUMS.txt"])
        old.require(MANIFEST, old.hashlib.sha256(manifest).hexdigest(), "R4-R1 manifest")
        checks = dict(reversed(line.split("  ", 1)) for line in manifest.decode("ascii").splitlines())
        old.require(18, len(checks), "manifest count")
        old.require(set(names) - {"SHA256SUMS.txt"}, set(checks), "bundle members")
        for name, digest in checks.items():
            old.require(digest, old.hashlib.sha256(z.read(names[name])).hexdigest(), f"{name} digest")
        saved = events(z.read(names["corrected/ledger.jsonl"]))
    recorded = json.loads(runtime["l1/execution.json"])
    old.require([old.FIRST, old.LAST], recorded["frames"], "recorded grid")
    old.require(old.VERSIONS["historical"][0], recorded["executed_sha"], "recorded source")
    old.require({"media": old.MEDIA_SHA, "reference": old.REF_SHA}, recorded["hashes"], "recorded hashes")
    incoming = events(runtime["l1/ledger.jsonl"])
    historical = old.bind_historical(json.loads(prior["historical/status.json"]),
                                     events(prior["historical/ledger.jsonl"]), incoming,
                                     json.loads(prior["historical-command.json"].decode("utf-8-sig")))
    return recorded, incoming, saved, historical, json.loads(r3["combined-qualified.json"])


def candidate(context):
    old.require("", subprocess.check_output(["git", "status", "--porcelain"], cwd=context, text=True),
                "candidate clean checkout")
    old.require(CANDIDATE, subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=context, text=True).strip(),
                "candidate revision")
    root = context / "tools/local-paddleocr-server"
    modules = []
    sys.path.insert(0, str(root))
    try:
        for name, digest in ((old.SOURCE, SOURCE_BLOB), (old.HELPER, HELPER_BLOB)):
            file = root / name
            old.require(digest, old.git_blob(file), f"{name} raw blob")
            module = importlib.import_module(file.stem)
            old.require(file, Path(module.__file__), f"{name} effective module")
            modules.append(module)
    finally:
        sys.path.pop(0)
    return modules


def capture_factory(o, media, log):
    native = o.cv2.VideoCapture

    def factory(label):
        def open_video(path):
            old.require(media, Path(path).resolve(), "decoder source")
            cv = o.cv2
            decoder = native(str(media), cv.CAP_ANY, [cv.CAP_PROP_HW_ACCELERATION, cv.VIDEO_ACCELERATION_NONE])
            try:
                old.require(True, decoder.isOpened(), "CPU decoder available")
                old.require(0, decoder.get(cv.CAP_PROP_HW_ACCELERATION), "decoder acceleration")
                old.require((1920, 1080, 2785, 30.), tuple(decoder.get(p) for p in (
                    cv.CAP_PROP_FRAME_WIDTH, cv.CAP_PROP_FRAME_HEIGHT, cv.CAP_PROP_FRAME_COUNT, cv.CAP_PROP_FPS)),
                    "source decode metadata")
                log("decoder_open", backend=decoder.getBackendName(), stage=label())
                return old.BoundedCapture(decoder, log, label)
            except BaseException:
                decoder.release()
                raise
        return open_video
    return factory


def execute(a, o, helper, options, saved, incoming, prior_r3, log, status):
    recorded, media = options
    program, graph = old.stage_program(Path(o.__file__))
    with patch.object(sys, "argv", recorded["canonical_argv"]):
        args = o.parse_args()
    comparison, = (e for e in saved if e["kind"] == "comparison")
    preflight, = (e for e in saved if e["kind"] == "preflight")
    old.require(preflight["args"], old.detached(vars(args)), "original exact options")
    meta = o.VideoMetadata(**preflight["metadata"])
    old.require(media, Path(meta.source_path).resolve(), "recorded metadata source")
    state, rows, changes = old.reconstruct(o, helper, incoming, args, meta, corrected=True,
                                           log=lambda kind, **entry: old.require(comparison, {"kind": kind, **old.detached(entry)},
                                                                                "strict 390-frame comparison"))
    collector, = (e for e in saved if e["kind"] == "collector")
    boundaries = next(e["output"][1] for e in incoming if e["kind"] == "collector")
    actual = dict(rows=rows, changes=changes, boundaries=boundaries, families=state.families,
                  support=state.support, reuse=state.reused_from)
    old.require(collector, {"kind": "collector", **old.detached(actual)}, "R4-R1 collector/support/reuse")
    old.require(prior_r3["corrected_support"], old.detached(state.support), "R3 native support")
    log("collector", **actual)
    log("preflight", calls=graph, args=vars(args), source=CANDIDATE, canonical=SOURCE_BLOB, helper=HELPER_BLOB)
    if a.preflight:
        status["verdict"] = "PREFLIGHT_PASS"
        return

    expected = prefix(e for e in saved if e["kind"] == "stage")
    matched = set()
    started = perf_counter()
    final = old.run_stages(o, program, dict(args=args, metadata=meta, video_path=media, detections=rows,
                           shot_boundaries=boundaries, row_visibility=state, canonical_captions=True,
                           _capture_factory=capture_factory(o, media, log)), log,
                           lambda key, actual: check_boundary(expected, matched, key, actual))
    status["downstream_seconds"] = perf_counter() - started
    old.require(set(expected), matched, "all sealed pre-suppression checkpoints")
    status["matched_pre_suppression_checkpoints"] = len(matched)
    log("validator_input", drafts=final)
    intervals = []
    code = state._validate_owned_interval.__code__

    def interval(frame, event, value):
        if frame.f_code is code and event == "return":
            loc = frame.f_locals
            intervals.append(dict(draft=loc["segment"].id, samples=loc["samples"], native=sorted(loc["native"]),
                                  verified_variants=loc["verified_variants"]))

    old.require(None, sys.getprofile(), "exclusive ownership trace")
    sys.setprofile(interval)
    try:
        state.validate(final, o.segment_cover_bbox_at_frame)
    except ValueError as error:
        status["validator"] = str(error)
        log("validator_rejection", text=str(error))
    else:
        status["verdict"] = "VALIDATOR_PASS_QUALITY_REVIEW_PENDING"
    finally:
        sys.setprofile(None)
        log("validator_intervals", intervals=intervals)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "video", "reference", "reports", "out"):
        cli.add_argument("--" + arg, required=True, type=Path)
    cli.add_argument("--preflight", action="store_true")
    a = cli.parse_args()
    media = a.video.resolve()
    a.out.mkdir(exist_ok=False)
    status = {"verdict": "HOLD", "source": CANDIDATE}
    counts = Counter()
    with (a.out / "ledger.jsonl").open("x", encoding="utf8") as stream:
        def log(kind, **data):
            counts[kind] += 1
            stream.write(json.dumps({"kind": kind, **old.detached(data)}, ensure_ascii=False) + "\n")

        try:
            with old.block_models(log):
                recorded, incoming, saved, historical, r3 = archived(a.reports, media, a.reference)
                log("historical_binding", **historical)
                execute(a, *candidate(a.source.resolve()), (recorded, media), saved, incoming, r3, log, status)
        finally:
            status["counts"] = dict(counts)
            (a.out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf8")
    print(json.dumps(status))
    return 2 if status["verdict"] == "HOLD" else 0


if __name__ == "__main__":
    raise SystemExit(main())
