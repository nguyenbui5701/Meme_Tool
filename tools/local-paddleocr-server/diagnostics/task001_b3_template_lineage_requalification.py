"""One R5-R1 CPU downstream regression from sealed TASK-001 observations."""

import argparse
from collections import Counter
from functools import partial
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

if __package__:
    from . import task001_b3_ownership_requalification as r5
else:
    import task001_b3_ownership_requalification as r5

old = r5.old
REVISION = "a5e9cdabb8b5ce168e1fe638b55121cd3afc9993"
BLOBS = ("1c8120ba604a00d814f5978c622d3d9dab726d2d", "7d6dd65d1719aecd9c704c6fb98b50d4ac6c2860")
BUNDLE = "da06f62f92612ef7eaf70927547f3bedcad0e974aea840c0fda1f2ea3aec147c"
MANIFEST = "59ddb413653f40910fab164e4d9adce1f8bb42da9dcd5ef23509ee93e4c5128f"


def verified_events(path):
    old.require(BUNDLE, old.sha256_file(path), "R5 bundle")
    with ZipFile(path) as z:
        names = {name.replace("\\", "/"): name for name in z.namelist()}
        manifest = z.read(names["SHA256SUMS.txt"])
        old.require(MANIFEST, hashlib.sha256(manifest).hexdigest(), "R5 manifest")
        checks = dict(reversed(line.split("  ", 1)) for line in manifest.decode("ascii").splitlines())
        old.require(25, len(checks), "R5 manifest count")
        old.require(set(names) - {"SHA256SUMS.txt"}, set(checks), "R5 manifest members")
        for name, digest in checks.items():
            old.require(digest, hashlib.sha256(z.read(names[name])).hexdigest(), name + " digest")
        status = json.loads(z.read(names["executed/status.json"]))
        old.require(("HOLD", r5.CANDIDATE), (status["verdict"], status["source"]), "R5 executed baseline")
        return r5.events(z.read(names["executed/ledger.jsonl"]))


def source_tree(context):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=context, text=True).strip()

    old.require("", git("status", "--porcelain"), "clean exact source")
    old.require(REVISION, git("rev-parse", "HEAD"), "source revision")
    root = context / "tools/local-paddleocr-server"
    modules = []
    sys.path.insert(0, str(root))
    try:
        for name, digest in zip((old.SOURCE, old.HELPER), BLOBS, strict=True):
            path = root / name
            old.require(digest, old.git_blob(path), name + " source blob")
            module = importlib.import_module(path.stem)
            old.require(path, Path(module.__file__), name + " effective module")
            modules.append(module)
    finally:
        sys.path.pop(0)
    return modules


def checkpoints(saved):
    counts = Counter()
    expected = {}
    for e in saved:
        if e["kind"] == "stage":
            label = e["name"], e["event"]
            expected[(*label, counts[label])] = e["rows"]
            counts[label] += 1
    old.require(58, len(expected), "R5 stage checkpoints")
    return expected


def only(events, kind):
    row, = (e for e in events if e["kind"] == kind)
    return row


def execute(a, log, status):
    media = a.video.resolve()
    recorded, inputs, prior, historical, r3 = r5.archived(a.reports, media, a.reference)
    prior_r5 = verified_events(a.reports / "task001-b3-o-r5-private.zip")
    log("historical_binding", **historical)
    expected = checkpoints(prior_r5)
    real, helper = source_tree(a.source.resolve())
    program, graph = old.stage_program(Path(real.__file__))
    with patch.object(sys, "argv", recorded["canonical_argv"]):
        args = real.parse_args()
    options = only(prior, "preflight")
    old.require(options["args"], old.detached(vars(args)), "sealed original options")
    old.require(only(prior_r5, "preflight")["args"], old.detached(vars(args)), "R5 options")
    metadata = real.VideoMetadata(**options["metadata"])
    old.require(media, Path(metadata.source_path).resolve(), "metadata source")
    strict = only(prior, "comparison")
    state, detections, changes = old.reconstruct(real, helper, inputs, args, metadata, corrected=True,
        log=lambda kind, **data: old.require(strict, {"kind": kind, **old.detached(data)}, "strict 390-frame diff"))
    boundaries = next(e["output"][1] for e in inputs if e["kind"] == "collector")
    collector = dict(rows=detections, changes=changes, boundaries=boundaries,
                     families=state.families, support=state.support, reuse=state.reused_from)
    for archive in (prior, prior_r5):
        old.require(only(archive, "collector"), {"kind": "collector", **old.detached(collector)}, "collector lineage")
    old.require(r3["corrected_support"], old.detached(state.support), "earlier native support")
    log("collector", **collector)
    log("preflight", paths=graph, args=vars(args), source=REVISION, blobs=BLOBS)
    if a.preflight:
        status["verdict"] = "PREFLIGHT_PASS"
        return
    matched = set()
    start = perf_counter()
    final = old.run_stages(real, program, dict(args=args, metadata=metadata, video_path=media, detections=detections,
        shot_boundaries=boundaries, row_visibility=state, canonical_captions=True,
        _capture_factory=r5.capture_factory(real, media, log)), log,
        partial(r5.check_boundary, expected, matched))
    status["downstream_seconds"] = perf_counter() - start
    old.require(set(expected), matched, "all R5 checkpoints byte-equivalent as objects")
    old.require(only(prior_r5, "validator_input")["drafts"], old.detached(final), "R5 final observations")
    log("validator_input", drafts=final)
    log("template_lineage", accepted=[dict(draft=segment.id, rows=list(bindings.values()))
                                      for segment, bindings in state._template_lineage.values()],
        rejected=dict(state._template_rejected))

    intervals = []
    code = state._validate_owned_interval.__code__

    def trace(frame, event, value):
        if frame.f_code is code and event == "return":
            loc = frame.f_locals
            intervals.append(dict(draft=loc["segment"].id, support=loc["samples"],
                                  native=sorted(loc["native"]), variants=loc["verified_variants"]))

    old.require(None, sys.getprofile(), "exclusive ownership trace")
    sys.setprofile(trace)
    try:
        state.validate(final, real.segment_cover_bbox_at_frame)
    finally:
        sys.setprofile(None)
        log("intervals", records=intervals)
    status["verdict"] = "VALIDATOR_PASS_QUALITY_REVIEW_PENDING"
    status["matched_checkpoints"] = len(matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reports", "out", "video", "reference", "source"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    status = {"verdict": "HOLD", "source": REVISION}
    counts = Counter()
    with (args.out / "ledger.jsonl").open("x", encoding="utf8") as stream:
        def log(kind, **data):
            counts[kind] += 1
            stream.write(json.dumps({"kind": kind, **old.detached(data)}, ensure_ascii=False) + "\n")

        try:
            with old.block_models(log):
                execute(args, log, status)
        except (ValueError, RuntimeError) as exc:
            status["error"] = str(exc)
        finally:
            status["counts"] = dict(counts)
            (args.out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf8")
    print(json.dumps(status))
    return 2 if status["verdict"] == "HOLD" else 0


if __name__ == "__main__":
    raise SystemExit(main())
