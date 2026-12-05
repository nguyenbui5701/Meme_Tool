"""Bounded CPU replay of TASK-001 downstream stages, not an OCR runner."""

import argparse
import ast
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import importlib.abc
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

import cv2

if __package__:
    from .task001_export_ownership_receipt import detached, git_blob, sha256_file
else:
    from task001_export_ownership_receipt import detached, git_blob, sha256_file

FIRST, LAST = 840, 1230
SOURCE = "video_ocr_timeline_v4_smooth_fix3_no_flicker.py"
HELPER = "task001_row_visibility.py"
ROW_BLOB = "08e9405161f3bc11931b6ac1c0759b71eb256ad3"
VERSIONS = {
    "historical": ("b751d5cb63e35565fd80b1267f2aa933ee91f5e9", "a882910b8a029a1312712c97046b0120d39d818e"),
    "corrected": ("8e01eb2e3c715aa43f61248984ca623f3fb592a2", "88b029de72138a0d004075acdce6ef3bee1573c1"),
}
MEDIA_SHA = "30ecc167f07e0e9b7547e094b905de0947a27d4ec42cbbe32e2dc9d99036471e"
REF_SHA = "303442d2127f9578026024952961ca4d314851b0285049361d490728803720d3"
BUNDLES = {
    "runtime": ("99564d3797fd0bd5a5d4fa73c37f5f991123c59939ae68959d8b683f285eec52", 24),
    "r3": ("7a77e6daa75c49edada699e59493b183e667fde5cae9c21313646b8e5f7cfe47", 21),
}
FORBIDDEN_IMPORTS = {"paddle", "paddleocr", "torch", "cupy", "onnxruntime", "tensorflow"}
UNSAFE_CALLS = {"collect_video_detections", "run_ocr_on_frame", "main", "getattr", "eval", "exec",
                "__import__", "export_inpaint_assets_zip", "read_video_metadata"}
UNSAFE_ATTRS = {"ocr", "cuda", "dnn", "UMat", "ocl", "PaddleOCR"}


def require(known, actual, label):
    if known != actual:
        raise ValueError(f"Unexpected {label}: {actual!r}")


def bundle(path, key, wanted=()):
    expected, count = BUNDLES[key]
    require(expected, sha256_file(path), key + " bundle SHA256")
    with ZipFile(path) as archive:
        entries = {name.replace("\\", "/"): name for name in archive.namelist() if not name.endswith("/")}
        manifest = archive.read(entries["SHA256SUMS.txt"]).decode("ascii").splitlines()
        require(count, len(manifest), "manifest count")
        selected, checked = {}, set()
        for line in manifest:
            digest, name = line.split("  ", 1)
            data = archive.read(entries[name])
            require(digest, hashlib.sha256(data).hexdigest(), name + " SHA256")
            if name in checked:
                raise ValueError("Duplicate manifest member")
            checked.add(name)
            if name in wanted:
                selected[name] = data
        require(set(entries) - {"SHA256SUMS.txt"}, checked, "bundle entries")
        require(set(wanted), set(selected), "required bundle entries")
        return selected


class BoundedCapture:
    def __init__(self, decoder, log, label):
        self.decoder, self.log, self.label = decoder, log, label
        self.next_frame = None

    @staticmethod
    def checked(value):
        if not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value or not FIRST <= value < LAST:
            raise ValueError(f"Out-of-range logical frame {value!r}")
        return int(value)

    def set(self, prop, value):
        require(cv2.CAP_PROP_POS_FRAMES, prop, "decoder seek property")
        frame = self.checked(value)
        actual = self.decoder.set(prop, frame)
        self.log("seek", stage=self.label(), frame=frame, ok=actual)
        if not actual:
            raise RuntimeError(f"Decoder could not seek at {frame}")
        self.next_frame = frame
        return actual

    def read(self):
        frame = self.checked(self.next_frame)
        require(frame, self.decoder.get(cv2.CAP_PROP_POS_FRAMES), "logical decoder position")
        ok, pixels = self.decoder.read()
        self.log("read", stage=self.label(), frame=frame, ok=ok)
        self.next_frame = frame + 1
        if not ok:
            raise RuntimeError(f"Missing checked pixels at {frame}")
        require((1080, 1920, 3), pixels.shape, "decoded frame shape")
        return ok, pixels

    def isOpened(self):
        return self.decoder.isOpened()

    def release(self):
        self.decoder.release()


class BlockModels(importlib.abc.MetaPathFinder):
    def __init__(self, log):
        self.log = log

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in FORBIDDEN_IMPORTS:
            self.log("forbidden_import", name=fullname)
            raise RuntimeError(f"Forbidden model/GPU import: {fullname}")


@contextmanager
def block_models(log):
    if FORBIDDEN_IMPORTS & sys.modules.keys():
        raise RuntimeError("Model modules already loaded; use an isolated process")
    guard = BlockModels(log)
    sys.meta_path.insert(0, guard)
    try:
        yield
    finally:
        sys.meta_path.remove(guard)


def load_source(context, mode):
    revision, blob = VERSIONS[mode]
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=context, text=True)
    require("", status, "isolated source worktree status")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=context, text=True).strip()
    require(revision, head, "source revision")
    root = context / "tools/local-paddleocr-server"
    for name, digest in ((SOURCE, blob), (HELPER, ROW_BLOB)):
        require(digest, git_blob(root / name), name + " raw blob")
    if {Path(SOURCE).stem, Path(HELPER).stem} & sys.modules.keys():
        raise RuntimeError("Canonical modules already loaded; use an isolated process")
    sys.path.insert(0, str(root))
    try:
        import importlib
        module = importlib.import_module(Path(SOURCE).stem)
        helper = importlib.import_module(Path(HELPER).stem)
        require(root / SOURCE, Path(module.__file__), "effective source")
        require(root / HELPER, Path(helper.__file__), "effective helper")
        return module, helper
    finally:
        sys.path.pop(0)


def stage_program(path):
    """Compile actual downstream statements, adding observation calls only."""
    tree = ast.parse(path.read_bytes())
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    main = functions["main"]
    start = next(i for i, node in enumerate(main.body)
                 if isinstance(node, ast.If) and any(isinstance(x, ast.Name) and x.id == "repair_contextual_name_role_rows"
                                                     for x in ast.walk(node)))
    stop = next(i for i, node in enumerate(main.body) if isinstance(node, ast.If)
                and any(isinstance(x, ast.Attribute) and ast.unparse(x) == "row_visibility.validate"
                        for x in ast.walk(node)))
    downstream = ast.Module(body=main.body[start:stop], type_ignores=[])
    pending = [downstream]
    seen = set()
    while pending:
        for n in ast.walk(pending.pop()):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                names = [alias.name.split(".")[0] for alias in n.names]
                if isinstance(n, ast.ImportFrom):
                    names.append((n.module or "").split(".")[0])
                if FORBIDDEN_IMPORTS & set(names):
                    raise ValueError("Model import in downstream call graph")
            if not isinstance(n, ast.Call):
                continue
            target = n.func
            if (isinstance(target, ast.Attribute) and target.attr in UNSAFE_ATTRS
                    or isinstance(target, ast.Name) and target.id in UNSAFE_CALLS):
                raise ValueError(f"Forbidden downstream call: {ast.unparse(target)}")
            if isinstance(target, ast.Name) and target.id in functions and target.id not in seen:
                seen.add(target.id)
                pending.append(functions[target.id])

    class Observe(ast.NodeTransformer):
        def visit(self, node):
            marked = isinstance(node, (ast.Expr, ast.Assign)) and isinstance(node.value, ast.Call)
            if not marked:
                return super().visit(node)
            name = ast.unparse(node.value.func)
            calls = [ast.copy_location(ast.Expr(value=ast.Call(func=ast.Name(id="_checkpoint", ctx=ast.Load()),
                      args=[ast.Constant(name), ast.Constant(when)], keywords=[])), node)
                     for when in ("call", "return")]
            return [calls[0], node, calls[1]]

    observed = Observe().visit(downstream)
    return compile(ast.fix_missing_locations(observed), str(path), "exec"), sorted(seen)


def row(o, raw):
    return o.Detection(**{**raw, "bbox": o.PixelBBox(**raw["bbox"]), "polygon": tuple(map(tuple, raw["polygon"]))})


def reconstruct(o, helper, events, args, meta, *, corrected):
    v = helper.RowVisibility(metadata=meta, sample_step=args.sample_step_frames, max_gap=args.max_gap_frames,
                             text_key=o.normalize_text, iou=o.bbox_iou, min_iou=args.iou_threshold)
    expected = {r["frame"]: r["rows"] for r in events if r["kind"] == "frame_output"}
    inputs = [r for r in events if r["kind"] == "frame_input"]
    require(list(range(FIRST, LAST)), [r["frame"] for r in inputs], "recorded frames")
    require(set(range(FIRST, LAST)), set(expected), "recorded output coverage")
    detections, changed, changes = [], [], []
    carry = {}
    for e in inputs:
        f, shot = e["frame"], e["shot"]
        rows = [row(o, item) for item in e["detections"]]
        require(True, all(item.frame == f and item.shot_index == shot for item in rows), "recorded scope")
        if e["mode"] == "fresh":
            proposals, carry = [], {}
            for p, members in e["proposals"]:
                parent, children = row(o, p), tuple(row(o, d) for d in members)
                hits = [d for d in rows if d == parent]
                if len(hits) > 1:
                    raise ValueError("Ambiguous recorded parent identity")
                if corrected and hits and len(children) > 1:
                    split = []
                    grouped = o.group_nearby_multiline_blocks(
                        list(children), block_vertical_gap_factor=args.block_vertical_gap_factor,
                        min_horizontal_overlap=args.min_block_horizontal_overlap, frame_width=meta.width,
                        frame_height=meta.height, max_block_width_ratio=args.max_block_width_ratio,
                        canonical_captions=True, row_proposals=split,
                    )
                    if grouped != [parent]:
                        proposals.extend(split)
                        carry[parent] = grouped
                        changes.append(dict(frame=f, parent=parent, inputs=children, outputs=grouped))
                        continue
                parent = hits[0] if hits else parent
                if len(children) == 1 and children[0] == parent:
                    children = (parent,)
                proposals.append((parent, children))
            result = v.fresh([b for a in rows for b in carry.get(a, [a])], proposals, f, shot)
        else:
            require("reuse", e["mode"], "recorded frame provenance")
            reused = {replace(a, frame=f, source="reuse", polygon=()): [
                replace(b, frame=f, source="reuse", polygon=()) for b in bs
            ] for a, bs in carry.items()}
            result = v.reuse([b for a in rows for b in reused.get(a, [a])], f, shot)
        if detached(result) != expected[f]:
            changed.append(f)
        detections.extend(result)
    require([1064, 1065, 1066] if corrected else [], changed, "changed collector frames")
    return v, detections, changes


def run_stages(o, program, scope_args, output, compare):
    """Record complete stage snapshots; reject historical drift at first boundary."""
    scope = dict(vars(o), **scope_args)
    cursor = Counter()
    current_stage = ""

    def checkpoint(name, when):
        nonlocal current_stage
        current_stage = name
        snapshot = detached(scope.get("segments"))
        key = (name, when, cursor[name, when])
        cursor[name, when] += 1
        output("stage", name=name, event=when, rows=snapshot)
        compare(key, snapshot)

    def label():
        return current_stage

    scope["_checkpoint"] = checkpoint
    with patch.object(o.cv2, "VideoCapture", scope_args["_capture_factory"](label)):
        exec(program, scope)
    return scope["segments"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=VERSIONS)
    for arg in ("source", "video", "reference", "runtime", "r3", "out"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--preflight", action="store_true")
    cli.add_argument("--historical-status", type=Path)
    a = cli.parse_args()
    media = a.video.resolve()
    require("m7.mp4", media.name, "source media name")
    require(MEDIA_SHA, sha256_file(media), "original media SHA256")
    require(REF_SHA, sha256_file(a.reference), "reference SHA256")
    inputs = bundle(a.runtime, "runtime", ("l1/execution.json", "l1/ledger.jsonl"))
    bundle(a.r3, "r3")
    recorded = json.loads(inputs["l1/execution.json"])
    require([FIRST, LAST], recorded["frames"], "recorded interval")
    require(VERSIONS["historical"][0], recorded["executed_sha"], "recorded source")
    require({"media": MEDIA_SHA, "reference": REF_SHA}, recorded["hashes"], "recorded input hashes")
    events = [json.loads(line) for line in inputs["l1/ledger.jsonl"].splitlines()]
    reference = json.loads(a.reference.read_bytes())
    v = reference["video"]
    require((1920,1080,2785,30.0), (v["width"],v["height"],v["total_frames"],v["frame_rate"]), "metadata")
    a.out.mkdir(exist_ok=False)
    status = {"mode": a.mode, "source": VERSIONS[a.mode], "row_helper": ROW_BLOB,
              "media": MEDIA_SHA, "reference": REF_SHA, "verdict": "HOLD"}
    counts = Counter()
    with (a.out / "ledger.jsonl").open("x", encoding="utf8") as stream:
        def log(kind, **data):
            counts[kind] += 1
            stream.write(json.dumps({"kind": kind, **detached(data)}, ensure_ascii=False) + "\n")

        try:
            with block_models(log):
                execute(a, recorded, events, v, media, log, status)
        finally:
            status["counts"] = dict(counts)
            with (a.out / "status.json").open("x", encoding="utf8") as dst:
                json.dump(status, dst, indent=2)
    print(json.dumps(status, ensure_ascii=False))


def execute(a, recorded, events, v, media, log, status):
    o, helper = load_source(a.source.resolve(), a.mode)
    program, graph = stage_program(Path(o.__file__))
    with patch.object(sys, "argv", recorded["canonical_argv"]):
        args = o.parse_args()
    require(("keyframes", "smooth", "adaptive", 1, 1., "lut", "sequential", 28., 41.),
            (args.tracking_mode, args.motion_profile, args.motion_keyframe_density, args.sample_step_frames,
             args.ocr_scale, args.det_normalization, args.frame_read_mode, args.start_time, args.end_time),
            "ordinary options")
    require((True, True), (args.bridge_missing_text_gaps, args.motion_template_tracking), "pixel paths")
    require(True, hasattr(cv2, "VIDEO_ACCELERATION_NONE"), "decoder CPU mode")
    meta = o.VideoMetadata(
        media.name, v["width"], v["height"], v["frame_rate"], v["total_frames"],
        v["total_frames"] / v["frame_rate"], source_path=media.as_posix(),
        source_file_size_bytes=v["source_file_size_bytes"],
    )
    log("preflight", calls=graph, args=vars(args), metadata=meta)
    if a.preflight:
        status["verdict"] = "PREFLIGHT_PASS"
        return
    corrected = a.mode == "corrected"
    if corrected:
        if a.historical_status is None:
            raise ValueError("Historical PASS receipt required")
        prior = json.loads(a.historical_status.read_bytes())
        require("HISTORICAL_PASS", prior["verdict"], "historical qualification")
        require(list(VERSIONS["historical"]), prior["source"], "historical receipt source")
        require(MEDIA_SHA, prior["media"], "historical receipt media")
    elif a.historical_status is not None:
        raise ValueError("Historical pass cannot be retried via a receipt")
    state, rows, changes = reconstruct(o, helper, events, args, meta, corrected=corrected)
    retained, = (r for r in events if r["kind"] == "validator")
    boundaries = next(e["output"][1] for e in events if e["kind"] == "collector")
    if not corrected:
        require(detached(state.support), retained["support"], "historical native support")
        require(detached(state.families), retained["families"], "historical families")
        require(detached(state.reused_from), retained["reuse"], "historical reuse lineage")
        require(detached(rows), next(e["output"][0] for e in events if e["kind"] == "collector"), "collector output")
    log("collector", rows=rows, changes=changes, boundaries=boundaries,
        families=state.families, support=state.support, reuse=state.reused_from)
    expected, cursor = {}, Counter()
    for e in events:
        if e["kind"] == "stage" and e["rows"] is not None:
            key = (e["name"], e["event"])
            expected[(*key, cursor[key])] = e["rows"]
            cursor[key] += 1
    matched = set()

    def compare(key, actual):
        if corrected or key not in expected:
            return
        if expected[key] != actual:
            log("divergence", key=key, expected=expected[key], actual=actual)
            raise ValueError(f"Historical divergence at {key}")
        matched.add(key)

    native_factory = cv2.VideoCapture

    def factory(label):
        def open_video(path):
            require(media, Path(path).resolve(), "decoder source")
            decoder = native_factory(str(media), cv2.CAP_ANY, [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
            if not decoder.isOpened():
                decoder.release()
                raise RuntimeError("Pinned CPU decoder unavailable")
            try:
                require(0, decoder.get(cv2.CAP_PROP_HW_ACCELERATION), "actual decoder acceleration")
                require((1920,1080,2785,30.), tuple(decoder.get(p) for p in (
                    cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FPS)),
                    "original decoder metadata")
                log("decoder_open", backend=decoder.getBackendName(), stage=label())
            except BaseException:
                decoder.release()
                raise
            return BoundedCapture(decoder, log, label)
        return open_video

    start = perf_counter()
    final = run_stages(o, program, dict(args=args, metadata=meta, video_path=media, detections=rows,
                       shot_boundaries=boundaries, row_visibility=state, canonical_captions=True,
                       _capture_factory=factory), log, compare)
    status["downstream_seconds"] = perf_counter() - start
    if not corrected:
        require(set(expected), matched, "matched retained checkpoints")
        require(retained["drafts"], detached(final), "historical final drafts")
    log("validator_input", drafts=final)
    validate(o, state, final, log, status, corrected=corrected)
    status["matched_retained_checkpoints"] = len(matched)
    if corrected and status["verdict"] == "CORRECTED_VALIDATOR_ACCEPT":
        payload = o.build_ocr_timeline_payload(
            meta, o.renumber_segments(final), sample_step_frames=args.sample_step_frames,
            shot_boundaries=boundaries, tracking_mode=args.tracking_mode, motion_profile=args.motion_profile,
            motion_keyframe_density=args.motion_keyframe_density, partial=False,
        )
        with (a.out / "diagnostic-timeline.json").open("x", encoding="utf8") as dst:
            json.dump(payload, dst, ensure_ascii=False, indent=2)


def validate(o, state, final, log, status, *, corrected):
    by_token = {}
    for token in sorted(set().union(*state.families)):
        samples = []
        for witness in state.support[token]:
            key = state.key(witness.row.text)
            compatible = []
            for i, draft in enumerate(final):
                if key not in map(state.key, draft.text.splitlines()):
                    continue
                cover = o.segment_cover_bbox_at_frame(draft, witness.frame)
                if cover is not None and state.iou(witness.row.bbox, cover) >= state.min_iou:
                    compatible.append({"draft": i, "text": draft.text, "cover": cover})
            samples.append({"support": witness, "compatible": compatible})
        by_token[token] = samples
    log("ownership", families=state.families, tokens=by_token)
    intervals = []
    code = state._validate_owned_interval.__code__

    def interval_result(frame, event, value):
        if event == "return" and frame.f_code is code:
            variables = frame.f_locals
            intervals.append({"draft": variables["segment"].id, "samples": variables["samples"],
                              "native": variables["native"]})

    if sys.getprofile() is not None:
        raise RuntimeError("Cannot isolate interval observation")
    sys.setprofile(interval_result)
    try:
        state.validate(final, o.segment_cover_bbox_at_frame)
    except ValueError as error:
        status["validator"] = str(error)
        log("validator_rejection", text=str(error))
        if not corrected:
            require("protected row has 2 valid units at frame 1064 (merged, missing, or duplicate row)", str(error),
                    "historical validator rejection")
            status["verdict"] = "HISTORICAL_PASS"
        return
    finally:
        sys.setprofile(None)
        log("validator_intervals", intervals=intervals)
    if not corrected:
        raise ValueError("Historical validator did not reproduce the recorded rejection")
    status["verdict"] = "CORRECTED_VALIDATOR_ACCEPT"


if __name__ == "__main__":
    main()
