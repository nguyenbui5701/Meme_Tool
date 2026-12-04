"""Replay the pinned L3 archive without model inference or source-media access."""

import argparse
from collections import Counter
from dataclasses import asdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import tracemalloc

if __package__:
    from . import task001_row_evidence as shadow
else:
    import task001_row_evidence as shadow

FrameObservation = shadow.FrameObservation
PairWitness = shadow.PairWitness
RowHistory = shadow.RowHistory
RowObservation = shadow.RowObservation
WitnessKind = shadow.WitnessKind


CANONICAL_BLOB = "eb560e59a252ff0c8435672f449ffca1aa74c785"
ARCHIVES = {
    "trace": "2468178ac29a5d6c8b7129afd390b4583ad5b953f318966409fa7458ba696da4",
    "boundary": "2aa149fee7a90f86b22fa6adda830936b82bc5848ccb5904cc0bbe01ad0073f1",
    "endpoints": "e1c6c6f85d680112715960653cf23456b29b6fc8d34208cd865649c1415b5d55",
    "target": "6793e58db3af4077b1139edd27ce5d174e1633e62502d64d39ffcd3acf214354",
    "control": "64cb3317fbae29146acbd09661d42038faa61295b048566f2a854e21603dff5d",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def wire(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def synthetic_rows(frame, count, *, divergent=False):
    for i in range(count):
        shift = 8 * (frame - 1) if i == 1 and divergent else 0
        yield RowObservation(f"row {i}", (120 + shift, 50 + 32 * i, 120, 24), (), .95, "ocr",
                             f"synthetic:{frame}:{i}")


def synthetic_decisions():
    def collect(divergent):
        history = RowHistory("synthetic-pair")
        for f in range(4):
            history.observe(FrameObservation(f, 0, tuple(synthetic_rows(f, 1 if f == 0 else 2,
                                                                        divergent=divergent)), True))
        return history

    def decision(history, kind=None):
        upper, lower = history.records[-1].rows
        refs = (upper.observation.ref, lower.observation.ref)
        witness = () if kind is None else (PairWitness(kind, refs, "synthetic-reviewed-layout"),)
        return asdict(history.membership(upper.token, lower.token, witness))

    same_observables = collect(False), collect(False)
    left, right = (decision(item) for item in same_observables)
    if same_observables[0].records != same_observables[1].records or wire(left) != wire(right):
        raise ValueError("Counterexample evidence changed with latent label")
    return {
        "late_independent_correlated_anchors_and_motion": decision(collect(True), WitnessKind.DISTINCT_ANCHORS),
        "staged_reveal_verified_layout": decision(same_observables[0], WitnessKind.COMMON_LAYOUT),
        "identical_observables_independent_world": left,
        "identical_observables_wrapped_world": right,
        "identical_observables_sha256": digest(wire([asdict(r) for r in same_observables[0].records])),
    }


def measure(frames, depth=8, rows=4):
    def stream(count):
        history = RowHistory("synthetic-benchmark", history_frames=depth, max_rows=rows)
        for f in range(count):
            history.observe(FrameObservation(f, 0, tuple(synthetic_rows(f, rows)), True))
        return len(history.records), sum(len(r.rows) for r in history.records)

    result = []
    for count in (frames // 10, frames):
        start = time.perf_counter()
        frames_kept, rows_kept = stream(count)
        elapsed = time.perf_counter() - start
        tracemalloc.start()
        try:
            if stream(count) != (frames_kept, rows_kept):
                raise ValueError("History cardinality changed on repeated stream")
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        result.append({"frames": count, "rows_per_frame": rows, "history_frame_limit": depth,
                       "frames_retained": frames_kept, "rows_retained": rows_kept,
                       "wall_seconds": elapsed, "python_tracemalloc_peak_bytes": peak})
    return {"python": platform.python_version(), "method": "two passes per size, no collected ledger",
            "samples": result}


def grouping_proof(events, captures, history, metadata, input_check):
    tool = Path(__file__).resolve().parents[1]
    source = tool / "video_ocr_timeline_v4_smooth_fix3_no_flicker.py"
    blob = source.read_bytes()
    blob_id = hashlib.sha1(f"blob {len(blob)}\0".encode("ascii") + blob).hexdigest()
    if blob_id != CANONICAL_BLOB:
        raise ValueError("Canonical replay source does not match accepted B2R1 blob")
    sys.path.insert(0, str(tool))
    import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr

    def grouped(event):
        rows = [ocr.Detection(
            row["text"], ocr.PixelBBox(**row["bbox"]), row["confidence"], row["frame"],
            row["shot_index"], row["source"], tuple(map(tuple, row["polygon"])),
        ) for row in event["before"]]
        result = ocr.group_nearby_multiline_blocks(
            rows, block_vertical_gap_factor=1.35, min_horizontal_overlap=.18,
            frame_width=metadata["width"], frame_height=metadata["height"],
            max_block_width_ratio=.72, canonical_captions=True,
        )
        return wire([asdict(row) for row in result])

    target_frames = (1546, 1548)
    prior = {f: grouped(events[f][1]) for f in target_frames}
    records = {f: history.observe(capture) for f, capture in captures.items()}
    reversed_history = RowHistory(history.window)
    reversed_records = {
        f: reversed_history.observe(FrameObservation(
            f, cap.shot, tuple(reversed(cap.rows)), cap.complete, cap.space, cap.roi_to_source, cap.bounds,
        ))
        for f, cap in captures.items()
    }
    if records != reversed_records or history.records != reversed_history.records:
        raise ValueError("Row order changed shadow results")
    proof = {}
    for f in target_frames:
        _, event = events[f]
        archived = wire(event["after"])
        post = grouped(event)
        if prior[f] != archived or post != archived or wire(event["before"]) != input_check[f]:
            raise ValueError(f"Grouping or input bytes diverged at frame {f}")
        proof[f] = {"input_rows": len(event["before"]), "blocks": len(event["after"]),
                    "input_sha256": digest(input_check[f]), "archived_output_sha256": digest(archived),
                    "baseline_output_sha256": digest(prior[f]), "post_shadow_output_sha256": digest(post)}
    return records, {"canonical_blob": blob_id, "frames": proof, "reversed_input_identical": True}


def replay(artifacts):
    trace = [json.loads(line) for line in artifacts["trace"].decode("utf-8").splitlines()]
    target, control = (json.loads(artifacts[key]) for key in ("target", "control"))
    metadata = target["video"]
    events = {}
    for line, event in enumerate(trace, 1):
        if event["event"] == "group_nearby_multiline_blocks":
            f = event["frame"]
            if f in events:
                raise ValueError("Archive has multiple pre-block events for one frame")
            events[f] = line, event
    captures = {}
    for f, (line, event) in sorted(events.items()):
        rows = []
        for index, row in enumerate(event["before"]):
            if row["frame"] != f or row["shot_index"] != event["shot"]:
                raise ValueError(f"Source frame or shot mismatch at trace line {line}")
            box = row["bbox"]
            rows.append(RowObservation(row["text"], tuple(box[k] for k in ("x", "y", "width", "height")),
                                       row["polygon"], row["confidence"], row["source"],
                                       f"trace:{line}:before:{index}"))
        captures[f] = FrameObservation(f, event["shot"], rows, complete=True,
                                       bounds=(metadata["width"], metadata["height"]))
    input_check = {f: wire(item["before"]) for f, (_, item) in events.items()}
    records, proof = grouping_proof(events, captures, RowHistory("m8-46-54.2"), metadata, input_check)
    # Evaluate the decision at its own frame, not with later or missing evidence.
    prefix = RowHistory("m8-46-54.2")
    decisions = {}
    for f, cap in captures.items():
        current = prefix.observe(cap)
        if f not in (1546, 1547, 1548):
            continue
        # Indexes identify the two retained rows in these archived events only.
        line, _ = events[f]
        annotated = {item.observation.ref: item for item in current.rows}
        a, b = (annotated[f"trace:{line}:before:{i}"] for i in (1, 2))
        decisions[f] = {"upper": asdict(a), "lower": asdict(b),
                        "decision": asdict(prefix.membership(a.token, b.token))}
        if f == 1546 and b.token is not None:
            decisions[f]["late_row_visibility"] = {
                1545: prefix.visibility(b.token, 1545), 1546: prefix.visibility(b.token, 1546),
            }
    start, end = (int(Decimal(t) * Decimal(str(metadata["frame_rate"]))) for t in trace[0]["window"])
    visible_controls = {}
    for frame in (900, 1050, 1140, 1141, 1170, 1171):
        visible_controls[frame] = [
            {"id": s["id"], "rows": len(s["text"].splitlines())}
            for s in control["segments"] if s["first_visible_frame"] <= frame <= s["last_visible_frame"]
        ]
    counts = Counter(item.provenance.value for record in records.values() for item in record.rows)
    coverage = {"frame_window_half_open": [start, end], "observed_frames": sorted(records),
                "unwatched_frames": sorted(set(range(start, end)) - records.keys()),
                "source_counts": dict(counts),
                "identity_counts": dict(Counter(item.reason for r in records.values() for item in r.rows)),
                "complete_means": "complete pre-block detector row list, not complete visible text",
                "coordinates": metadata["coordinate_mapping"],
                "visual_witnesses": {"boundary": {"red_absent": [1545], "red_present": [1546]},
                                     "endpoints": {"red_absent": [1500], "red_present": [1605, 1625]}},
                "controls": {"status": "OUTPUT_ONLY_NOT_VERIFIED_PRE_BLOCK", "frames": visible_controls}}
    return {"row-ledger": [asdict(r) for r in records.values()],
            "membership-ledger": {"archive": decisions, "synthetic": synthetic_decisions()},
            "coverage": coverage, "no-output-mutation": proof}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ARCHIVES:
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--benchmark-frames", type=int, default=4000)
    args = parser.parse_args()
    if not 100 <= args.benchmark_frames <= 20_000:
        parser.error("Benchmark frames must be in [100, 20000]")
    try:
        artifacts = {name: getattr(args, name).read_bytes() for name in ARCHIVES}
        if {name: digest(data) for name, data in artifacts.items()} != ARCHIVES:
            raise ValueError("Private inputs differ from retained archive hashes")
        result = replay(artifacts)
        result["benchmark"] = measure(args.benchmark_frames)
        result["input-hashes"] = ARCHIVES
        args.out.mkdir(parents=True, exist_ok=False)
        for name, data in result.items():
            (args.out / f"{name}.json").write_text(json.dumps(data, ensure_ascii=True, indent=2) + "\n",
                                                  encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Shadow replay failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
