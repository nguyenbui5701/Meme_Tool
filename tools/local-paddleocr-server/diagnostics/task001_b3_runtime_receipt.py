"""Record TASK-001 B3 evidence during one pinned ordinary OCR invocation."""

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

if __package__:
    from .task001_export_ownership_receipt import detached, git_blob, sha256_file, write_new
else:
    from task001_export_ownership_receipt import detached, git_blob, sha256_file, write_new


TOOL = Path(__file__).resolve().parents[1]
CANONICAL = TOOL / "video_ocr_timeline_v4_smooth_fix3_no_flicker.py"
HELPER = TOOL / "task001_row_visibility.py"
BLOBS = {
    CANONICAL.name: "a882910b8a029a1312712c97046b0120d39d818e",
    HELPER.name: "08e9405161f3bc11931b6ac1c0759b71eb256ad3",
    "test_ocr_task001_track_protection.py": "df50bb285e618e9fd7ef5b5fa544e4eda0509d93",
    "test_ocr_task001_contained_edge_ownership.py": "ca114f747a65e166036f4c348d95caf8b75ec590",
}
MEDIA = {
    "m7": "30ecc167f07e0e9b7547e094b905de0947a27d4ec42cbbe32e2dc9d99036471e",
    "m10": "b73246aed2a027fbbd62ffaebc4c2e85f782e4e9b10f9be538df2d8b7ed29b",
    "m8": "89eb25eb79ccf74b3b40316c98d68a5823f259e7c2569cb64cbbd9503157d38b",
    "m11": "3a0a2330848febe26ae48f62cad08fecafee7fdc2ec4ef6aea12945bca71677c",
}
# video, timestamps, half-open frame interval, archived reference, visual witnesses
WINDOWS = {
    "l1": ("m7", "28", "41", (840, 1230),
           "303442d2127f9578026024952961ca4d314851b0285049361d490728803720d3",
           (976, 984, 985, 986, 1049, 1050, 1051)),
    "l4": ("m10", "41", "51", (1230, 1530),
           "6015eafc757e904a970fc970622556c8325f04eb5b4dc15f363281b40ac8afac",
           (1256, 1320, 1408, 1412, 1424, 1430)),
    "b1": ("m7", "55", "62", (1650, 1860),
           "1c807a3ef36950ad7c24c5c775a50228cebf28fd4c9d642c10563ba97a9fa68a", (1707, 1800)),
    "b2": ("m8", "46", "54.2", (1380, 1626),
           "33743c8c4cdfbe5986012ed22e90d454db6da05813a19bd3e14934b6c2038565",
           (1425, 1426, 1500, 1545, 1546, 1625)),
    "motion": ("m11", "32", "39", (960, 1170),
               "e148293139ad6cde5e8d0430c7f925247d4ae644e3a8190e71a1e9fbb93e3e55", (1079, 1080, 1081)),
}
OPTIONS = (
    "--tracking-mode", "keyframes", "--motion-profile", "smooth", "--motion-keyframe-density",
    "adaptive", "--sample-step-frames", "1", "--ocr-scale", "1.0", "--det-normalization",
    "lut", "--frame-read-mode", "sequential", "--progress-every-frames", "150",
)
STAGES = {
    "merge_detections", "coalesce_pixel_verified_reveals", "coalesce_revealed_caption_fragments",
    "coalesce_canonical_caption_layouts", "resolve_temporal_segment_conflicts",
    "coalesce_edge_clipped_motion_fragments", "finalize_motion_tracking", "renumber_segments",
}
EDGE_GATES = {
    "edge_segments_share_lane", "edge_segments_touch_horizontal_boundary", "edge_fragment_texts_match",
    "is_short_edge_tail_fragment", "supports_transition", "project_fragment_onto_canonical_track",
}


@contextmanager
def observe(canonical, helper, emit, save_frame, errors):
    """Observe actual calls without wrapping, replaying or editing them."""
    if sys.getprofile() is not None:
        raise ValueError("An existing profiler prevents passive capture")
    sources = {str(canonical), str(helper)}

    def publish(kind, **data):
        emit({"kind": kind, **detached(data)})

    def profile(frame, event, result):
        code = frame.f_code
        if code.co_filename not in sources or event not in {"call", "return"}:
            return
        name = code.co_name
        parent = frame.f_back
        try:
            if name in STAGES and parent is not None and parent.f_code.co_name == "main":
                loc = frame.f_locals
                rows = result if event == "return" and isinstance(result, list) else loc.get("segments")
                publish("stage", name=name, event=event, rows=rows)
            elif name == "collect_video_detections" and event == "return":
                publish("collector", output=result, totals={
                    k: frame.f_locals.get(k) for k in ("frame_index", "ocr_frame_count", "reused_frame_count")
                })
            elif name in {"fresh", "reuse"} and parent is not None and parent.f_code.co_name == "collect_video_detections":
                loc = frame.f_locals
                index = loc["frame"]
                if event == "call":
                    publish("frame_input", mode=name, frame=index, shot=loc["shot"],
                            detections=loc["detections"], proposals=loc.get("proposals"))
                    save_frame(index, parent.f_locals["frame"])
                else:
                    publish("frame_output", mode=name, frame=index, shot=loc["shot"], rows=result)
            elif name == "run_ocr_on_frame" and event == "call":
                loc = frame.f_locals
                publish("ordinary_ocr_frame", frame=loc["frame_index"], shot=loc["shot_index"])
            elif name in EDGE_GATES and event == "return" and parent is not None and (
                parent.f_code.co_name == "coalesce_edge_clipped_motion_fragments"
            ):
                loc = parent.f_locals
                a, b = loc["canonical"], loc["fragment"]
                data = {"gate": name, "canonical_id": a.id, "fragment_id": b.id, "result": result}
                if name in {"supports_transition", "project_fragment_onto_canonical_track"}:
                    data.update(canonical=a, fragment=b)
                publish("edge_decision", **data)
            elif name == "independent_parts" and event == "return":
                publish("reveal_decision", seed=frame.f_locals.get("target"), result=result)
            elif name == "replace_segment_observations" and event == "call" and parent is not None and (
                parent.f_code.co_name in STAGES
            ):
                loc = parent.f_locals
                publish("rewrite", stage=parent.f_code.co_name, operands={
                    key: loc[key] for key in ("canonical", "fragment", "target", "part", "family_segments")
                    if key in loc
                }, actual_args=frame.f_locals)
            elif name == "validate" and event == "return" and code.co_filename == str(helper):
                loc = frame.f_locals
                model = loc["self"]
                publish("validator", ownership=loc.get("ownership"), families=model.families,
                        support=model.support, reuse=model.reused_from, drafts=loc["segments"],
                        interval_calls=loc.get("interval_calls"))
            elif name == "build_ocr_timeline_payload" and event == "return":
                publish("serialized", payload=result)
        except Exception as exc:
            if len(errors) < 20:
                errors.append(f"{name}:{event}: {type(exc).__name__}: {exc}")

    sys.setprofile(profile)
    try:
        yield
    finally:
        sys.setprofile(None)


def launch(canonical, helper, argv, emit, save_frame, errors, *, run=runpy.run_path):
    original_argv = sys.argv
    sys.argv = argv
    try:
        with observe(canonical, helper, emit, save_frame, errors):
            return run(str(canonical), run_name="__main__")
    finally:
        sys.argv = original_argv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", required=True, choices=WINDOWS)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--executed-sha", required=True)
    args = parser.parse_args()
    video, start, end, interval, reference, witnesses = WINDOWS[args.gate]
    hashes = {"media": sha256_file(args.video), "reference": sha256_file(args.reference)}
    blobs = {name: git_blob(TOOL / name) for name in BLOBS}
    identity = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=TOOL, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=TOOL, text=True).strip()
    environment = {"python": sys.version.split()[0], "paddle_gpu": version("paddlepaddle-gpu"),
                   "paddleocr": version("paddleocr"), "cuda_path": os.environ.get("CUDA_PATH", "")}
    if (hashes != {"media": MEDIA[video], "reference": reference} or args.video.name != video + ".mp4"
            or blobs != BLOBS or identity != args.executed_sha or dirty or sys.getprofile() is not None
            or (environment["python"], environment["paddle_gpu"], environment["paddleocr"]) !=
            ("3.10.5", "2.6.1", "2.9.1") or Path(environment["cuda_path"]).name != "v11.8"):
        parser.error("Pinned source, inputs, workspace, or runtime environment differs")
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    argv = [str(CANONICAL), str(args.video.resolve()), "--output", str(run_dir / "candidate.json"),
            *OPTIONS, "--start-time", start, "--end-time", end]
    counts = Counter()
    errors = []

    def save_frame(index, pixels):
        if index in witnesses:
            import cv2
            ok, png = cv2.imencode(".png", pixels)
            if not ok:
                raise ValueError(f"Cannot encode observed frame {index}")
            with (run_dir / f"frame-{index}.png").open("xb") as image:
                image.write(png.tobytes())
            counts["visual_witness"] += 1

    status = 1
    with (run_dir / "ledger.jsonl").open("x", encoding="utf-8", newline="\n") as ledger:
        def emit(record):
            ledger.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts[record["kind"]] += 1

        sys.path.insert(0, str(TOOL))
        try:
            launch(CANONICAL, HELPER, argv, emit, save_frame, errors)
            status = 0
        except SystemExit as exc:
            status = exc.code
            raise
        finally:
            sys.path.pop(0)
            write_new(run_dir / "execution.json", {
                "executed_sha": identity, "gate": args.gate, "source_blobs": blobs,
                "hashes": hashes, "environment": environment, "canonical_argv": argv, "frames": interval,
                "exit": status, "capture_errors": errors, "counts": dict(counts),
            })
    return status


if __name__ == "__main__":
    raise SystemExit(main())
