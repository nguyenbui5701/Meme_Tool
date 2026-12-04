"""Private bounded CPU evidence capture for TASK-001 B2R2-C. No OCR entrypoint."""

import argparse
from dataclasses import asdict, dataclass
from fractions import Fraction
import io
import json
from pathlib import Path
import re
import subprocess

from PIL import Image, ImageChops

if __package__:
    from . import task001_row_evidence as shadow
    from .task001_row_evidence_replay import ARCHIVES, digest, wire
else:
    import task001_row_evidence as shadow
    from task001_row_evidence_replay import ARCHIVES, digest, wire


SOURCE_SHA256 = "89eb25eb79ccf74b3b40316c98d68a5823f259e7c2569cb64cbbd9503157d38b"
WINDOWS = (
    ("onset", "m8-46-54.2", 1544, 1550, (0, 0, 1440, 340)),
    ("persistence", "m8-46-54.2", 1600, 1606, (0, 0, 1440, 340)),
    ("multiline", "m8-28-40", 1047, 1053, (610, 90, 830, 250)),
)


def archive_bytes(paths):
    files = {key: paths[key].read_bytes() for key in ARCHIVES}
    if {key: digest(data) for key, data in files.items()} != ARCHIVES:
        raise ValueError("Retained archive hash mismatch")
    return files


@dataclass(frozen=True)
class Scope:
    run: str
    window: str
    source_sha256: str
    shot: int | None
    frame: int

    @property
    def history_key(self):
        return digest(wire([self.run, self.window, self.source_sha256]))

    def event_ref(self, ordinal):
        return digest(wire([asdict(self), "pre-block", ordinal]))


@dataclass(frozen=True)
class ImageRef:
    scope: Scope
    parent_sha256: str
    sha256: str
    rect: tuple[int, int, int, int]

    @property
    def key(self):
        return digest(wire(asdict(self)))


@dataclass(frozen=True)
class EventRef:
    scope: Scope
    ordinal: int

    @property
    def key(self):
        return self.scope.event_ref(self.ordinal)


@dataclass(frozen=True)
class Review:
    kind: str
    scope: Scope
    crop_id: str
    rows: tuple[EventRef, ...]
    review_id: str
    reviewer: str
    observation: str


class EvidenceGate:
    """Only verified source crops and live row references can accompany a human review."""

    def __init__(self, history, verified_frames, verified_crops):
        self.history = history
        self.frames = verified_frames
        self.crops = verified_crops

    def _row(self, ref):
        scope = ref.scope
        full = self.frames.get(scope)
        if (ref.ordinal < 0 or full is None or full.scope != scope or scope.shot is None
                or scope.history_key != self.history.window):
            return None
        for record in self.history.records:
            if (record.shot, record.frame, record.space) != (scope.shot, scope.frame, "source"):
                continue
            for item in record.rows:
                if (item.observation.ref == ref.key and item.token is not None
                        and shadow._valid_geometry(item.observation, full.rect[2:])):
                    return item
        return None

    def _review(self, review, arity):
        scope = review.scope
        crop = self.crops.get(review.crop_id)
        full = self.frames.get(scope)
        if (not all(x.strip() for x in (review.reviewer, review.review_id, review.observation))
                or scope.shot is None or scope.history_key != self.history.window
                or crop is None or crop.scope != scope or full is None or full.scope != scope
                or crop.parent_sha256 != full.sha256 or not _contains(full.rect, crop.rect)
                or len(review.rows) != arity or len(set(review.rows)) != arity):
            return None
        rows = tuple(self._row(ref) for ref in review.rows)
        if any(row is None or not _contains(crop.rect, row.observation.bbox) for row in rows):
            return None
        return rows

    def membership(self, a, b, reviews=()):
        left, right = self._row(a), self._row(b)
        if left is None or right is None or left.token == right.token:
            return shadow.Decision(shadow.Membership.UNKNOWN, ("unresolved_scoped_pair",))
        witnesses, review_ids, signatures = [], set(), set()
        for review in reviews:
            checked = self._review(review, 2)
            try:
                kind = shadow.WitnessKind(review.kind)
            except ValueError:
                kind = None
            if (checked is None or kind is None or any(ref.scope != review.scope for ref in review.rows)
                    or {item.token for item in checked} != {left.token, right.token}):
                return shadow.Decision(shadow.Membership.UNKNOWN, ("invalid_scoped_review",))
            refs = tuple(sorted(item.observation.ref for item in checked))
            signature = (review.kind, review.crop_id, refs)
            if review.review_id in review_ids or signature in signatures:
                return shadow.Decision(shadow.Membership.UNKNOWN, ("duplicate_scoped_review",))
            review_ids.add(review.review_id)
            signatures.add(signature)
            witnesses.append(shadow.PairWitness(kind, refs, review.review_id))
        return self.history.membership(left.token, right.token, witnesses)

    def visibility(self, anchor, scope, reviews=()):
        row = self._row(anchor)
        if (row is None or scope not in self.frames or scope.shot != anchor.scope.shot
                or scope.history_key != anchor.scope.history_key):
            return shadow.Visibility.UNKNOWN
        result = self.history.visibility(row.token, scope.frame)
        if not reviews:
            return result
        # An absence review must identify one recently established row and a
        # region in a separately captured frame, not a missing OCR observation.
        if len(reviews) != 1:
            return shadow.Visibility.UNKNOWN
        review, = reviews
        if (review.kind != "absence" or review.scope != scope or review.rows != (anchor,)
                or abs(anchor.scope.frame - scope.frame) > self.history.link_span
                or self._review(review, 1) is None or result == shadow.Visibility.OBSERVED):
            return shadow.Visibility.UNKNOWN
        return self.history.visibility(row.token, scope.frame,
                                       shadow.AbsenceWitness(row.token, scope.frame, review.review_id))


def _probe(source):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,nb_frames,start_pts,time_base,r_frame_rate,avg_frame_rate:stream_side_data=rotation",
        "-of", "json", str(source),
    ], capture_output=True, text=True, check=True)
    stream, = json.loads(result.stdout)["streams"]
    if ((stream["width"], stream["height"]) != (1440, 1080)
            or int(stream["nb_frames"]) != 1626 or stream["start_pts"] != 0
            or any(Fraction(stream[key]) != 30 for key in ("r_frame_rate", "avg_frame_rate"))
            or any(item.get("rotation", 0) for item in stream.get("side_data_list", []))):
        raise ValueError("Unexpected dimensions, rotation, or CFR time base for pinned m8")
    return stream


def _decode_window(source, out, first, last, time_base):
    us = first * 1_000_000 // 30
    seek = f"{us // 1_000_000}.{us % 1_000_000:06d}"
    command = [
        "ffmpeg", "-hide_banner", "-nostdin", "-hwaccel", "none", "-threads", "1",
        "-noautorotate", "-ss", seek, "-copyts", "-i", str(source), "-map", "0:v:0",
        "-vf", "showinfo", "-frames:v", str(last - first + 1), "-fps_mode", "passthrough",
        "-threads", "1", "-start_number", str(first), "-n", str(out / "%06d.png"),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    (out / "decode.log").write_text(result.stderr, encoding="utf-8")
    result.check_returncode()
    bases = re.findall(r"config in time_base: (\d+/\d+)", result.stderr)
    if not bases or any(Fraction(base) != time_base for base in bases):
        raise ValueError("Decoder/filter frame time base differs from the source")
    # Showinfo can report a lookahead frame that is not encoded into a PNG.
    pts = [int(p) for p in re.findall(r"showinfo[^\n]*?\bn:\s*\d+\s+pts:\s*(\d+)", result.stderr)]
    pts = pts[:last - first + 1]
    expected = [Fraction(f, 30) for f in range(first, last + 1)]
    if [p * time_base for p in pts] != expected or len(list(out.glob("*.png"))) != len(expected):
        raise ValueError(f"CPU capture does not match exact source indices {first}..{last}")
    return command, pts


def _contains(outer, inner):
    if len(outer) != 4 or len(inner) != 4:
        return False
    x, y, w, h = inner
    a, b, c, d = outer
    return w > 0 and h > 0 and a <= x and b <= y and x + w <= a + c and y + h <= b + d


def _crop(image, frame_scope, frame_sha, rect, output):
    if not _contains((0, 0, *image.size), rect):
        raise ValueError("Cannot register crop beyond source frame")
    x, y, w, h = rect
    image.crop((x, y, x + w, y + h)).save(output)
    return ImageRef(frame_scope, frame_sha, digest(output.read_bytes()), rect)


def _padded(rect, width, height, padding=12):
    x, y, w, h = rect
    left, top = max(0, x - padding), max(0, y - padding)
    return left, top, min(width, x + w + padding) - left, min(height, y + h + padding) - top


def _events(trace):
    events = {}
    for index, line in enumerate(trace.decode("utf-8").splitlines(), 1):
        event = json.loads(line)
        if event["event"] == "group_nearby_multiline_blocks":
            if event["frame"] in events:
                raise ValueError("Colliding archived frame locator")
            events[event["frame"]] = index, event
    return events


def capture(source, out, files):
    source = source.resolve()
    if digest(source.read_bytes()) != SOURCE_SHA256:
        raise ValueError("Only the pinned original m8 source is authorized")
    stream = _probe(source)
    events = _events(files["trace"])
    control = json.loads(files["control"])
    control_block, = [seg["text_bbox"] for seg in control["segments"] if seg["id"] == "ocr_011"]
    width, height = stream["width"], stream["height"]
    time_base = Fraction(stream["time_base"])
    captures, commands = {}, []
    out.mkdir(parents=True, exist_ok=False)
    for label, window, first, last, context in WINDOWS:
        directory = out / label
        directory.mkdir()
        command, pts = _decode_window(source, directory, first, last, time_base)
        commands.append(command)
        for frame, stamp in zip(range(first, last + 1), pts):
            line, event = events.get(frame, (None, None))
            scope = Scope(ARCHIVES["trace"], window, SOURCE_SHA256, event["shot"] if event else None, frame)
            frame_path = directory / f"{frame:06d}.png"
            data = frame_path.read_bytes()
            frame_sha = digest(data)
            full = ImageRef(scope, frame_sha, frame_sha, (0, 0, width, height))
            def item(ref, path, **extra):
                return {"id": ref.key, **asdict(ref), "path": path.relative_to(out).as_posix(), **extra}
            crops = [item(full, frame_path, kind="frame")]
            with Image.open(io.BytesIO(data)) as image:
                if image.size != (width, height):
                    raise ValueError("Decoded frame dimensions differ from source")
                context_path = directory / f"{frame:06d}.context.png"
                crops.append(item(_crop(image, scope, frame_sha, context, context_path),
                                  context_path, kind="context"))
                for ordinal, row in enumerate(event["before"] if event else ()):
                    box = tuple(row["bbox"][key] for key in ("x", "y", "width", "height"))
                    row_path = directory / f"{frame:06d}.row{ordinal}.png"
                    crops.append(item(_crop(image, scope, frame_sha, _padded(box, width, height), row_path),
                                      row_path, kind="archived_row_crop", row_ref=scope.event_ref(ordinal)))
                if label == "multiline" and frame <= 1050:
                    box = tuple(control_block[k] for k in ("x", "y", "width", "height"))
                    block_path = directory / f"{frame:06d}.block.png"
                    crops.append(item(_crop(image, scope, frame_sha, _padded(box, width, height), block_path),
                                      block_path, kind="archived_block_crop", segment="ocr_011"))
            captures[frame] = {"scope": asdict(scope), "pts": stamp, "trace_line": line,
                               "images": crops, "coordinate_space": "source_pixels"}
    if digest(source.read_bytes()) != SOURCE_SHA256:
        raise ValueError("Source hash changed during capture")
    return {"archive_sha256": ARCHIVES, "source": stream, "source_sha256": SOURCE_SHA256,
            "cpu_target_frames": len(captures), "ocr_inference_frames": 0,
            "commands": commands, "frames": captures}


def verify_images(root, manifest, events):
    """Rehash images and verify each crop against its registered parent pixels."""
    root = root.resolve()
    if (manifest["source_sha256"] != SOURCE_SHA256 or manifest["archive_sha256"] != ARCHIVES
            or manifest["source"]["time_base"] != "1/15360"):
        raise ValueError("Capture identity differs from pinned source/archive")
    expected = {f: window for _, window, start, end, _ in WINDOWS for f in range(start, end + 1)}
    if set(manifest["frames"]) != {str(f) for f in expected}:
        raise ValueError("Capture contains unexpected or missing target frames")
    frames, crops = {}, {}
    for key, entry in manifest["frames"].items():
        f = int(key)
        line, event = events.get(f, (None, None))
        scope = Scope(ARCHIVES["trace"], expected[f], SOURCE_SHA256, event["shot"] if event else None, f)
        if (Scope(**entry["scope"]) != scope or entry["coordinate_space"] != "source_pixels"
                or entry["trace_line"] != line or Fraction(entry["pts"], 15360) != Fraction(f, 30)):
            raise ValueError("Capture frame, scope, or time mapping mismatch")
        loaded = {}
        row_keys = {}
        if event is not None:
            row_keys = {
                scope.event_ref(i): tuple(row["bbox"][k] for k in ("x", "y", "width", "height"))
                for i, row in enumerate(event["before"])
            }
        witnessed_rows = set()
        for item in entry["images"]:
            ref = ImageRef(Scope(**item["scope"]), item["parent_sha256"], item["sha256"], tuple(item["rect"]))
            path = (root / item["path"]).resolve()
            if (not path.is_relative_to(root) or ref.scope != scope or item["id"] != ref.key
                    or ref.key in crops or not _contains((0, 0, 1440, 1080), ref.rect)):
                raise ValueError("Duplicate or unbound crop identity")
            data = path.read_bytes()
            if digest(data) != ref.sha256:
                raise ValueError("Capture image hash mismatch")
            with Image.open(io.BytesIO(data)) as original:
                image = original.convert("RGB")
            if image.size != ref.rect[2:]:
                raise ValueError("Capture crop dimensions do not match source rect")
            if item["kind"] == "archived_row_crop":
                row_ref = item["row_ref"]
                if (row_ref not in row_keys or row_ref in witnessed_rows
                        or not _contains(ref.rect, row_keys[row_ref])):
                    raise ValueError("Crop is not bound to its exact archived row")
                witnessed_rows.add(row_ref)
            loaded[ref] = image
            crops[ref.key] = ref
        if witnessed_rows != row_keys.keys():
            raise ValueError("Capture lacks its registered archived row crops")
        full, = [ref for ref in loaded if ref.rect == (0, 0, 1440, 1080)]
        frames[scope] = full
        for ref, image in loaded.items():
            x, y, w, h = ref.rect
            if (ref.parent_sha256 != full.sha256
                    or ImageChops.difference(loaded[full].crop((x, y, x + w, y + h)), image).getbbox()):
                raise ValueError("Crop pixels do not match registered parent/transform")
    return frames, crops


def _reviews(path):
    if path is None:
        return ()
    return tuple(Review(
        item["kind"], Scope(**item["scope"]), item["crop_id"],
        tuple(EventRef(Scope(**ref["scope"]), ref["ordinal"]) for ref in item["rows"]),
        item["review_id"], item["reviewer"], item["observation"],
    ) for item in json.loads(path.read_text(encoding="utf-8")))


def audit(root, files, reviews=(), *, capture_sha256):
    manifest_bytes = (root / "capture.json").read_bytes()
    if digest(manifest_bytes) != capture_sha256:
        raise ValueError("Capture manifest differs from the independently pinned hash")
    manifest = json.loads(manifest_bytes)
    events = _events(files["trace"])
    frames, crops = verify_images(root, manifest, events)
    history = shadow.RowHistory(Scope(ARCHIVES["trace"], "m8-46-54.2", SOURCE_SHA256, 1, 1546).history_key)
    gate = EvidenceGate(history, frames, crops)
    scopes = {scope.frame: scope for scope in frames}
    decisions, rows = {}, {}
    for f, scope in sorted(scopes.items()):
        if scope.shot is None:
            rows[f] = {"pre_block": "NOT_CAPTURED", "scope": asdict(scope)}
            continue
        line, event = events[f]
        observed = []
        for ordinal, row in enumerate(event["before"]):
            if row["frame"] != f or row["shot_index"] != scope.shot:
                raise ValueError("Archived row/frame scope mismatch")
            box = tuple(row["bbox"][key] for key in ("x", "y", "width", "height"))
            observed.append(shadow.RowObservation(row["text"], box, row["polygon"], row["confidence"],
                                                  row["source"], scope.event_ref(ordinal)))
        record = history.observe(shadow.FrameObservation(f, scope.shot, observed, complete=True, bounds=(1440, 1080)))
        rows[f] = {"pre_block": "ARCHIVED", "scope": asdict(scope), "trace_line": line,
                   "locators": {scope.event_ref(i): i for i in range(len(observed))}, "evidence": asdict(record)}
        if f not in (1546, 1547, 1548, 1550, 1605):
            continue
        a, b = (EventRef(scope, i) for i in ((0, 1) if f == 1605 else (1, 2)))
        qualified = gate.membership(a, b, tuple(w for w in reviews if w.scope == scope and w.kind != "absence"))
        decisions[f] = {"pair": [asdict(a), asdict(b)], "membership": asdict(qualified),
                        "lower_visibility": gate.visibility(b, scope)}
        if f == 1546:
            negative = tuple(w for w in reviews if w.scope == scopes[1545] and w.kind == "absence")
            decisions[f]["prior_frame_visibility"] = gate.visibility(b, scopes[1545], negative)
    return {"row_ledger": rows, "membership_ledger": decisions,
            "reviews": [asdict(w) for w in reviews], "verified_images": len(crops),
            "capture_sha256": capture_sha256}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path)
    mode.add_argument("--audit-capture", type=Path)
    parser.add_argument("--capture-sha256", help="Previously recorded capture.json SHA256 for audit")
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    for name in ARCHIVES:
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        files = archive_bytes(vars(args))
        if args.audit_capture is not None:
            if args.capture_sha256 is None or not re.fullmatch(r"[a-fA-F0-9]{64}", args.capture_sha256):
                raise ValueError("Audit requires the independently recorded --capture-sha256")
            ledger = audit(args.audit_capture, files, _reviews(args.reviews),
                           capture_sha256=args.capture_sha256.lower())
            with args.out.open("x", encoding="utf-8") as stream:
                json.dump(ledger, stream, indent=2)
            print(f"Verified {ledger['verified_images']} source-aligned images; no OCR inference")
        else:
            if args.reviews is not None or args.capture_sha256 is not None:
                raise ValueError("Reviews and capture pin require an existing CPU capture")
            manifest = capture(args.source, args.out, files)
            target = args.out / "capture.json"
            target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            print(f"CPU target frames: {manifest['cpu_target_frames']}; OCR inference frames: 0")
            print(f"Capture manifest SHA256: {digest(target.read_bytes())}")
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as exc:
        parser.exit(2, f"Bounded CPU capture failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
