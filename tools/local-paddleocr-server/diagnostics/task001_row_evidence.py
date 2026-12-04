"""Bounded TASK-001 shadow history; no OCR, media access or production hooks."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import Enum
import math
import unicodedata


class Provenance(str, Enum):
    FRESH = "fresh"
    REUSE = "reuse"
    DERIVED = "derived"


class Membership(str, Enum):
    SAME_SUPPORTED = "SAME_SUPPORTED"
    DISTINCT_SUPPORTED = "DISTINCT_SUPPORTED"
    UNKNOWN = "UNKNOWN"


class Visibility(str, Enum):
    OBSERVED = "OBSERVED"
    VERIFIED_ABSENT = "VERIFIED_ABSENT"
    UNKNOWN = "UNKNOWN"


class WitnessKind(str, Enum):
    COMMON_LAYOUT = "common_layout"
    DISTINCT_ANCHORS = "distinct_anchors"


@dataclass(frozen=True, order=True)
class RowToken:
    window: str
    shot: int
    serial: int


@dataclass(frozen=True)
class RowObservation:
    text: str
    bbox: tuple[float, float, float, float] | None
    polygon: tuple[tuple[float, float], ...]
    confidence: float
    source: str
    ref: str
    lineage: str | None = None

    def __post_init__(self):
        if self.bbox is not None:
            object.__setattr__(self, "bbox", tuple(self.bbox))
        object.__setattr__(self, "polygon", tuple(tuple(point) for point in self.polygon))


@dataclass(frozen=True)
class FrameObservation:
    frame: int
    shot: int
    rows: tuple[RowObservation, ...]
    complete: bool
    space: str = "source"
    roi_to_source: tuple[float, ...] | None = None
    bounds: tuple[int, int] | None = None

    def __post_init__(self):
        object.__setattr__(self, "rows", tuple(self.rows))
        if self.roi_to_source is not None:
            object.__setattr__(self, "roi_to_source", tuple(self.roi_to_source))
        if self.bounds is not None:
            object.__setattr__(self, "bounds", tuple(self.bounds))


@dataclass(frozen=True)
class RowEvidence:
    observation: RowObservation
    provenance: Provenance
    token: RowToken | None
    reason: str
    alternatives: tuple[RowToken, ...] = ()
    previous_ref: str | None = None
    fresh_root: str | None = None
    gap: int | None = None
    motion_residual: float | None = None
    recognition_vote: bool = False


@dataclass(frozen=True)
class FrameEvidence:
    frame: int
    shot: int
    complete: bool
    space: str
    roi_to_source: tuple[float, ...] | None
    unwatched_gap: tuple[int, int] | None
    rows: tuple[RowEvidence, ...]


@dataclass(frozen=True)
class PairWitness:
    """Externally verified layout/anchors in the image, not an OCR group label."""
    kind: WitnessKind
    row_refs: tuple[str, str]
    ref: str

    def __post_init__(self):
        object.__setattr__(self, "row_refs", tuple(self.row_refs))


@dataclass(frozen=True)
class AbsenceWitness:
    token: RowToken
    frame: int
    ref: str


@dataclass(frozen=True)
class Decision:
    status: Membership
    reasons: tuple[str, ...]
    evidence_refs: tuple[str, ...] = ()


def _text_key(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if not c.isspace())


def _provenance(source):
    if source in {"ocr", "ocr_recovery"}:
        return Provenance.FRESH
    return Provenance.REUSE if source == "reuse" else Provenance.DERIVED


def _valid_geometry(obs, bounds=None):
    box = obs.bbox
    if (box is None or len(box) != 4 or not all(map(math.isfinite, box))
            or min(box[2:]) <= 0 or not 0 <= obs.confidence <= 1):
        return False
    if bounds is not None:
        width, height = bounds
        x, y, w, h = box
        if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
            return False
    quad = obs.polygon
    if not quad:
        return True
    if len(quad) != 4 or any(len(point) != 2 or not all(map(math.isfinite, point)) for point in quad):
        return False
    if bounds is not None and any(not (0 <= u <= width and 0 <= v <= height) for u, v in quad):
        return False
    edges = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(quad, quad[1:] + quad[:1])]
    crosses = [a[0] * b[1] - a[1] * b[0] for a, b in zip(edges, edges[1:] + edges[:1])]
    return all(x > 0 for x in crosses) or all(x < 0 for x in crosses)


def _center(row):
    x, y, w, h = row.bbox
    return x + w / 2, y + h / 2


def _match_residual(obs, frame, prev, fresh):
    a, b = obs.bbox, prev.observation.bbox
    if any(max(a[i], b[i]) > min(a[i], b[i]) * 1.8 for i in (2, 3)):
        return None
    one, two = _text_key(obs.text), _text_key(prev.observation.text)
    if one != two and (min(len(one), len(two)) < 4 or SequenceMatcher(None, one, two).ratio() < .75):
        return None
    predicted = _center(prev.observation)
    if len(fresh) == 2 and prev.provenance == Provenance.FRESH:
        (f0, r0), (f1, _) = fresh
        if f1 == f0 + 1:
            dx, dy = (p - q for p, q in zip(predicted, _center(r0.observation)))
            predicted = predicted[0] + dx * (frame - f1), predicted[1] + dy * (frame - f1)
    residual = math.dist(_center(obs), predicted)
    return residual if residual <= .65 * min(a[3], b[3]) else None


def _independent_motion(samples):
    if len(samples) < 3 or samples[-1][0] - samples[-3][0] != 2:
        return False
    pairs = [p for _, p in samples[-3:]]
    scale = min(row.observation.bbox[3] for pair in pairs for row in pair)
    for side in zip(*pairs):
        sizes = [row.observation.bbox[2:] for row in side]
        if any(max(values) - min(values) > .25 * scale for values in zip(*sizes)):
            return False
    relative = [tuple(a - b for a, b in zip(*(_center(r.observation) for r in pair))) for pair in pairs]
    steps = [tuple(v - u for u, v in zip(a, b)) for a, b in zip(relative, relative[1:])]
    return (sum(a * b for a, b in zip(*steps)) > 0
            and math.dist(relative[0], relative[-1]) >= .5 * scale)


class RowHistory:
    """Stream evidence to the caller; retain at most a configured frame span."""

    def __init__(self, window, *, history_frames=12, max_rows=64, link_span=3):
        if not window or not 1 <= link_span < history_frames or max_rows < 1:
            raise ValueError("Invalid shadow window/limits")
        self.window = window
        self.history_frames = history_frames
        self.max_rows = max_rows
        self.link_span = link_span
        self._records = deque()
        self._serial = 0

    @property
    def records(self):
        return tuple(self._records)

    def observe(self, capture: FrameObservation) -> FrameEvidence:
        frame, shot = capture.frame, capture.shot
        previous = self._records[-1] if self._records else None
        refs = [row.ref for row in capture.rows]
        if (frame < 0 or shot < 0 or (previous and frame <= previous.frame)
                or len(refs) > self.max_rows or not all(refs) or len(set(refs)) != len(refs)):
            raise ValueError("Invalid frame order, row capacity or event locators")
        next_history = [r for r in self._records if r.shot == shot and frame - r.frame < self.history_frames]
        if set(refs).intersection(item.observation.ref for r in next_history for item in r.rows):
            raise ValueError("Reused source-event locator")
        latest = {}
        fresh = defaultdict(lambda: deque(maxlen=2))
        for r in next_history:
            for item in r.rows:
                if item.token is not None:
                    latest[item.token] = r.frame, item
                    if item.recognition_vote:
                        fresh[item.token].append((r.frame, item))
        rows = sorted(capture.rows, key=lambda row: (
            row.bbox if _valid_geometry(row, capture.bounds) else (), row.text, row.ref,
        ))
        same_view = Counter((r.bbox, _text_key(r.text)) for r in rows)
        claims = Counter()
        pending = []
        for row in rows:
            provenance = _provenance(row.source)
            reason = None
            candidates = {}
            if capture.space != "source":
                reason = "unmapped_coordinates"
            elif not _valid_geometry(row, capture.bounds):
                reason = "invalid_geometry"
            elif len(row.text.splitlines()) != 1 or not _text_key(row.text):
                reason = "not_single_row"
            elif provenance == Provenance.DERIVED:
                reason = "derived_not_identity"
            elif same_view[row.bbox, _text_key(row.text)] > 1:
                reason = "duplicate_observation"
            else:
                for token, (last, item) in latest.items():
                    if provenance == Provenance.REUSE:
                        if (frame == last + 1 and row.lineage == item.observation.ref
                                and row.text == item.observation.text and row.bbox == item.observation.bbox):
                            candidates[token] = 0.0
                    elif frame - last <= self.link_span:
                        residual = _match_residual(row, frame, item, fresh[token])
                        if residual is not None:
                            candidates[token] = residual
                if not candidates and provenance == Provenance.REUSE:
                    reason = "unverified_reuse_lineage"
            claims.update(candidates.keys())
            pending.append((row, provenance, candidates, reason))

        evidence = []
        for row, provenance, candidates, reason in pending:
            alternatives = tuple(sorted(candidates))
            if reason is not None:
                item = RowEvidence(row, provenance, None, reason)
            elif len(alternatives) == 1 and claims[alternatives[0]] == 1:
                token = alternatives[0]
                last, predecessor = latest[token]
                vote = provenance == Provenance.FRESH
                item = RowEvidence(row, provenance, token, "associated" if vote else "reuse_linked",
                                   previous_ref=predecessor.observation.ref,
                                   fresh_root=row.ref if vote else predecessor.fresh_root,
                                   gap=frame - last - 1, motion_residual=candidates[token],
                                   recognition_vote=vote)
            elif alternatives:
                item = RowEvidence(row, provenance, None, "ambiguous_candidates", alternatives)
            else:
                self._serial += 1
                token = RowToken(self.window, shot, self._serial)
                item = RowEvidence(row, provenance, token, "fresh_seed",
                                   fresh_root=row.ref, recognition_vote=True)
            evidence.append(item)
        gap = (previous.frame + 1, frame - 1) if previous and frame > previous.frame + 1 else None
        record = FrameEvidence(frame, shot, capture.complete, capture.space,
                               capture.roi_to_source, gap, tuple(evidence))
        self._records = deque(next_history)
        self._records.append(record)
        return record

    def visibility(self, token, frame, absence=None):
        record = next((r for r in self._records if r.frame == frame), None)
        if record is None or token is None or token.shot != record.shot or token.window != self.window:
            return Visibility.UNKNOWN
        observed = any(item.token == token for item in record.rows)
        if absence and absence.token == token and absence.frame == frame and absence.ref:
            if not observed and any(item.token == token for r in self._records for item in r.rows):
                return Visibility.VERIFIED_ABSENT
            return Visibility.UNKNOWN
        return Visibility.OBSERVED if observed else Visibility.UNKNOWN

    def membership(self, a, b, witnesses=()):
        if a is None or b is None or a == b or a.window != self.window or b.window != self.window or a.shot != b.shot:
            return Decision(Membership.UNKNOWN, ("unresolved_pair_identity",))
        shared = []
        for record in reversed(self._records):
            if shared and record.frame != shared[-1][0] - 1:
                break
            rows = {item.token: item for item in record.rows if item.token in (a, b)}
            if set(rows) != {a, b}:
                break
            shared.append((record.frame, (rows[a], rows[b])))
        shared.reverse()
        fresh = [(f, pair) for f, pair in shared if all(item.recognition_vote for item in pair)]
        if len(fresh) < 2:
            return Decision(Membership.UNKNOWN, ("insufficient_shared_fresh_evidence",),
                            tuple(sorted(item.observation.ref for _, pair in shared for item in pair)))
        paired_refs = {frozenset(item.observation.ref for item in pair) for _, pair in shared}
        verified = [w for w in witnesses if w.ref and frozenset(w.row_refs) in paired_refs]
        kinds = {w.kind for w in verified}
        motion = _independent_motion(fresh)
        common = WitnessKind.COMMON_LAYOUT in kinds
        distinct = WitnessKind.DISTINCT_ANCHORS in kinds
        refs = {item.observation.ref for _, pair in shared for item in pair}
        refs.update(w.ref for w in verified)
        reasons = tuple(reason for supports, reason in (
            (common, "verified_common_layout"), (distinct, "verified_distinct_anchors"),
            (motion, "independent_motion"),
        ) if supports)
        if common and (distinct or motion):
            return Decision(Membership.UNKNOWN, ("conflicting_cues", *reasons), tuple(sorted(refs)))
        if common:
            return Decision(Membership.SAME_SUPPORTED, reasons, tuple(sorted(refs)))
        if distinct and motion:
            return Decision(Membership.DISTINCT_SUPPORTED, reasons, tuple(sorted(refs)))
        return Decision(Membership.UNKNOWN, ("insufficient_membership_corroboration", *reasons),
                        tuple(sorted(refs)))
