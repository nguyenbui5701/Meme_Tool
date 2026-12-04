"""Private row support for canonical smooth OCR; never decides semantic membership."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from video_ocr_timeline_v4_smooth_fix3_no_flicker import Detection


@dataclass(frozen=True)
class RowSupport:
    token: int
    frame: int
    row: "Detection"
    provenance: str
    predecessor: int | None


@dataclass
class _Track:
    latest: RowSupport
    first_frame: int
    started_solo: bool
    solo_reads: int


class RowVisibility:
    def __init__(self, *, metadata, sample_step, max_gap, text_key, iou, min_iou):
        self.size = metadata.width, metadata.height
        self.step = sample_step
        self.max_gap = max(sample_step, max_gap)
        self.key = text_key
        self.iou = iou
        self.min_iou = min_iou
        self._active = {}
        self._serial = 0
        self._shot = None
        self._previous_frame = None
        self._fresh_frame = None
        self._fresh_outputs = ()
        self._fresh_rows = {}
        self._replacements = {}
        self._protected_by_key = None
        self.support = defaultdict(list)
        self.families = set()
        self.proposals = {}
        self.reused_from = {}

    def _valid(self, row, frame, shot):
        box = row.bbox
        width, height = self.size
        quad = row.polygon
        if quad:
            if len(quad) != 4 or not all(0 <= x <= width and 0 <= y <= height for x, y in quad):
                return False
            edges = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(quad, quad[1:] + quad[:1])]
            turns = [a[0] * b[1] - a[1] * b[0] for a, b in zip(edges, edges[1:] + edges[:1])]
            if not (all(turn > 0 for turn in turns) or all(turn < 0 for turn in turns)):
                return False
        return (
            row.frame == frame and row.shot_index == shot
            and row.source in {"ocr", "ocr_recovery"}
            and len(row.text.splitlines()) == 1 and bool(self.key(row.text))
            and math.isfinite(row.confidence) and 0 <= row.confidence <= 1
            and 0 <= box.x < box.x + box.width <= width
            and 0 <= box.y < box.y + box.height <= height
        )

    def fresh(self, detections, proposals, frame, shot):
        """Keep original proposals for cadence; return only the tracking view."""
        if self._shot != shot:
            self._active.clear()
        self._shot, self._previous_frame = shot, frame
        self._fresh_frame = frame
        self._active = {token: track for token, track in self._active.items()
                        if frame - track.latest.frame <= self.max_gap}
        self._fresh_outputs = tuple(detections)
        self.proposals[frame] = tuple(proposals)
        members = {id(parent): rows for parent, rows in proposals}
        layout = [members.get(id(detection), (detection,)) for detection in detections]
        valid_rows = {id(row): (row, len(rows) == 1) for rows in layout for row in rows
                      if self._valid(row, frame, shot)}
        previous_by_key = defaultdict(list)
        for token, track in self._active.items():
            previous_by_key[self.key(track.latest.row.text)].append((token, track))
        candidates = {
            ident: [
                token for token, track in previous_by_key[self.key(row.text)]
                if self.iou(track.latest.row.bbox, row.bbox) >= self.min_iou
            ]
            for ident, (row, _) in valid_rows.items()
        }
        claims = Counter(token for options in candidates.values() for token in options)
        peers = defaultdict(list)
        for ident, (row, _) in valid_rows.items():
            peers[self.key(row.text)].append((ident, row))
        self._fresh_rows = {}
        for ident, (row, solo) in valid_rows.items():
            options = candidates[ident]
            if any(other != ident and self.iou(row.bbox, peer.bbox) >= self.min_iou
                   for other, peer in peers[self.key(row.text)]):
                continue
            if not options:
                self._serial += 1
                token = self._serial
                support = RowSupport(token, frame, row, row.source, None)
                self._active[token] = _Track(support, frame, solo, int(solo))
            elif len(options) == 1 and claims[options[0]] == 1:
                token = options[0]
                track = self._active[token]
                support = RowSupport(token, frame, row, row.source, track.latest.frame)
                track.latest = support
                track.solo_reads += int(solo)
            else:
                continue
            self._fresh_rows[ident] = support
            self.support[token].append(support)

        self._replacements = {}
        for i, rows in enumerate(layout):
            if len(rows) < 2 or any(id(row) not in self._fresh_rows for row in rows):
                continue
            tokens = frozenset(self._fresh_rows[id(row)].token for row in rows)
            tracks = [self._active[token] for token in tokens]
            latest_start = max(track.first_frame for track in tracks)
            # Unequal observations are not a DISTINCT decision. The older row
            # must have been established alone before a joint proposal can
            # consume it; a single late detector miss is not a new row onset.
            if tokens in self.families or any(
                track.started_solo and track.solo_reads >= 2 and track.first_frame < latest_start
                for track in tracks
            ):
                self.families.add(tokens)
                self._replacements[i] = rows
        return self._tracking_view(detections)

    def _tracking_view(self, detections, replacement=None):
        replacements = self._replacements if replacement is None else replacement
        if not replacements:
            return detections
        return [row for i, detection in enumerate(detections)
                for row in replacements.get(i, (detection,))]

    def reuse(self, detections, frame, shot):
        if (shot != self._shot or self._previous_frame is None or frame - self._previous_frame != self.step
                or len(detections) != len(self._fresh_outputs)
                or any((now.text, now.bbox, now.confidence, now.frame, now.shot_index, now.source)
                       != (old.text, old.bbox, old.confidence, frame, shot, "reuse")
                       for now, old in zip(detections, self._fresh_outputs))):
            self._fresh_rows = {}
            self._replacements = {}
            self._previous_frame = None
            return detections
        self._previous_frame = frame
        self.reused_from[frame] = self._fresh_frame
        for fresh in self._fresh_rows.values():
            track = self._active[fresh.token]
            support = RowSupport(fresh.token, frame, fresh.row, "reuse", track.latest.frame)
            track.latest = support
            self.support[fresh.token].append(support)
        replacements = {
            i: tuple(replace(row, frame=frame, source="reuse") for row in rows)
            for i, rows in self._replacements.items()
        }
        return self._tracking_view(detections, replacements)

    def validate(self, segments, bbox_at):
        """Fail closed on a regraft/lost row; never repair the exported JSON."""
        if not self.families:
            return
        by_text = defaultdict(list)
        for segment in segments:
            for line in segment.text.splitlines():
                by_text[self.key(line)].append(segment)
        ownership = {}
        protected = set().union(*self.families)
        by_key_frame = defaultdict(list)
        for history in self.support.values():
            for support in history:
                by_key_frame[self.key(support.row.text), support.frame].append(support)
        for token in sorted(protected):
            for support in self.support[token]:
                key = self.key(support.row.text)
                applicable = [
                    segment for segment in by_text[key]
                    if segment.first_frame <= support.frame <= segment.last_frame
                    and self.iou(support.row.bbox, bbox_at(segment, support.frame)) >= self.min_iou
                ]
                if len(applicable) != 1 or len(applicable[0].text.splitlines()) != 1:
                    raise ValueError(f"protected row has {len(applicable)} valid units at frame {support.frame}"
                                     " (merged, missing, or duplicate row)")
                ownership[id(applicable[0])] = applicable[0]
        for segment in ownership.values():
            for frame in range(segment.first_frame, segment.last_frame + 1):
                # A sparse sample represents the same existing sample interval;
                # dense snapshots cannot extend protection across unknown gaps.
                frame_box = bbox_at(segment, frame)
                supported = any(
                    self.iou(support.row.bbox, frame_box) >= self.min_iou
                    for f in range(frame, frame - self.step, -1)
                    for support in by_key_frame[self.key(segment.text), f]
                )
                if not supported:
                    raise ValueError(f"protected row export has no visibility support at frame {frame}")

    def permits_stationary_join(self, previous, following):
        """Only restrict the legacy short-gap join for a protected row instance."""
        if not self.families or following.first_frame <= previous.last_frame + 1:
            return True
        if self._protected_by_key is None:
            self._protected_by_key = defaultdict(lambda: defaultdict(list))
            for token in set().union(*self.families):
                for support in self.support[token]:
                    self._protected_by_key[self.key(support.row.text)][support.frame].append(support.row)
        at_frame = self._protected_by_key.get(self.key(previous.text), {})

        def matches(frame, box):
            return any(row.shot_index == previous.shot_index and self.iou(row.bbox, box) >= self.min_iou
                       for row in at_frame.get(frame, ()))

        if not (matches(previous.last_frame, previous.cover_bbox)
                or matches(following.first_frame, following.cover_bbox)):
            return True
        return all(matches(frame, previous.cover_bbox)
                   for frame in range(previous.last_frame + 1, following.first_frame))
