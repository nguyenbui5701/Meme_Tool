"""Private row support for canonical smooth OCR; never decides semantic membership."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from video_ocr_timeline_v4_smooth_fix3_no_flicker import BBoxObservation, Detection


@dataclass(frozen=True)
class RowSupport:
    token: int
    frame: int
    row: "Detection"
    provenance: str
    predecessor: int | None


@dataclass(frozen=True)
class _TemplateLineage:
    original: "BBoxObservation"
    selected: "BBoxObservation"
    support: RowSupport
    scope: tuple[int, int, int]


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
        self._template_lineage = {}
        self._template_rejected = Counter()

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
        for index, segment in enumerate(segments):
            for key in {self.key(line) for line in segment.text.splitlines()}:
                by_text[key].append(index)

        protected = set().union(*self.families)
        qualified = self._qualified_reading_runs(segments, protected, bbox_at)
        by_sample = defaultdict(list)
        for index, run in qualified.items():
            for support in run.values():
                by_sample[support].append(index)

        def compatible(support):
            exact = [
                index for index in by_text[self.key(support.row.text)]
                if segments[index].first_frame <= support.frame <= segments[index].last_frame
                and self.iou(support.row.bbox, bbox_at(segments[index], support.frame)) >= self.min_iou
            ]
            return sorted(set(exact).union(by_sample.get(support, ())))

        ownership = defaultdict(dict)
        for token in sorted(protected):
            for support in self.support[token]:
                applicable = compatible(support)
                if len(applicable) != 1 or len(segments[applicable[0]].text.splitlines()) != 1:
                    raise ValueError(f"protected row has {len(applicable)} valid units at frame {support.frame}"
                                     " (merged, missing, or duplicate row)")
                samples = ownership[applicable[0]]
                previous = samples.setdefault(support.frame, support)
                if previous.token != token:
                    raise ValueError(f"export has simultaneous distinct row owners at frame {support.frame}")

        # A coalescer can retain the original BBoxObservations of a static row
        # on both sides of a cut. Only an exact, unique original observation is
        # eligible to corroborate such a handoff; text and overlap are not proof.
        owned_keys = {self.key(segments[index].text) for index in ownership}
        native_rows = {}
        for history in self.support.values():
            for support in history:
                row = support.row
                key = self.key(row.text)
                if key in owned_keys:
                    signature = key, support.frame, row.bbox, row.confidence, support.provenance
                    native_rows[signature] = None if signature in native_rows else support

        for index, samples in ownership.items():
            segment = segments[index]
            if index in qualified:
                run = qualified[index]
                for frame, support in run.items():
                    if compatible(support) != [index] or samples.setdefault(frame, support) != support:
                        raise ValueError(f"ambiguous export lineage at frame {frame}")
                self._validate_owned_interval(segment, samples, run, bbox_at, verified_variants=True)
                continue
            key = self.key(segment.text)
            native = set()
            for observation in segment.observations:
                frame = observation.frame
                if not segment.first_frame <= frame <= segment.last_frame:
                    continue
                signature = key, frame, observation.bbox, observation.confidence, observation.source
                if signature not in native_rows:
                    continue
                support = native_rows[signature]
                if support is None:
                    raise ValueError(f"ambiguous observation lineage at frame {frame}")
                if frame not in samples and compatible(support) != [index]:
                    raise ValueError(f"ambiguous export lineage at frame {frame}")
                previous = samples.setdefault(frame, support)
                if previous.token != support.token:
                    raise ValueError(f"conflicting row lineage at frame {frame}")
                native.add(frame)
            self._validate_owned_interval(segment, samples, native, bbox_at)

    @staticmethod
    def _observation_signature(observation):
        return observation.frame, observation.bbox, observation.confidence, observation.source

    def _template_native_index(self):
        by_signature = {}
        by_frame = {}
        for token, history in self.support.items():
            for sample in history:
                row = sample.row
                signature = sample.frame, row.bbox, row.confidence, sample.provenance
                by_signature[signature] = None if signature in by_signature else sample
                key = token, sample.frame
                by_frame[key] = None if key in by_frame or token != sample.token else sample
        return by_signature, by_frame

    def _commit_template_lineage(self, segment, original, refined, pairs, native_index):
        if not pairs:
            return
        installed = segment.observations
        if (len(installed) != len(refined) or any(a is not b for a, b in zip(installed, refined))
                or installed[0].frame != segment.first_frame or installed[-1].frame != segment.last_frame):
            self._template_rejected["incomplete replacement"] += len(pairs)
            return
        source_frames = Counter(o.frame for o in original)
        selected_frames = Counter(o.frame for o in installed)
        original_ids = {id(o) for o in original}
        selected_ids = {id(o) for o in installed}
        by_signature, by_frame = native_index
        scope = segment.shot_index, segment.first_frame, segment.last_frame
        committed = {}
        for frame, raw, selected in pairs:
            if raw is None or id(raw) not in original_ids:
                self._template_rejected["missing original raw observation"] += 1
                continue
            if (id(selected) not in selected_ids or not scope[1] <= frame <= scope[2]
                    or frame != raw.frame or frame != selected.frame
                    or source_frames[frame] != 1 or selected_frames[frame] != 1):
                self._template_rejected["invalid or ambiguous observation frame"] += 1
                continue
            # A blend explicitly uses raw. A tracker substitution may instead
            # follow another instance and cannot claim native ownership here.
            if selected.source != "ocr_tracker" or self.iou(raw.bbox, selected.bbox) < self.min_iou:
                self._template_rejected["unproven tracking substitution"] += 1
                continue
            support = by_signature.get(self._observation_signature(raw))
            if (support is None or support.row.shot_index != scope[0]
                    or by_frame.get((support.token, frame)) is not support):
                self._template_rejected["missing, ambiguous or foreign native support"] += 1
                continue
            row = support.row
            if support.provenance == "reuse":
                origin = self.reused_from.get(frame)
                fresh = by_frame.get((support.token, origin))
                previous = by_frame.get((support.token, frame - self.step))
                if (origin != row.frame or row.frame >= frame or support.predecessor != frame - self.step
                        or fresh is None or fresh.provenance != row.source or fresh.row != row
                        or previous is None or previous.row != row or not self._valid(row, origin, scope[0])):
                    self._template_rejected["unqualified reuse predecessor"] += 1
                    continue
            elif support.provenance != row.source or not self._valid(row, frame, scope[0]):
                self._template_rejected["not a native original observation"] += 1
                continue
            committed[id(selected)] = _TemplateLineage(raw, selected, support, scope)
        if committed:
            self._template_lineage[id(segment)] = (segment, committed)

    def _template_support(self, segment, observation, by_signature, evaluated):
        entry = self._template_lineage.get(id(segment))
        if entry is None or entry[0] is not segment:
            return None
        binding = entry[1].get(id(observation))
        if (binding is None or binding.selected is not observation
                or binding.original.frame != observation.frame
                or binding.scope != (segment.shot_index, segment.first_frame, segment.last_frame)
                or self.iou(observation.bbox, evaluated) < self.min_iou):
            return None
        support = by_signature.get(self._observation_signature(binding.original))
        return support if support is binding.support else None

    def _qualified_reading_runs(self, segments, protected, bbox_at):
        """Corroborate a whole same-shot run, not an alias between text keys."""
        by_signature = {}
        by_frame = defaultdict(list)
        predecessor = {}
        freshly_seen = set()
        fresh_sources = {"ocr", "ocr_recovery"}
        for token, history in self.support.items():
            last = None
            for sample in history:
                row = sample.row
                signature = sample.frame, row.bbox, row.confidence, sample.provenance
                by_signature[signature] = None if signature in by_signature else sample
                by_frame[row.shot_index, sample.frame].append(sample)
                if (sample.token == token
                        and sample.predecessor == (None if last is None else last.frame)
                        and (last is None or (
                            last.frame < sample.frame and last.row.shot_index == row.shot_index
                            and self.key(last.row.text) == self.key(row.text)
                        ))):
                    predecessor[sample] = last
                    if sample.provenance == row.source and row.source in fresh_sources and sample.frame == row.frame:
                        freshly_seen.add((token, row))
                last = sample

        def local_peer(a, b):
            if self.iou(a, b) < self.min_iou:
                return False
            dx = abs((2 * a.x + a.width) - (2 * b.x + b.width))
            dy = abs((2 * a.y + a.height) - (2 * b.y + b.height))
            return dx < min(a.width, b.width) and dy < min(a.height, b.height)

        def linked(a, b, peers):
            return [p for p in peers if p.provenance in fresh_sources and local_peer(a.row.bbox, p.row.bbox)] == [b]

        qualified = {}
        for index, segment in enumerate(segments):
            if len(segment.text.splitlines()) != 1:
                continue
            key = self.key(segment.text)
            run = {}
            mismatched_protected = False
            for obs in segment.observations:
                frame = obs.frame
                if not segment.first_frame <= frame <= segment.last_frame:
                    continue
                evaluated = bbox_at(segment, frame)
                sample = by_signature.get(self._observation_signature(obs))
                if sample is None and obs.source == "ocr_tracker":
                    sample = self._template_support(segment, obs, by_signature, evaluated)
                if sample is None or frame in run:
                    break
                row = sample.row
                if (row.shot_index != segment.shot_index or sample not in predecessor
                        or self.iou(row.bbox, evaluated) < self.min_iou):
                    break
                if sample.provenance in fresh_sources:
                    if sample.provenance != row.source or not self._valid(row, frame, segment.shot_index):
                        break
                elif sample.provenance == "reuse":
                    prior = predecessor[sample]
                    origin = self.reused_from.get(frame)
                    if (prior is None or prior.row != row or frame - prior.frame != self.step
                            or origin != row.frame or origin >= frame
                            or not self._valid(row, origin, segment.shot_index)
                            or (sample.token, row) not in freshly_seen):
                        break
                else:
                    break
                if any(other != sample and local_peer(row.bbox, other.row.bbox)
                       for other in by_frame[row.shot_index, frame]):
                    break
                mismatched_protected |= sample.token in protected and self.key(row.text) != key
                run[frame] = sample
            else:
                ordered = sorted(run)
                if (not mismatched_protected or not ordered
                        or ordered != list(range(segment.first_frame, segment.last_frame + 1, self.step))
                        or sum(s.provenance in fresh_sources and self.key(s.row.text) == key for s in run.values()) < 2):
                    continue
                for current, following in zip(ordered, ordered[1:]):
                    a, b = run[current], run[following]
                    if a.token == b.token:
                        if predecessor[b] != a:
                            break
                    elif (a.provenance not in fresh_sources or b.provenance not in fresh_sources
                          or self.key(a.row.text) == self.key(b.row.text)
                          or not linked(a, b, by_frame[b.row.shot_index, b.frame])
                          or not linked(b, a, by_frame[a.row.shot_index, a.frame])):
                        break
                else:
                    qualified[index] = run
        return qualified

    def _validate_owned_interval(self, segment, samples, native, bbox_at, *, verified_variants=False):
        runs = []
        current = None
        for frame in range(segment.first_frame, segment.last_frame + 1):
            sample = samples.get(frame)
            if sample is not None:
                if current is None or current.token != sample.token:
                    runs.append([sample, sample, 0])
                runs[-1][1] = sample
                runs[-1][2] += frame in native and sample.provenance in {"ocr", "ocr_recovery"}
                current = sample
            # A retained sample can cover only its existing sparse sample interval.
            if (current is None or frame - current.frame >= self.step
                    or self.iou(current.row.bbox, bbox_at(segment, frame)) < self.min_iou):
                raise ValueError(f"protected row export has no visibility support at frame {frame}")
        if len(runs) <= 1 or verified_variants:
            return

        if (segment.tracking != "static" or segment.bbox_keyframes
                or segment.shot_index not in {start.row.shot_index for start, _, _ in runs}
                or any(count < 2 for _, _, count in runs)):
            raise ValueError("export lineage lacks corroborated static support across shots")
        for (_, previous, _), (following, _, _) in zip(runs, runs[1:]):
            if (following.row.shot_index != previous.row.shot_index + 1
                    or following.frame != previous.frame + self.step
                    or previous.frame not in native or following.frame not in native
                    or following.provenance not in {"ocr", "ocr_recovery"}
                    or following.predecessor is not None
                    or self.support[previous.token][-1] != previous
                    or self.support[following.token][0] != following):
                raise ValueError(f"unproven row lineage handoff at frame {following.frame}")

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
