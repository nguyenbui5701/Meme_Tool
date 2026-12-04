# TASK-001 Phase A diagnostic receipt

Authorization: `a47073b92b2cc382d5d7691addb9aa100c9aee82`.
Immutable production baseline: `ad593d9707af36c9116ae09ea833dc3559607377`.
The canonical blob and entire tools tree at authorization matched the baseline.
The local media SHA-256 values matched the earlier five-run audit. No media,
raw OCR text dumps, raw trace, screenshots, model weights or local paths are
included in this commit. Frame numbers use original source timebase (30 FPS,
zero-based); frame intervals below are inclusive.

## How to reproduce

Use the exact 20 windows and original baseline CLI in the approved task. For
each traced window, run the external observer with the same installed Python,
PaddleOCR 2.9.1, Paddle GPU 2.6.1, CUDA 11.8, GPU 0 and same model cache.
Set CUDA DLL search paths as in the existing launcher. Example from repo root:

```powershell
& $env:OPENREEL_OCR_PYTHON -B -X utf8 tools/local-paddleocr-server/diagnostics/task001_trace.py "$env:MEDIA_DIR/m8.mp4" 46 54.2 --watch 1426 1500 1545 1546 1547 1605 1625 --out reports/trace-task001-m8-46-54.2
& $env:OPENREEL_OCR_PYTHON -B -X utf8 tools/local-paddleocr-server/diagnostics/task001_compare.py reports/<run>/m8-46-54.2.json reports/trace-task001-m8-46-54.2
```

The observer is opt-in, source-hash-guarded, restricted to the approved windows,
and writes only to a new ignored directory. It captures detector polygons and
recognizer results before Paddle's score drop, normalization, filtering/grouping,
frame reuse/shot decisions, assignments, direct votes, track snapshots across
temporal stages and serialization. Raw model polygons use model-call input
coordinates; normalized detections use the canonical origin/scale and recovered
rotated boxes are reported after canonical inverse mapping. Do not equate an
anchor bbox with the bbox at a later moving sample. Record lost rows separately
from wrong glyphs. Exact output equality is checked against the ordinary run,
not against the whole-clip baseline (different initial state and final context).

## Source witnesses (sanitized)

- **m8 L3:** frames 1545 and 1546 straddle the real red row onset. At 1500 it
  is absent; at 1605 and final frame 1625 it is present. Expected red interval
  starts at 1546, with a separate stable banner. The window output incorrectly
  starts the joint segment at 1426. The 1141–1170 banner gap is real; 1140/1171
  show it, sampled frames inside the gap do not.
- **m9 T1/T2:** reviewed 0/4/26/42/50/51/99/100. Title remains visually the same
  across those frames; both name labels are present on the first five and
  replaced at 51. At 26/42 real dialogue changes and the labels still move
  slightly: do not preserve the previous shot's dialogue or freeze label bbox.
- **m11 R6/R7:** both comment blocks enter from the right with suffixes clipped,
  become fully visible by 1080, and are absent at the cut at 1147. Keep their
  independent moving geometry and do not invent early suffix visibility.
  Opening title plus numeric second row is visible at 0–3, absent at 4.
- **Controls:** m7 2730 credit, m8 900 independent dialogue and 1050 true
  multiline, m9 900/1350/1800 faded/visible caption controls, m10 1320 correct
  central two-line dialogue separate from side annotations, m11 1620/5400
  legitimate two-line dialogue. The synthetic fixture fixes expected layer,
  gap, motion, and vote semantics for future candidate tests, not visual truth
  or a passing claim for an unimplemented fix.

## First divergence ledger

Baseline IDs are aliases from the full outputs in the SA design. Trace IDs
are local to a bounded window. Prefer frame, bbox and semantic membership.

| Case | Reproduction / first observed divergence | Proposed minimum change (not implemented) |
|---|---|---|
| L1 m7 f1050 | **Reveal/projection at target frame.** Two independent Paddle polygons at x613–787 and x848–1021, and two separate tracks in `merge_detections`. `coalesce_revealed_caption_fragments` absorbs into one 971–1196 track, including 220 projected observations. The first composite seed is already in the merged list at f976, not in the watched raw frames: seed origin **UNKNOWN**. | Reject absorption of two simultaneously supported name tracks that represent separate anchors, before projection. Don't globally disable reveal recovery; probe original composite seed before changing raw grouping. |
| L2 m7 f1707/1800 | **Vertical layer grouping.** f1707 Paddle polygons separate: dialogue horizontal around x1250–1712/y243–352, sign narrow vertical x1522–1598/y391–537. `group_nearby_multiline_blocks` creates the mixed block before collect/track. f1800 has independent fresh rows again, but serialized track still contains the sign row. | Veto incompatible row orientation at membership; preserve true dialogue multiline. Retain sign separately or review; no policy removal. |
| L3 m8 f1500/1546/1548 | **Layer grouping, then layout reconstruction.** At 1500 raw has banner only; 1546/1547 collect keeps two distinct rows; f1548 `group_nearby_multiline_blocks` combines them. First observed early timing error is `coalesce_canonical_caption_layouts`, expanding joint 1548…1594 parent to 1426…1625 with 163 layout-union observations from the family. Fresh red recognition also loses one glyph at f1546/1605. | Guard independently appearing rows before grouping and require evidence for row visibility before constructing parent lifetime. Address spelling later. Preserve the true earlier gap and the legitimate two-line control. |
| L4 m10 f1320 | **Canonical layout reconstruction** is the first wrong membership at f1320: raw has separate gray watermark and blue note; the note is independently tracked (1256–1424). `coalesce_canonical_caption_layouts` grafts it into a three-row parent active 1255–1424; `coalesce_edge_clipped_motion_fragments` later extends to 1496. Part of the watermark remains separate. A mixed seed exists at f1412 before these stages; raw seed origin **UNKNOWN**, f1412 wasn't watched. | Require simultaneous compatible row support and no independently supported unrelated note. A watermark may be preserved separately; do not suppress the note or central two-line dialogue. |
| R1 m7 f0 | **Recognition.** Full title bbox; pre-drop top-line result uses wrong glyph with confidence about .986, repeated in multiple fresh frames; final text uses same typo. | Recover only from independent direct evidence of complete text, else review; no hardcoded substitution or confidence-only heuristic. |
| R2 m7 f2491/2550 | **Recognition + canonical selection** for title: raw typo at f2491, correct raw spelling at f2550, but merge canonical remains initial typo. Name correct at f2491/2550; earlier polluted name seed exists at f2492, then reveal/project extends it to f2550. Seed origin not established. | Distinguish fresh competing title readings in C; gate contaminated reveal expansion like L1 in B. |
| R3 m8 f0/1/2 | **Horizontal grouping** loses repeat even though raw f1/2 has two spatially distinct groups. f0 raw contains both; after voting/track expansion the longer segment is removed by `suppress_duplicate_segments`, so final has no f0 line. | Preserve independent repeated spans of the same phrase and require multiplicity/coverage before treating shorter track as duplicate. Keep actual repeated runs, not simply longest strings. |
| R4 m10 f660/990 | **Recognition** f653/f660: fresh full line repeatedly chooses the wrong family-role glyph. At f928 an edge-partial read initializes the other track with a wrong glyph. At f990 raw and collected dialogue-row text are correct, but **canonical selection in `merge_detections`** retains the initial multiline typo. | Use supported distinct-frame per-row evidence or review in C. Initial partial or typo is not a reliable canonical vote. |
| R5 m10 f3960 | **Reuse lag, then canonical/motion coalescing.** Source closing bracket is absent f3959 and first visible f3960 in the dense witness; fresh f3959 missing it is not a detector defect. Collected f3960 reuses the preceding incomplete credit. Fresh f3961 groups the full credit; coalesced final track still lacks the bracket at f3961/3966. No forced-fresh counterfactual was run for f3960. | First review bracket-aware canonical selection for final text. Do not change reuse cadence globally; probe precise appearance/refresh criteria only if required by C. |
| R6 m11 f1079–1081 | **Canonical text selection in `merge_detections`.** Three consecutive fresh frames contain both complete moving blocks after grouping; at f1080 full-row x513–1305 (pink) and x677–1256 (blue) show separate layers. Merge keeps initial edge-clipped text, because completeness/consensus helpers skip multiline. Later layout/edge projection changes lifetimes, not the truncated text. f1146 reuse already contains both complete strings. | In C, require corroborated direct per-row complete reads under the same track membership, keeping moving path and partial entry visibility. Do not disable reuse to fix this case. |
| R7 m11 f0–3 | **Filtering before grouping.** At f0 pre-drop Paddle has numeric row with confidence .902 and bbox x531–926/y532–695; normalized row is still present, but disappears in canonical CJK filter. f4 title truly absent. | Permit only supported numeric continuation inside the detected title context before grouping, never all standalone non-CJK. |
| T1 m9 f4/42 | **Recognition, then shot split and evidence filter.** Both holes have fresh title polygons/readings. Scene boundary closes prior track in `merge_detections`, typo variant remains confined to one frame at each hole, then `filter_segments_by_evidence` removes both. Not a detector miss or stale reuse. | In D, only consider pixel-verified continuation of the same title through cut; do not change the global scene threshold or min-detection default. |
| T2 m9 f26/42 | **Recognition** at f26: left label's correct bbox exists but reading becomes another two-glyph token. **Tracking split then filtering** at f42: both proper names are fresh, remain tracks 42–50, then `filter_keyframe_artifacts` removes both. f51 real replacement is a separate event. | Keep each identity and motion if independently supported across the cut; avoid global short-label relaxation, and do not fill the f51 replacement. |
| W1 m7/m8/m9 | **Secondary-text policy / filtering survival**, not a proved text-removal bug. Verified surviving sign/rotating title in bounded outputs. At m9 f450 raw fresh rotated title candidate is read and retained alongside independent dialogue; axis-aligned height about 129px exceeds the small-title gate at 1080p. Exact watermark wording and full per-fragment m7/m8 recognition causes remain **UNKNOWN**. | E only on approval: role-aware reporting with independent layers; retain actual dialogue/title. No blanket discard of narrow/faded text. |
| W2 m10 f1320 and other sampled frames | **Policy / shot-scoped tracks.** Two meaningful disclaimer lines retained separately in bounded runs; repeated across scene windows. The original f2310 typo is outside the approved windows and **NOT TRACED**; no root-cause inference for that glyph. | Keep disclaimer; ask owner whether to deduplicate reporting rather than hide it. Leave E on HOLD. |

Serialization faithfully carried the bad text/intervals already present in
the upstream tracks in the traced cases; no serialization-first failure was
found. A detector-first failure is not demonstrated for the selected target
frames (R5 has a true reveal, R7/T2 have valid polygons). Watch coverage isn't
exhaustive: detector/recognizer origin of untraced seeds is unresolved.

## Verification and next gate

- Baseline `smoke.ps1`: 294 tests, PASS, 0 skipped, four CLI help checks.
- All **20/20** approved CLI windows returned 0 and `partial=false`.
  All **14/14** instrumented windows returned 0 and matched their ordinary
  window's JSON **byte-for-byte**. Six control windows were CLI only.
- Final diagnostic branch `smoke.ps1`: 298 tests, PASS, 0 skipped, four CLI help
  checks, with the same existing local Python used for baseline.
  Regression calculations cover diagnostic wiring and synthetic controls;
  these are not acceptance tests of a production fix. Video hashes unchanged;
  no full-clip rerun, model change, OCR canonical edit, CapCut install/render,
  translation, Film_Tool modification, deploy, PR or merge.
- Raw evidence is local under ignored `reports/`. Neither generated traces
  nor decoded images enter Git. Window results and source samples are bounded;
  no global accuracy, speed, or visual output claim.

**Smallest proposed Phase B:** authorize separate narrow guards for look-alike
independent layers: (1) L2 orientation membership veto, (2) L3/L4 prevent
component-only observations from extending unsupported multirow lifetime,
(3) L1 block reveal absorption across simultaneous independently anchored
names. Preserve legitimate multiline, visible reveals, real gaps and original
motion. Do not bundle text recovery, cut logic or secondary-text policy. Mark
ambiguous seed cases HOLD until witness/fixture review; any expanded probe
requires SA authorization. B–E remain on HOLD pending review and Owner GO.
