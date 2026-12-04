# TASK-001 Phase A: evidence closure submission

SA review/spec: `45b24fda9b8548e924701f187be8b24585dcfa93`.
Implementation reviewed: `b40d3df7609ff57e17fd8c2ab5077ec422c77112`.
Production baseline: `ad593d9707af36c9116ae09ea833dc3559607377`.
SA accepted execution; this receipt submits closure evidence for review.
B–E remain HOLD. No OCR, GPU, smoke or new fixture execution in this pass.

## F1: existing file verification

Directly compared both files' bytes and computed both hashes for each pair.
Each ordinary and traced file has the SHA-256 shown. Parsed JSON comparison
also passed all 14 pairs, independently of the byte check.

| Window | SHA-256, ordinary and traced | Bytes / parsed equal |
|---|---|---|
| m7-0-8 | `9093f15172b81d288d6a32880326aacf746857a10690e592fcb5c59ff62fa8fa` | yes / yes |
| m7-28-41 | `303442d2127f9578026024952961ca4d314851b0285049361d490728803720d3` | yes / yes |
| m7-55-62 | `eb5c21c56eac4cdc930aabf039e5b9caa993cb9df3f120f114a1d6cc7975ec33` | yes / yes |
| m7-82-92.834 | `dded2c11e1298bd8b363adab624d7660d9df6bb34f0e525bae5055b6116265fd` | yes / yes |
| m8-0-3 | `b9ec17960777bfe5f9c10ba51d74820167f01515a63d43446e685a59d1cbb2d7` | yes / yes |
| m8-46-54.2 | `6793e58db3af4077b1139edd27ce5d174e1633e62502d64d39ffcd3acf214354` | yes / yes |
| m9-0-4 | `484dd85bd788dd02cf1c28f1eeef7ae6ff2963e6987370c0f1e7afa94b394f0d` | yes / yes |
| m9-14-18 | `139a5fb44a4c9bc1900661408343fd9cbabd6a7285b66e4af02aac7865e4adef` | yes / yes |
| m10-20-26 | `98da042dc7704c748161f9a38cd62bd884df3eafe2cfcbce425d5731680eeba9` | yes / yes |
| m10-30-35 | `72fd5e68b9e7dc7fa12ceefe09f16ebfd433574e667a95e1466124702a66ec50` | yes / yes |
| m10-41-51 | `6015eafc757e904a970fc970622556c8325f04eb5b4dc15f363281b40ac8afac` | yes / yes |
| m10-130-134.534 | `479fb205e85cbf3206244bf0e1b8637f19ec93452ba5e4f8629ff1ba37c7d97f` | yes / yes |
| m11-0-2 | `2fb77e7030baa175c663c99f51804b2d1250f2d5dcff1863879d908ba93ec07f` | yes / yes |
| m11-32-39 | `e148293139ad6cde5e8d0430c7f925247d4ae644e3a8190e71a1e9fbb93e3e55` | yes / yes |

Recovered publication `smoke-final.log` dated 2026-12-03: `Ran 294 tests in 1.841s`,
`OK` (no skip count) and all four CLI help outputs. SHA-256
`e91e77e883d33835c3fecb67f89e26aac02db302bc63d04604aec9d471046087`.
The earlier publication unittest-only log also has 294 OK. The Phase A
pre-harness smoke exit 0 was observed in its command transcript. A full
Phase A pre-harness log, its exact count line and a standalone exit artifact
are **NOT VERIFIED** from retained local files. The retained Phase A smoke logs
are post-harness 298 tests; do not relabel them as baseline.

## F2: existing stage excerpts

Private excerpts `L1.json`–`L4.json`, `R6.json`, `T1-T2.json` carry the
original trace SHA-256 and each event's 1-based JSONL source line. Below,
numbers preceding stage names are those lines. Frame ranges are inclusive.
IDs before renumber are temporary; raw geometry here describes full-frame
scale-1 detector polygons, not moving track anchors.

- **L1 m7 f1050:** 118 raw polygons separate, with envelopes
  (613,837)–(787,899) and (848,831)–(1021,896); 132 grouping / 135 fresh
  collect retain both. 244 merge has separate tracks 015/016 [971–1196],
  plus composite seed 020 at [976–977] (1 OCR, 1 reuse). 265 reveal
  absorption replaces independent tracks at f1050 with composite 025
  (220 projections), final 010. **Confirmed:** downstream absorption.
  **NOT VERIFIED:** raw detector/recognizer/grouping origin of seed f976
  (no frame watch); its existence at merge does not implicate Paddle.
- **L2 m7 f1707:** 22 raw dialogue polygon (1253,243),(1712,256),(1709,352),
  (1250,340); sign (1522,391),(1598,391),(1598,537),(1522,537). After separate
  line evidence, 36 block stage joins them and 39 collects mixed fresh OCR.
  268 merge has mixed draft 027; final 014 [1707–1822]. f1800 freshly reads
  separate rows again. **Confirmed:** multiline grouping creates the fault
  at f1707. Early harness block `before` is empty because the adapter did not
  capture the `lines` parameter; inspect preceding line event, not emptiness
  as evidence. Exact accepting predicate and component provenance inside the
  generated union were not traced.
- **L3 m8:** 38/56/59 f1500 banner alone, envelope x272–1170/y32–103.
  122/136/163 f1546 banner plus independent red row; red quad
  (350,161),(1162,164),(1162,239),(350,236). 194/212/227 f1548 transitions
  from two raw rows to one block. 367 merge includes banner 017 [1426–1547]
  (53 OCR/69 reuse), red 036 [1546–1547] (2 OCR) and parent 037 [1548–1594]
  (25 OCR). 387 layout absorbs family into parent [1426–1625]
  (163 layout_union/37 OCR), final 005. **Confirmed:** wrong grouping at
  f1548 and then unsupported retrospective timing in layout. Existing red
  boundary grid is f1536–1547: no red f1545, visible f1546. Existing endpoint
  grid is f1426/1500/1545/1546/1605/1625. Red glyph loss is separate.
  Preserve the real banner gap f1141–1170.
- **L4 m10 f1320:** 105 raw gray row (56,402)–(274,460) and blue note
  (116,643)–(345,719) separate; 123/126 still keep note independent.
  203 merge has note 018 [1256–1424] (104 OCR/62 reuse), gray fragment 023
  [1266–1408], mixed seed 037 [1412–1412] (1 OCR). 227 layout grafts note into
  parent [1255–1424] (167 layout_union/1 OCR) leaving 023 independent.
  238 edge projection extends the mixed parent [1255–1428] to [1255–1496]
  with 68 projections; final 014/016. **Confirmed:** graft at target followed
  by edge extension. **NOT VERIFIED:** raw origin of f1412 seed (unwatched).
  Use existing frame-1320 witness; no B3 execution authorized.

L1/L2 source witnesses are the existing m7 sheet at f1050/1800. L3/L4 are the
existing m8 boundary/endpoints and m10 f1320 images. Do not infer dense
visibility for unreviewed frames. Serialization was downstream, not the
first fault in these excerpts.

## Preserve R6, T1/T2 for C/D

- **R6:** m11 raw/collect lines 298/315, 316/337, 338/355 show complete fresh
  rows at f1079–1081 for each separate moving block. Merge 477 retains clipped
  text on 028 [1046–1146] and 030 [1052–1146]; layout 497 and edge 508 change
  lifetimes without recovering text. f1146 reuse already has both complete
  strings. Keep full-entry/comment-grid witnesses; exact first fully visible
  frame for each whole block was not established by these excerpts.
- **T1/T2:** m9 raw/collect line pairs 78/99 f4, 386/403 f26, 580/597 f42.
  f26 left label has a box with a wrong raw reading. At f42 both labels have
  fresh correct readings. Merge 863 creates short tracks; 893 artifact filter
  removes names [42–50], 894 evidence filter removes title [4–4]/[42–42].
  Opening witness order: 0/4/26/42/50/51/99/100. f51 names genuinely change.

## F3: executable fixture designs (not executed)

The 298 tests check baseline and diagnostic plumbing, not a production fix.
Use artificial text and fresh dataclasses per test because canonical routines
mutate drafts. Unit fixtures need no video, model or subprocess.

- **B1/L2:** construct two `Detection` objects (five Han glyphs vs two,
  confidence .92/.99, same frame/shot) using f1707 quad offsets translated
  to a synthetic origin (subtract 1200,200). Derive bboxes from the ordered
  points. Call `belongs_to_multiline_block(lower, [upper], ...)` and
  `group_nearby_multiline_blocks([upper,lower], ...)` at canonical defaults.
  First establish that baseline joins the rows; if not, minimize from exact
  pre-block evidence. Candidate asserts two unchanged text/geometry rows,
  including early-return routes. The sign's top polygon edge is horizontal,
  so an edge-angle test alone does not resolve writing direction; aspect
  ratio alone is also not sufficient. Controls: compatible upright/rotated
  multiline, tight name-role, centered tail, top-boundary continuation, and
  indeterminate missing/degenerate polygons. Do not reject every unknown.
- **B2a/L3:** feed synthetic f1546 and f1548 rows with the traced relative
  polygons, width, height and spacing through canonical block grouping.
  Expect f1546 separate as a control; verify baseline f1548 mixed. Candidate
  should keep banner/note separate while retaining true multiline with
  comparable alignment. If the inputs cannot distinguish the two cases,
  stop for SA design; don't encode clip-specific text, coordinates or colors.
- **B2b/L3:** build `SegmentDraft` objects with explicit per-frame
  `BBoxObservation`: top A [10–15], bottom B [14–15], A+B parent [16–19],
  same shot and compatible boxes e.g. A=(100,30,250,36), B=(120,72,205,36),
  parent=(100,30,250,78). Use distinct non-bracketed strings. Run
  `coalesce_canonical_caption_layouts(..., preserve_membership=True)`.
  Establish baseline erroneously has B-bearing parent at f10; candidate must
  preserve A and have no B at f10–13 while retaining B from first direct
  support f14. Positive controls: parent/dual-child/parent alternation,
  moving row reveal, and independently supported simultaneous rows. Negative
  controls: real gap and missing child evidence. Reuse/projection alone isn't
  an independent row witness. If row identity isn't recoverable, HOLD rather
  than invent provenance or flatten motion.

B1 is separately authorized/reviewed before B2. Require fail-before/pass-after
when implemented; B2 compares with both B1 and the original baseline. No
candidate test has passed yet.

## F4: instrumentation and scope limits

Harness allowlist is stem/window, not a media SHA guard; original media hashes
were verified separately in Phase A. The source guard normalizes CRLF.
Sparse watches do not establish the earliest error outside captured frames.
No new runtime to fill missing evidence. Canonical source, diagnostic harness,
original Task spec and SA branch remain unchanged. No PR, deploy or merge.
