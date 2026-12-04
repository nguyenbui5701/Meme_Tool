# TASK-001 B2R3: representation-first integration

Offline gates and three bounded candidate windows PASS. SA review and Owner
acceptance pending; not whole-video or real CapCut acceptance.

Authorization 016104bd889813246027533a30bfa221df0fbead; reviewed parent
906759b0c5ba0bea673915784627759caae13e18; immutable original baseline
ad593d9707af36c9116ae09ea833dc3559607377. Design/15 and the Task spec were
integrated verbatim. No changes to prior receipts or diagnostic harnesses.

- Test-first commit 2955a21d858c8c5f8b2aae259b408700663439fe; B2R1 canonical
  blob eb560e59a252ff0c8435672f449ffca1aa74c785, initial fixture blob
  be2362d9c50348874127bc30a8624b736c962729.
- Executed candidate 6faef574f67f7e56ae5fc696532b08e0cbc9bbbb; canonical
  blob 4fb3af34fbfc85b8386b365fc99f6cbcaab7e929. This receipt adds no code.

## G1-G6: Offline implementation and checks

The integration fixture runs the canonical CLI, mocking only media input and
the OCR model results; it uses archived L3 geometry with substitute text. The
red run on unmodified B2R1 had one failure and three passing controls. The
collector made five mock OCR calls at f0/3/8/10/16, using the real reuse
decision between calls. At f8 it saw A and B separately; at f10 the canonical
layout proposed A+B. Baseline serialized A [0..9], B [8..9], A+B [10..23].
B2R1 already prevented the retrospective lifetime expansion in this fixture;
the remaining failure was losing separate row geometry and continuity at f10.
The same assertions now pass: A [0..23], B [8..23], with the same OCR calls.

Canonical smooth collection keeps immutable post-line row observations and
unchanged layout proposals. Scoped, one-to-one text/geometry association
tracks established rows separately. Only the tracking view replaces a proposal
when corroborated unequal row support would consume an established row.
Collector recognition/ROI, refresh, scene detection and reuse decisions still
consume the original grouped view. Reuse carries exact precursor support
without adding fresh votes. This does not assign SAME or DISTINCT membership.

The additional gap fixture localized a genuine regraft: tracking and layout
reconstruction kept B [8..13] and [20..23], but the stationary-overlay
coalescer's existing same-text, coverage, center-shift and max-gap predicate
joined them into B [8..23]. A guard on that join rejects intervals without
row support only for protected rows. A final read-only invariant refuses
unsupported, absent, mixed or duplicate protected output; there is no JSON
repair. Legacy/noncanonical grouping, B1 and B2R1 guards remain in place.

12 new tests cover the target, coextensive layout, parent/dual-child/parent,
staged reveal, short dropout, real gap, shot reset, independent same-text
rows, ambiguous matches/reuse provenance, determinism and actual serialization.
Synthetic consumer proof exercises the existing OCR schema validator, exact-ID
and exact-source translation loader/parser, CapCut project builder/localizer
and draft validator. The lower entry starts at 266667 microseconds, retains
its position keyframes and has exactly one translation; an old combined
sourceText is rejected. Templates and synthetic media are temporary, not
existing CapCut projects. Focused: **285 passed**. Smoke: **365 passed** (353
prior + 12), no skips, four CLI help checks. An initial smoke failure exposed
a Phase A bookmark; the canonical collector statement was preserved so the
historical diagnostic test and harness did not need edits.

## G7: Bounded verification

The source and reference hashes were verified before the ordered candidate
probes. Same existing launcher, Python 3.10.5, Paddle GPU 2.6.1, PaddleOCR
2.9.1, CUDA 11.8 and GPU environment. Options: keyframes / smooth / adaptive,
sample 1, scale 1.0, LUT, sequential reads; unchanged recognition and ROI
defaults. No diagnostic replay on video, additional inference path, retries
or extra windows. The planned candidate windows total 27.2 seconds.

| Probe | Reference | Candidate result |
|---|---|---|
| m8 46..54.2s | Phase A | 18 -> 18; 16 exact except ID, no metadata differences or unrelated changes |
| m8 28..40s | Phase A | 30 -> 30; byte-identical, no loss of valid multiline, parallel dialogue, or true gap |
| m7 55..62s | Accepted B1 | 32 -> 32; byte-identical, including the two B1 rows at f1707/f1800 |

All three exited 0 with partial=false. The exact-ID map and complete residual
rows (all fields, including geometry, cover, timing, evidence and keyframes)
are in the private semantic diff for each window.

m8 target mapping: old ocr_001 + the upper part of old ocr_005 -> new
ocr_001 (banner [1380..1625]); lower part of old ocr_005 -> new ocr_016
(red row [1546..1625]). The retained trace supplies independent geometry
witnesses; at f1500/1545 the candidate has no red row, and at f1546/1605/1625
both rows have separate boxes. The red row has 75 fresh + 5 reuse observations,
no layout union, and the banner has 165 fresh + 81 reuse observations. The
lower static box is larger than the first onset reading (IoU .765 at f1546)
but independent; later witness IoU is .963/.951. All unrelated boxes, times,
evidence and keyframes agree. m8 is a cumulative comparison to Phase A, not a
claim of an independently measured B2R1-only delta. The control retains two
dialogue tracks at f900, multiline at f1047..1050, and the banner gap
f1141..1170 with presence at f1140/f1171.

## SHA256

| Artifact | SHA256 |
|---|---|
| m8 media | 89eb25eb79ccf74b3b40316c98d68a5823f259e7c2569cb64cbbd9503157d38b |
| m7 media | 30ecc167f07e0e9b7547e094b905de0947a27d4ec42cbbe32e2dc9d99036471e |
| m8 target reference | 6793e58db3af4077b1139edd27ce5d174e1633e62502d64d39ffcd3acf214354 |
| m8 target candidate | 33743c8c4cdfbe5986012ed22e90d454db6da05813a19bd3e14934b6c2038565 |
| m8 control reference and candidate | 64cb3317fbae29146acbd09661d42038faa61295b048566f2a854e21603dff5d |
| m7 B1 reference and candidate | 1c807a3ef36950ad7c24c5c775a50228cebf28fd4c9d642c10563ba97a9fa68a |
| m8 target semantic diff | 6c86db9ebe9bc6a52c5a6ecd8c79a261ac63644abd6a3ab9d0ef79a93647bcaf |
| m8 control semantic diff | a95a6b59266110c61b6beff0b2b45350a56a9cde5e224d464be475e7d354e389 |
| m7 control semantic diff | e88d74d38ca5631c42a1fa1ad53b6021d288b40f58fbb8d2578bcf7f41a799c7 |
| Red log | 8e6d9624eedde01ae179a468bd24852a90ac7f950ce7f69ddb44fe0fd9bcdaf1 |
| Red fixture | ea3bbe7d29483281362ce3bf92588510bc68f93b9def445a4bab538f1ed6b3d3 |
| Green fixture | 9490fd14ee507ba2a22161ab6cd1fc24e3338c008a2190fc2a725046ed400b67 |
| Synthetic row support ledger | e91e22bd3139085049150a5d2840107e1e9b0a811bd65a8319e9ab22499a79bc |
| Source diff | 4b4a231cb139679d1a332ce24004b7783db03c681949e3641e822117f98487aa |
| Synthetic CapCut proof | 25940a88715dc9b590e796ac3f05b4d0a941572ff90d3a86ba33484433235124 |
| Focused log | 798e04348e28106780c93ae510311877f5b1731fea9749eab33ebed8a0f0a841 |
| Smoke log | 6908f2d477d8a1dbd3596a0e8570d4ecf78e484a5c9596c71b964715df1ff4d3 |

The private package includes logs, exact commands/options, complete candidate
and reference JSON, witness summaries, and a file-level SHA256 manifest. The
GPU runs use ordinary CLI output, not a traced replay: real frame witnesses
come from the candidate export and retained archive; the detailed row ledger
is from the executable offline fixtures.

## Contract and limits

No public format or consumer source was modified. One ID still maps to one
translation and one continuous interval. For supported unequal lifetimes, use
new exact-source translations for split units; do not reuse an older file by
ID. The representation does not infer semantic independence. Proof is bounded
to the fixtures and the authorized windows, not whole-video or real CapCut
acceptance. An existing two-frame dual-child counterexample still produces
the identical baseline duplicate when the preexisting parent track spans
both children; the disjoint parent/dual-child/parent fixture remains green.
Unrelated legacy behavior was not expanded. Ambiguous row identity is
conservative, and an unsupported protected export fails closed.

Rollback reference is the accepted B2R2-C task checkout 906759b0c5ba0bea673915784627759caae13e18;
use an independent checkout or a reviewed normal revert of the B2R3 commits;
do not overwrite prior outputs or reset/force-push. No deployment, PR, merge
or B3-E. Await SA review and Owner acceptance.
