# TASK-001 Phase B2: HOLD at the B2a evidence gate

Authorization `52583892ec079384e460dea309ca3c03a922cb4c`; accepted B1
`15fb0ef12bb316f7d14482be6fa146e7e0bc811d`; immutable production baseline
`ad593d9707af36c9116ae09ea833dc3559607377`. Design/11 and the Task spec are
byte-identical to the authorized Git blobs. Canonical OCR remains B1 blob
`a96d59224b9430bd2bb4d890b9150449b33b4004`. No Phase A or B1 edits.

## B2a: repeatable baseline failure and counterexample

- Offline replay invoked the actual B1 grouping function with the archived
  four pre-block observations at each frame, 1440x1080, canonical mode and
  original grouping options (gap factor 1.35, overlap .18, max width .72).
  Every output field matched the archived trace: f1546 4 -> 4, f1548 4 -> 3.
  The two target rows separate at f1546; f1548 yields a mixed bbox
  (273,34,897,215). This locates the failure at block grouping, not recognition
  or serialization. The synthetic fixture preserves all non-text fields and
  CJK glyph counts. Its desired-separation assertion on B1 fails (exit 1).
- f1546 lower bbox y=161/h=78 and gap=59; f1548 y=149/h=100 and gap=47.
  With the same upper geometry, the lower row crosses the existing top-region
  boundary (151.2 px) and moves inside the allowed-gap envelope. These are
  reasons the predicate changes, not evidence of shared layer ownership.
- Executable counterexample: the same two lines (with identical text, quads,
  confidence, frame/shot, source and frame grouping options) could be rendered
  as separate overlays or as a single deliberately wrapped caption. The
  actual grouping function emits one multiline block for both constructions.
  This is a synthetic identifiability counterexample, not a claim that f1050
  has identical measured geometry. The archived control timeline has two
  dialogue tracks active at f900, a valid two-row caption active at f1050, and
  banner intervals ending at f1140 and resuming at f1171. These are retained
  output controls, not new pre-block captures or candidate checks.
- The source-frame onset witness and Phase A track history support independent
  rows for this particular clip. Neither that history nor appearance is
  available to the membership predicate. A blanket geometry veto could break
  a genuine staged reveal. No candidate rule or threshold change was made.

## B2b and proposed next gate

Retained L3 trace already shows the distinct lifetime error: mixed parent
[1548..1594], banner child [1426..1547], and late row [1546..1547] enter the
family; layout reconstruction emits [1426..1625] with 163 layout_union
observations and 37 OCR observations. The source witness has no late row at
f1545. This is retained trace evidence, not a newly executed B2b fixture.
B2b implementation, red-green gate and all three candidate GPU probes:
**NOT RUN**. No candidate JSON, candidate checksum or semantic ID diff exists.

Request SA approval either for a narrowed B2b task or for private evidence
passed into grouping: keep per-row source support/history before block merge
and a per-frame witness for joint row presence, including already-established
rows supported by reuse. Appearance can corroborate, not decide independently.
Separate layer membership from temporal co-visibility; earlier visibility of
one row alone proves neither unrelatedness nor a genuine reveal. Preserve
unresolved components rather than assert a common lifetime. No schema or
upstream change is authorized by this receipt.

## Verification and local artifact hashes (SHA256)

Python 3.10.5; installed Paddle GPU 2.6.1 / PaddleOCR 2.9.1; existing CUDA
11.8 path and RTX 3050 Ti 4096 MiB confirmed without model execution.
Focused KF6/7/8/9/reveal/B1/B2 and canonical tests: 175 passed. Smoke: 310
passed (307 previous plus 3 diagnostic witnesses), no skips, four CLI helps
passed. These passing tests document unchanged B1 behavior, not B2 success.

| Local artifact | SHA256 |
|---|---|
| m8 target A timeline | `6793e58db3af4077b1139edd27ce5d174e1633e62502d64d39ffcd3acf214354` |
| m8 control A timeline (rehashed retained file) | `64cb3317fbae29146acbd09661d42038faa61295b048566f2a854e21603dff5d` |
| m7 accepted B1 timeline | `1c807a3ef36950ad7c24c5c775a50228cebf28fd4c9d642c10563ba97a9fa68a` |
| m8 target A trace | `2468178ac29a5d6c8b7129afd390b4583ad5b953f318966409fa7458ba696da4` |
| m7 input | `30ecc167f07e0e9b7547e094b905de0947a27d4ec42cbbe32e2dc9d99036471e` |
| m8 input | `89eb25eb79ccf74b3b40316c98d68a5823f259e7c2569cb64cbbd9503157d38b` |
| exact-replay.log | `2ac440cadef4877478adedfd31d72cd7664465342aad93b5b0f6c59b6279942c` |
| red.log | `0d41a2dca88bb23a3cf925d8ab1824baeb545fc86117b45c4162c951004fdd2c` |
| focused.log | `39d0868409fbdf8c8a8c231d04d93174f8618931a1f493b26353597e8b86b1b2` |
| smoke.log | `e6f4550415d916af54e20cbe96556179a19f1aab193ac46b255cfd52b5c8e9ab` |

No Paddle inference, OCR re-run, Film_Tool, CapCut, deployment, PR, merge
or B3-E work. Raw trace, media, timelines and full logs remain local.
