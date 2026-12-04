# TASK-001 B2R2-C: bounded evidence closed; L3 membership HOLD

Authorization: 8d28d7176df191aba9bafc2351a78d13ec07fb1e. Reviewed shadow parent:
6781de75b2d38c6e66314da6ab86aa8fb074e035. Canonical B2R1 blob remains
eb560e59a252ff0c8435672f449ffca1aa74c785. Design/14 and Task were integrated
verbatim. No production grouping, OCR, serialization or schema changes.

## Integrity and capture

All five retained archive files were rehashed before capture. Original m8
matched its expected SHA256 before and after. One bounded CPU extraction per
inclusive window: f1544..1550, f1600..1606, f1047..1053. Exactly **21 target
frames** saved, no extra target frame, no window retry. Decoder keyframe
preroll is not a captured target frame. FFprobe and each FFmpeg showinfo log
agreed on 30 FPS and time base 1/15360; each output PTS equals frame * 512.
PNG frames retain 1440x1080 source coordinates. The manifest carries full
frame, crop bounds (local-to-source translation), PTS, scope, parent/crop
hashes, options and archived event locator when present. Frames without a
matching archived event have unknown canonical shot ID, not an inferred one.

The independently pinned capture manifest was audited against **74** PNGs:
21 full frames, 21 context crops, 28 archived-row crops and four archived
multiline block crops. The audit revalidated each hash, scope, expected
source frame/PTS, crop pixels and registered row reference. Eight additional
manually located visual-only control row crops have their own parent and
rect/hash records; they are not pre-block observations. Strict witness joins
require the live run/window/shot/frame/row reference and verified crop. Invalid
bounds, wrong/stale/duplicate references, and contradictory evidence cannot
promote a decision. Archive-only replay no longer promotes a hardcoded
contact-sheet label to verified absence in the shadow visibility ledger.

**OCR inference: 0 frames.** Existing pre-block rows cover f1546/47/48 and
f1605. The missing frames are readable in source-aligned CPU images. Another
reading would not reveal whether similarly fixed screen-space rows have
independent semantic ownership, and OCR on the control would not supply that
missing L3 distinction. There was no named comparison that justified a model
call. No GPU, OCR replay or candidate timeline.

## Findings

| Window | Directly visible / measurable | Qualification |
|---|---|---|
| f1544..1550 | Banner stays in place; red row absent in the reviewed region at f1544/45 and visible f1546..50. The preceding white outlined text is different. | Scoped f1545 absence verified from the referenced image; f1546 observed. f1549 is visual-only, not a fresh OCR observation. |
| f1600..1606 | Both upper rows persist while foreground/background changes under them. Rows appear fixed to screen space; no verified separate visual anchors. | Only f1605 has the scoped archived pre-block pair; continued visibility does not resolve ownership. |
| f1047..1053 | Two aligned rows share stroke/fill and a common center at f1047..50; both disappear at f1051 in the crop. | Legitimate multiline visual/output control. No matching pre-block archive for this window. Real matched staged reveal remains NOT VERIFIED; synthetic controls PASS. |

The upper box is (273,34,896,68) at f1546..48 and f1550. The lower row height is
78/87/100 px at onset, but its measured center stays near (756,200),
(760.5,198.5), (757.5,199). At f1605 it is (752,202.5). Onset deformation is
not verified differential translation. The 22 px height spread exceeds the
existing motion cue's 17 px size stability budget; thresholds were not changed.
Different styling and onset support an external visual interpretation, not
automatic semantic membership. f1546/47/48/1550/1605 remain **UNKNOWN**.
Neither verified absence nor contiguous presence is retroactively added to a
row track. Stop evidence collection here.

## Verification

218 focused tests and 353 smoke tests passed (342 prior + 11 adversarial),
no skips, and four CLI help checks passed. Added cases include stale refs after
eviction, cross-run/window/shot/frame/source collisions, forged manifest/crop,
out-of-bounds rows, duplicate/conflicting reviews, missing/partial evidence,
and identical stationary-layer versus staged-reveal observations. Existing
synthetic positive expectations are unchanged. Pinned archive grouping replay
is unchanged: f1546 4 -> 4 and f1548 4 -> 3, before and after shadow. The
serialized proof is byte-identical to B2R2-S, not an end-to-end timeline test.
No full clip, B3-E, CapCut, deployment, PR or merge.

## Representation-first alternative (proposal only)

Preserve row observations, geometry and source/reuse lineage before block
grouping. Keep membership as a separate, possibly unresolved relation. Let
each row retain its supported intervals; parent layout or translation grouping
must not start a hidden row early, erase an independent row, or fill a gap.
Design a non-destructive internal representation and qualify the export
mapping separately: stable IDs and existing JSON/CapCut compatibility, one
translation per legitimate multiline, unaffected same-text speakers, duplicate
control, motion/keyframes, and independent row visibility during staged reveals.
Require a separate SA/Owner decision before any integration or new runtime gate.
This is evidence closure, not L3 or B2 end-to-end acceptance.

## SHA256 and reproduction

Use capture module --source and the five archived inputs plus --out for the
fixed CPU command. Use --audit-capture, --capture-sha256, --reviews and a new
--out ledger to revalidate without video decode. The private capture manifest
contains exact FFmpeg argv; run the existing focused modules plus
test_ocr_task001_row_evidence_capture and ./smoke.ps1 with the existing Python.

| Input or private artifact | SHA256 |
|---|---|
| m8 source | 89eb25eb79ccf74b3b40316c98d68a5823f259e7c2569cb64cbbd9503157d38b |
| L3 trace | 2468178ac29a5d6c8b7129afd390b4583ad5b953f318966409fa7458ba696da4 |
| Boundary sheet | 2aa149fee7a90f86b22fa6adda830936b82bc5848ccb5904cc0bbe01ad0073f1 |
| Endpoint sheet | e1c6c6f85d680112715960653cf23456b29b6fc8d34208cd865649c1415b5d55 |
| Target timeline | 6793e58db3af4077b1139edd27ce5d174e1633e62502d64d39ffcd3acf214354 |
| Control timeline | 64cb3317fbae29146acbd09661d42038faa61295b048566f2a854e21603dff5d |
| capture/capture.json | c2b44fcf98416c4aeeb2b0bad95bacadb7fbd5b62db46881bc15c7dbd12fc5cc |
| qualified-ledger-final.json | 6cc15e9d370ade52c3fccab75b3b6a8722568d3bed7624eeccbf10396e1e085f |
| visual-review-ledger.json | 7a2e8c59abbc0af60155b7423b714b447895de8b546252f57e942fd42af98559 |
| scoped-reviews.json | 88cb098f9a69c47a6ea61a05280f969631186075e42a7a3bb1664a265129e53f |
| no-output-mutation.json | d0ff302e7bc82ca31a907e92c264ea55c88be691ccc120384450560ad5b95e53 |
| archive-proof.log | a53d99b70f00e320584d7aa177cead407eb9efd542a2cf84c7ef2b69cb3189d8 |
| audit-final.log | 9981504d479a5e7e87e72243e0e7bfda2f332615fe731bc4d2d1a4a42a88eca7 |
| capture.log | 9b66d06b7c7753e742d58138eaece0e7d8e10b1cdd36d7d8fefa6d2cc44008bf |
| focused.log | aaa7420e6e5edcc575cb106193263546c742e495af0f224c8dc61d4448193ed4 |
| smoke.log | 64f7225d50b3d7fe2f392aa7f16c9a2edfba5ff1ff280f0f4bd29d6dd7667aae |
