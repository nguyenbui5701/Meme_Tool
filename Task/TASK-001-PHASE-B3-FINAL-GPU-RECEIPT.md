# TASK-001 B3 final GPU qualification receipt

2026-12-06. **WINDOW 1 QUALITY HOLD / FOUR LATER WINDOWS NOT RUN**. The new material duplicate at the fading-name control is outside the approved known-limitation exception. No production correction, retry or further research.

## Exact frozen source and checks

- Authorization `6e08e19b31b7f6c1484bc6d670f85951858f49e2`; parent `a8a9a7d919ebd3c231abdd03ed3ef18b467eae8b`. Exact approved Task integrated. Executed clean HEAD `3b8b483e02566373acecd5a09ac6bd0c17e0544c`, tree `44db34b2f91a710af615346a7a8896fe632d147d`. This receipt has no source delta.
- Canonical `fd206dff48322d26e7303b3186fc2d6f235d0d32`, row helper `7d6dd65d1719aecd9c704c6fb98b50d4ac6c2860`, R6-R2 conflict test `039865a78fd9a7ab1e15d736134a7b71508afb0f`, R6-R3 control test `d0792081d87a5e18d4efe3ed2a35a550d33d5da0`, existing adapter `292ee6e2d45a3274981caec768113b0c45235bbc`. No adapter added/changed. Tools match tested source `41ddca4552567bae9f85c1b47188bedbcb50f1fd`; prior focused 239/239, smoke 457/457 and four CLI helps verified from exact-source logs (not rerun). Prior archive/synthetic tests unchanged.
- R6-R3 ZIP `8f29efe649ea1292826f125daf607e4c1d2b12e3d873160cf9d4fa5323adcea9`, manifest `793ec3064cce40f72a9ffab29f2295feacd287844c07981ecca595c868a053ed`, 79/79 reverified. Original media/reference hashes checked for all five gates, using corrected m10 pin. Preflight matched Windows Python 3.10.5, Paddle GPU 2.6.1/PaddleOCR 2.9.1, CUDA 11.8 and the prior inference cache hashes. Actual det/rec/cls predictors used GPU 0; no separate GPU probe.

## Window 1: m7 [840,1230), 28-41 s

One frozen ordinary execution with original keyframes/smooth/adaptive sample1 scale1.0 LUT sequential settings. **390/390** collector slots, 322 fresh + 68 reused, **624 ordinary model calls + 31 targeted ROI calls**, one maximum per actual fresh frame. Collector 390 reads/1 seek, reveal 2 reads/2 seeks, template 336 reads/6 seeks. Visual accounting reuses the captured PNGs; no additional source video reads for visuals or background research. Measured runtime 247.949 s; trustworthy per-process peak VRAM not available. Recorder reported zero errors.

Unchanged validator PASS, one protected family with full 46- and 68-frame intervals. The right interval retains eight source tokens including 20 protected samples and 34 template producer bindings. Both independent sign tracks remain. Ordinary serializer exit 0, `partial=false`, 37 unique segments, one keyframed. Private candidate SHA256 `83b74ddacb54b399367860fe4d0475c81e7f8bc5a88d4b889a60b1bd15f6bfa8`. Exact synthetic source-text/ID parse and in-memory CapCut construction verify 37/37 one-to-one IDs. This is a compatibility result, not authorization to translate, render, or install the rejected timeline.

All 31 historical ROI records and every fresh/reuse frame input/output are exactly equal to retained R6-R1. The known background-admission veto still rejects the exact left reading at f1204/08/12/16; f1213 reuses f1212. The decoder evidence and exact causal stage records separate that unchanged limitation from downstream progress. At f1050 the two names remain independent. At f1210, both survive R6 reveals, layout and R6-R2 conflict with original 10/15 observations and native spans. Final output preserves two separate covers throughout f1202-1216; the old f1202-1216 composite does not survive. The left name at f1216 has visible source support in the PNG but not a newly recovered independent native row. No claim of closed background admission.

## Mandatory quality failure: fading control

At **f1220-1224** the raw images show two fading names. Frozen final output has **three** simultaneous layers rather than the prior two. Names `ocr_032` (right, cover x840/y820/w191/h84) and `ocr_033` (left, x606/y828/w191/h81) are both active f1202-1229. The extra static `ocr_037` concatenates them and covers **x596/y816/w440/h98** on f1220-1224, overlapping both independent covers. The prior output suppressed the fading composite and showed only the pair. The old admission failure at f1220/1224 explains the raw seed's existence, not why this revision newly exports it on top of the two names.

Internal draft `ocr_084` is present in both ledgers from merge through the last captured edge return. Between that return and finalization, the frozen run joins the adjacent name drafts and retains `ocr_084`; in the prior run the fade seed disappears. The stored stage granularity does not independently identify the exact inner retention predicate. No new replay was performed. Five-frame additional covering layer visible in the evaluated-cover witness, not merely a changed ID. It is a new duplicate under the explicit acceptance exclusion, so no `PASS_WITH_KNOWN_LIMITATION`. Whole-window 390-frame geometry/text/lifetime/multiplicity and keyframe diffs retained (34/37 exact rows vs R6-R1, 27 exact vs Phase A); the only row differences vs R6-R1 are the names and old/new composites described above.

## Disposition

1. m7 L1: **HOLD**; validator and serializer pass, fading control fails.
2. m10 L4: **NOT RUN**, preflight only.
3. m7 B1: **NOT RUN**, preflight only; byte equality not claimed.
4. m8 B2: **NOT RUN**, preflight only; byte equality not claimed.
5. m11 motion: **NOT RUN**, preflight only.

390 of 1,356 ordinary frame slots consumed. No retry, CPU downstream replay, production changes, rerender, external consumer handoff, Phase C-E, deploy, PR or merge. Retain the frozen implementation; only the exact approved Task and receipt are new. Await SA quality disposition; no automatic correction.

Private ZIP SHA256 `f85a73c6f88420991d94fe40dd8d8c5dec4e5a71c7170ff589ae3ad2f9fb1cb3`; manifest `f17119cd314d316b0bef832eefcbfab04fecc0ab7d8673f4ff3511aa97ed56f9`, **46/46** verified. Includes preflight, command/runtime logs, native/model/interval ledgers, actual output, full-window diffs, synthetic consumer identity proof and visual witnesses. No private artifacts committed.
