# TASK-001 B3-O-R6-R1: Native composite recovery receipt

2026-12-05. **OFFLINE PASS / FIRST GPU WINDOW QUALITY HOLD / FOUR WINDOWS NOT RUN**. The candidate JSON is diagnostic evidence, not accepted output.

## Source and qualification

- Authorization `51d7235fc5a592da55834ab4a7223e29824d9f98`; exact parent `afa0aa498c81fdb95cb34e51e7f04dd3692d461f`. Approved Design/29 and Task match the authorization. Red `abc32701fc0f8e75a2d938d1b2e1c8f4bb00c6a2`; offline green and GPU execution `646d5903fd314d661371f555ecc2c2185913da5c`, tree `ddbcafc379059a9aa793de9a6519f674d44db1e6`.
- Candidate canonical `4986e2de62d18dee3cbdf5317ddc9a33f65874e6` (parent `61842800146116cf06a790db9345e73eb9f852b2`); immutable row helper `7d6dd65d1719aecd9c704c6fb98b50d4ac6c2860`; recovery test `ea17bea67bdc682b886cee0a5ce841ad86a521aa`; passive adapter `292ee6e2d45a3274981caec768113b0c45235bbc`; adapter test `2700fbaf542b2f0f760bf421c4e0e51e61c7238d`. Canonical AST changes only the collector and the new private recovery helper. No change to prior recovery, reveal, suppression, tracking, validator, consumers or previous tests/adapters.
- R6 ZIP `150a1ee7272fb523871af72066732665536428f311f970e0ed8a4b31620d2993` and manifest `24d3d481e936c7a1d881f114bdfc5742d89748fb178ad80435d3d6a54cdac9a8` verified 15/15. Prior R5-R1/R5/R4-R1/R4/R3/B3-R verified 18/25/18/21/21/24. Original media and references for all five windows matched including the corrected m10 hash from Design/23.
- Actual archived pre-commit frames f1204/08/12/16 have singleton parent and right recovery, with no native left child. f1213 was reuse. The private offline fixture uses the actual earlier fresh pairs and proposals with no new decode; controlled synthetic results exercise one ROI call and atomic parent replacement on all four fresh seeds, not evidence of genuine current visibility.
- Focused **235/235**, smoke **453/453** (446 unchanged + seven new), four CLI helps, no unexpected skips, archived L1/L4 **3/3**, and synthetic translation/CapCut tests. Preflight all five gates: Python 3.10.5, Paddle GPU 2.6.1, PaddleOCR 2.9.1, CUDA 11.8, RTX 3050 Ti GPU 0, existing PP-OCRv4 det/rec and mobile v2 classifier files hashed. Runtime predictor creation independently confirmed all three bound to GPU 0 and the preflight cache directories.

## Window 1 actual result

m7 `[840,1230)`: all 390 collector input/output frames captured, 322 ordinary fresh frames and 68 reuse. **624 ordinary model calls + 31 targeted ROI calls** (including ordinary recovery under the ordinary count); every targeted call was on a distinct fresh frame. None accepted. Decoder: collector 390 reads/1 seek; reveal frame helper 2 reads/2 seeks; template 336 reads/6 seeks. Runtime **231.94 s** as measured by adapter; no trustworthy per-process peak VRAM available on this Windows run. Recorder reported no capture error.

The new ROI returned exactly the expected left name in all four target calls, with confidences **0.995736, 0.997243, 0.996988, 0.997027** respectively. Each was rejected by the uncovered-stroke gate before any mutation. The captured images show the rejected edge components tracing the scene background between the two names (rock/snow contours), not a third visible name. The ledger contains original parent and sibling, ROI bounds, returned quads, results and confidence; the private contact sheet marks the actual rejected edge components. f1213 reused the uncorrected f1212 output, as expected after rejection. Do not treat the strong recognizer result alone as proof of arbitrary ROI acceptance.

Both separate drafts survive the R6 reveal checks and canonical layout at f1210. The first retained stage that removes both independent outputs is `resolve_temporal_segment_conflicts`: its input has `ocr_072/073/076`, its return only `ocr_076`. The ordinary final output still has a single composite at f1204/f1210/f1216. Separate names at f1050 and the fading f1220-1224 control remain. The observed first conflict-stage removal is a separate finding from ROI rejection; the scope did not permit modifying conflict resolution.

Unchanged validator PASS: one actual protected family, two intervals (46/46 and 68/68); the right interval contains eight native tokens including 20 protected samples and 34 template producer bindings. Both sign tracks remain. The ordinary serializer exits 0, `partial=false`, 37 distinct IDs, schema parser passes. Private JSON SHA256 `bb733d9794a8bf29e91a34a3be556ff24dc2d013b8d30861eb75361af103a2e5`. All 390 frames are included in the reference comparison (29 exact diagnostic correspondences); no revision-specific translation or CapCut handoff is authorized on this failed output.

## Window disposition and delivery

1. m7 L1: **HOLD**, missing independent native left support at seed frames and mixed final layer.
2. m10 L4: **NOT RUN**, preflight only.
3. m7 B1: **NOT RUN**, preflight only.
4. m8 B2: **NOT RUN**, preflight only.
5. m11 moving captions: **NOT RUN**, preflight only.

No retry, separate GPU probe, extra source window, historical or frozen CPU replay, or source edits after execution. Recommend separate review of how to distinguish glyph strokes from background edges in the uncovered gap, using these saved witnesses without treating general background edges as text. The surviving-composite conflict route is separately reviewable; do not weaken the validator or force deletion. Rollback is the exact parent; nothing deployed, no PR or merge.

Private bundle SHA256 `a63ef4650d41fd1e51acf17f8763dd32883b587effcafecbc2be03416e73757e`; manifest `3c5ad71d377df750f0df052d0a3c9775aa1f8cca32e18d45767457bda4125533`; 55/55 recomputed. Contains the exact source/run references, preflight, recovery and interval ledgers, candidate and semantic diff, in-window witness PNGs, tests, and logs. No private artifacts committed.
