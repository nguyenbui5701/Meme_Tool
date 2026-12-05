# TASK-001 B3-O-R4-R1: Corrected-only CPU replay receipt

2026-12-05. Status: **OFFLINE_PREFLIGHT_PASS / CORRECTED_EXECUTION_COMPLETE / OWNERSHIP_HOLD**. Not runtime acceptance and not a production candidate.

## Exact inputs and preflight

- Owner authorization `226c4684d0e97d6fa7cc283e1e42677094e0c1aa`; implementation parent `4fec2dbd628d1ceaa09296f2fd2049b4f7374e5f`. Design/25 and TASK-001 match the approved blobs.
- Corrected canonical source `8e01eb2e3c715aa43f61248984ca623f3fb592a2`; canonical blob `88b029de72138a0d004075acdce6ef3bee1573c1`; row helper `08e9405161f3bc11931b6ac1c0759b71eb256ad3`. Both production blobs unchanged. Historical source `b751d5cb63e35565fd80b1267f2aa933ee91f5e9`, canonical blob `a882910b8a029a1312712c97046b0120d39d818e`, historical diagnostic execution `0d65f0dbe01322b90ffe18e7a85c39ef1c620551`.
- Executed diagnostic/test commit `6f2264a5d1a318204f50a2e3df9fb9a3f297da7e`; tree `1d8c1efe61a22ac058db829957c2d42b828d7561`; adapter `f23357189d2e8fa45927d020fc51ec58dfb5ae6b`; new test `ebcb8ceaaaa4152280d92b28204f9c2baddf3770`. This receipt does not change those blobs.
- SHA256 verified for m7, the historical reference, and all pinned archived inputs: R4 21/21 members, B3-R 24/24, R3 21/21. m10's corrected hash remains binding per Design/25; no m10 access or replay in this phase.
- Historical status and ledger came from the same pinned R4 archive. Reconciled original rejection at f1064, all 390 collector boundaries, 2,430 collector rows, full support/family/reuse evidence, final drafts, and all 13 retained checkpoints against the B3-R evidence. No historical execution or decoder session was started.

## Diagnostic red-green

The original guard stopped on real recorded outputs with changed frames `[1064,1065,1066,1086,1087]`. Strict preflight compares all 390 frame lists in original order; f1064-1066 exactly replace the original parent with the witnessed component rows, including their native polygons. At f1086-1087 exactly two rows per frame differ, only in polygon (nonempty to empty). Those rows trace to the same-shot f1085 raw parent and witnessed components, actual predecessor lineage, and recorded ordinary polygon-clearing reuse. Fresh f1085 and the other 384 frames are exact. The full field diff and all 17 regrouped proposals, including f1085, are retained privately. No comparison normalization or change to reconstruction/cloning was used.

Negative controls reject extra or missing differences, malformed order/count/fields, ambiguous component or predecessor provenance, and invalid historical status binding. Focused regression: 261/261. PowerShell smoke: 424/424 (420 existing tests unchanged plus four new), four CLI helps, no unexpected skips. The actual corrected support/families/reuse agree with retained comparable evidence. Actual corrected merge matched the R3 checkpoint before any pixel-stage work.

## One authorized execution

One corrected CPU pass on m7 `[840,1230)`, 390 recorded source slots. All four enabled pixel stages executed in canonical order, and the unchanged validator ran exactly once. Ledger: 58 stage call/return records, 4 CPU decoder opens, 9 seeks, 272 logical read calls, 247 distinct indices in `[952,1216]`. Per pixel stage: missing-prefix bridge 0, reveal 2, stationary-dropout bridge 2, template tracking 268. No out-of-window request, model/OCR inference, GPU work, historical replay, extra window or retry. Downstream elapsed 10.701 s; reliable peak working set not measured.

The diagnostic process recorded HOLD and exited normally; the validator rejected: `protected row has 0 valid units at frame 1063 (merged, missing, or duplicate row)`. Zero interval checks ran after this rejection. No actual serializer call, candidate JSON, or translation/CapCut revision map was produced.

## Corrected first loss and ownership

- Token 46 has 20 exact support signatures (17 fresh OCR, 3 reuse), all in internal draft `ocr_029` at merge and through `filter_segments_by_evidence`. All 20 disappear at `suppress_duplicate_segments`, where the adjacent `ocr_012` survives. An isolated call to the exact canonical function using the actual retained pair reproduces that removal without a decoder. This is corrected-path evidence, not inference from the historical failure.
- The pair has distinct simultaneous native boxes at f1043 and f1063. Geometry coverage 0.430052, text similarity 0.666667 and center distance 36.311 px satisfy the duplicate predicate's distance fallback (42.46 px); the larger detection count retains the other draft. Evidence establishes different native geometry, not external visual ground truth.
- Separately, the merge representative of `ocr_029` includes an extra Han character relative to token 46's observed short reading. Exact owner accounting therefore already differs from sample retention at merge. Do not treat that wording mismatch as the cause of the later physical removal. Remaining protected family `{39,46}`: token 39 has one valid unit on all 46 supported frames; token 46 has zero on all 20.

## Whole-window accounting and limits

Both independent names are present at f1050 and span `[971,1196]`, retaining 185 and 221 observations respectively and 144 simultaneous fresh witnesses. Ten composites existed immediately after reveal. Three spans `[984,986]`, `[1048,1048]`, `[1152,1164]` are gone by stationary label coalescing; six more `[976,977]`, `[996,1040]`, `[1072,1132]`, `[1144,1146]`, `[1176,1190]`, `[1220,1224]` disappear at duplicate suppression. The distinct later span `[1202,1216]` survives through final motion. The private ledger preserves their draft observations and removals. Disappearance alone does not prove redundancy or establish acceptable native remainder.

Private accounting compares all 390 reference frames to rejected internal drafts (text, visibility, geometry, motion, keyframes, multiplicity). It is not a serialized compatibility result or a public ID mapping. Interval acceptance and absence of unsupported losses/gaps/duplicates remain **NOT VERIFIED**.

## Evidence and next decision

Private bundle SHA256 `29f8c462fe7d480471b15c132827bfe4be1973087921b41790ea0ebf7fbc6090`; SHA256 manifest `f4241855384163da6cbbc50941932e18bc3708a8500aebbd645d4caaaebcf008`, 18/18 archive members verified. Retains red, focused/smoke, preflight and execution logs, complete comparison, raw ledgers, rejected drafts, isolated pair fixture, and accounting script/output. No private artifacts are committed.

For SA review only: protect independently supported simultaneous native tracks at the demonstrated destructive predicate, and separately specify how representative readings can retain identity-scoped native ownership. Do not disable deduplication, introduce global fuzzy aliases, or weaken validation. Rollback is diagnostic-only: use the exact parent with its old comparison behavior; no production rollback required. No further execution, C-E, deploy, PR, or merge is authorized.
