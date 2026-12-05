# TASK-001 B3-O-R4 recorded-input CPU receipt

2026-12-05. **HISTORICAL_PASS / CORRECTED_PREFLIGHT_HOLD.** Historical replay reproduced the rejection exactly. Corrected reconstruction stopped before merge, decoder creation, or validation. No candidate export or ordinary runtime acceptance.

## Pinned identities and qualification

- Authorization `e1d39914ddff9ee38568439f7086ed98edd4649c`; Design/24 and Task blobs match. Parent `5c7ab8c861e23a17022eb17ef47a5a330cffc705`.
- Historical source `b751d5cb63e35565fd80b1267f2aa933ee91f5e9`, canonical `a882910b8a029a1312712c97046b0120d39d818e`; R3 source `8e01eb2e3c715aa43f61248984ca623f3fb592a2`, canonical `88b029de72138a0d004075acdce6ef3bee1573c1`. Clean detached source contexts, helper `08e9405161f3bc11931b6ac1c0759b71eb256ad3` in both. No edits to either source, helper, consumers, historical diagnostics, or existing tests.
- Executed diagnostic commit `0d65f0dbe01322b90ffe18e7a85c39ef1c620551`, tree `4ba1191ccd3bed1e00bf892c03566ec46718af64`. Adapter blob `5a506fe583ddf9ee3453cbc79dcf95d9527b1577`, test blob `c8cc489879472c2e22013e099fc34816875b4c5e`. Adapter tests **6/6**, focused **257/257**, smoke **420/420**, no skips, four CLI helps.
- Original m7 SHA256 `30ecc167f07e0e9b7547e094b905de0947a27d4ec42cbbe32e2dc9d99036471e`; reference `303442d2127f9578026024952961ca4d314851b0285049361d490728803720d3`. Prior B3-R and R3 artifacts verified: **24/24** and **21/21** manifest members. Original 1920x1080/30fps/2785-frame media, seven recorded shot boundaries, original keyframes/smooth/adaptive/sample1/scale1.0/LUT/sequential options. Model imports blocked; actual downstream call graph checked; CPU decoder acceleration explicitly disabled.

## Historical and corrected gates

Historical reconstruction matched all **390** collector outputs, all native support/families/reuse lineage, complete merge, **13** retained stage snapshots and validator input. Every enabled downstream stage executed in canonical order. The unchanged validator rejected with two valid units at f1064. Historical family ownership ledger includes tokens 39, 46, 50 and 51; no owned-interval calls after rejection.

The single R3 attempt found collector differences at **1064, 1065, 1066, 1086, 1087**, not the three allowed by the R3 recorded-data expectation. It exited at the comparison guard before downstream execution. A separate localized check using the actual f1085 proposal and actual `fresh/reuse` reproduces the extra two differences: historical replacements preserve their component polygons on reuse; after regrouping into separate rows, the ordinary reuse-clone path strips those polygons. Both rows retain equal text, bbox, confidence, frame, shot and `reuse` provenance. The isolated result explains the observed boundary mismatch; it is not an integrated replay or permission to normalize it away. No retry or gate relaxation.

## Ownership and composite accounting

Historical token 46 has 20 exact native-support signatures (17 OCR, 3 reuse). At merge they all belong to draft `ocr_029`, seeded at f1043 with representative text that differs from the token's shorter OCR text. At f1063 the shorter right-column observation is x=1476; a simultaneous distinct left-column reading is x=1450. Merge preserves the exact observations but not a separate exact-text representative for the shorter reading. The first loss of all 20 signatures is **`suppress_duplicate_segments`**, not merge or template tracking. Running that exact pure function on the two saved input drafts reproduces the removal: `ocr_012` (150 detections) outranks `ocr_029` (65); the cross-column cover overlap is 0.430052 and text similarity 0.666667. The ledger establishes distinct adjacent OCR columns and a historical discard, not a fresh visual finding or proof of corrected physical text loss. No validator rewriting or aliasing.

The historical stage timeline and previously stored R3 ten-span/eight-inner-span accounting are included separately. The corrected f1050 pair and later composite [1202,1216] were **not** qualified in a full CPU chain. No corrected ownership/interval PASS, serializer, candidate SHA or translation mapping.

## Budget, artifacts and next review

One downstream pass used **390/780 source-frame slots**; the R3 preflight read **zero** pixels. Historical ledger records **498 physical API read calls for logical indices** (247 unique, min 952, max 1216), ten seeks and four CPU decoder opens. Reads: pixel reveal 2, stationary dropout 2, template tracking 494, first bridge 0. Internal keyframe/GOP decoder work is outside logical access accounting. Downstream wall time **11.300 s**; no reliable peak working-set value was recorded. Zero OCR calls and GPU execution.

Private bundle SHA256 `1cc81b3b659ac1b58aa3d3ef096a6ad35c60f20de23b0e12aff25b560ee58782`; **21/21** members verified. Contains exact invocation/qualification logs, complete historical stage/ownership ledger, R3 preflight failure, all signatures, historical isolated suppression and executable reuse-boundary evidence. No private artifacts committed.

For SA: first decide how the recorded replay should compare regrouped reuse polygon provenance and authorize a new bounded attempt if appropriate. Treat representative-text binding and destructive duplicate suppression as separate concerns. A later correction should require actual native owner/physical track evidence before discarding a protected independent column; do not loosen exact-text or interval validation. Rollback is an independent checkout of the pinned parent (same canonical source) or a reviewed diagnostic revert. No production correction, retry, additional windows, runtime authorization, deploy, PR or merge.
