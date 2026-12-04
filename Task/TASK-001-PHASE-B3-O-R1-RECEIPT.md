# TASK-001 B3-O-R1 offline qualification

2026-12-05. **Offline PASS; SA review and any runtime authorization pending.**

## Pinned Revisions

- Exact restored implementation baseline: `7ff46abfdd4b084089f606dc2f1b857f29ea0646`, canonical blob `4fb3af34fbfc85b8386b365fc99f6cbcaab7e929`. Local predecessor `662cba861d6f8ac5909517bbc93ddf59380fb85a` differed only in SA documentation and the prior HOLD receipt. No failed production patch was carried forward.
- Authorization: `36e4fbb10d7e2279064022b0bba1a6f3f108a928`. Design/18, Design/19 and the task spec match exactly. Verified the previous private bundle and its member hashes and the L1/L4 closure and ordinary timeline hashes listed in the B3-O receipt.
- Red fixture commit: `5f8b1ca2a6eadb8741b5d9024506d693fff95af2`. L1-only source commit: `55a3e258ec1c9ac078172e2a5eff57d52d1f75b3`. The additional two-call adversarial test was also run against the red canonical blob before committing the edge correction.
- Implementation: `56d31bbb7d49bb323e251ac09be3d4e27205b997`; canonical blob `77e94926ca4bc9cbbd43e90a98defcd905b7552e`. Row helper blob unchanged: `08e9405161f3bc11931b6ac1c0759b71eb256ad3`. AST delta is limited to `coalesce_revealed_caption_fragments` and `coalesce_edge_clipped_motion_fragments`; no changes to existing tests, layout, validator, or consumers.

## Offline Results

- **L1:** Real archive-only replay is unchanged (three serialized segments, including the short seed). With nine explicitly artificial observations at f984–986, the baseline collapses the two independent names into one projected track; the correction preserves both native tracks at f1050 with geometry and lifetime [971,1196] unchanged. A seed can only be removed on complete, unique, same-shot and same-frame coverage with exact combined text. Unseeded reuse, missing observations, conflicting pairs, and native remainder do not authorize deletion. OCR observations from outside the overlap or the seed anchor are not deletion proof.
- **L4:** Both `ocr_037 <- ocr_018` and `ocr_053 <- ocr_018` fail on isolated baseline predicates and are blocked by the correction. On the full retained input the stage counts are 76 input, 76 layout, 72 conflict, 54 baseline edge vs. 72 corrected edge. Note `ocr_018` retains lifetime [1256,1424] and the f1320 native bbox [116,643,229,76]; the watermark `ocr_023` keeps [1266,1408] and its four keyframes. No mixed note is active at f1320. Serialized diff: 52 unchanged except ID, 2 shortened back to their own supported spans (`ocr_037`, `ocr_053)), and 18 preserved inputs formerly consumed without sufficient retained transition evidence. Historical stage238 already contains a contaminated parent; it is a distinct fixture, not proof of clean current behavior or retrospective repair.
- **Edge positive controls:** The existing 12-frame dropout still yields one canonical segment [0,20], 21 observations and the full multiline text. Left/right recovery, short tail, same-row movement, and legacy controls pass. The new two-call control verifies that a successful first projection cannot license absorption of a later-compared interior track.
- **Provenance limit:** Native transition tests use scoped pre-projection OCR/recovery samples and require compatible geometry/motion. Neither raw composite-seed origin f976/f1412 is known. Missing archive observations are not verified absence; blocked joins in reconstructed snapshots do not prove real footage behavior.

| Gate | Result |
| --- | --- |
| Restored canonical / B3-R1 test module | 17 tests, 18 expected red assertion failures counting subtests |
| Private archive harness, same assertions red/green | 2 failures of 3 on red; 3/3 on candidate |
| Isolated L1 and reveal controls | 20/20 |
| Focused including B1/B2 and synthetic OCR/translation/CapCut contract | 230/230 |
| Windows `./smoke.ps1` | 398/398, zero skips, four CLI helps |

## Resources And Delivery

Replay-only benchmark, 30 timed iterations and 10 traced-allocation iterations per stage, excluding fixture copying: L1 reveal 0.348 -> 0.345 ms median, peak traced allocation 10,074 -> 5,328 B; L4 edge 408.735 -> 67.525 ms, 70,328 -> 12,620 B. The sparse excerpt avoids repeated grafts; this is not an OCR throughput claim or a process RSS measurement.

Private evidence bundle SHA256: `746eed14ab471cae696e49bada5af37754a2c90bb6dca908c6ab0c72f393a6f9`. Member manifest covers red/green logs, both source deltas, stage inputs/outputs, native/derived projection ledger, serialized semantic ID map, and resource measurements. Raw data stays outside Git.

Risk: legitimate joins with sparse native transition evidence can remain split. A separate runtime GO should qualify m7 28–41s and m10 41–51s plus agreed positive controls. Verify full geometry, timing, keyframes and revision-specific translation IDs. Rollback is the pinned restored baseline, via a separate checkout or reviewed revert. No source video decode, inference, GPU, full replay, deploy, PR or merge.
