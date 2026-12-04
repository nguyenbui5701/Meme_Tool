# TASK-001 B3-O offline receipt

**HOLD: existing positive control regressed and full L4 excerpt still loses the note.**
No qualified implementation SHA or runtime candidate. Production source restored.

## Pinned inputs

- SA authorization: `10e7331798ce4972f8004eed051bda088a72e5ba`. Design/18 and the task spec match it byte-for-byte.
- Parent: `7ff46abfdd4b084089f606dc2f1b857f29ea0646`. Canonical blob `4fb3af34fbfc85b8386b365fc99f6cbcaab7e929`; row helper blob `08e9405161f3bc11931b6ac1c0759b71eb256ad3`. Both restored/preserved at delivery.
- Test-first diagnostic commit: `5cb8d2d12cec8c737d06c4d9d63f936d3052cf2a`. Unqualified attempt canonical blob hash: `bdc3f7f8882ed19d2f2548a64abcd2b8f05848a2` (local patch only). The red tests are archived rather than installed in the restored test tree.

| Archived input | SHA256 |
| --- | --- |
| m7 28–41s ordinary JSON | `303442d2127f9578026024952961ca4d314851b0285049361d490728803720d3` |
| m10 41–51s ordinary JSON | `6015eafc757e904a970fc970622556c8325f04eb5b4dc15f363281b40ac8afac` |
| L1 closure excerpt | `6b42cb97145cb4260a596d0b7e6f19412a8527966b4d04c3c1dd8ac604068298` |
| L4 closure excerpt | `b48eb11cc84bd37960ec79e608cd5bc3101a2c4286179f1857a5609e131459e0` |
| m7 trace | `832ef78b4ca698554f6ddb1500903a5551b8d7203169792921bf6d5063a644a0` |
| m10 trace | `02155d96ae63c63aea628cb331ae3bff4dd76eb209ce95fa473e42adb5453ac2` |

## Divergence and controls

- **L1:** Phase A stage244 retained both name tracks; stage265 consumed them. Current canonical reveal leaves the tracks intact on archive-only sparse input, so the original full behavior cannot be replayed exactly from that excerpt. The faithful executable counterexample supplies nine explicitly artificial samples (three per track including the seed at f984–986) alongside the archived geometry, native f1050 witnesses, and stage metadata. At f1050 it reproduces replacement of both tracks by one projected composite with lifetime [971,1196]. The attempt preserves both rows, their native samples and intervals, and independently serialized geometry and IDs. It leaves the short seed in the archive-only result where redundancy cannot be proven.
- **L4:** Phase A stage203 retained the note and watermark; stage227 grafted the note and stage238 extended that parent. Current B2R1 layout and the checked conflict resolver keep the note and watermark separate on retained stage227 inputs. The first reproduced divergence in the tested current chain is edge recovery: `ocr_037` consumes the independently supported interior note `ocr_018`, starts at f1256 instead of f1412, and other fragments subsequently extend it. The loose edge test accepts the tall parent's near-edge box even though the matched note itself is interior. This reconstruction uses archived observations only. Missing watched-frame or raw seed evidence remains unknown; reconstructed endpoints are not native observations.
- **Attempt failure:** The row-count guard blocks `ocr_037 ← ocr_018`, but the full excerpt still exhibits `ocr_053 ← ocr_018` in the same coalescer. That alternate seed has the same parsed row count and a projected span before it absorbs the note; its retained samples do not establish native edge continuity for the note. At f1320 the note is still replaced by a mixed projection. Separately, a real positive fixture has a native prefix ending at the right frame boundary followed by a valid moving two-line caption after dropout. The same guard rejected this valid join.
- Raw origins at f976 and f1412 remain **UNKNOWN**. The results are offline stage fixtures and serializer outputs, not a full-pipeline replay or media acceptance. The historical dual-child duplicate and unrelated tracks were not targeted.

## Verification and rollback

| Check | Result |
| --- | --- |
| Baseline B3 fixture | 7 tests, 6 assertion failures counting subtests; L1 and L4 reproduce as described |
| Attempt B3 fixture | 7/7, including minimized L4; full retained L4 excerpt still fails ownership |
| Attempt focused regression | 219/220; `test_edge_prefix_with_twelve_frame_dropout_joins_full_track` failed |
| Attempt smoke | 387/388, same failure; CLI help phase not reached |
| Restored baseline smoke | 381/381, four CLI helps, no skips |
| Existing synthetic OCR/translation/CapCut consumer test | Pass in focused run; real CapCut NOT RUN |

Private evidence bundle SHA256: `309745886a2bcdb7d4c5c36eeadff72fbfaabb185dd782d89a7dd2fdf04c7f71`. Includes a member SHA256 manifest, source diff, fixtures, logs, before/after stages, serialized outputs, and ownership ledger. No raw evidence in Git. No GPU, inference, source video decode, or new runtime timeline.

**For SA:** Require both archived consumption pairs and the existing genuine edge/dropout control in the next offline gate. Consider native edge contact on the fragment at the transition and compatible native motion/lineage, not row count, fuzzy text, or derived near-edge geometry alone. In the residual pair, the seed's complete raw lineage is not retained; do not turn that absence into a production verdict. Keep the L1 proof separate from the edge fix and do not target unrelated duplicate cleanup. Rollback is already complete; the diagnostic commit is not a production candidate. Runtime GO for m7/m10 remains on hold pending offline review.
