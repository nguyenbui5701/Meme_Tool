# TASK-001 B3-O-R5-R1: Explicit template observation lineage receipt

2026-12-05. **P1-B3-10 REQUALIFIED / INTEGRATED QUALITY HOLD**. No timeline written and no ordinary GPU acceptance.

## Exact source and tests

- Authorization `7031b8e55a185ed1342372b37d6eb883091e2a0e`; parent `bd26efcc4d663edbb8b41166f79ddb23a31deb67`. Approved Design/27 and Task match the authorization. Baseline canonical `cea2de41dd45662b1658ade7d1569d25fb2cadbd`, row helper `9041d4bebd49d4ef8bd25b376354f4a71aef8422`. Previous tests and historical diagnostics unchanged.
- Red test commit `4cb6fb5e2217b417cd8426bd9271d5c19187370a`; green and executed production `a5e9cdabb8b5ce168e1fe638b55121cd3afc9993`; executed adapter `174b6d6d7cb6c135b9881d48df7fd80b1076200d`, tree `1ec4b03ef1599d1b7f6ceb396ae378ac5b93ffe0`.
- Executed blob map: canonical `1c8120ba604a00d814f5978c622d3d9dab726d2d`, row helper `7d6dd65d1719aecd9c704c6fb98b50d4ac6c2860`, template tests `27b9dbfe9f30db2d686339a8b96e2c50af075067`, adapter `3f56d7fe25530fb2509b478a376eaa25bfa1e669`, adapter test `9dcae9e1f34029f8e64e46c9559a59a61325a65a`.
- R5 ZIP and 25/25 manifest entries checked, along with R4-R1/R4/R3/B3-R bindings and original m7/reference SHA256. Focused 225/225, smoke 442/442 (435 unchanged plus seven new), four CLI helps, no unexpected skips; archived L1/L4 3/3; synthetic translation/CapCut regressions passed.

## Red-green and sidecar contract

The controlled CPU fixture retains the complete sealed R5 support ledger and final drafts. Archive-scored match inputs drive the real selector and replacement: 68 observations, exactly 34 transformed signatures (31 OCR and three reuse), 29 confidence changes, with token 46 retaining only 17 exact final signatures. The old validator rejects at f1063. The new producer yields exactly the same observations and the validator accepts all 68 right-sign frames, including 20 protected ownership samples. No source pixels were decoded for this fixture.

The producer records the actual raw and selected objects at selection and commits immutable records only after the replacement succeeds. Registration checks unique frame samples and native support; reuse needs the recorded fresh origin and predecessor. Qualification checks the exact selected identity on the same draft/scope, rechecks original support and the existing geometry threshold, and applies all R5 run and competing-owner rules. The exact-text B2 path remains unchanged. Native proof does not attach to synthetic endpoints, tracker-only rows, unproven substitutions or stale/copied observations. No new fresh votes, altered text, or changes to output selection, counts, keyframes, cover or confidence.

## Single CPU execution

m7 `[840,1230)`, 390 recorded slots. Strict collector/support/reuse/options check passed. All 58 R5 stage checkpoints and the final draft snapshot matched exactly as JSON objects (including both signs' geometry, observations and keyframes). Actual validator passed both protected interval checks: token 39 **46/46**, token 46 **20/20**, and the right interval **68/68** with eight original tokens. The right sign has **34/34** committed producer bindings, including the three reuse frames, and 34 exact untransformed observations. Six drafts have accepted bindings, 108 total; the only reported rejection category was nine selections without an original raw observation. No binding was injected by the adapter.

Four CPU decoder opens, 10 seeks, 340 logical reads (missing-prefix bridge 0, reveal 2, stationary dropout 2, template 336), 247 distinct frames in `[952,1216]`. No out-of-window requests, new OCR/model/GPU calls, historical replay or retries. Measured downstream 11.698 s vs R5's 10.338 s; one run each, no speed conclusion. Reliable peak working set not measured.

## Independent quality gate: HOLD

Both names at f1050 preserve the exact 185/221 observation arrays and 144 simultaneous fresh witnesses. Whole-window accounting covers all 390 frames and all ten reveal composites, plus later bound changes. There is no output-level change from R5.

The later `[1202,1216]` span remains an unsupported consolidation. For example, f1210 has two standalone fresh OCR name rows in disjoint geometry; both independent drafts and the composite exist at merge. `coalesce_pixel_verified_reveals` first removes `ocr_073` from that frame and extends the composite; `coalesce_revealed_caption_fragments` then removes `ocr_072`. Final output has only the union draft `ocr_076` for both names. This is a separate loss of independent geometry, not template-lineage regression or new visual ground truth. In contrast, on `[1220,1224]` the composite disappears at duplicate suppression and both name drafts remain; f1221-1223 have direct paired fresh witnesses. This does not establish external visual ground truth at the two endpoint frames.

The independent-label gate fails despite validator PASS. No serializer or consumer revision mapping ran. Whole-window absence of unsupported gaps, duplicates and physical loss remains unqualified. No further production changes under this authorization. Recommend separate review of only the demonstrated later reveal consumption predicates and their native remainder; do not weaken the producer/validator contract. Rollback is the exact parent before any adoption.

Private ZIP SHA256 `0b4a2f00471db6db4cbbfbb16c716f0be91ef9f2302d17a1b8e0d644688cf069`; manifest `ac6786420867ebbd1bfbab8c84aab6c25d2988cd0b5c2d8775b5770e2998755e`; 18/18 verified. Contains exact raw/selected accepted records, rejection counts, stage/interval/whole-window/native remainder accounting and execution logs. No private evidence committed. No C-E, deploy, PR, merge or ordinary GPU test.
