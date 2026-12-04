# TASK-001 B2R2-S: shadow qualified; L3 membership HOLD

Authorization `d1bd3214425761dff3d31131173f81cc3c90afd8`; implementation parent
`e1a952491702f34169a84ac054d93607b9b7f521`. Design/13 and Task match the approved
blobs verbatim. Exact canonical B2R1 blob remains
`eb560e59a252ff0c8435672f449ffca1aa74c785`. Expectations committed before the
shadow implementation in `78f8dfe260a0771ab4f2d572594b5f99a7e7f13c`;
test blob `357c34bb5a117886d6ec2185802564cf27701694` is unchanged.

## Shadow qualification

- Immutable pre-block observations and decisions retain source/lineage refs,
  frame/shot, coordinate space and optional transform, geometry, recognition
  provenance and ambiguity. Matching requires compatible text and geometry,
  optionally using recent measured motion, and a unique one-to-one claim.
  Skipped/partial frames create no row observations; an OCR miss is not
  verified absence. Reuse needs contiguous explicit lineage and cannot seed a
  row or vote. Derived rows and ambiguous matches do not become fresh evidence.
- SAME requires a verified common-layout witness tied to co-observed entries
  plus shared fresh evidence. DISTINCT requires a verified separate-anchor
  witness plus consistent relative motion on three consecutive fresh shared
  frames with stable row sizes. Inconclusive or conflicting cues yield UNKNOWN.
  Witnesses are external reviewed visual evidence, not OCR grouping labels.
  Onset, color and coordinates alone cannot decide. Stationary independent
  layers may remain UNKNOWN. Neither positive state extrapolates visibility.
- Synthetic controls: independent moving rows with distinct anchors ->
  DISTINCT_SUPPORTED; staged reveal with verified layout -> SAME_SUPPORTED,
  without backfilling the late row. Independent and wrapped worlds with
  identical observations -> identical UNKNOWN decisions. Tests also cover
  same-text speakers, gaps/reacquisition, shot/window isolation, unordered rows,
  reuse and derived strings, invalid geometry, collisions and bounded capacity.

## Archived L3 and output invariance

The pinned half-open m8 window [1380,1626) has 13 complete pre-block detector
snapshots and 233 unwatched frames. The 52 archived rows are all fresh-tagged:
32 seeds, 20 associations. A complete detector list is not exhaustive image
evidence. Boundary contact sheet verifies the late red row absent in the
witnessed region at f1545 and present at f1546; endpoint crops retain f1500
absence and presence at f1605/f1625. These are visual witnesses, not synthetic
OCR observations. f900/f1050 and the f1141..1170 banner gap were checked at
retained timeline output only; pre-block qualification for them is NOT VERIFIED.

| Frame | Pre-block input -> canonical grouped output | Shadow membership |
|---|---|---|
| f1546 (trace line 136) | 4 -> 4 | UNKNOWN: one shared fresh frame |
| f1547 (trace line 178) | 4 -> 4 (archived) | UNKNOWN: no membership corroboration |
| f1548 (trace line 212) | 4 -> 3 | UNKNOWN: no membership corroboration |

At f1546 and f1548 the exact grouping function, options and archived arrays were
replayed before and after shadow. Both results match archived output field by
field and as canonicalized UTF-8 JSON bytes; pre-block input bytes stay
unchanged. Reverse input order produced identical shadow records on all 13
frames. This is a per-frame proof, not a new timeline comparison. No candidate
timeline was emitted and no production hook was added.

## Proposed Integration Contract

Only under future authorization: consume an immutable source-coordinate row
snapshot after line grouping and before multiline grouping, keyed by window,
shot, frame and source-event locator. Send decisions separately via a read-only
side channel. Reset association at shot/window boundaries. On reuse, carry an
explicit predecessor reference for each established row only if row-level
continuity is known; a reused union bbox is not row-level proof. Record
unobserved runs, preserve unknown behavior and existing B1/B2R1 output until a
policy is reviewed. Overflow or invalid evidence must fail closed without
changing grouping. No public schema or JSON contract change is proposed.

L3 still lacks synchronized independent anchors with stable per-row trajectories
or an independently reviewed common layout binding both rows. The sparse
geometry, visible onset and color contrast fit more than one ownership story.
Request the smallest targeted capture for a later gate: source-aligned, full
pre-block row sets and provenance across the f1544..1550 transition, with
registered surrounding-context crops anchored to both rows; include a later
frame/run with measurable independent persistence or motion if the transition
does not show one, and matched true-multiline and staged-reveal controls.
Collect only if separately authorized. Even dense observations may remain
ambiguous. B2 end-to-end and B3-E remain HOLD.

## Tests And Resource Bound

Focused KF6/7/8/9/reveal/B1/B2/B2R1/shadow/canonical: 207 passed, including the
17 new tests. `./smoke.ps1`: 342 passed (325 prior + 17), no skips, four CLI
help checks passed. Archived replay exit 0. No OCR, model/GPU execution or
source-video open/decode. Existing smoke includes its own temporary synthetic
three-frame fixture. No production behavior changes, deployment, PR or merge.

Python 3.10.5, synthetic streams with four rows/frame, eight-frame history.
400 and 4,000 frames retained eight frames/32 row records each; untraced wall
time 0.121 s / 1.239 s. Separate `tracemalloc` peaks: 50,122 / 24,234 bytes.
This is Python allocation peak, not RSS, benchmarked without collecting a
ledger. The replay adapter collects the bounded archive for reporting; that
artifact storage and input payload size are not included in the history bound.
Timing is not a production performance claim.

## Reproduction And Private Artifacts

Run `python -B -X utf8 -m unittest -v test_ocr_task001_row_evidence` from the
tool directory and `./smoke.ps1 -Python <existing-environment-python>` from
repo root. Use `diagnostics/task001_row_evidence_replay.py --trace <trace>
--boundary <contact-sheet> --endpoints <endpoint-sheet> --target <target-json>
--control <control-json> --out <new-directory>` from the tool directory. The
adapter verifies all five pinned archive hashes before replaying.

| Local artifact | SHA256 |
|---|---|
| L3 trace | `2468178ac29a5d6c8b7129afd390b4583ad5b953f318966409fa7458ba696da4` |
| Boundary contact sheet | `2aa149fee7a90f86b22fa6adda830936b82bc5848ccb5904cc0bbe01ad0073f1` |
| Endpoint contact sheet | `e1c6c6f85d680112715960653cf23456b29b6fc8d34208cd865649c1415b5d55` |
| Target timeline | `6793e58db3af4077b1139edd27ce5d174e1633e62502d64d39ffcd3acf214354` |
| Control timeline | `64cb3317fbae29146acbd09661d42038faa61295b048566f2a854e21603dff5d` |
| row-ledger.json | `bc2b2a74802548065cce2650b4b7b401332a8cb1c26838b5e1e1586c61a0846d` |
| membership-ledger.json | `ed8317fd82f26deb4e4e8cf7912770adb673c1c0e028e7e22d8985b2ff69b378` |
| coverage.json | `d63b173b834ba0c999f20760241296d1cbcce46dcebeeadc4a21dc03add7c8c7` |
| no-output-mutation.json | `d0ff302e7bc82ca31a907e92c264ea55c88be691ccc120384450560ad5b95e53` |
| benchmark.json | `6d010b92e8cad3017841002a47bc8e50e402fbc0ccf69dac18624534604cd771` |
| input-hashes.json | `87709d5b7a875a6dadffa0af7ed036f97cf8c05298b38771d34e1844dae525d0` |
| replay-final.log | `0e5838d8a78ce5c3e4a7ac900fca1763e7dd59b028ce7546855f601fdb1d1629` |
| extra-check.log | `f2610049106e3a16c286da9202ba2e812d25ec176c7f8032258a6d0793a72717` |
| focused.log | `3a928a0244a35a778a8e1377b9c76a259ce59dc973b3542eb1058e1623d27c6c` |
| smoke.log | `cf274961b881c6de3c68eccad77dd8f00a6a3ba676a721ebe846b03cd94a491f` |

Raw/private evidence is excluded from Git. B2R2-S is a shadow qualification,
not real L3 membership validation or a B2 candidate release.
