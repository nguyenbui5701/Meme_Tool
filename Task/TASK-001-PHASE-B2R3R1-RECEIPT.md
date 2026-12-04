# TASK-001 B2R3-R1: offline export ownership correction

Authorization aa4e48590cd07628eac76eef7940c8664dc64a38; exact implementation
parent 3c8e700929eb38404e1508aa8ca189f4572cd4f0. Design/16 and Task docs were
integrated verbatim. Canonical blob remains 4fb3af34fbfc85b8386b365fc99f6cbcaab7e929.
Reviewed helper blob 6e1f61f3c8f7a02ceee27c25155b3f879987e312, corrected helper blob
08e9405161f3bc11931b6ac1c0759b71eb256ad3. AST scope check shows only validate
and the new private interval checker differ. Collector, association, reuse,
stationary join, tracking, schema and consumers are unchanged.

## Red to green

Test-first commit e371b06b685196eb3bbe379dc8bf6fcc285cd0e6 kept the reviewed
helper. The acceptance test blob e3e0ae4462fb46c323e11808dfa0dcedcefd7763 is
identical before and after the guard fix. Eleven tests ran on the baseline:
four expected failures (the two SA false passes, a single incorporated read
after a shot cut, and a same-shot identity reset); seven controls passed.
All eleven passed with the correction.

| Counterexample, using actual fresh and validate | Reviewed | Corrected |
|---|---|---|
| P1-B2R3-01: two protected same-text rows at f2; one union export [0..2] | Accepted | Rejected: simultaneous distinct owners at f2 |
| P1-B2R3-02: X export [0..3]; only new shot token observes X at f3 | Accepted | Rejected: no scoped visibility support at f3 |
| Same-shot new token with matching text and compatible aggregate cover | Accepted | Rejected: unproven handoff |
| Valid same-text speakers, separate boxes and intervals | Accepted | Accepted |
| Real native static coalescer output with corroborated observations on both sides of the cut | Accepted | Accepted |

Compatibility still starts with the existing text/geometry gate. Ambiguous
or missing matches fail; there is no nearest-export fallback. Then each
export/frame has at most one protected owner. Each owned interval uses scoped
samples for that identity, not a global text/frame lookup. Sparse support
extends only over the existing sample interval. A change of token must be an
adjacent static cross-shot continuation: exact, unique original observations
retained in the export, a closed predecessor and new shot seed, and at least
two independent fresh witnesses per leg. Boundary reuse may corroborate the
old side but does not count as a fresh witness. Stale, derived, ambiguous,
or absent evidence cannot supply a handoff. Valid split intervals do not
borrow support from another token. Validation does not rewrite the drafts.

Focused: **296 passed**. Smoke: **376 passed** (365 existing + 11), no skips,
four CLI help checks. Existing mocked canonical and synthetic CapCut consumer
checks passed. There was no GPU/model inference, OCR replay, source video
decode, new probe, deployment, PR or merge. Smoke's existing temporary
synthetic inpaint fixture is not source media.

## Resource impact

The validator indexes existing evidence only and adds no producer work.
Index space is linear in the owned-frame bindings and relevant native
samples. The owned-interval scan is linear in exported frames; candidate
matching also scans the relevant same-text export bucket, as before.
Synthetic-only CPython 3.10.5 microbenchmark, two exports, minimum of three
untraced calls and separate tracemalloc allocation peaks (not process RSS):

| Frames / support records | Reviewed time / peak | Corrected time / peak |
|---|---|---|
| 500 / 998 | 0.0085 s / 118,664 B | 0.0091 s / 247,410 B |
| 5,000 / 9,998 | 0.1213 s / 1,120,696 B | 0.1492 s / 2,547,914 B |

No full-workflow performance claim. A missing or rewritten original
observation can cause a conservative rejection across shots; the validator
does not invent producer provenance or decide semantic membership.

## Private evidence hashes (SHA256)

| Artifact | SHA256 |
|---|---|
| red.log | 7aa5f8584c2fb036210b6187755d2dbcb208e958b2ac335948fc60df61818f47 |
| green.log | 766c30de5a124bf27c1b534259147eb49f41528286736185cf3103b0f5720062 |
| focused.log | 5dd08362adf9b310a3dbe76eafb42dfa3ea0792d4b658f36c8a328a1711cc9ef |
| smoke.log | 42f77a64ee30aab797caa88e07e64b17baf8ee2e30cf03c10567956e515150b1 |
| counterexample-results.json | 69ff60892999237a7803c6003d78fc850b72bbb0fbf02012808f40379063a2b6 |
| validation-source.diff | f084b9f9bf6d8f133d3d77ba75a86862cbbe41a8adc182187a698fa478940687 |
| scope-proof.json | 6a09654425f1ba10c2a4fc068f6ff64d99bd69e6a3269a4be11e6c848ec96b6b |
| resources.json | e7737f9a82a46f9d76535d12bf9e122a9e4e748fd7b35c53a359dce245f5faa2 |
| evidence.log | 08bb898137fe21030bc6185b83d1329c0ee83c6f069975dadcbc3817adf04ff5 |
| measure_ownership.py | e74cb364d0194a4cc9c4f268dbd1a24fa6ffe760bd7f83522539784a8b8ad37b |

Offline PASS only. The bounded runtime record remains attached to the prior
executed B2R3 hash. Its real support ledger was not retained. There is no
runtime PASS for the corrected HEAD, and no B2 closure or B3-E authorization.
Await SA review before any separately authorized requalification.
