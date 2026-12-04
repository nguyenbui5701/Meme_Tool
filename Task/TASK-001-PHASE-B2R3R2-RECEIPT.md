# TASK-001 B2R3-R2: bounded runtime requalification PASS

Authorization 34b71c94bc1cb61f1e3384f301c71630566361b3. Exact implementation
parent daaf0d42eaeea75bfaba54887c355138c223e99c. Executed
a7adeac0c6f4f2efe2ebf1a2c5d4ba3a05dfbccf. The approved Design/17 and Task
blobs were integrated verbatim. Canonical blob
4fb3af34fbfc85b8386b365fc99f6cbcaab7e929 and corrected helper
08e9405161f3bc11931b6ac1c0759b71eb256ad3 were verified; both remain unchanged.
This receipt adds no code to the executed commit.

## Offline preflight

The private adapter ran the real canonical CLI with only the final validation
call observed. It forwarded the original objects and callback unchanged,
called the corrected validator exactly once, and restored the diagnostic
profiler after return/raise. The profiler recorded actual evaluated boxes and
the actual validator's owned samples and token runs, including its native
observation accounting; it did not replay the validator or geometry callback.
Tests prove acceptance/rejection, original argument/return/exception identity,
no mutation, preserved geometry and mock OCR call sequences, identical
synthetic canonical output, diagnostic write failure isolation, and native
cross-shot receipt capture. Adapter: **5 passed**. Focused: **301 passed**.
Smoke: **381 passed** (376 retained + 5), no skips, plus four CLI help checks.

Preflight verified both source blobs, original m8 and the two references,
existing model defaults without bundled overrides, Python 3.10.5, Paddle GPU
2.6.1, PaddleOCR 2.9.1, CUDA 11.8, and the RTX 3050 Ti host. The private
runtime log and execution receipt record exact argv and exit status.

## Single runtime and output

One ordinary source execution of m8 46..54.2 s, inclusive/exclusive frame
interval [1380,1626), in a new output namespace. Same keyframes/smooth/adaptive,
sample step 1, scale 1.0, LUT and sequential settings. Exit 0, partial=false.
Exactly one validator invocation and one ledger write; no diagnostic errors,
baseline replay, extra OCR inference path, retry, other window or full clip.

- Candidate equals the accepted B2R3 target both byte-for-byte and as parsed
  JSON. SHA256 is 33743c8c4cdfbe5986012ed22e90d454db6da05813a19bd3e14934b6c2038565.
- Same 18 segments, three keyframed segments with 50 keyframes total, IDs,
  timings, geometry and evidence. Banner ocr_001 [1380..1625] with text bbox
  (273,33,896,68); lower row ocr_016 [1546..1625] with text bbox
  (340,152,828,100). No red at f1500/1545; no mixed or duplicate red row.

## Actual validation evidence

Corrected validator verdict ACCEPT, nonempty protected family {17,36}.
Full ledger: 990 actual support records, final raw drafts and native
observations, 652 evaluated geometry calls, scoped token lineage, owned
samples and native runs. Live state/draft fingerprint before and after was
ccee7faa822a1fa58faca0a0eabaa7b5d18d09b71217b66c967ac60f545095b9.
The stored-data audit verified exactly one owner per protected sample, full
owned-interval coverage and a unique native observation at each of the two
owned exports' combined 326 frames. It did not call the validator again.

| Export | Token runs | Ownership evidence |
|---|---|---|
| Banner | token 1, shot 0, [1380..1425]; token 17, shot 1, [1426..1625] | All 246 owned frames native; exact cut evidence f1425 -> f1426 with 39/126 independent native fresh observations per leg. Old token closes before the fresh seed. |
| Lower row | token 36, shot 1, [1546..1625] | All 80 owned frames native; no foreign lineage or handoff. |

The offline accounting utility initially used a string draft index against
a list. That private audit was corrected and rerun on the same immutable
files; the GPU runtime, candidate and validator ledger were not rerun or
changed.

## SHA256

| File | SHA256 |
|---|---|
| Original m8 | 89eb25eb79ccf74b3b40316c98d68a5823f259e7c2569cb64cbbd9503157d38b |
| B2R3 accepted and corrected candidate JSON | 33743c8c4cdfbe5986012ed22e90d454db6da05813a19bd3e14934b6c2038565 |
| Phase A original reference | 6793e58db3af4077b1139edd27ce5d174e1633e62502d64d39ffcd3acf214354 |
| preflight.log | 5895fbc6bb51c8c18c1f737143edf06fcd9aac479dfcc044f741f5769a70cb14 |
| adapter-tests.log | 50401b28808133d042cedb774503c6ad4434675ca89a628d64015fbbe3177d1a |
| focused.log | bf275682f529b6e77cbf5a612e8a66d8b4eea3ace92fdd047953acdda60bc608 |
| smoke.log | c19dd91568e0f0a2ecd2a30f6446d1032a4cb52eaaf2fdeabde6e8d51e913922 |
| runtime.log | 670366d227465412839e25a2d00afbf96f33368df8a7069241135dd34017b4bb |
| execution.json | 5c02ddd15b0f45f6a9fa0fb8ec317414b04206856e34f9aefd2f0fc943c57364 |
| validation-ledger.json | 7bf04b58bf8330f69462b1818d151101427b997dbf5967346d1ffac5eaa80fd2 |
| ownership-accounting.json | 1c5b881fce290b36f5a50417877740e55c365391b836d3d7b8307d193d68b9ea |
| audit.log | b2a57e6fde14253b80feef8ab77d08ff68812aad8efbbb57e31d2fd62091fd76 |
| audit_runtime.py | ec78ad5e7a2d5c8d35be76b217f31f14280234236801f9c78ae566f5dcc98ca6 |

Raw evidence and the recursive SHA256 manifest are private local files.
Historical m8 28..40 and m7 55..62 controls were not rerun on this SHA.
The prior executed B2R3 source/output remain pinned for comparison or
reviewed rollback in an independent checkout. No production source, schema,
dependency, Film_Tool or CapCut consumer change. No deployment, PR, merge,
or B3-E. Await SA/Owner review before bounded B2 closure; not whole-video
or real CapCut acceptance.
