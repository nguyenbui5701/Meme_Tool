# TASK-001 Phase B1: candidate handoff

Status: bounded B1 gates pass, pending SA/Owner review. B2–E HOLD.
Authorization `0086556f0780657a87a0cbe0bb7fc8e2d5033bb8`; accepted Phase A
`27aa295fb74fe9576067c77159993c5b7715de88`; immutable baseline
`ad593d9707af36c9116ae09ea833dc3559607377`. The approved SA files were
integrated verbatim on the task branch; Phase A artifacts/receipt are unchanged.

## Red/green and implementation

Test-first commit `0c8a963558a0654af1b1f67461b35b42509d4213` kept the exact
baseline canonical blob. The L2 unit fixture uses 1920x1080, original Y,
ordered polygons, exact bbox/confidences, synthetic 5/2 Han strings and
default canonical block options. Baseline accepted the mixed pair, and its
transitive case put the sign into a preceding valid two-row block.
`unittest -v test_ocr_task001_layer_membership`: red exit 1 (2 expected
failures, 7 pass); candidate exit 0 (9 pass). The expected failure is not
marked as an expectedFailure in candidate smoke.

The canonical membership guard runs before orientation early-return.
An ordered, finite, convex quad supplies local axes. Han counts and relative
glyph advance/scale identify a compact vertical column next to a credible
horizontal row even when their top edges point almost the same way.
Inconclusive geometry, unsupported text or invalid polygons do not add a
veto. Standalone vertical lines are not removed. Noncanonical mode is
unchanged. No recognition, reuse, scene/threshold default, downstream
tracking function, JSON contract, model or dependency changed.

- Focused: 108 pass, no skips. Modules: B1, KF6/7/8/9 and reveal.
- `./smoke.ps1` with the existing Python 3.10 environment: 307 pass
  (298 retained + 9 new), no skips, all four CLI help checks.
- Controls: upright and rotated multiline, name-role, centered tail,
  top-boundary continuation, standalone vertical line, independent same-text
  speakers, invalid/missing polygon, legacy mode and transitive membership.
- Private logs: `red.log`, `green.log`, `focused.log`, `smoke.log`. Smoke
  SHA-256 `4032404aafc17542c6c75c348bc6b166d1ae4a55719875ef6df1f2fc6eb4e693`.

## One authorized probe: m7 55–62 s

Same GPU 0 RTX 3050 Ti Laptop 4 GB, CUDA 11.8, Paddle GPU 2.6.1,
PaddleOCR 2.9.1, existing environment and cache. Verified read-only input
SHA-256 against Phase A before and after:
`30ecc167f07e0e9b7547e094b905de0947a27d4ec42cbbe32e2dc9d99036471e`.
No retry. Candidate exit 0, `partial=false`.

```powershell
& .\tools\local-paddleocr-server\run-video-ocr-kf8.cmd "$env:MEDIA_DIR/m7.mp4" --output "<new-output>.json" --tracking-mode keyframes --motion-profile smooth --motion-keyframe-density adaptive --sample-step-frames 1 --ocr-scale 1.0 --det-normalization lut --frame-read-mode sequential --start-time 55 --end-time 62 --progress-every-frames 150
```

Baseline output SHA-256 `eb5c21c56eac4cdc930aabf039e5b9caa993cb9df3f120f114a1d6cc7975ec33`.
Candidate output SHA-256 `1c807a3ef36950ad7c24c5c775a50228cebf28fd4c9d642c10563ba97a9fa68a`.
Private `semantic-diff.json` SHA-256
`0384e76cf6f5d0b763f3cc22497260cabaFCDE04CD4C13EA6FF2660D81A5B2A9`.

## Entire-window comparison

Exact comparison only excludes segment ID for matching. All metadata
(including cuts and timeline contract) is identical. Baseline 33 vs candidate
32 segments; **28 exact except ID**, including both keyframed tracks with
all four keyframes identical. No duplicate ID, frame range, or keyframe order
violation. Output at both f1707 and f1800 has unchanged dialogue text
`我刚在干嘛` in independent candidate 014 and the sign in independent 016.
No mixed dialogue/sign layer remains. Both are static and active in
1707–1822, equal to the former mixed track span; this is output timing, not
newly annotated ground truth for every frame.

| Baseline | Candidate | Complete affected-family accounting |
|---|---|---|
| 014 mixed, 1707–1822 | 014 dialogue + 016 sign, 1707–1822 | Dialogue bbox (1240,244,468,110); sign (1515,391,78,147), replacing union (1240,244,468,294). Evidence counts/cover changed with component membership. |
| 024 dialogue + 025 sign, 1804–1808 | 014 and 016 respectively | Separate short duplicate fragments no longer coexist with the long tracks. The new tracks carry the corresponding rows over that interval; not an ID-only rename. |
| 019 sign fragment, 1710–1793 | 020 | Same text, span and static mode; anchor x +1 px and cover/evidence deltas. |
| 023 sign fragment, 1802–1813 | 024 | Same text, span and static mode; anchor x -1 px, h -2 px and cover/evidence deltas. |

All five changed/removed baseline rows and four candidate rows are accounted
for in that local family. The two small sign-fragment deltas are disclosed:
their text and timing are unchanged, but their evidence and bbox are not.
Progress logs show fresh/reuse counts at f1800 unchanged (147/4), ROI recovery
70 -> 46, raw collected detections 1528 -> 1609. Grouping feeds the existing
recovery pipeline; no candidate trace was run to attribute each changed
observation to an exact downstream predicate. No out-of-family delta was found.

No production acceptance outside this window, full-clip re-run, B2–E,
Film_Tool edit, CapCut, deployment, PR or merge. Roll back the candidate
code with normal Git revert or a separate pinned checkout; old JSON/outputs
remain intact. Private before/after JSON, complete ID mapping/diff and logs
are shared separately, not committed.
