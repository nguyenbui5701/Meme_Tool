# TASK-001 B3-O-R6-R2: Real-pixel and independent conflict protection receipt

2026-12-06. **CONFLICT OFFLINE PASS / PIXEL REMAINDER HOLD / ALL GPU WINDOWS NOT RUN**. This is a partial implementation, not an integrated candidate.

## Source and sealed evidence

- Authorization `af9f1a128328a8d7a43e46aa20aa9c4415aa6ba1`; exact parent `e00c91e63fb0b356e3ba81f9ede62e3cb21cee30`. Only approved Design/30 and Task were integrated from the authorization. Baseline canonical `4986e2de62d18dee3cbdf5317ddc9a33f65874e6`; immutable row helper `7d6dd65d1719aecd9c704c6fb98b50d4ac6c2860`. All 453 previous tests and previous adapters unchanged.
- Conflict red commit `9af9441f47d8215274702c5549c01237d9ba6e40`; tested green `df2963198c64469ebf5ca1c000c3b5302b2fe876`, tree `2472762e290b624fa014e43430c486c93cb6b052`, canonical `fd206dff48322d26e7303b3186fc2d6f235d0d32`, new test `039865a78fd9a7ab1e15d736134a7b71508afb0f`. No ordinary GPU executed SHA. AST scope: only the conflict entry point and its two existing absorbers changed.
- R6-R1 ZIP `a63ef4650d41fd1e51acf17f8763dd32883b587effcafecbc2be03416e73757e` and its manifest `3c5ad71d377df750f0df052d0a3c9775aa1f8cca32e18d45767457bda4125533` reverified 55/55. The prior R6/R5-R1/R5/R4-R1/R4/R3/B3-R archive hashes and member manifests were rechecked. The source m7 hash matched the authorization before any CPU capture.

## P1-B3-13: red reproduced, no safe green qualified

Actual recovery hook replayed all 31 sealed target inputs with exact proposals, original prior fresh history, unchanged ROI and original pixels. The stub returns the sealed GPU OCR response only; it asserts the actual crop equals the sealed ROI. No new OCR, model or GPU call occurred. Baseline rejects all 31 and does not mutate detections or proposals. For f1204/1208/1212/1216 the audit reproduces the 3/1/4/4 rejected connected components and the exact prior recognition scores 0.9957358241/0.9972431660/0.9969876409/0.9970273376.

31 visually reviewed sites in the private ledger: 28 background contours, two background-contour sites with fading labels (f1220/f1224), and one with a partially occluded right label (f1108). These classifications describe the observed components, not automatic permission to accept a recovery. Eight PNGs came from the sealed run; one CPU decoder requested exactly 23 seeks and 23 reads for the remaining distinct ledger indices. All positions checked before/after; absolute 1920x1080 coordinates; the codec may internally decode preceding GOP frames. No full downstream replay.

Two measured alternatives were insufficient. Requiring edge continuation outside the caption band fails on genuine enclosed background contours at f1204/f1212/f1216. Local contrast, connected extent and cross-scale gradient agreement overlap with explicitly synthetic low-contrast partial and faded/narrow strokes on the very same f1204 image (for example, the narrow mutation reduces the original component count from three to two). The experiment also retains matching-style, different-style, monochrome and touching/occluded mutations for review. These are counterexamples to those feature families as standalone release gates, not a completed production classifier. No reliable positive background witness across all four mandatory frames with the required glyph negatives was established. **The production pixel gate was left byte-identical**; four required positive cases are not green. Collector/combined quality qualification and integrated pixel/conflict execution are not claimed.

## P1-B3-14: actual conflict qualification

Full sealed 84-draft input reproduces the exact baseline 80-draft output. Executing the inner functions independently and in sequence confirms stable-contained absorption removes `ocr_040`, `ocr_047`, `ocr_072`, and `ocr_073`. The chain absorber on the original input removes only `ocr_040` and `ocr_047`, and removes nothing after the baseline stable pass. The two unchanged removals are the one-frame variants at f1110 and f1152, absorbed by `ocr_034` and `ocr_046`, respectively; the private ledger records the actual keepers.

Canonical conflict resolution now freezes the existing R6/R3 native witness set before either mutation and shares it across both absorbers. Independent children cannot be taken by alternate composite targets. No proof is taken from projection or reused-only children. Legacy behavior and the separate composite deletion criteria remain unchanged. Actual corrected same-input conflict output is **84 -> 82**: both target names are restored with exact 10/15 samples and lifetimes. The unresolved composite keeps all five original observations and no longer extends back to f1202. It remains present; this is not duplicate closure. Only the two restored drafts and the composite's original start differ from baseline; the other two removals and all unrelated surviving drafts are unchanged.

Focused **237/237**, smoke **455/455** (453 unchanged + two tests with multiple controls), four CLI helps, no unexpected skips, archived L1/L4 **3/3**, synthetic translation/CapCut regression passed. Scope check confirms that recovery and validator code were not edited.

## Stop and handoff

G3 failed to qualify, so no GPU preflight or candidate runtime. All five windows **NOT RUN**; no GPU budget consumed, no ordinary/new ROI model calls, no retries, no serializer or consumer handoff. No measured runtime/VRAM impact. Recommend separate SA review of a positive scene-continuity witness for the gap (for example, comparison to a separately verified neighboring background, with explicit provenance). This would need separate scope approval and must verify current glyph absence independently; historical text alone is not current visibility. Rollback is the exact parent. No C-E, deploy, PR or merge.

Private bundle SHA256 `c7fff90ee4c08a59cff395c5867ef96ba41715bce52847da67a2a58c0213c735`, manifest `3b9848f66cdb0da94a729e6348f965062edfe9564d7923503c9a40085382c268`, 57/57 members verified. Includes captures/mapping, real and synthetic images, classifications, red/green stage ledgers, first-removal accounting, source scope and tests. No raw artifacts committed.
