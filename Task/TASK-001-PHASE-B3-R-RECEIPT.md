# TASK-001 B3-R bounded runtime receipt

2026-12-05. **HOLD at L1.** The first ordinary invocation exited 2 before serialization. It also reproduced the L1 name-track regression in the rejected drafts. No retry or later window ran.

## Pinned Preflight

- Authorization `cbc3476d7a7c73d75dfa668e418c654d526a91c3`. Design/22 and Task match exactly. Implementation parent `594d0d758cba3ef4c0c5972f6e675b7859faea23`; offline qualified production source `91ab1ef289db329b8db9f3b5d67af5fba82843e5`.
- Executed `b751d5cb63e35565fd80b1267f2aa933ee91f5e9`, tree `4a79f18e80a8a844a2caaff0822ca1b8fa7f5e61`. Canonical `a882910b8a029a1312712c97046b0120d39d818e`, row helper `08e9405161f3bc11931b6ac1c0759b71eb256ad3`, R1 test `df50bb285e618e9fd7ef5b5fa544e4eda0509d93`, R2 test `ca114f747a65e166036f4c348d95caf8b75ec590`, all unchanged.
- Passive adapter blob `72567982be0ce6090e9899b3b1e46e5629fe0fc3`; adapter test `ff950e5be60927d0f13c85ef396f1bc5aab39489`. It observes ordinary calls without replacing pipeline functions, performing inference, replaying projection/validator, or changing output. Tests: adapter **4/4**; focused **247/247**; smoke **410/410** with four CLI helps and zero skips.
- Verified all four original-media and all five reference SHA256 from Design/22 locally. Python 3.10.5, Paddle GPU 2.6.1, PaddleOCR 2.9.1, CUDA 11.8, RTX 3050 Ti Laptop GPU, no bundled model overrides. L1 input SHA256 `30ecc167f07e0e9b7547e094b905de0947a27d4ec42cbbe32e2dc9d99036471e`; reference SHA256 `303442d2127f9578026024952961ca4d314851b0285049361d490728803720d3`.

## Ordinary Runtime

Only m7 [28,41)s, frames [840,1230). Keyframes/smooth/adaptive, sample 1, scale 1.0, LUT, sequential, progress every 150, new output namespace. Ledger records 390 frame inputs and outputs: 322 ordinary OCR frames and 68 reuse frames, one validator call, zero capture errors, and seven PNG witnesses from the already decoded ordinary frames. Exit 2; no candidate JSON, SHA256, partial flag, or revision-specific export ID map. The whole-window diagnostic diff is explicitly archive-to-rejected-drafts, not a candidate semantic diff.

- **L1 target failure, f1050:** The image and fresh native observations show separate `江富贵` and `江二狗`. Merge and pixel-verified reveal retain draft IDs `ocr_016` and `ocr_015`, both [971,1196]. The first observed collapse is `coalesce_revealed_caption_fragments`: it absorbs both into internal draft `ocr_025`, [971,1196], with 220 fragment-projection samples, including f1050 bbox (600,825,421,77). That mixed shape survives through final draft validation. Edge recovery executed zero projections.
- **Real seed evidence:** At f976 and f984, the composite is already a singleton proposal and has source OCR in ordinary collector input; only the right name is also available from recovery there. f985/f986 reuse the result from f984. At f1049-1051 both individual native observations are present. The guard reported [false,false] for the actual initial f984-986 seed. The real observations do not support the artificial three-track, same-frame history from the offline fixture. The earlier raw detector/recognizer cause is not established by this adapter.
- **Independent validator failure, f1064:** Protected token 39, `有人闯军区`, matches two drafts: standalone `ocr_030` [1043,1088] (IoU 0.814234) and mixed sign-plus-dialogue `ocr_034` [1064,1066] (IoU 0.312256). The mixed proposal already contains the sign and dialogue as separate component inputs; the combined result is present at collector output and both drafts are present after merge. Neither layout, conflict nor edge removes the duplicate representation. The audit reconstructed these two match geometries from saved drafts using the geometric evaluator only; the validator was not rerun.

| Gate | Result |
| --- | --- |
| G0/G1 preflight and passive evidence | PASS |
| G2 m7 L1 | FAIL: collapsing names and rejecting export |
| G3 m10 L4; G4 m7 B1; G5 m8 B2; G6 m11 motion | NOT RUN |
| G7 bounded runtime acceptance | HOLD |

Consumed **13.0 s / 390 source frames** of the **45.2 s / 1356** budget, one invocation. Remaining 32.2 s / 966 frames not used, not authorized to resume without review. Private bundle SHA256 `99564d3797fd0bd5a5d4fa73c37f5f991123c59939ae68959d8b683f285eec52`, 24/24 member hashes verified. It contains original invocation arguments and logs, evidence, visual witnesses, per-frame rejected-draft comparison, and ownership/projection accounting. No media or private artifacts committed.

**Risk and rollback:** Treat unchanged B3-O-R2 production source as offline-only, not runtime-qualified. Keep the rejection guard intact; do not bypass it or reuse archived translations against internal draft IDs. For SA, address the long reveal absorption and the protected sign/dialogue duplicate as separate findings using the real ledger. A reviewed checkout of the pinned parent removes the diagnostic entry but leaves the same canonical source; it is not a proposed production correction. No production fix, retry, later gate, C-E, deploy, PR or merge.
