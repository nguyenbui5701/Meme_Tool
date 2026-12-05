# TASK-001 B3-O-R2 offline receipt

2026-12-05. **Offline PASS. SA exact-source review and runtime GO pending.**

## Exact Revisions

- Authorization `d32223f121f0251199d8f74fad89d178fd35a3af`; Design/20, Design/21 and the task spec match it byte-for-byte.
- Parent `34176d8f9e3533c4285fdfaf2e3e2a3e4a9443e6`, tree `42d368497e8515528af66c998915be1db72fec3e`.
- Red `b63809058cf5b53a4172fb0676a2342c5f528a89`, tree `f61a82a50ead5c5510eebb8305704e81133151c5`, unchanged R1 canonical `77e94926ca4bc9cbbd43e90a98defcd905b7552e`.
- Green `91ab1ef289db329b8db9f3b5d67af5fba82843e5`, tree `109f5d5b9c062acfe70f0433f4aeaa6f8b7c0d0e`, canonical `a882910b8a029a1312712c97046b0120d39d818e`. Same new test blob in red/green: `ca114f747a65e166036f4c348d95caf8b75ec590`.
- Row helper `08e9405161f3bc11931b6ac1c0759b71eb256ad3` and existing R1 test `df50bb285e618e9fd7ef5b5fa544e4eda0509d93` unchanged. AST comparison after masking only the contained branch was identical. Extension handoff, L1 reveal, projection, B2 layout, legacy path, and consumers were not changed.

## Evidence

The actual 640x360 coalescer on R1 projected once and removed the contained f2-8 track after one coincident edge observation. Six native samples at x=200 were lost. R2 runs no projection for this case and keeps both identities, all seven fragment observations, their geometry, both intervals, and both serializer outputs. Coincident duplicates, including a single fully witnessed frame, and the compatible clipped suffix still join with unchanged output.

The contained path now requires native coverage for the sampled span, including additional native fragment witnesses. It rejects conflicting geometry, a missing native counterpart, a competing distinct owner and lack of literal text coverage. Overlapping boxes alone do not establish ownership. Horizontal clipping may reduce the fragment width without invalidating otherwise compatible geometry. Projection and reuse cannot supply missing native proof.

| Verification | Result |
| --- | --- |
| Same new actual-coalescer assertions | Red: 8 failures across 8 tests including subtests; green: 8/8 |
| Unmodified private L1/L4 harness | 3/3; entire archive evidence JSON byte-identical to R1 |
| Full L4 archive stages | 76 input / 76 layout / 72 conflict / 72 edge; no projections |
| Focused B1/B2, motion, serializer and synthetic consumer suite | 238/238 |
| Windows `./smoke.ps1` | 406/406, zero skips, four CLI helps |

The existing 12-frame dropout, short edge tail and two-call derived-evidence laundering controls passed unchanged. L1 archive-only and artificial-supplement outcomes remain distinct. f976/f1412 seed origins remain unknown.

Archive output SHA256: `21fe8e7b41b695b111f60a223dbfeeb1c3bf59d0c90b2ce1c70acc8449fe94bb`. Private bundle SHA256: `cb32d1b56b7d097d21fa41a34632bb0ea067ab24d72732f82a64fed122743efc`; all 12 member hashes verified. Bundle contains actual red/green outputs, native ownership ledger, serialized outputs, source diff, archive results and test logs. No private artifacts in Git.

Risk: genuine duplicates with sparse or conflicting native evidence may remain separate; audit multiplicity and geometry during separately authorized runtime. Rollback: run the exact pinned R1 parent in an independent checkout, or apply a reviewed revert without rewriting branch history. No source video decode, inference, GPU, full replay, deploy, PR or merge.
