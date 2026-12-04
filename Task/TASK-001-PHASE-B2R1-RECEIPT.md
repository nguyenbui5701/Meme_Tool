# TASK-001 B2R1: offline lifetime-safety PASS

Status: stage-level result only, pending SA/Owner review. B2 membership and L3
end-to-end remain unverified. B2R2 and B3-E remain HOLD.

Authorization `122c374a3816cb448f44aab076ffd5dfa2641954`; implementation parent
`cb11f2a886ac52abd0d6833d77fb9f9346a4f032`. The two authorized SA documents
were integrated verbatim. Test-first red commit
`894875e1b9e344ab09ea39fe857701b106dd48b9` retained canonical B1 blob
`a96d59224b9430bd2bb4d890b9150449b33b4004`. Candidate canonical blob:
`eb560e59a252ff0c8435672f449ffca1aa74c785`. The acceptance test blob
`a6e5377269ee0d2d11e4129569fa9034858f77a8` is identical on red and green.

## Behavior and interval accounting

Only the canonical lifetime reconstruction path with
`preserve_membership=True` is gated. A family may be consumed only when
every frame is covered by either one observed parent or exactly one compatible
observed child for every distinct row. The gate uses supplied observations
before endpoint padding or projection. It requires exact text, valid geometry,
row order and contiguity; simultaneous parent/child or duplicate-row tracks
are ambiguous. Contiguous reuse can continue a previously observed track; it
cannot establish one. Unsupported families retain their original tracks and
intervals. Existing motion geometry and layout-union construction are used
only after the gate passes. Existing parent observations are not proof of
correct upstream grouping. Legacy `preserve_membership=False` is unchanged.

| Synthetic case | Accepted B1 output | B2R1 output |
|---|---|---|
| Leading A [10..15], B [14..15], AB [16..19] | AB [10..19], B early by four frames | Original three tracks; no B at f10..13 |
| Trailing A [2..6], B [2..4], starting parent [0..1] | AB [0..6] | Original tracks; no B at f5..6 |
| Missing middle row of three | ABC through the partial tail | No new middle row in the tail |
| Parent [0..1], both children [2..4], parent [5..7] | AB [0..7] | Exact B1 output, all eight observations |
| Same leading fixture in legacy mode | AB [10..19] | Exact B1 output |

22 paired synthetic examples had identical inputs. All 21 canonical examples
retained the input's per-frame row multiset; six examples had full outputs
identical to B1, including motion/reuse, valid multiline, name-role, real gap
and legacy. Safety tests additionally compare retained IDs, text, geometry,
intervals, observations, and unaffected keyframes; they exercise missing
observations, independent same-text tracks and unsupported sources.
These examples do not resolve ownership of real layers with equivalent
observations, repair an already mixed parent, or prove downstream L3 onset.

## Verification and artifacts

- Red: exit 1, 15 tests with 16 failing assertions/subtests, no errors or skips.
  The required reproduction failed at f10, while positive controls passed.
- Green: same tests, 15 passed. Focused KF6/7/8/9/reveal/B1/B2/layout/canonical:
  190 passed. `./smoke.ps1`: 325 passed (all 310 previous plus 15), no skips,
  and four CLI help checks passed.
- No model/GPU inference, OCR/video probe, source-video open/decode or Phase A
  replay. The existing regression suite includes its own temporary synthetic
  three-frame inpaint fixture. No other phase, Film_Tool, deployment, PR or
  merge.

Local synthetic snapshots, logs and source diff stay out of Git. SHA256:

| Artifact | SHA256 |
|---|---|
| red.log | `4077e52f2844f7747bdbf606665a168cf7c707176761f2f23c35b484922b5832` |
| green.log | `a548884ef4a4d80b0fcfff5352251069044e87141ece9b2a126ec5b9f3d482ce` |
| focused.log | `73f98855ffd85722f36ee8c2376444f224351b03fd80978e55d40d4c3b52b4d8` |
| smoke.log | `35d61f6583e05a549e637333d79e537ca6c6248fe97e07e71597d4bc48d85231` |
| baseline-fixtures.json | `823264d7f5c45383b6e07186d05f06030c43d38a60f9b3b90781a1c45af53c05` |
| candidate-fixtures.json | `bc05f5dd8c7a12ffbe9f698b6201c52117d271c919c6b865c75988df705a65fe` |
| interval-accounting.json | `0c218f0d1136cbf6ae7f83220d592991a4fd6dd7495c2e56acebea18a25f4d8f` |
| source.diff | `8a757d3c78c4ba11f0f97e638c37d49c8e1b150e0fb0f7c2a54367871beb083f` |
| run_layout_evidence.py | `b35febe3e9414ace4acf18305841a9f2e681a430a417c935257af91018e3fb1d` |
