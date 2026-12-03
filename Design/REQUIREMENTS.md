# Requirements — v1.0 (proposed)
## Context
Owner reports the Chinese cat meme localization tool works well, especially timeline. Remaining small defects are not yet enumerated. Baseline published at ad593d9707af36c9116ae09ea833dc3559607377; HANDOFF reports 294 passing tests, not independently rerun by SA.

| ID | Requirement | Acceptance |
|---|---|---|
| FR-01 | OCR produces source text, timing, geometry and motion keyframes using canonical script | Existing accepted clips/fixtures retain expected segments, text, IDs, frame boundaries and keyframe paths except explicitly approved defect delta |
| FR-02 | Chinese to Vietnamese using existing manual ChatGPT prompt or local Ollama | Same OCR revision; complete unique ID/sourceText mapping; translatedText nonempty; review/fallback visible; no timing edits by translator |
| FR-03 | Build new CapCut project from exact matching video, OCR, translation and local template | New project only; opens on Owner machine; translated overlay follows original timing/positions; layout and legibility reviewed |
| FR-04 | Optional text cleaning using existing worker/backends | Separate output, source unchanged; timing, frame dimensions and audio compatibility verified; visual artifacts reviewed |
| FR-05 | Batch processing remains supported | No enabled personal jobs in Git; failures isolated and reported; previous successful outputs preserved |
| FR-06 | Repair a defect only after bounded scope approval | Repro before fix, focused tests, regression report, rollback |
| NFR-01 | Timeline regression protection | On unchanged golden cases, exact semantic equality for IDs/start/end/geometry/keyframes with same inputs/environment; approved exceptions documented per segment |
| NFR-02 | Compatibility | Existing CLI options/defaults, JSON contracts and Film_Tool shared helpers preserved unless approved with tests in both repositories |
| NFR-03 | Data safety | Originals, templates and existing projects read-only; no silent overwrite; new artifact names for each run |
| NFR-04 | Reproducibility | Record SHA, command, environment/model/prompt options, fixture identity, test totals and limitations |
| NFR-05 | Environment isolation | No automatic driver/CUDA/global pip edits or weights commits |
| NFR-06 | Privacy and licensing | No private clips/projects/logs/configs/secrets in public Git; use local paths and synthetic/minimized fixtures; review ProPainter license for intended use |
| NFR-07 | Maintainability | Small scoped diffs and independent tests; no unrelated refactors; one integration owner per task |

## Out of scope
Browser app/OpenReel UI, film dubbing/ASR/TTS/voice cloning/lip-sync, Film_Tool changes, new OCR architecture, mass dependency upgrade, model defaults tuning without measured evidence.

## Defect intake (Owner fills; no actual defects inferred)
ID; stage; exact baseline SHA; video dimensions/fps/duration; timestamp/frame and OCR ID; observed vs expected; reproduction command/settings; sanitized evidence or local reference; frequency; impact; expected unaffected behavior. SA classifies P0 data loss/security, P1 wrong output or regression, P2 localized quality/usability, P3 cosmetic. Priority does not waive regression gates.
