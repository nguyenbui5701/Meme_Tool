# Architecture — v1.0 (proposed)
Baseline: ad593d9707af36c9116ae09ea833dc3559607377. Source map based on repository inventory and selected source inspection; not a full line-by-line audit or runtime certification.

```mermaid
flowchart LR
  V[Read-only source video] --> O[Canonical PaddleOCR timeline]
  O --> J[OCR JSON]
  J --> M[Manual ChatGPT or local Ollama]
  M --> T[Translation-only JSON]
  J --> C[Optional cleaning workers]
  V --> C
  C --> W[New cleaned video]
  J --> B[CapCut builder]
  T --> B
  V --> B
  W -. verified matching media .-> B
  P[Read-only local template] --> B
  B --> N[New CapCut project]
  N --> Q[Owner render review]
```

## Existing component map
All Python scripts below are under tools/local-paddleocr-server/.
| Component | Actual file / entry points | Contract |
|---|---|---|
| OCR | video_ocr_timeline_v4_smooth_fix3_no_flicker.py (main, finalize_motion_tracking, build_ocr_timeline_payload, serialize_ocr_timeline_segment) | Canonical source; frame/geometry/ID/timeline authority; launcher name kf8 is historical |
| Translation | translate_ocr_local.py; localize_capcut_draft.py (translate_ocr_segments, translation_output_payload) | Existing style, model, review, safety and cache behavior; manual prompt v1.3.3 also supported |
| Alignment | align_ocr_translations.py | Explicit remap via source text; duplicate/ambiguous text risk; inspect fallback/unused report; not proof of identical OCR revision |
| Composition | build_capcut_project.py (probe_video, validate_video_against_ocr, load_chatgpt_translations, rebase_template_draft); localize_capcut_draft.py (build_localized_draft) | Validate target media and translation schema openreel-vietnamese-translations-v1; new local project |
| Validation | validate_capcut_keyframe_draft.py | Position X/Y checks and explicit repair/fit options; visual review still necessary |
| Cleaning | remove_chinese_text.py (load_timeline, load_inpaint_assets); propainter_worker.py; inpaint_lama_worker.py | Independent environment; output new video; preserve geometry/timing/audio |
| Orchestration | run-video-ocr-kf8.cmd, run_ocr_batch_kf8.cmd, build_capcut_projects_batch.cmd, setup.ps1, smoke.ps1 | Portable launch, isolated environments, private job lists |

## Boundaries / proposed evolution
Treat OCR JSON as immutable upstream artifact for downstream stages. IDs are revision-specific; filename/frame count or ID alone is insufficient identity. Translation controls words/style only; composition derives timing/position from validated OCR, not LLM. Preserve schema and timebase conventions of existing source; no conversions based on guessed units. Cleaning is optional and may reuse approved mask assets; do not require it for subtitle-only builds.
For future task approval, a sidecar manifest may carry source SHA256, OCR SHA256, environment and options without changing existing JSON. Not implemented or mandatory for legacy flow. No architecture split/refactor needed just to adopt this design. Prefer focused fixes around the responsible component; cross-component change requires explicit scope.
Shared Film_Tool read-only interfaces: canonical OCR, build_capcut_project.py, localize_capcut_draft.py, validate_capcut_keyframe_draft.py. Coordinate migration and test both repositories before any approved breaking change; do not edit Film_Tool here.

## Observations, not confirmed Owner defects
translate_ocr_local.py main guards same OCR input path but the inspected entry point does not explicitly reject every pre-existing output name before calling atomic_write_json; verify helper behavior and expected overwrite policy before proposing a fix. Alignment uses nearest numeric ID tie-breaking for repeated text; ambiguity could be risky, but not established as a user-visible bug. Compact cover may leave original text visible (documented). No change authorized by these observations.
