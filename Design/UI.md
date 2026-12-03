# User experience / UI — v1.0 (proposed)
## As-is
Windows-first CLI and CMD/PowerShell launchers; no native GUI or browser editor in scope. Manual ChatGPT or Ollama translation, then CapCut Desktop for interactive editing and final inspection. No screenshots or actual render verified by SA.

## Workflow
1. Select source video and unique OCR JSON output. Run run-video-ocr-kf8.cmd with existing accepted settings.
2. Inspect OCR results; if invalid, stop downstream and record frame/segment evidence.
3. Choose manual ChatGPT with Prompt_dich_v1.3.3_translation_only.txt, or translate_ocr_local.py. Review mapping and fallback. Alignment is explicit, not automatic cross-revision acceptance.
4. Optional cleaning to a new video using run-video-clean-gpu.cmd; keep exact source coordinate/timing relationship.
5. Close CapCut; choose existing local reusable template and new project name; run build_capcut_project.py. Do not modify original template/project.
6. Open new project in CapCut. Inspect text, position, timing, readability, coverage and audio. Owner accepts or records defects.

## Proposed UX contract for future approved tasks
Retain CLI flags/defaults. Provide clear stage name, input/output names, progress/count where meaningful, final PASS/REVIEW/FAIL with exit code and actionable error. Preserve current exit semantics unless approved; e.g. translation exit 3 on source-text fallback, exit 2 on caught failure. No success message for partial work. Never hide review flags, auto-run expensive inference, silently overwrite or expose secrets. Paths with spaces and Vietnamese/Chinese Unicode must be covered in relevant tests.
Batch: identify each job, output path and result independently; summary must distinguish failed and review-required jobs. Existing local job lists remain private.
CapCut acceptance: no flicker, drift, wrong caption duration, unintended overlaps or off-screen text on unaffected cases; inspect static/moving/edge/multiline captions, scene cuts, font rendering and background cover. Compact background is not a guarantee of complete Chinese text coverage.
No GUI implementation until separately approved. If GUI is requested, design a thin controller over unchanged CLI contracts first; browser app remains excluded under root rules.
