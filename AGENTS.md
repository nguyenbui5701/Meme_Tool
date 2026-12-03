# Development Rules: Meme_Tool

## Read First

1. Read this file, HANDOFF.md and the relevant specification under `Task/`.
2. Follow the user's selected task. If no actionable task exists, ask for the
   specification; do not invent or start an upgrade from the roadmap.
3. Analyze existing design/code and acceptance criteria before editing.

## Scope and Safety

- Python OCR, translation, cleanup, CapCut and batch only. No browser app here.
- Do not add film dubbing/ASR/TTS/voice cloning/lip-sync to this repository.
- Canonical OCR: `video_ocr_timeline_v4_smooth_fix3_no_flicker.py`. No copy.py.
- Preserve IDs, frame geometry/timing and JSON contracts unless task-approved.
- Do not change Film_Tool. Its helper imports are a read-only shared contract.
- Source videos and existing CapCut projects are read-only. Use new output names.
- Keep model environments isolated. No automatic driver/CUDA/global pip changes.
- Never commit secrets, media, jobs, weights, venvs or private batch config.
- Preserve user/Copilot edits; no force push, destructive reset or unrelated refactor.

## Delivery

1. Work on `task/<id>-<short-name>` from the accepted baseline.
2. Implement the spec and focused regression tests; update docs for new options.
3. Run `./smoke.ps1` before delivery/deployment. Fix failures; report skips and
   GPU/CapCut checks not run. Heavy acceptance may be delegated to the user.
4. Deploy only within the task's agreed scope; pushing source is NOT a validated
   CapCut/GPU deployment. Report changed files, commands, test results and risks.
5. Let the user run acceptance. Do NOT create a pull request automatically.
6. Only on the user's explicit instruction, create a PR with the task/spec,
   implementation summary, tests, known limits and rollback notes for AI SA review.

Existing model/cache behavior and quality remain the baseline until a task
explicitly changes them. Do not mark acceptance complete without user evidence.
