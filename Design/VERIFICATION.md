# Verification and regression gates — v1.0 (proposed)
Baseline HANDOFF reports 294 unit/regression PASS, 0 skipped, CLI --help PASS; clean GPU install, long OCR, ProPainter render and CapCut acceptance not run. SA has not rerun baseline.

## Golden evidence strategy
Owner retains accepted short clips and outputs locally; record SHA256 and environment, flags/model/prompt version, known acceptable screenshots/frames. Track synthetic/probe fixtures only in Git. Establish same-environment baseline and candidate with identical input/config; deterministic semantic comparison ignores only predeclared volatile metadata (never geometry/time/IDs). For unrelated defects, unchanged golden IDs/order/text/start/end frame/keyframe times/coordinates/bboxes must match exactly. If model nondeterminism is demonstrated, characterize it and have Owner approve explicit tolerance before comparison; never choose tolerances after seeing candidate.
For intended OCR changes, record exact allowed segment/frame deltas and reasons; all other cases remain unchanged. Compare missing/extra segments, boundary deltas in frames, path displacement in pixels at matched frames, flicker/fragmentation, and scene-cut violations. No blanket performance improvement target until measured.

| Gate | Criteria | Evidence owner |
|---|---|---|
| G0 | Approved spec and frozen base; scope/paths | SA + Owner |
| G1 | Repro of defect; known expected outcome | Codex/Owner |
| G2 | Focused tests pass, negative cases where relevant | Codex |
| G3 | ./smoke.ps1 succeeds: dependency check, all test_*.py and four CLI help checks; no unexplained skips or lost tests | Codex |
| G4 | Golden timeline unchanged outside approved delta; schema and shared helpers preserved | Codex + SA review |
| G5 | Relevant real local run, visual CapCut and optional cleaning/GPU acceptance, no input mutation | Owner |
| G6 | Independent SA review of exact head/base and evidence; no blocker | SA |
| G7 | Owner merge/release decision; cleanup recorded | Owner + SA |

Coverage as applicable: static/moving/edge captions, short label/flash cut, repeated symbols, multiline/reveal, Unicode, translation mismatch/duplicate/missing/fallback, invalid video/template/output, position keyframes, font and background, batch failure isolation, clean video geometry/audio.
Existing tests: test_ocr_kf6/7/8/9.py, test_video_ocr_timeline_v4_smooth_fix3_no_flicker.py, test_ocr_reveal.py, test_ocr_frame_reader.py, test_ocr_tracking_speed.py, test_ocr_normalization_speed.py, test_translate_ocr_local.py, test_align_ocr_translations.py, test_build_capcut_project.py, test_localize_capcut_draft.py, test_capcut_role_colors.py, test_validate_capcut_keyframe_draft.py, test_remove_chinese_text.py (all under tool directory).
Report PASS/FAIL/NOT RUN/NOT APPLICABLE with rationale; static review and mock tests cannot certify GPU, visual quality or interactive CapCut. Use actual exit codes, pass/fail/skip counts and sanitized evidence. No claim of passing merely because code compiled or pushed.
Rollback: retain accepted commit, outputs and env; revert scoped change with normal Git workflow; no destructive reset or deletion of originals.
