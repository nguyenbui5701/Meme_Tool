# Publication Baseline - 2026-12-03

## Scope

Clean source snapshot of the working local Python meme pipeline, published to
nguyenbui5701/Meme_Tool. The OpenReel web app and its Git history are intentionally
not included, as requested. Upstream LICENSE is preserved. ProPainter code and
weights are installed separately under its own license.

Included: canonical OCR, keyframe regressions/probe JSON fixtures, translation
prompts (including 1.3.3 translation-only), Ollama translation, CapCut builder,
validator, alignment helper, inpainting workers, portable installers and tests.

Excluded: obsolete OCR variants/copy.py, venvs, models, videos/audio, archives,
personal job lists/configuration, CapCut projects and generated reports.

## Packaging Changes

- Root setup/requirements and smoke commands for clean installation.
- Launchers use repository-relative environments or explicit environment overrides.
- Batch templates have no active personal jobs. Core OCR/translation/inpainting
  algorithms were copied without changes for this publication.
- Task workflow, installation instructions, safety rules and upgrade backlog added.

## Verification

- 294 unit/regression tests passed, 0 skipped.
- Canonical OCR, local translation, CapCut build and cleaning --help smoke passed.
- Tested in the clean exported tree using the existing compatible Python 3.10
  environment. No package install/model download or original environment change.
- Common credential/private-key pattern scan: no matches; only source and small
  fixtures staged. This is not a guarantee against every possible secret format.
- Fresh GPU installation, long OCR, ProPainter render and interactive CapCut
  acceptance were NOT run. The user performs these after publication.

## Contracts / Known Limits

Film_Tool uses build_capcut_project.py, localize_capcut_draft.py,
validate_capcut_keyframe_draft.py and the canonical OCR script read-only. Changes
to these contracts require regression testing in BOTH repositories.

OCR IDs are revision-specific. Never pair translations from a different run by
ID alone. Compact background and a successful builder exit do not guarantee
source-text coverage. Preserve review gates and old successful output versions.

## Next Work

No upgrade task or PR is started by this snapshot. Put the next spec in Task/,
read AGENTS.md and UPGRADE_PLAN.md, smoke test before delivery, then wait for user
acceptance and an explicit PR request for AI SA review.
