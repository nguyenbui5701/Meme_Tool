# Meme_Tool

Windows-first Python pipeline for Chinese meme video localization:

`video -> PaddleOCR timeline/keyframes -> Vietnamese translation JSON -> CapCut project`

Optional: ProPainter removes original text before the CapCut build. No dubbing,
ASR or voice cloning is part of this tool. Original video/audio is read-only.

This repository publishes the Python pipeline only, not the OpenReel browser
editor. The canonical OCR file is
`tools/local-paddleocr-server/video_ocr_timeline_v4_smooth_fix3_no_flicker.py`.
The historical `kf8` launcher name does NOT mean the source is frozen at KF8.
Do not use old `copy.py` or earlier OCR variants.

## Start

Read [INSTALL.md](INSTALL.md) for Python 3.10, FFmpeg, GPU/CPU and ProPainter setup.
From the repository root, after setup:

```powershell
$Tools = Join-Path $PWD 'tools/local-paddleocr-server'
$Python = Join-Path $PWD '.venvs/control/Scripts/python.exe'
$Video = 'D:\Media\clip01.mp4'
$Ocr = 'D:\Media\clip01.ocr.json'
$Translations = 'D:\Media\clip01.vi.json'
& "$Tools/run-video-ocr-kf8.cmd" $Video --output $Ocr --tracking-mode keyframes --motion-profile smooth --sample-step-frames 1 --ocr-scale 1.0
```

Send the OCR JSON and `Prompt_dich_v1.3.3_translation_only.txt` to ChatGPT manually,
then save the returned translation JSON. Alternatively, with Ollama running and
the selected model installed:

```powershell
& $Python "$Tools/translate_ocr_local.py" $Ocr --output $Translations --model 'qwen3:4b-instruct' --translation-style adaptive --review-mode selective
```

Close CapCut. Create a reusable template once with one ordinary video segment
and at least one styled text segment. Build a NEW project:

```powershell
& $Python "$Tools/build_capcut_project.py" $Ocr $Translations --video $Video --template-project "$env:LOCALAPPDATA/CapCut/User Data/Projects/com.lveditor.draft/OpenReel Template" --project-name 'clip01-localized' --background-cover-mode compact
```

Existing project names are refused, not overwritten. Review the render in
CapCut. Translation IDs/source text must correspond to the same OCR revision.
Compact backgrounds do not guarantee full Chinese text coverage.

## Batch, Cleaning and Tests

- Copy `run_ocr_batch_kf8.cmd` to `run_ocr_batch.local.cmd` in the same tools
  directory, then enable your jobs. The tracked batch has no enabled personal jobs.
- Likewise copy `build_capcut_projects_batch.cmd` to
  `build_capcut_projects_batch.local.cmd`, then configure template and jobs.
- Cleaning: run `run-video-clean-gpu.cmd VIDEO OCR_JSON --output NEW_VIDEO
  --engine propainter --device cuda:0 --fp16`. An existing `--inpaint-assets-zip`
  may be reused. No need to export frames/masks when only building subtitles.
- Smoke/regression: `./smoke.ps1`. This does not run heavy model inference.
- Detailed historical options: [tool README](tools/local-paddleocr-server/README.md).
  Machine-specific paths there are examples, not installation defaults.

## Next Development

Read [AGENTS.md](AGENTS.md), [Task/README.md](Task/README.md) and
[UPGRADE_PLAN.md](UPGRADE_PLAN.md). The next implementation starts only from a
user-approved task. No pull request is created without the user's instruction.

Film_Tool uses three CapCut helper modules and the canonical OCR script from
this repository read-only. Preserve these interfaces or coordinate a migration.
See [HANDOFF.md](HANDOFF.md) for the publication baseline and test scope.
