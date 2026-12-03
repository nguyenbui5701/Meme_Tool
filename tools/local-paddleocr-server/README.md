# Local PaddleOCR Server

This helper runs OCR on your machine for the OpenReel Text Localization panel.
Frames are sent only to `http://localhost:8765/ocr`.

## Start on Windows

### CapCut text colors by role

Step 1 OCR is unchanged. In step 2, use the updated
`Prompt_dich_v1.3.3_translation_only.txt` (or the compatible updated V1.3.2 prompt).
Each translation now includes `segmentRole`. Local Ollama also exports this field.
Step 3 `build_capcut_project.py` applies colors automatically, with no new flag:

| segmentRole | Text color | Shadow |
| --- | --- | --- |
| `dialogue` | `#0090FF` | Off |
| `label` (name, title/relationship attached to a character) | `#000000` | Off |
| `title`, `warning`, `narration`, `caption` (editorial commentary) | `#F4C70F` | Black |

Classification is semantic: a spoken warning remains `dialogue`; an editorial
warning is `warning`. Name + role in a multiline character label stays `label`.
Character monologues, inner thoughts and self-narrated life stories are also
`dialogue` (blue), even with no listener. Reserve yellow `narration` for external
editorial narration/banners. Classify a persistent scene banner separately from
the character's changing lines; do not color an entire introduction yellow just
because it establishes the story. First-person grammar alone does not decide.
Font, background mode, timeline and Position X/Y paths are unchanged. Shadow
uses the native CapCut material and rich-text fields from the supplied draft.

Old translation files without `segmentRole` still build with the donor's colors
and a console warning. To recolor an existing translation without translating
again, add only `segmentRole` per item (manually or ask ChatGPT to classify using
the matching OCR JSON), preserving all IDs, sourceText and translatedText. Then
build a new project name; existing projects are not modified automatically.
Local translation cache policy was bumped so newly requested translations
include the updated classification. No new library is required.

### Server setup

```powershell
cd D:\Vibecode\Project1\test\openreel-video
py -3.10 -m venv .venv-paddleocr
.\.venv-paddleocr\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r tools\local-paddleocr-server\requirements.txt
python -m uvicorn server:app --app-dir tools/local-paddleocr-server --host 127.0.0.1 --port 8765
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv-paddleocr\Scripts\Activate.ps1
```

## Verify

```powershell
Invoke-RestMethod http://localhost:8765/health
```

Expected:

```json
{ "status": "ok" }
```

Then open OpenReel, capture a frame, select **Local PaddleOCR Server**, and click **Run OCR on captured frame**.

The first OCR request can be slow because PaddleOCR downloads and initializes language models.

## Step 1: OCR a Full Video to JSON

### Compact Credits and Label Rows

In `--tracking-mode keyframes --motion-profile smooth`, small book-title credits
and narrow vertical adaptation credits are excluded before caption grouping.
Large opening titles and ordinary dialogue mentioning a book remain eligible.
Use `--keep-small-title-watermarks` to retain these small credits.

A missing opening/closing parenthesis on a short role is repaired only when a
high-confidence name is aligned directly above it. Two short unbracketed rows
may form one label when their sizes, centers and very tight spacing agree.
This does not extend a role's lifetime from name-only observations. Static and
sensitive grouping retain their prior behavior.

Additional smooth-keyframe safeguards from the `test_kf8` audit:
- A credible full sentence wins over an inflated ROI glyph crop; a stray terminal
  book bracket on a shorter crop does not override the complete reading.
- Modest same-line overlap at sentence punctuation may be joined when row alignment and
  confidence agree. Low-confidence vertical crops spanning two clear rows are
  removed before grouping.
- Literal prefix/suffix fragments can join a moving caption at an internal
  occlusion boundary, with matching scale, lane and projected visible anchors.
  No gap is filled by this pass, and it does not join different shots.
- A separate pixel-verified reveal pass now shows the full canonical text from
  the first visible fragment, including short role labels. Full size requires
  at least two direct complete readings. It checks a surviving glyph against
  both grayscale and strict-edge templates through every missing frame and the
  next OCR endpoint. Only gaps of up to two frames can be filled; unavailable
  pixels, failed matching or a shot/lane change keep fragments separate. This
  pass runs only in smooth keyframe mode and does not run Paddle again.
  Early clipped boxes are reconstructed using their visible edge; the center
  can be outside the canvas. There is no object-occlusion mask in CapCut, so
  the complete Vietnamese sentence may render over the foreground occluder.
- Stable identical captions can bridge up to 0.8 seconds (still limited by
  `--max-bridge-gap-frames`) only after every missing frame passes verification.
  Gaps longer than 12 frames additionally require strong edge-template evidence.
- A weak single-glyph crop contained in a high-confidence complete row is not an
  extra layer. A crop mixing a small credit and a name is discarded only when
  independent detections of both parts support the separation.
- If both role parentheses disappear, nearby complete name/role observations
  in the same shot can establish membership. Both rows must still be detected
  in the current frame; absent or changed roles are never reconstructed.
- A moving caption may replace its clipped initial text with a longer literal
  prefix/suffix reading supported by at least two high-confidence direct OCR
  frames. Reused readings alone cannot promote text. Timing is unchanged.
- Long single-line captions also vote over direct readings inside each track,
  so an incorrect first reading need not persist for the whole banner. A
  correction needs at least three distinct direct OCR frames and 65% support
  among eligible high-confidence variants. Tracker/reused frames cannot vote.
- A partially occluded 3-4 character name can retain its full text when the
  literal 2+ character fragment overlaps the complete track in time and agrees
  with its projected geometry. Both tracks require high confidence; other lanes,
  different names, missing-frame gaps, and name/role blocks remain separate.

The local two-video acceptance command is `video/test_kf8/run_acceptance_kf9.cmd`
(relative to the workspace root). It writes new `video1_test_kf9.json` and
`video2_test_kf9.json`, never overwrites the KF8 files, and keeps LUT enabled.
For the follow-up residual fixes, use `video/test_kf8/run_acceptance_kf9b.cmd`.
It writes `video1_test_kf9b.json` and `video2_test_kf9b.json` without overwriting
KF9 results. Use translations made from the new JSON after acceptance, because
segment IDs can change. The optional 13-frame raw OCR probe is
`video/test_kf8/run_probe_kf9_residual.cmd`.
The subsequent consensus/name fix has a shorter verification command:
`video/test_kf8/run_acceptance_kf9c_focus.cmd` processes 21.5-26.5s of video 1
and 53-67s of video 2. Its `*.kf9c.focus.json` outputs are diagnostic ranges,
not complete timelines for translation or CapCut project creation.
To verify full-sentence reveal behavior, run
`video/test_kf8/run_acceptance_kf9d_reveal.cmd` (37.8-42s of video 1). It creates
`video1_test_kf9d.reveal.json` without changing earlier timelines. This focused
diagnostic is not a full translation input.
Generate fresh translations from these new JSONs: removed/merged segments change
OCR IDs, so old translations must not be matched just by ID.

### Detector Normalization (CPU)

The OCR CLI's `--det-normalization original|lut` defaults to `original`.
`run_ocr_batch_kf8.cmd` explicitly selects `lut` after the local A/B check below;
its video list and other settings are unchanged. To revert that batch, change
`--det-normalization lut` to `--det-normalization original` on its wrapper call.
The `lut` mode replaces only the detector instance's HWC
uint8 NormalizeImage operator with an OpenCV lookup table. The table is evaluated
using the installed Paddle operator for every byte value and channel, then
bit-checked on a second probe. No installed library files are edited. Float/PIL
inputs retain the original operator. Unsupported detector layouts stop with a
clear error rather than silently benchmarking the unoptimized path.

This keeps FP32, model weights, sampling, recognition/classifier batches and
tracking unchanged. It reduces CPU preprocessing work, not GPU memory limits.
To verify it on this machine, run the local `v6_2.mp4` A/B from the repo root:

```powershell
& tools\local-paddleocr-server\run_ocr_speed_v6_2.cmd
```

The default runs the first 60 seconds twice, both with sequential decoding and
the existing tracking optimization. Reports go to a new timestamped folder in
`video/24_9/audit_speed_kf8/`: `original.timeline.json`, `lut.timeline.json`, their
profiles, and `comparison.json`. No existing output is overwritten. The script
returns exit code 3 if the JSON differs. Use `--duration 30` for a shorter test or
`--full-video` for full coverage. CPU operator speedups are not end-to-end GPU
speedup claims; compare the complete timeline and wall time before adopting.

Measured on 2026-09-28, first 60 seconds of `v6_2.mp4`: original 424.30 seconds,
LUT 374.32 seconds (11.8% less total time). Timeline JSON matched exactly; both
runs made 2,534 OCR calls. Detector normalization fell from 68.46 to 5.00 seconds.
This validates the tested sample, not a guaranteed saving for every full video.

### Sequential Decoding (KF8)

The frame collector now defaults to `--frame-read-mode sequential`. Consecutive
samples (`--sample-step-frames 1`) reuse the decoder position instead of seeking
through the H.264 GOP again for every frame. The first frame, nonzero start times,
and non-consecutive samples still use an exact frame seek. OCR scale, sampling,
reuse decisions, recovery, and tracking settings are unchanged.

Use `--frame-read-mode seek` to select the previous reading behavior for an A/B
check. The change affects source decoding, not the quality/performance profile.

For the local `video/24_9/v2.mp4` test case:

```powershell
& .\run_ocr_speed_v2.cmd
```

This runs the first 60 seconds twice, in separate Python processes, with legacy
and sequential decoding. Reports and separate timeline JSON files go into a
new timestamped folder under `video/24_9/audit_speed_kf8/`. `comparison.json`
records exact JSON equality, the first differing JSON path if any, and profiled
wall times. `seek.profile.json` and `sequential.profile.json` include stage times;
nested inclusive times overlap and must not be added. Profiling adds overhead.
The original video and existing OCR JSON are not overwritten.

Measured on the first 60 seconds of `v2.mp4`: legacy seek took 490.59 seconds,
sequential decoding took 346.69 seconds (29.3% less time), with exactly equal
timeline JSON. This is a measured sample, not a full-video speed guarantee.

Smooth motion tracking also skips template matching when the existing selection
rules already guarantee that the direct OCR observation wins regardless of the
template result. Missing/uncertain observations and sensitive mode still use the
tracker. This does not change sampling, model precision, or OCR thresholds.

To benchmark an updated pipeline against a saved sequential result without
rerunning the old baseline:

```powershell
& .\run_ocr_speed_v2.cmd --mode sequential --baseline-dir "D:\Vibecode\Project1\video\24_9\audit_speed_kf8\20260927-123221-064699"
```

The video, range, and explicit settings must match the saved profile. New reports
are written to a new timestamped folder; `comparison.json` records exact JSON
equality and elapsed time. Historical comparisons can be affected by GPU load or
temperature, so use them as measurements rather than guaranteed speedups.

Use `--full-video` for the full A/B run, or `--mode sequential --full-video` to
profile the optimized full video once. The standalone `profile_ocr_kf8.py` also
accepts another video path, `--start-time`, and `--duration`.

`benchmark_ocr_decode.py` measures decoding without Paddle and compares SHA-256
of decoded pixels. On 270 frames across the start/middle/end of `v2.mp4`, seek
and sequential reads took 22.05s and 1.92s respectively, with zero pixel
mismatches. This is a sampled decoder benchmark, not an end-to-end OCR speedup
or a guarantee for every video codec. Regression tests also cover frame indices,
nonzero starts, sparse sampling, decode failure, OCR reuse, and scene cuts.

### Caption and Edge Corrections (KF8)

Enabled only by `--tracking-mode keyframes --motion-profile smooth` in the
canonical script. No changes to translation, background sizing, removal, or
the JSON segment schema. The `copy.py` implementation is not updated.

- Repeated adjacent glyphs are counted using their geometry, rather than
  removing a text suffix/prefix that actually belongs to a different glyph.
  A credible complete repeated row wins over an overlapping ROI partial.
  Child layers are trimmed only during overlap with the fuller repeated row.
- A tightly centered, short final row can join its longer caption. A wide
  heading near the top can retain a quotation-mark-sized gap within one row.
  Distant character labels still use the existing separation checks.
- Partial text at a horizontal edge anchors the full caption to the edge
  that remains visible. Old velocity cannot keep extrapolating a stationary
  partial name beyond the canvas. The original visible timing is retained.
- Short labels can survive a flash cut when freshly read at confidence >= .95
  and corroborated by the same nearby label within two frames. Reuse alone,
  a different location, or a long gap does not qualify. This does not merge
  shots or fill frames with no detection.
- A low-confidence, tall label can be re-read at +/-90 degrees without first
  knowing its correct name. At most two suspect regions and two angles each
  are attempted per fresh OCR frame. Replacement requires higher confidence
  and matching geometry. `--no-rotated-label-recovery` disables this as well as
  the existing KF7 recovery. Uncertain tall labels cannot join a broad heading.
- A Chinese caption followed by a symbol-only censored expression is not
  discarded merely because it contains `@`. Creator handles remain filtered.
  A wide, low-confidence, symbol-heavy row may also be re-read at 2x with angle
  classification disabled for that ROI only (at most two calls per fresh OCR
  frame). Replacement requires more recognized Chinese characters, confidence
  >= .90 with an improvement of .08, and matching geometry. This retry is also
  disabled by `--no-rotated-label-recovery`; normal captions are not re-read.

The log identifies `caption pipeline: KF8`. CPU replay tests cover the recorded
`long_vd1` detections. The four-frame GPU probe verified rotated-name recovery
and readable symbol-heavy captions without the angle classifier. Full-video
tracking and final CapCut export still need acceptance testing.
`video/test_v5/run_ocr_probe_long_kf8_recognition.cmd` runs
four targeted recognition frames without overwriting the original 26-frame
probe. `run_ocr_long_kf8_acceptance.cmd` writes a new `long_vd1_kf8.json` and
refuses to overwrite an existing result. Translate that new JSON; do not reuse
old translations by OCR ID after segment membership changes.

```powershell
python -m unittest test_ocr_kf8.py test_ocr_kf7.py test_ocr_kf6.py test_video_ocr_timeline_v4_smooth_fix3_no_flicker.py
```

### Tilted Labels (KF7)

The smooth keyframe profile now preserves Paddle's quadrilateral internally to
compare tilted rows in their local text axes. Final JSON boxes and CapCut
animation remain axis-aligned Position X/Y; no Rotation keyframes are added.

A role with a misread opening bracket, such as a book-title bracket followed by
a closing parenthesis, is normalized only when it forms a geometrically valid
pair with a high-confidence character name. This contextual pair can retain
role confidence down to 0.75 without lowering the global OCR/UI thresholds.

When a small label seen in the last three source frames disappears from OCR,
the pipeline may re-read a predicted ROI at 2x scale and up to three rotation
axes, testing both upright and upside-down polarity (at most six OCR calls per
missing label). It requires fresh recognition of the same text; it does not simply
extend the old bbox. History resets at a scene cut. At most three missing labels
are retried per sampled frame. Normal frames with all labels present incur no
additional OCR calls. Use `--no-rotated-label-recovery` to disable the extra work.
Decorative star markers lost during rotation are stabilized within the same
recent spatial track. Letters and digits are not discarded to force a match.
Older observations of an already visible label cannot trigger a duplicate ROI
recovery merely because that label has moved far from its old position.
In smooth tracking, a high-confidence fresh ROI recovery also takes precedence
over a lagging template match, preventing the recovered label from snapping
back to a background position after a missing read.

The log includes `roi_recovered` counts for missing-label recovery.
Static/sensitive modes and the translation/removal workflows are unchanged.

Regression command:

```powershell
python -m unittest test_ocr_kf7.py test_ocr_kf6.py test_video_ocr_timeline_v4_smooth_fix3_no_flicker.py
```

`video/test_v5/run_ocr_kf7_acceptance.cmd` reruns only videos 1 and 2, writing new
`.kf7.json` files without overwriting KF6 results. Translate the new IDs before
creating comparison exports. Video 3 is covered by the existing replay tests;
its source and outputs are not modified.

### Canonical Captions (KF6)

The canonical GPU wrapper enables the new caption fixes only with
`--tracking-mode keyframes --motion-profile smooth`. Static and sensitive
postprocessing retain their previous behavior. No translation, background,
ProPainter or output segment schema changes are required.

```powershell
tools\local-paddleocr-server\run-video-ocr-gpu.cmd `
  "D:\path\input.mp4" `
  --output "D:\path\input.kf6.json" `
  --tracking-mode keyframes --motion-profile smooth `
  --sample-step-frames 1 --ocr-scale 1.0
```

- Full-row detections are reconciled with crop fragments using text coverage,
  row geometry and character spacing, rather than confidence alone.
- Multiline captions compare individual row heights. Aligned name/parenthesized
  role labels can share one multiline ID; neighboring actors stay separate.
- Readable character labels use the active picture height instead of embedded
  black borders when applying the small-UI filter. Watermark exclusion remains.
- Short-name/role changes and line membership are protected during matching and
  voting. Reused frames have less voting weight than direct OCR observations.
- New or uncertain captions are rechecked after 3 source frames; clean stationary
  results are refreshed after 30 source frames. The sampling step still applies.
  This can cost more OCR calls than earlier versions but avoids indefinitely
  reusing an incomplete first read.
- Scene checks include the active picture and abrupt, spatially broad changes
  relative to recent frames. Genuine cuts split tracks before motion fitting.

These are geometry/tracking fixes, not a guarantee of correct Chinese spelling.
If every OCR pass reads a character incorrectly, it is not guessed from context.
Rotation animation remains outside the Position X/Y workflow.

CPU-only regression tests (including recorded detections from all 23 probe frames):

```powershell
cd tools\local-paddleocr-server
python -m unittest test_ocr_kf6.py test_video_ocr_timeline_v4_smooth_fix3_no_flicker.py
```

For the three local `video/test_v5` acceptance clips, run
`video/test_v5/run_ocr_kf6_acceptance.cmd` from the workspace. It writes separate
`vd1_test_v5.kf6.json`, `vd2_test_v5.kf6.json`, and `vd3_test_v5.kf6.json` files and
refuses existing outputs. Translate the new IDs again before comparing CapCut
exports; old translation files may no longer match the merged IDs.

### Legacy Static Command

Use this when you want PaddleOCR to produce the first-stage Chinese OCR timeline JSON for the manual ChatGPT translation workflow.

```powershell
cd D:\Vibecode\Project1\test\openreel-video
.\.venv-paddleocr\Scripts\Activate.ps1

python tools\local-paddleocr-server\video_ocr_timeline.py `
  "D:\youtube\xàm\vd3\source\meme\s18\s18_11.mp4" `
  --output "D:\youtube\xàm\vd3\source\meme\s18_11.paddleocr.timeline.json" `
  --openreel-output "D:\youtube\xàm\vd3\source\meme\s18_11.openreel.complete-ai.json" `
  --language ch `
  --sample-step-frames 2 `
  --ocr-scale 1.5
```

The canonical keyframe OCR script can optionally package every analyzed source
frame and its matching ProPainter mask without changing the JSON result:

```powershell
tools\local-paddleocr-server\run-video-ocr-gpu.cmd `
  "D:\path\input.mp4" `
  --output "D:\path\input.keyframes.gpu.timeline.json" `
  --inpaint-assets-zip "D:\path\input.inpaint-assets.zip" `
  --tracking-mode keyframes `
  --sample-step-frames 1
```

The ZIP layout is:

```text
input.inpaint-assets.zip
|-- manifest.json
|-- frames/
|   |-- 0000.jpg
|   |-- 0001.jpg
|   `-- ...
`-- masks/
    |-- 0000.png
    |-- 0001.png
    `-- ...
```

Each mask is a full-resolution black image. Final tracked OCR cover boxes are
white and include the normal 8 px cover padding plus 2 px inpaint padding by
default. A frame with no active OCR segment is completely black. Numbering is
relative to the packaged range and starts at `0000`; `manifest.json` records
the original source frame offset. For more than 9,999 packaged frames the
index width grows automatically so lexical and numeric order remain identical.

Frames use JPEG quality 95 by default to keep the archive practical. Use
`--inpaint-frame-format png` for lossless frames, or tune the rectangle with
`--inpaint-mask-extra-padding-px`. When `--start-time` / `--end-time` is used,
only that analyzed range is packaged. PaddleOCR still runs once; ZIP export is
a second video decode after tracking and does not perform OCR again. Omitting
`--inpaint-assets-zip` preserves the previous Step 1 behavior exactly.

Outputs:

- `*.paddleocr.timeline.json`: `type: "chinese-ocr-localization-timeline-v1"`. Send this to ChatGPT with your translation/CapCut prompt.
- `*.openreel.complete-ai.json`: optional OpenReel-compatible JSON with normalized `0..1` bboxes. This is useful for quick inspection inside OpenReel, but it has empty `translatedText` because this step does not translate.

Recommended options:

- `--sample-step-frames 2`: slow audit every 2 frames. Good balance for moving meme labels.
- `--sample-step-frames 1`: denser and more accurate for fast moving text, but slower.
- `--start-time 0 --end-time 10`: test only one short range before running the full video.
- `--ocr-scale 1.5`: upscale frames before OCR so tiny Chinese/Japanese/Korean text is easier to detect.
- `--det-limit-side-len 1920`: keep PaddleOCR detector input large enough for small text.
- `--det-db-thresh 0.25 --det-db-box-thresh 0.45`: keep more small-text boxes before postprocessing filters remove noise.
- `--no-reuse-unchanged-frames`: force OCR on every sampled frame. By default, visually unchanged frames reuse the previous OCR result to avoid thousands of redundant PaddleOCR calls.
- `--unchanged-frame-threshold 1.2`: lower this if short text changes are missed; raise it if the video is almost static and OCR is still too slow.
- `--block-vertical-gap-factor 1.35`: merge stacked Chinese lines into one segment using `\n`.
- `--min-region-contrast 14`: drop faint/ghost OCR text. Lower it if real low-contrast text is missed; raise it if faded background text still appears.
- `--no-small-text-roi-pass`: disable the extra lower-frame ROI OCR pass. It is enabled by default to catch tiny yellow CJK labels.
- `--small-text-roi-scale 2.0`: upscale lower-frame ROI crops before OCR.
- `--small-text-roi-every-frames 4`: run the extra small-text ROI pass every 4 source frames. Use `2` if tiny labels are still missed; use `8` if full-video OCR is too slow.
- `--max-line-width-ratio 0.68`: prevent same-row chain merges such as several character labels becoming one huge bbox.
- `--min-segment-detections 2`: drop OCR-only one-frame fragments. Bridge-generated gap-fill segments are still kept.
- `--max-bridge-gap-frames 60`: fill short OCR dropout gaps between similar moving labels using template matching.
- `--bridge-chunk-frames 8`: split a bridged gap into short static segments instead of creating keyframes.
- `--bridge-match-threshold 0.28`: minimum template-match score for bridge evidence.
- `--max-temporal-vote-gap-frames 90`: normalize nearby short OCR variants, for example `爸爸` / `爸备` / `备爸`.
- `--cover-padding-px 8`: padding around Chinese text for the later text-background cover.
- `--include-non-cjk`: include English/non-CJK detections. By default, only Chinese/Japanese/Korean detections are exported.

For a long video, start with a 10-second audit:

```powershell
python tools\local-paddleocr-server\video_ocr_timeline.py `
  "D:\youtube\xàm\vd3\source\meme\s18\s18_11.mp4" `
  --output "D:\youtube\xàm\vd3\source\meme\s18_11.first10.timeline.json" `
  --start-time 0 `
  --end-time 10 `
  --sample-step-frames 2 `
  --ocr-scale 1.5
```

If the result catches small text well, remove `--start-time` / `--end-time` and run the full video.
If you press `Ctrl+C`, the script writes a partial JSON from the frames already processed and marks `analysis.partial: true`.

For a short moving label dropout, test only that range first:

```powershell
python tools\local-paddleocr-server\video_ocr_timeline.py `
  "D:\Vibecode\Project1\video\tikgo.me-88960114.mp4" `
  --output "D:\Vibecode\Project1\video\tikgo.me-88960114.dropout-test.timeline.json" `
  --start-time 21.3 `
  --end-time 24.6 `
  --sample-step-frames 1 `
  --ocr-scale 1.0 `
  --max-bridge-gap-frames 60 `
  --bridge-chunk-frames 8
```

For videos with tiny yellow labels and accidental chain merges, use:

```powershell
python tools\local-paddleocr-server\video_ocr_timeline.py `
  "D:\Vibecode\Project1\video\tikgo.me-70314569.mp4" `
  --output "D:\Vibecode\Project1\video\tikgo.me-70314569.paddleocr.timeline.json" `
  --sample-step-frames 1 `
  --ocr-scale 1.0 `
  --small-text-roi-scale 2.0 `
  --small-text-roi-every-frames 4 `
  --bridge-chunk-frames 4 `
  --bridge-match-threshold 0.22 `
  --max-line-width-ratio 0.68 `
  --min-segment-detections 2
```

The default output remains static for compatibility:

- `tracking` is `"static"`.
- `bbox_keyframes` is `[]`.
- Moving labels are split into static cover segments when the configured thresholds are crossed.

## Optional Motion Keyframes

Use the canonical GPU wrapper with `--tracking-mode keyframes` to combine a
continuous moving text instance into one segment with linear position samples:

```powershell
tools\local-paddleocr-server\run-video-ocr-gpu.cmd `
  "D:\Vibecode\Project1\video\s23\test.mp4" `
  --output "D:\Vibecode\Project1\video\s23\test.keyframes.gpu.timeline.json" `
  --tracking-mode keyframes `
  --motion-profile smooth `
  --sample-step-frames 1
```

In keyframe mode:

- Static text still exports with `tracking: "static"` and no keyframes.
- Meaningful movement exports with `tracking: "keyframed"` and at least two
  `bbox_keyframes` containing absolute frame/time, text bbox, cover bbox,
  off-screen `motion_cover_bbox`, and confidence.
- `cover_bbox` remains clipped to the source frame for OpenReel compatibility.
  CapCut Position X/Y uses `motion_cover_bbox`, allowing a caption to move
  naturally through an edge instead of freezing at `x=0`.
- Previous text ROIs are checked independently before reusing an OCR result.
  A moving small label therefore forces a fresh OCR pass even when its pixels
  are too sparse to affect the whole-frame percentile.
- Moving observations are refined frame by frame with source-pixel template
  tracking, then passed through confidence-weighted constant-velocity smoothing.
  Disable this only for diagnosis with `--no-motion-template-tracking`.
- Position is smoothed and simplified. Fast paths at 12 px/frame or above use
  adaptive keyframes with at most 1 px interpolation error relative to the
  smoothed observations; slower paths use a 3 px target. Spacing cannot discard
  a point if it exceeds that budget, and there is no hard 10-keyframe cap.
  These budgets describe simplification, not the accuracy of the original OCR.
- Motion classification checks sustained local movement as well as overall
  displacement. A return trip, several direction changes, or a brief movement
  during a long stationary hold still gets keyframes. A large moving track is
  no longer frozen at its median position because its total reversal count is
  high. Isolated bbox spikes and small directionless jitter remain filtered.
- `--motion-keyframe-density adaptive` is the default. Use
  `--motion-keyframe-density every-frame` to emit one smoothed Position X/Y
  sample for every visible source frame while keeping one CapCut text segment.
- `--motion-profile smooth` is the default. It rejects directionless motion
  below 18 px and requires coherent movement for ambiguous 18-40 px paths.
- `--motion-profile sensitive` restores the previous 10 px span behavior when
  a source really contains subtle movement that the smooth profile suppresses.
- Creator handles such as `@username` containing CJK, and recognizable mixed
  CJK/meme-credit variants, are excluded before line/block grouping. This also
  excludes readable handles; use `--keep-watermark-handles` when they belong in
  the translation. No particular creator name is hardcoded. OCR confidence and
  full-bbox contrast alone cannot reliably identify low-opacity watermarks.
  When a handle overlaps a real caption, a local OCR pass on strong strokes
  attempts to recover the caption with its own source-coordinate bbox.
- The tiny-UI filter protects confident, centered dialogue lines, including a
  second subtitle line near small labels. Very small edge UI is still filtered.
- After artifact cleanup, stationary captions can bridge a dropout of up to
  12 frames when the text and shot agree and a nearby template match reaches
  0.80 in every missing frame. A hidden frame rejects the join. This pass also
  respects `--no-bridge-missing-text-gaps` and `--max-bridge-gap-frames`.
- Short same-text detections that overlap and follow the dominant path are
  absorbed into that track instead of becoming duplicate CapCut layers.
- Consecutive edge-clipped prefix/suffix OCR fragments on the same row are
  coalesced while still visible. A fully hidden gap or scene cut starts a new
  segment.
- Isolated one-character artifacts shorter than 9 sampled frames are removed
  in the smooth profile unless they belong to a coherent track. Longer
  medium/low-confidence items still use the 45% evidence threshold. Override
  with `--keep-low-evidence-single-char`, or tune
  `--single-char-min-duration-frames` and `--single-char-min-evidence-ratio`.
- Short labels up to three CJK/alphanumeric tokens are also removed when both
  duration and direct evidence are low. Tune this with
  `--short-label-min-duration-frames` and
  `--short-label-min-evidence-ratio`, or override it with
  `--keep-low-evidence-short-label`.
- Multi-frame transition clusters use a short stabilization window so an
  unreliable first bbox cannot create a rapid false intro movement. Tune the
  window with `--transition-settle-frames`.
- Stable banners can bridge an OCR dropout up to
  `--stationary-label-max-gap-frames`. A text covering at least 90% of a span
  that occupies 80% of the analyzed video can also become one static overlay
  across scene cuts when its position and size remain stable.
- Scene cuts, long unverified dropouts, changed text, and separate concurrent
  instances remain separate segments.
- `--openreel-output` exports matching normalized `motionSamples` for moving
  segments.

For a dense diagnostic export, add:

```powershell
--motion-keyframe-density every-frame
```

This increases the Position X/Y data substantially. It does not create one
text segment per frame.

## Package Step 1 For Another Windows PC

Build a transferable Step 1 bundle from the source PC:

```powershell
cd D:\Vibecode\Project1\test\openreel-video
powershell -ExecutionPolicy Bypass -File `
  tools\local-paddleocr-server\build-step1-portable.ps1
```

The command writes:

```text
dist\openreel-step1-ocr-windows.zip
dist\openreel-step1-ocr-windows.zip.sha256
```

By default the ZIP includes the Chinese PP-OCRv4 detection/recognition models
and angle classifier from `%USERPROFILE%\.paddleocr`, but it does not include a
virtualenv, Python, CUDA, cuDNN, or the NVIDIA driver. Those machine-dependent
components are installed after extraction with `setup-cpu.cmd` or
`setup-gpu-cu118.cmd`. Detailed Vietnamese instructions are included in
`README_VI.md` inside the ZIP.

To create a smaller bundle that downloads models on the target PC:

```powershell
powershell -ExecutionPolicy Bypass -File `
  tools\local-paddleocr-server\build-step1-portable.ps1 `
  -WithoutModels
```

To package both PaddleOCR and the ProPainter cleanup integration for another
Windows PC, run:

```powershell
powershell -ExecutionPolicy Bypass -File `
  tools\local-paddleocr-server\build-ocr-clean-portable.ps1
```

This writes `openreel-ocr-propainter-windows.zip` and its SHA256 file beside
the build script. The bundle contains the current OpenReel integration code
and Windows setup/run scripts only. Python environments, Paddle models,
ProPainter source/weights, CUDA, cuDNN, and FFmpeg are installed on the target
PC using the included `README_VI.md`.

Use `promp_translate_capcut_keyframe.txt` for the ChatGPT-to-CapCut step. Keep
the existing NO-KEYFRAME prompt for JSON generated without the tracking flag.

## Build A New CapCut Project From A Reusable Template

This workflow avoids creating a new CapCut project and importing the target
video by hand for every OCR run. Ollama translates text only; Python owns all
CapCut IDs, media references, tracks, timing, and Position X/Y keyframes.

Create one small reusable project in CapCut first:

1. Add exactly one ordinary video clip.
2. Set the desired canvas size.
3. Add at least one subtitle with the desired font/background style.
4. Close CapCut. Do not reuse this project while the builder is running.

For each target video:

1. Run PaddleOCR normally. New OCR files also record `video.source_path`,
   `video.source_file_size_bytes`, and `video.duration_microseconds`.
2. Translate the OCR JSON locally. This command does not read or create a
   CapCut draft:

```powershell
python tools\local-paddleocr-server\translate_ocr_local.py `
  "D:\video\vd_test_v2.json" `
  --output "D:\video\vd_test_v2.translations.vi.json" `
  --model "qwen3:4b-instruct" `
  --translation-style adaptive `
  --review-mode selective
```

   The default rules come from `Prompt_dich_v1.3.2_translation_only.txt`.
   Translation uses hierarchical context for long videos and selectively
   naturalizes uncertain or stiff dialogue. `adaptive` keeps serious scenes
   natural and uses meme wording only when the source supports it.
   `--review-mode all` reviews every row at extra runtime; `off` disables the
   second pass. The default `selective` leaves confident labels alone.

   Exit code `0` means every segment translated successfully. Exit code `3`
   still writes a complete file but one or more failed rows contain source-text
   fallback; their IDs are printed for rerun. Exit code `2` means no valid
   output was produced.
3. Close CapCut and install the generated project:

```powershell
python tools\local-paddleocr-server\build_capcut_project.py `
  "D:\video\vd_test_v2.json" `
  "D:\video\vd_test_v2.translations.vi.json" `
  --video "D:\video\vd_test_v2.mp4" `
  --template-project "$env:LOCALAPPDATA\CapCut\User Data\Projects\com.lveditor.draft\OpenReel Template" `
  --project-name "vd_test_v2-localized"
```

`--video` is always required. It may point to the original video or a
ProPainter-cleaned copy, but its width, height, FPS, frame count, duration, and
rotation must match the OCR input within one frame. The default destination is:

```text
%LOCALAPPDATA%\CapCut\User Data\Projects\com.lveditor.draft
```

The template is never changed. The command refuses to overwrite an existing
project, removes every old timeline layer/effect, keeps only the template's
canvas and subtitle style, creates a fresh local project identity, updates
`draft_content.json`, `draft_meta_info.json`, the timeline mirror and cover,
then installs the project atomically. Open CapCut again after the command
finishes. Use `--background-cover-mode ocr` when the Vietnamese native
background must follow the OCR cover geometry; the default is `compact`.

ChatGPT remains an optional alternative: give it the OCR JSON and
`Prompt_dich_v1.3.2_translation_only.txt`, then save the same translation JSON
schema. The project builder accepts either local or ChatGPT translation files.

If OCR is rerun, its segment IDs can change. A translation file made for an
older OCR run then fails with `Translation sourceText does not match OCR`.
The editor's warning about visually similar `）` and `)` does not itself mean
the JSON differs. Compare the actual source text for the reported ID.

For an older translation file whose source text is still present in the new
OCR, align rows before building the project:

```powershell
python tools\local-paddleocr-server\align_ocr_translations.py `
  "D:\video\current-ocr.json" `
  "D:\video\older-translations.json" `
  --output "D:\video\translations.aligned.json"
```

The new file keeps the existing Vietnamese translations and copies each
`sourceText` exactly from its matched current OCR segment. Matching first uses
exact text, then line spacing/bracket formatting and decorative star markers;
it never matches different Chinese words. Rows with no match retain Chinese
source text and are marked `needsReview: true`, with their IDs printed. Review
those rows before using the aligned file in CapCut. Exit code `3` means such
rows need review; `0` means all rows matched. The original file is untouched.

## Legacy: Translate Locally And Build A Draft Directly

`localize_capcut_draft.py` replaces the ChatGPT draft-generation step. It sends
only OCR text and nearby OCR context to a local Ollama model. Python, rather
than the model, creates every CapCut material, track, timeline range, and
Position X/Y keyframe.

Install Ollama on Windows, open a new terminal, and pull the recommended model:

```powershell
winget install Ollama.Ollama
ollama pull qwen3:4b-instruct
ollama list
```

Prepare the CapCut input before running the command:

1. Create or duplicate the target project inside CapCut.
2. Put the complete source video in that project. Its FPS and duration must
   match the PaddleOCR JSON; a project with a trimmed video is rejected.
3. Add one subtitle with the desired font and native background if the project
   does not already contain a localization subtitle.
4. Close CapCut before reading or replacing its `draft_content.json`.

Run local translation and deterministic draft generation:

```powershell
cd D:\Vibecode\Project1\test\openreel-video

python tools\local-paddleocr-server\localize_capcut_draft.py `
  "D:\Vibecode\Project1\video\s23\s23_7.keyframes.gpu.timeline.json" `
  "$env:LOCALAPPDATA\CapCut\User Data\Projects\com.lveditor.draft\s23_7\draft_content.json" `
  --output "D:\Vibecode\Project1\video\s23\draft_content.localized.json" `
  --model "qwen3:4b-instruct" `
  --safety-profile multi-platform `
  --background-cover-mode compact
```

The CLI loads `Prompt_dich_v1.3.2_translation_only.txt` by default. These rules require a
whole-video context pass, natural Vietnamese word order, consistent forms of
address, exact OCR source line counts, and capitalization at the start of every
Vietnamese line. Python also enforces capitalization and line-count consistency
after Ollama responds. To use another revision without editing the script, pass:

```powershell
--translation-rules "D:\path\Prompt_dich_custom.txt"
```

The translation rules content is part of the cache fingerprint. Editing the
rules automatically starts a new translation cache; `--no-cache` is not needed
for that case.

Choose one of three Vietnamese writing profiles with `--translation-style`:

- `adaptive` (default): V1.3.2 scene-dependent natural/meme localization.
- `natural`: fluent contextual Vietnamese without forced slang.
- `gen-z-meme`: freer Gen Z/internet-meme wording for Chinese cat meme videos,
  while preserving meaning, character relationships, line counts, and safety
  rules.

Generate the two versions to different output files:

```powershell
# Standard natural version
python tools\local-paddleocr-server\localize_capcut_draft.py `
  "D:\path\video.keyframes.gpu.timeline.json" `
  "D:\path\draft_content.original.json" `
  --output "D:\path\draft_content.natural.json" `
  --translation-style natural

# Gen Z / Vietnamese internet-meme version
python tools\local-paddleocr-server\localize_capcut_draft.py `
  "D:\path\video.keyframes.gpu.timeline.json" `
  "D:\path\draft_content.original.json" `
  --output "D:\path\draft_content.gen-z-meme.json" `
  --translation-style gen-z-meme
```

The Gen Z profile is defined in `Prompt_dich_gen_z_meme_v1.txt`. The selected
profile and its rule content are included in the cache fingerprint, so both
versions can be generated from the same OCR JSON without cache contamination.

The second positional argument must be an original draft that already opens on
this machine and contains `platform` and `last_modified_platform`. Do not use a
standalone ChatGPT JSON that lost those fields as the base draft.

By default, localization replaces every text layer already present in the input
draft. The original text is used as a style donor first, then its tracks and
materials are removed before localized OCR layers are added. Pass
`--keep-original-text` only when intentional original text must remain alongside
the localized layers.

`--background-cover-mode compact` is the default. It writes
`background_width=0`, `background_height=0`, removes fixed sizing, and lets the
background hug the translated text. Static single-line captions remain on one
line and are scaled down, no lower than 50%, when needed to stay inside the
video display area. Use `--background-cover-mode ocr` for the previous OCR-box
cover sizing, or `--background-cover-mode content` to preserve the donor's
background sizing.

If the original project has no suitable subtitle material, pass a separate
CapCut project as a style donor:

```powershell
python tools\local-paddleocr-server\localize_capcut_draft.py `
  "D:\path\video.keyframes.gpu.timeline.json" `
  "D:\path\original-project\draft_content.json" `
  --style-draft "D:\path\subtitle-template\draft_content.json" `
  --output "D:\path\draft_content.localized.json"
```

Use `--style-material-id MATERIAL_ID` when the donor draft contains several
different subtitle styles. The selected material must be linked to a text
segment so its segment and extra-material skeleton can also be cloned.

The default cache is stored under:

```text
%LOCALAPPDATA%\OpenReel\capcut-localization-cache
```

Successful batches are cached immediately. Re-running the same OCR/model/policy
continues from the cache. Use `--no-cache` to force a new translation.

The CLI flushes progress immediately. It reports cache hits, the current batch,
segment IDs, percent complete, batch duration, and an estimated remaining time.
While Ollama is still processing one request, a heartbeat is printed every 10
seconds so a long local inference does not look stuck. Change the interval with:

```powershell
--progress-interval-seconds 5
```

Use `--progress-interval-seconds 0` only when heartbeat output is not wanted.
Project files with many shot boundaries can require many sequential requests;
the current completed batch is written to cache before the next one starts.

The default Ollama context is `8192` so the V1.3.2 adaptive rules, scene context,
and structured response fit in one request. Long videos are summarized in
bounded chronological chunks and merged into a compact story/name/relationship
context before translation. Use a smaller `--num-context` only when memory is
more important than translation quality; values below 6144 may truncate rules.

To skip the optional project summary and start translating batches immediately:

```powershell
python tools\local-paddleocr-server\localize_capcut_draft.py `
  "D:\path\video.keyframes.gpu.timeline.json" `
  "D:\path\original-project\draft_content.json" `
  --output "D:\path\draft_content.localized.json" `
  --skip-project-context
```

Exit codes:

- `0`: every OCR segment was translated and the complete draft passed structural validation.
- `3`: the draft is complete, but one or more failed translations use the original Chinese text. The IDs are printed in the console.
- `2`: input, Ollama, CapCut schema, timing, or structural validation failed; no output draft is written.

The `multi-platform` profile preserves meaning while asking the local model to
soften explicit violence, self-harm, sexual content, drugs, gambling, and
targeted harassment. A deterministic post-pass also applies the required V1.3
Vietnamese censor spellings. This reduces text risk but cannot guarantee a
platform will accept the complete video, because platforms also evaluate audio,
images, and changing policy rules.

The CLI never overwrites an input file and does not create a review sidecar.
It prints translated, cached, censored, fallback, and review counts in the
console. After checking that `fallback=0`, back up the CapCut project and replace
only that project's `draft_content.json` with the generated output.

The keyframe prompt now writes the source OCR ID to `raw_segment_id`. After
ChatGPT creates `draft_content.json`, validate and repair the localization
layers before opening the draft in CapCut:

```powershell
python tools\local-paddleocr-server\validate_capcut_keyframe_draft.py `
  "D:\Vibecode\Project1\video\s23\test.keyframes.gpu.timeline.json" `
  "D:\Vibecode\Project1\video\s23\draft_content.json" `
  --output "D:\Vibecode\Project1\video\s23\draft_content.fixed.json" `
  --fix-keyframes `
  --fit-text
```

The validator:

- restores every OCR `bbox_keyframes` sample as matching CapCut Position X/Y
  items and sets the clip transform to the final sample;
- supports older drafts without `raw_segment_id` by matching exact timeline
  plus position, and stops instead of guessing if that match is ambiguous;
- keeps the original draft unchanged and writes a separate
  `*.validation.json` report;
- keeps text centers and motion paths fixed while shrinking text no lower than
  75%. Long text may be wrapped once. Unresolved edge/collision cases are
  listed for manual review.

### CapCut Project Identity And Incomplete AI Drafts

Do not open or drag a standalone `draft_content.json` from an arbitrary folder
into CapCut. Create or duplicate the target project inside CapCut first, close
CapCut, and replace only that project's `draft_content.json` under:

```text
%LOCALAPPDATA%\CapCut\User Data\Projects\com.lveditor.draft\PROJECT_NAME
```

The ChatGPT output must preserve the original draft's top-level `platform` and
`last_modified_platform` blocks. If they are missing, CapCut may report that the
project comes from an unusual path. Restore them from a project that opens on
the same machine:

```powershell
python tools\local-paddleocr-server\validate_capcut_keyframe_draft.py `
  "D:\Vibecode\Project1\video\s23\s23_7.keyframes.gpu.timeline.json" `
  "D:\Vibecode\Project1\video\s23\draft_content.json" `
  --reference-draft "$env:LOCALAPPDATA\CapCut\User Data\Projects\com.lveditor.draft\s23_7\draft_content.json" `
  --output "D:\Vibecode\Project1\video\s23\draft_content.fixed.json" `
  --fix-keyframes `
  --fit-text
```

Strict validation rejects a draft if ChatGPT omitted any OCR layers and prints
all missing `ocr_###` IDs. `--allow-missing-segments` can create a partial draft
for diagnosis, but that output is not a complete localization and should not be
used as the final project.

## Remove Source Text With ROI Inpainting

`remove_chinese_text.py` creates a clean source video from the original video
and its existing `*.gpu.timeline.json`. It does not run PaddleOCR again or
modify the timeline JSON. Static bboxes and moving `bbox_keyframes` are turned
into frame masks, split at scene boundaries, processed as small moving crops,
and composited back at the original resolution.

ProPainter is the default backend. Its official code and weights are licensed
for non-commercial use unless separate permission is obtained. Keep it in a
separate environment from PaddleOCR:

```powershell
git clone https://github.com/sczhou/ProPainter.git D:\Vibecode\Project1\test\openreel-video\propainter\ProPainter
py -3.10 -m venv D:\Vibecode\Project1\test\openreel-video\propainter\ProPainter\.venv
D:\Vibecode\Project1\test\openreel-video\propainter\ProPainter\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r D:\Vibecode\Project1\test\openreel-video\propainter\ProPainter\requirements.txt
```

Configure the checkout and its Python interpreter permanently for new command
prompts:

```powershell
setx PROPAINTER_ROOT "D:\Vibecode\Project1\test\openreel-video\propainter\ProPainter"
setx PROPAINTER_PYTHON "D:\Vibecode\Project1\test\openreel-video\propainter\ProPainter\.venv\Scripts\python.exe"
```

Open a new terminal after `setx`. The first ProPainter run downloads its
official checkpoints into the checkout's `weights` directory. FFmpeg and
FFprobe must also be available on `PATH`.

Run a ten-second benchmark before processing a long video:

```powershell
python tools\local-paddleocr-server\remove_chinese_text.py `
  "D:\path\input.mp4" `
  "D:\path\input.keyframes.gpu.timeline.json" `
  --inpaint-assets-zip "D:\path\input.inpaint-assets.zip" `
  --output "D:\path\input.clean.first10.mp4" `
  --engine propainter `
  --device cuda:0 `
  --fp16 `
  --start-time 0 `
  --end-time 10
```

After the benchmark succeeds, omit `--start-time` and `--end-time` for the
complete video:

```powershell
tools\local-paddleocr-server\run-video-clean-gpu.cmd `
  "D:\path\input.mp4" `
  "D:\path\input.keyframes.gpu.timeline.json" `
  --inpaint-assets-zip "D:\path\input.inpaint-assets.zip" `
  --output "D:\path\input.clean.mp4" `
  --engine propainter `
  --device cuda:0 `
  --fp16
```

The default `--performance-profile balanced` keeps one ProPainter worker alive
for the complete run, so RAFT, flow completion, and ProPainter are loaded only
once. It uses 48 core frames, 6 context frames on each side, at most 76,800
internal model pixels, `neighbor_length=5`, `ref_stride=15`, and an internal
`subvideo_length=20` suitable for the RTX 3050 Ti 4 GB. The worker writes only
the result frames needed by CLEAN; it does not encode ProPainter's two debug
videos for every chunk. Nearby sequential captions in the same vertical lane
are coalesced into one ROI. Persistent captions in separate lanes may also be
coalesced when their lifetimes substantially overlap. A quality guard rejects a
merge when model resizing would reduce active text below 20 pixels high. Use
`--no-coalesce-rois` to diagnose a visual regression.

A single caption wider than the 720-pixel ROI limit is divided into moving
horizontal tiles. The backend mask hides every source-text pixel visible inside
a tile crop, while the compositing mask applies only that tile. This prevents
adjacent characters from being copied back into the inpainted result. Model-size
results are resized in memory while composing the final video instead of writing
another full-size patch image for every frame. The output remains at the source
resolution. On CUDA OOM, the current chunk is split, retried at 57,600 pixels,
then routed through LaMa and finally OpenCV instead of abandoning the video.

Use `--performance-profile quality` for the old 20-frame chunk size while still
benefiting from the persistent worker. `--performance-profile fast` uses
64-frame chunks, 51,200 model pixels, and 12 RAFT iterations. Explicit
`--chunk-frames`, `--max-model-pixels`, or `--raft-iterations` values override
the selected profile. `--no-persistent-propainter` restores the legacy behavior
of starting the official CLI separately for each chunk and is intended only for
compatibility diagnostics.

The optional LaMa fallback uses `simple-lama-inpainting` in another isolated
environment:

```powershell
py -3.10 -m venv D:\AI\lama-env
D:\AI\lama-env\Scripts\Activate.ps1
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install simple-lama-inpainting
setx LAMA_PYTHON "D:\AI\lama-env\Scripts\python.exe"
```

Useful diagnostics:

```powershell
# Validate video/JSON and show scene-aware ROI tasks without processing.
python tools\local-paddleocr-server\remove_chinese_text.py `
  "D:\path\input.mp4" "D:\path\input.keyframes.gpu.timeline.json" `
  --output "D:\path\unused.mp4" --plan-only

# Keep generated crop frames, masks, and patches for inspection.
python tools\local-paddleocr-server\remove_chinese_text.py `
  "D:\path\input.mp4" "D:\path\input.keyframes.gpu.timeline.json" `
  --output "D:\path\input.clean.mp4" --keep-masks --work-dir "D:\path\clean-debug"
```

When `--inpaint-assets-zip` is supplied, CLEAN uses its white/black masks and
reads source pixels from the original MP4 so JPEG archive compression is not
introduced into the final video. ZIP processing defaults to the reliable full
rectangle with `--archive-mask-mode bbox`. Without a ZIP, `--mask-mode adaptive`
remains the default: it isolates contrast/edge components and falls back to the
padded OCR rectangle. `--archive-mask-mode hybrid` is available for experiments
but can leave bright outlined text behind. CLEAN expands archived masks by `8`
pixels by default to cover glow/outline that extends beyond the OCR rectangle;
override it with `--archive-mask-dilation-px N`. Moving masks also include the
tracked position up to three frames ahead (`--motion-mask-lookahead-frames 3`)
and two frames behind (`--motion-mask-lookbehind-frames 2`),
plus 16% horizontal safety padding per side
(`--motion-mask-width-padding-ratio 0.16`). These compensate for OCR geometry
lag and width underestimation on fast horizontal captions. Static tracks receive
16% horizontal safety padding (`--static-mask-width-padding-ratio 0.16`) because
they can contain a prefix/suffix missed by the consolidated OCR bbox. CLEAN also
pads mask timing by two frames (`--mask-timing-padding-frames 2`) to cover a
slightly late segment start or early end. Every OCR segment uses an independent
ROI by default, including static captions; wide captions are split into bounded
tiles only when they move. Static captions stay in one ROI to avoid tile seams;
`--tile-static-rois` enables the old tiled behavior. Use `--max-roi-width 0` or
`--no-isolate-segment-rois` only when comparing
against the legacy grouped ROI behavior. The old `--isolate-motion-rois` flag is
kept as a compatibility alias. Exit code `0` means the selected backend completed
every chunk, `3`
means a valid video was created with one or more fallback chunks, and `2` means
no valid output could be completed.
