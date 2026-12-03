# Upgrade Backlog (Not Authorization to Implement)

Baseline: current canonical OCR, translation-only and deterministic CapCut flow.

1. Capture accepted short clips/expected OCR as private local acceptance fixtures;
   keep synthetic/probe JSON regressions in Git, not copyrighted media.
2. Improve installation diagnostics and environment portability without changing
   OCR/model parameters. Measure before changing performance defaults.
3. Formalize the OCR/translation/CapCut helper contracts used by Film_Tool;
   add compatibility tests before a breaking change.
4. Address tracking/edge/multiline bugs only from a reproducible task and compare
   static/moving captions, scene cuts, timing and IDs against the baseline.
5. Add CI for CPU smoke tests; keep GPU inference and CapCut rendering as explicit
   user acceptance gates. No automatic publish/deploy workflow in this snapshot.

Each item needs a task in `Task/` with inputs, non-goals, acceptance and rollback.
