# Upgrade roadmap — proposed, NOT authorization
Phase 0: establish Design and collaboration workflow. Owner approves design SHA. No production changes.
Phase 1: collect actual small bugs from Owner, prioritize one defect or cohesive set; freeze golden local examples, select targeted tests. Issue TASK-001 only after defect scope/design is agreed. No model inference required just for docs.
Phase 2: fix approved defect in smallest component; Codex integrates and tests. ChatGPT produces independent files only when beneficial. Owner accepts actual local output, explicitly requests PR; SA reviews.
Phase 3: repeat defect-driven cycle. Candidate improvements from UPGRADE_PLAN.md: install diagnostics, revision/contract verification, CPU CI, performance profiling only with evidence. Consider output collision guard and alignment ambiguity only after repro and design approval. No change to OCR/timeline quality by default.
Phase 4: consider CLI ergonomics or optional thin native controller only if requested; no browser UI in scope.

Open decisions: list actual defects and examples; whether golden private clips are available; accepted baseline local environment/CapCut version; whether each proposed improvement is desired. Owner may approve governance now without approving future implementation. No active task file created yet because requirement and task design are not closed; existing Task/README.md and TEMPLATE.md already exist.
