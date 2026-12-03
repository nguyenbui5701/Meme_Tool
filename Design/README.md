# Meme_Tool — Design v1.0
Status: PROPOSED / Owner approval pending. Date: 2026-12-03.
Baseline source: `ad593d9707af36c9116ae09ea833dc3559607377`.
Owner: repository owner. Maintainer: AI-SA. This is a design-only change, not implementation authorization.

## Reading order
1. Root AGENTS.md, HANDOFF.md, Task/README.md and the selected Task specification (when issued).
2. Design/REQUIREMENTS.md — scope and acceptance.
3. Design/UI.md — existing CLI experience and proposed improvement constraints.
4. Design/ARCHITECTURE.md — as-is map and target boundaries.
5. Design/AI_WORKFLOW_RULES.md — ownership, Git, review and cleanup.
6. Design/VERIFICATION.md — regression and release gates.
7. Design/ROADMAP.md — candidates and open decisions, not a task.

Root rules remain authoritative; this design supplements them. If conflict, stop and ask Owner to resolve in Git. Existing Task/TEMPLATE.md remains authoritative for task lifecycle. No active task is issued until relevant design and reproducible defect scope are approved. Design approval is not permission to implement unrelated backlog items.

## Design record
- D-001: preserve accepted OCR timing, geometry, IDs and default behavior. No rewrite.
- D-002: keep Windows-first CLI, optional manual/locally hosted translation and CapCut integration. No browser app.
- D-003: keep SA design and implementation work separate; local review worktrees outside the main checkout.
- D-004: phase upgrades by reproducible defect and bounded regression evidence. No speculative fixes.
- D-005: public Git is the coordination source, not a storage location for private videos, credentials or generated projects.
All decisions above are proposed except existing constraints documented in AGENTS.md. Owner approval via Git comment/commit referencing exact design SHA. SA records decisions and revised docs in Git.
