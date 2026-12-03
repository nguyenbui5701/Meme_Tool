# AI collaboration rules — v1.0 (proposed)
Root AGENTS.md and Task/README.md remain binding. No automatic PR or deployment. Owner explicitly approves each task and requests PR after local acceptance; no self-merge.

| Role | Ownership |
|---|---|
| Owner | scope/requirements decisions, local acceptance, PR request, merge/release |
| AI-SA | Design/**, Task specifications, architecture decisions, independent PR review and task closure; no production-code edits by default |
| Codex AI Code | single integration owner, local checkout, environment, assembly, regression, deployment only if agreed, final commit and requested PR |
| ChatGPT AI Code | bounded individual files/tests on delegated branch; static verification and clear limits; no touching Codex working tree or overlapping ownership |

## Git workflow
- SA creates/updates Design and commits/pushes each coherent revision; prefer sa/design-* branch for proposed changes. Owner approves exact SHA in Git, then integrates via Owner-authorized method. No task implementation from draft design.
- After approval SA creates Task/TASK-NNN-short-name.md with design SHA, source baseline SHA, read list, defect repro, exact allowed files, non-goals, child assignments, contracts, acceptance, test commands, rollback and status. Commit and publish spec; implementation needs Owner GO. Existing Task template and lifecycle remain.
- Codex creates task/<id>-<short-name> from accepted baseline (including approved task). For separate ChatGPT work, use task/<id>-<short-name>-part-<n> from pinned integration base. Codex assigns disjoint paths, dependencies and interface; ChatGPT returns commit SHA/file list/test evidence. Codex reviews, integrates (e.g. cherry-pick), resolves conflicts, runs full agreed smoke and reports.
- Before writes inspect branch/head/diff, preserve user edits, do not force-push/reset or overwrite others. No two agents edit same file simultaneously. Any shared-file change returns to Codex or needs explicit reassignment.
- Git is coordination record. Use concise task/PR comments: role, task ID, base/head SHA, status, paths, commands and result, limits/blockers, next owner. Read only relevant docs/files and targeted diffs to reduce tokens; do not reread full OCR script blindly or paste big logs.
- No private media, API keys, model weights, generated CapCut projects, caches or user paths/logs in public Git. Provide sanitized reports or local references.

## Review isolation
Canonical local directory name: ReviewPR (not 'Review PR'), sibling to implementation repo, not tracked in Git. Example from repo root in PowerShell, after user requested PR:
```powershell
git fetch origin refs/pull/<N>/head
git worktree add --detach ../ReviewPR/Meme_Tool-PR-<N>-<shortSHA> <exact-reviewed-head-SHA>
```
Verify FETCH_HEAD equals PR head SHA; pin base SHA too. Never checkout reviewer changes in Codex working tree. Use read-only review except isolated test outputs. If remote-only connector is available, inspect exact-SHA files/diffs and disclose no actual local checkout or runtime test; do not claim checkout happened.
SA posts review anchored to head SHA: scope and architecture, blocking findings with file/line and reproduction, nonblocking suggestions, tests independently run vs reported, remaining risk and verdict. Re-review latest head after any change. GitHub APPROVE/REQUEST_CHANGES if permitted; if own-account review forbidden use clear top-level comment with verdict, not fake approval.
- BLOCK / REQUEST_CHANGES for P0/P1, unmet acceptance gate, timeline regression or critical missing evidence. Keep review worktree and Task; append numbered corrective work and acceptance criteria to Task, commit/push via SA branch. No merge.
- PASS / APPROVE when mandatory gates satisfied and no blocking findings. Post review first; record PR URL/head SHA, residual risk and closure in Git (PR comment or Design decision record). Remove only clean SA-owned worktree via git worktree remove <exact-path> (no --force). If unavailable/dirty, report and preserve. Delete only matching active Task spec in an explicit SA cleanup commit after verdict and verified durable PR record; preserve Task/README.md, TEMPLATE.md and unrelated tasks. Coordinate cleanup branch with Owner/Codex so task isn't resurrected by merge; if unsafe to delete yet, mark closure pending and report why. Never delete implementation repo or user files.
- Owner alone decides merge. If HEAD changes after review, acceptance invalid until re-reviewed. Preserve previous passing commits for rollback; no automatic deployment or retries outside task.
