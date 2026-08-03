# MetaBCI

## Agent skills

### Issue tracker

双轨：本地 `.scratch/<feature-slug>/`（gitignored）+ GitHub `1656351159/metabci` Issues（里程碑 `chapter4-ssvep`），状态以 GitHub 为准。分支约定：功能分支开发 → PR 到 `main` → 用户验收后合并。See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the five default triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout: one `CONTEXT.md` at the repo root plus `docs/adr/`, created lazily by `/domain-modeling`. See `docs/agents/domain.md`.
