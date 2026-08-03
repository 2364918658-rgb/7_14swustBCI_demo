# Issue tracker: 双轨（本地 Markdown + GitHub Issues）

本仓库的工单同时存在于两处，内容一致、状态以 GitHub 为准：

- **本地**：`.scratch/<feature-slug>/`（已被 `.gitignore` 忽略，不入库），供 agent 本地读写
- **GitHub**：`1656351159/metabci` 的 Issues（fork 已开启 Issues），供用户查看进度与验收

每张本地工单文件头部有 `**GitHub:** <issue URL>` 一行与 GitHub issue 对应；GitHub issue 标题带 `[ch4-NN]` 前缀与本地编号对应。工单完成时两边都要更新状态（GitHub 关闭 issue / 打勾，本地改 Status 行）。

## GitHub 侧约定

- 里程碑 `chapter4-ssvep` 聚合本特性的全部工单，用于看整体进度
- Triage 标签即 `triage-labels.md` 中的五个标签，已建在 fork 上
- Blocking 关系写在 issue 正文的 `## Blocked by` 一节，引用 issue 编号（如 `#2`）
- Spec 不入 GitHub，见本地 `.scratch/chapter4-ssvep/spec.md`

## 分支与合并约定（用户明确要求）

- **平常开发一律在功能分支**（如 `ch4/01-generator`），从 `docs/update-readme` 切出
- **不直接提交 main**；每个功能分支完成后开 PR 到 `main`
- **用户验收合格后才合并 PR**；agent 不自行合并

## 本地侧约定

- One feature per directory: `.scratch/<feature-slug>/`
- The spec is `.scratch/<feature-slug>/spec.md`
- Implementation issues are one file per ticket at `.scratch/<feature-slug>/issues/<NN>-<slug>.md`, numbered from `01` — never a single combined tickets file
- Triage state is recorded as a `Status:` line near the top of each issue file (see `triage-labels.md` for the role strings)
- Comments and conversation history append to the bottom of the file under a `## Comments` heading

## When a skill says "publish to the issue tracker"

双写：先写本地文件 `.scratch/<feature-slug>/issues/<NN>-<slug>.md`，再用 `gh issue create --repo 1656351159/metabci` 创建对应 issue（带 `[<feature>-NN]` 标题前缀、对应里程碑与 ready-for-agent 标签），并把 issue URL 回写到本地文件头部。

## When a skill says "fetch the relevant ticket"

优先读本地文件（路径或编号会由用户给出）；需要状态或验收记录时用 `gh issue view` 查 GitHub 对应 issue。

## Wayfinding operations

Used by `/wayfinder`. The **map** is a file with one **child** file per ticket.

- **Map**: `.scratch/<effort>/map.md` — the Notes / Decisions-so-far / Fog body.
- **Child ticket**: `.scratch/<effort>/issues/NN-<slug>.md`, numbered from `01`, with the question in the body. A `Type:` line records the ticket type (`research`/`prototype`/`grilling`/`task`); a `Status:` line records `claimed`/`resolved`.
- **Blocking**: a `Blocked by: NN, NN` line near the top. A ticket is unblocked when every file it lists is `resolved`.
- **Frontier**: scan `.scratch/<effort>/issues/` for files that are open, unblocked, and unclaimed; first by number wins.
- **Claim**: set `Status: claimed` and save before any work.
- **Resolve**: append the answer under an `## Answer` heading, set `Status: resolved`, then append a context pointer (gist + link) to the map's Decisions-so-far in `map.md`.
