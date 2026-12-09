# 基础发布安排（历史记录）

以下保留2026年11月29日首次17组发布前的安排，不代表当前上传状态。代码和附件现已发布，当前为27个所选正式组合；统一入口见 [CURRENT_RESULTS.md](CURRENT_RESULTS.md)、`formal_experiments/current_results.json` 和 [MIGRATION.md](MIGRATION.md)。FR-MT Gen+GCAD只采用97.826087%（p85）。下文“未上传”“尚不存在”等均为当时状态，不能用来判断当前分支或结果。

本轮没有上传，也没有删除远端分支。

| 项目 | 目标 |
| --- | --- |
| 仓库 | `https://github.com/heyanggg/genGcad` |
| 发布分支 | `codex/smartgen-gcad-rasr` |
| Release tag | `smartgen-formal-17-portable-20261129` |
| 核心附件 | `smartgen-formal-17-core-20261129.zip` |
| 9组补充附件 | `smartgen-formal-17-gen-gcad-20261129.zip` |
| 本地附件目录 | `rasr_research/backups/` |
| 当前开发分支 | `codex/next-research`，保留原历史 |

2026-11-29 已通过只读远端列表确认：当前有 10 个分支，目标分支尚不存在。首次检查的 TLS 问题已通过仅本次使用 OpenSSL 后端解决，没有改全局 Git 设置。上传时仍会重新检查；若目标分支已被其他工作创建，先停下确认，不覆盖。

新分支第一次提交采用白名单干净快照，不直接推送本地全部历史。
Git保存代码、说明、17组报告/配置/日志与校验清单；同一Release的两个互补ZIP保存完整数据和模型。核心包含代码、共享资源与8组RaSR结果，补充包含9组Gen+GCAD结果；解压到同一目录恢复全部17组。
两个ZIP的SHA256、各自大小、合计大小与下载位置由打包程序另存根目录 `release.json`，避免自引用。旧的仅8组ZIP不再是本轮上传对象，不与新版混用。

上传全部17组正式实验：9组Gen+GCAD、8组Gen+GCAD+RaSR及必要共享资源。不传其他实验、legacy_code、B1/B2等无用中间样本、凭据、安装好的环境。
本地 17 组及历史材料仍保留，不为发布而删除。

等你确认网络合适并明确允许后才上传。上传工具默认拒绝，需要显式授权参数。
上传成功、核对远端代码与附件摘要后，再列出旧分支并按确认范围清理。
本轮不改 main、不强推、不改旧 Release，也不清理分支。
