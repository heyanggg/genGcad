# Gen+RaSR 正式消融实验

Gen+RaSR 保留 SmartGen 的 TSS、SSC、GSS、生成和 TOF，以及 RaSR C/T/S 插入替换增强，不向生成提示加入 GCAD 方向关系。本目录仅收录所选正式组；其他尝试留在本地。

本系列9组与另外两种方法共同构成当前27组，统一阅读入口为 `formal_experiments/current_results.json` 和 [CURRENT_RESULTS.md](CURRENT_RESULTS.md)。下表、路径及命令保留仓库ST/DT/MT标识；论文使用ST/TT/NT，DT→TT、MT→NT，不重命名目录。

| 场景 | F1 |
| --- | --- |
| SP-ST | 96.483826% |
| US-ST | 95.746032% |
| FR-ST | 96.174863% |
| SP-MT | 93.491124% |
| US-MT | 92.199397% |
| FR-MT | 97.826087% |
| SP-DT | 96.684613% |
| US-DT | 97.019499% |
| FR-DT | 98.499741% |

结果、报告和配置在 `formal_experiments/Gen_RaSR/<场景>/`。FR-ST 使用用户指定的96.174863%，不是98.876404%的其他记录。具体运行设置保存在各组 `recipe.json`、`calibration.json` 和 `selection.json`，原记录不覆盖；`portable.json` 给出同一所选结果的可迁移资产位置。

## 换电脑恢复

先按主 README、根目录 `release.json` 和 `docs/MIGRATION.md` 恢复原18组共用数据并准备同一软件环境。已经恢复过的电脑无需重复下载原附件。

从 `formal_experiments/Gen_RaSR/release.json` 列出的链接下载按场景划分的增量 ZIP，放在项目目录上一级。代码与报告直接位于 `codex/smartgen-gcad-rasr` 分支，附件只放独立生成原件、所选模型和数据；无需重新调用生成服务。

```text
python tools/gen_rasr_release.py restore --directory .. --check-only
python tools/gen_rasr_release.py restore --directory ..
python tools/gen_rasr_release.py verify
```

恢复会先检查所有附件的大小、SHA256和路径。相同文件跳过，未知本地改动不会覆盖。`bundle-manifest.json` 是本增量的逐文件清单；旧 `assets.json` 保留本机历史来源，不代表要下载那些历史探索目录。

## 复评所选正式结果

在原有 PyTorch 环境运行，输出文件使用尚不存在的新路径：

```text
python tools/gen_rasr_release.py replay --scenario SP-ST --device cuda --output runs/sp-st-formal-replay.json
python tools/gen_rasr_release.py replay --scenario US-ST --device cuda --output runs/us-st-formal-replay.json
python tools/gen_rasr_release.py replay --scenario FR-ST --device cuda --output runs/fr-st-formal-replay.json
python tools/gen_rasr_release.py replay --scenario SP-MT --device cuda --output runs/sp-mt-formal-replay.json
python tools/gen_rasr_release.py replay --scenario US-MT --device cuda --output runs/us-mt-formal-replay.json
python tools/gen_rasr_release.py replay --scenario FR-MT --device cuda --output runs/fr-mt-formal-replay.json
python tools/gen_rasr_release.py replay --scenario SP-DT --device cuda --output runs/sp-dt-formal-replay.json
python tools/gen_rasr_release.py replay --scenario US-DT --device cuda --output runs/us-dt-formal-replay.json
python tools/gen_rasr_release.py replay --scenario FR-DT --device cuda --output runs/fr-dt-formal-replay.json
```

复评读取各组自己的所选模型、阈值与测试集，核对保存的预测，不生成、不训练、不修改原结果。根目录原18组发布索引和正式记录保持不变；Gen+RaSR使用独立索引与增量附件。

US-DT 当前所选完整模型 F1 为99.656652%，见 `formal_experiments/selected_updates.json` 和 `docs/US_DT_UPDATE.txt`。旧92.300557%完整组及消融组原始执行汇总均保留，消融组的 `comparison-reference.json` 明确记录此次用户选定的新完整模型对照。
