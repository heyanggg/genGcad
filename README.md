# SmartGen GCAD RaSR

在 SmartGen 的行为数据生成流程中结合 GCAD 关系建模与 RaSR 多关系增强。

当前采用27组正式结果：9组 Gen+GCAD、9组 Gen+GCAD+RaSR、9组 Gen+RaSR，覆盖 SP、US、FR 的季节、时段和人数迁移。当前选择以 [current_results.json](formal_experiments/current_results.json) 和[当前正式结果说明](docs/CURRENT_RESULTS.md)为准；同一组合的旧记录仅作历史存档，不重复计为当前正式组。

## 所有项目任务的阅读入口

只读 `codex/smartgen-gcad-rasr` 分支。先读本 README、[方法与写作约定](docs/PAPER_WRITING_GUIDE.md)、[项目目录](project_directory.txt)，再按任务读源码、当前结果索引及所选组自己的配置、报告。可复制的[长期项目提示词](docs/PROJECT_CONVENTIONS.md)适用于所有项目工作，不只用于论文。表述上的收敛不代表算法代码已精简。

## 实验结果

<!-- CURRENT_RESULTS_TABLE -->
| 仓库场景 | Gen+GCAD F1 | Gen+RaSR F1 | Gen+GCAD+RaSR F1 |
|---|---:|---:|---:|
| SP-ST | 97.112156% | 96.483826% | 98.201936% |
| SP-DT | 98.442008% | 96.684613% | 99.128414% |
| SP-MT | 91.329480% | 93.491124% | 94.047619% |
| US-ST | 95.337463% | 95.746032% | 95.974543% |
| US-DT | 90.358710% | 97.019499% | 99.656652% |
| US-MT | 94.174615% | 92.199397% | 95.250816% |
| FR-ST | 96.174863% | 96.174863% | 98.876404% |
| FR-DT | 97.192445% | 98.499741% | 99.166667% |
| FR-MT | 97.826087% | 97.826087% | 98.360656% |
<!-- END_CURRENT_RESULTS_TABLE -->

仓库路径、配置和命令继续使用 ST／DT／MT，不重命名。论文正文、图表、图注和实验组名称使用 **ST／TT／NT**：DT→TT（时段迁移），MT→NT（人数迁移）。例如仓库FR-MT在论文中写FR-NT，US-DT写US-TT。

FR-MT Gen+GCAD 当前只采用 **97.826087%（p85）**；99.447514%记录不作为当前正式结果。US-DT完整模型采用 **99.656652%**，不是92.300557%。Gen+RaSR FR-ST采用 **96.174863%**，不要与完整模型FR-ST的98.876404%混淆。各组精确指标和正确文件路径均在当前索引中；分数相同不代表数据、模型或配置相同。

## 项目结构

```text
SmartGen/                         # TSS、SSC、GSS、TOF、GCAD与RaSR核心代码
rasr_research/
├── pipeline/                     # 源序列准备、SSC与Codex生成
├── evaluation/                   # 检测器训练、校准与结果核验
├── support/                      # 正式实验仍依赖的公共协议与校验
└── archiving/                    # 正式结果登记与归档
tools/                            # 结果整理和受控上传工具
formal_experiments/
├── current_results.json / current_directory.txt  # 当前27组所选结果
├── results.json / index.html / directory.txt      # 原基础快照，历史索引
├── Gen_GCAD/                     # 9组正式实验
├── Gen_GCAD_RaSR/                # 9组，每组包含报告、配置、数据与模型
├── Gen_RaSR/                     # 9组正式消融实验
├── current/                      # 当前正式选择的阅读视图，不复制数据或模型
├── datasets/                     # 正式实验所需的共用数据与语义向量
└── _internal/                    # 运行记录及文件校验清单
```

## 数据与模型

GitHub 仓库保存代码、报告、指标和配置。已有17组基础包保持不变，FR-MT 使用新增补充包保存：

- 基础 Release `smartgen-formal-17-portable-20261129`：下载 `smartgen-formal-17-core-20261129.zip` 和 `smartgen-formal-17-gen-gcad-20261129.zip`。
- FR-MT Release `smartgen-formal-18-fr-mt-20261129`：下载 `smartgen-formal-18-fr-mt-20261129.zip`。

上述三个包用于恢复基础快照和共用数据，不代表当前正式选择只有18组。当前还需 FR-MT Gen+GCAD p85 的小补充包、US-DT完整模型更新包，以及9组Gen+RaSR增量包；下载元数据和复评入口见[迁移指南](docs/MIGRATION.md)及[当前正式结果说明](docs/CURRENT_RESULTS.md)。已有附件不必重复下载，代码与结果分开保存。

仓库 `heyanggg/genGcad`，发布分支 `codex/smartgen-gcad-rasr`。只 clone 不含大文件。将三个ZIP放到项目上一级目录，在项目根目录执行：

```bash
python tools/restore_incremental.py --metadata release.json --directory ..
python smartgen.py verify --full
```

恢复器会先校验三个包，只更新清单中明确记录的旧版文件；不覆盖无法识别的本地修改。已经恢复17组的电脑可添加 `--increment-only`，只校验现有数据并读取新补充包，不需要保留或重新下载两个旧ZIP，详见 [FR-MT补充包说明](docs/FR_MT_RELEASE.txt)。

## 使用

流程：真实源数据 → TSS → RaSR C/T/S 插入与替换 → SSC → Codex 生成 → TOF → 异常检测。

先用 `formal_experiments/current_results.json` 定位所选组：`report.txt`查看报告，`result.json`查看指标；配置可能名为`config.json`、`portable.json`或`recipe.json`，按索引记录读取，不根据旧目录默认值猜测。原始数据只有正常行为；异常测试沿用SmartGen上游构造样本，不描述为实采攻击。

[项目代码目录](project_directory.txt)按功能列出保留代码与入口。旧探索、非正式试验和旧发布包已整理到项目外的本地归档；当前测试仍需的两个历史辅助模块保留在 legacy_code。归档位置、恢复方式与清理范围见[本地项目整理说明](docs/LOCAL_CLEANUP.md)。

统一入口（不带子命令只显示帮助，不会自动实验）：

```bash
python smartgen.py --help
python smartgen.py status
python smartgen.py doctor
python smartgen.py verify --full
```

旧电脑沿用现有环境，不重装。新电脑推荐 WSL2/Linux，在项目根目录安装一次：

```bash
conda env create -f environment.yml
conda activate smartgen-rasr
python smartgen.py evaluate --scenario SP-ST --limit 32 --output runs/restore-check.json
```

最后一条仅加载已有检测器做恢复检查，不训练、不生成。`smartgen.py status/evaluate`的基础配置仍保留历史版本；FR-MT Gen+GCAD、US-DT完整模型及Gen+RaSR的当前复评请使用索引中的入口。新运行统一写入`runs/`，不覆盖正式数据；生成必须明确授权并指定预算。

- [换电脑恢复指南](docs/MIGRATION.md)：下载、安装、恢复、检查、故障处理及可选离线环境搬迁。
- [完整命令手册](docs/COMMANDS.md)：复用数据继续训练、完整 B3、预算、输出目录。
- [基础包发布安排](docs/PUBLICATION.md)：历史发布记录；当前27组的恢复与选择以迁移指南和当前结果索引为准。

基础流程与命名参考 [SmartGen](https://github.com/horizonsinzqs/SmartGen)。

<!-- US_DT_COMPLETE_UPDATE -->
## US-DT 完整模型正式更新

当前采用99.656652%，旧记录保留。配置、报告和恢复入口见[当前结果说明](docs/CURRENT_RESULTS.md)与[US-DT恢复说明](docs/US_DT_UPDATE.txt)。

<!-- GEN_RASR_FORMAL -->
## Gen+RaSR 正式消融实验

收录9组Gen+RaSR所选正式实验，见[当前结果索引](formal_experiments/current_results.json)和[恢复与复评说明](docs/GEN_RASR.md)。报告、配置和代码直接在分支中阅读，数据与模型在已发布的Release附件中。
