# SmartGen GCAD RaSR

在 SmartGen 的行为数据生成流程中结合 GCAD 关系建模与 RaSR 多关系增强。

本项目收录18组正式实验：9组 Gen+GCAD 和9组 Gen+GCAD+RaSR，覆盖 SP、US、FR 数据集的季节、时段和人数迁移任务。报告、配置、数据和模型随可迁移版保存；FR-MT 收录原始 B3 的 F1 98.3607% 结果。

## 论文撰写入口

根据本分支撰写论文前，请先阅读 [论文写作约定](docs/PAPER_WRITING_GUIDE.md)。GCAD 方法部分按原论文前三模块组织，交代必要的行为数据与预测器适配，不把工程开关和附加筛选逐项扩写成方法模块或实现设置清单。本约定仅收敛论文结构，现有算法和正式实验记录保持不变。

## 实验结果

| 场景 | Gen+GCAD F1 | Gen+GCAD+RaSR F1 | 变化（百分点） |
|---|---:|---:|---:|
| SP-ST | 97.112156% | [98.201936%](formal_experiments/Gen_GCAD_RaSR/SP-ST/report.txt) | +1.089781 |
| SP-DT | 98.442008% | [99.128414%](formal_experiments/Gen_GCAD_RaSR/SP-DT/report.txt) | +0.686406 |
| SP-MT | 91.329480% | [94.047619%](formal_experiments/Gen_GCAD_RaSR/SP-MT/report.txt) | +2.718139 |
| US-ST | 95.337463% | [95.974543%](formal_experiments/Gen_GCAD_RaSR/US-ST/report.txt) | +0.637079 |
| US-DT | 90.358710% | [92.300557%](formal_experiments/Gen_GCAD_RaSR/US-DT/report.txt) | +1.941846 |
| US-MT | 94.174615% | [95.250816%](formal_experiments/Gen_GCAD_RaSR/US-MT/report.txt) | +1.076201 |
| FR-ST | 96.174863% | [98.876404%](formal_experiments/Gen_GCAD_RaSR/FR-ST/report.txt) | +2.701541 |
| FR-DT | 97.192445% | [99.166667%](formal_experiments/Gen_GCAD_RaSR/FR-DT/report.txt) | +1.974222 |
| FR-MT | 99.447514% | [98.360656%](formal_experiments/Gen_GCAD_RaSR/FR-MT/report.txt) | -1.086858 |

ST：冬季→春季；DT：白天→夜间；MT：单人→多人。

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
├── results.json / index.html / directory.txt
├── Gen_GCAD/                     # 9组正式实验
├── Gen_GCAD_RaSR/                # 9组，每组包含报告、配置、数据与模型
├── datasets/                     # 正式实验所需的共用数据与语义向量
└── _internal/                    # 运行记录及文件校验清单
```

## 数据与模型

GitHub 仓库保存代码、报告、指标和配置。已有17组基础包保持不变，FR-MT 使用新增补充包保存：

- 基础 Release `smartgen-formal-17-portable-20261129`：下载 `smartgen-formal-17-core-20261129.zip` 和 `smartgen-formal-17-gen-gcad-20261129.zip`。
- FR-MT Release `smartgen-formal-18-fr-mt-20261129`：下载 `smartgen-formal-18-fr-mt-20261129.zip`。

新电脑需要三个包；已恢复17组的电脑只需补充第三个包。完整文件清单、下载地址及SHA256见根目录 `release.json`。本次只上传指定的FR-MT原始结果，不包含后续尝试。项目代码与结果分开保存。

仓库 `heyanggg/genGcad`，发布分支 `codex/smartgen-gcad-rasr`。只 clone 不含大文件。将三个ZIP放到项目上一级目录，在项目根目录执行：

```bash
python tools/restore_incremental.py --metadata release.json --directory ..
python smartgen.py verify --full
```

恢复器会先校验三个包，只更新清单中明确记录的旧版文件；不覆盖无法识别的本地修改。已经恢复17组的电脑可添加 `--increment-only`，只校验现有数据并读取新补充包，不需要保留或重新下载两个旧ZIP，详见 [FR-MT补充包说明](docs/FR_MT_RELEASE.txt)。

## 使用

流程：真实源数据 → TSS → RaSR C/T/S 插入与替换 → SSC → Codex 生成 → TOF → 异常检测。

各组的 `report.txt` 查看结果，`result.json` 保存完整指标，`config.json` 保存运行参数，`files.json` 列出数据和模型。

[项目代码目录](project_directory.txt)按功能列出保留代码与入口。本地历史代码单独放在 legacy_code，不随17组正式实验上传。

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

最后一条仅加载已有检测器做恢复检查，不训练、不生成。新运行统一写入 `runs/`，不覆盖正式数据。Codex 生成必须显式允许并指定调用预算。

- [换电脑恢复指南](docs/MIGRATION.md)：下载、安装、恢复、检查、故障处理及可选离线环境搬迁。
- [完整命令手册](docs/COMMANDS.md)：复用数据继续训练、完整 B3、预算、输出目录。
- [17组基础包发布安排](docs/PUBLICATION.md)：保留基础包的分支与附件记录；当前18组增量恢复见上述补充包说明。

基础流程与命名参考 [SmartGen](https://github.com/horizonsinzqs/SmartGen)。


<!-- US_DT_COMPLETE_UPDATE -->
## US-DT 完整模型正式更新

当前所选完整模型 F1 为 **99.656652%**，旧92.300557%记录保留。先读[正式更新索引](formal_experiments/selected_updates.json)与[恢复说明](docs/US_DT_UPDATE.txt)。

<!-- GEN_RASR_FORMAL -->
## Gen+RaSR 正式消融实验

收录8组Gen+RaSR所选正式实验，见[结果汇总](formal_experiments/Gen_RaSR/results.json)及[恢复与复评说明](docs/GEN_RASR.md)。报告、配置和代码可直接阅读；数据与所选模型按组存放于本目录release.json列出的Release附件。原18组记录不变。
