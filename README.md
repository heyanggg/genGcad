# SmartGen GCAD RaSR

在 SmartGen 的行为数据生成流程中结合 GCAD 关系建模与 RaSR 多关系增强。

本项目发布17组正式实验：9组 Gen+GCAD 和8组 Gen+GCAD+RaSR，覆盖 SP、US、FR 数据集的季节、时段和人数迁移任务。全部组的报告、配置、数据和模型均随迁移版保存。

## 实验结果

| 场景 | Gen+GCAD F1 | Gen+GCAD+RaSR F1 | 提升（百分点） |
|---|---:|---:|---:|
| SP-ST | 97.112156% | [98.201936%](formal_experiments/Gen_GCAD_RaSR/SP-ST/report.txt) | +1.089781 |
| SP-DT | 98.442008% | [99.128414%](formal_experiments/Gen_GCAD_RaSR/SP-DT/report.txt) | +0.686406 |
| SP-MT | 91.329480% | [94.047619%](formal_experiments/Gen_GCAD_RaSR/SP-MT/report.txt) | +2.718139 |
| US-ST | 95.337463% | [95.974543%](formal_experiments/Gen_GCAD_RaSR/US-ST/report.txt) | +0.637079 |
| US-DT | 90.358710% | [92.300557%](formal_experiments/Gen_GCAD_RaSR/US-DT/report.txt) | +1.941846 |
| US-MT | 94.174615% | [95.250816%](formal_experiments/Gen_GCAD_RaSR/US-MT/report.txt) | +1.076201 |
| FR-ST | 96.174863% | [98.876404%](formal_experiments/Gen_GCAD_RaSR/FR-ST/report.txt) | +2.701541 |
| FR-DT | 97.192445% | [99.166667%](formal_experiments/Gen_GCAD_RaSR/FR-DT/report.txt) | +1.974222 |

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
├── Gen_GCAD_RaSR/                # 8组，每组包含报告、配置、数据与模型
├── datasets/                     # 17组所需的共用数据与语义向量
└── _internal/                    # 运行记录及文件校验清单
```

## 数据与模型

GitHub 仓库保存代码、报告、指标和配置。同版本 Release 的两个互补ZIP共同保存17组所需数据、模型及代码：`smartgen-formal-17-core-20261129.zip`（代码、共享资源及8组RaSR）和 `smartgen-formal-17-gen-gcad-20261129.zip`（9组Gen+GCAD）。两个包均需下载并恢复到同一目录。代码与结果分开，不复制第二套代码；其他实验和未采用消融不上传。本轮仅本地准备，尚未上传。

计划仓库 `heyanggg/genGcad`，发布分支 `codex/smartgen-gcad-rasr`。只 clone 不含大文件，须下载同版本 Release 的两个ZIP；也可将两者依次解压到同一全新空目录，不必先 clone。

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
- [待上传安排](docs/PUBLICATION.md)：分支、附件、上传范围与后续清理。

基础流程与命名参考 [SmartGen](https://github.com/horizonsinzqs/SmartGen)。
