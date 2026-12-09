# 本地项目整理说明

当前项目保留完整融合运行代码和27组所选正式结果，见 [CURRENT_RESULTS.md](CURRENT_RESULTS.md)。FR-MT Gen+GCAD只采用97.826087%（p85）。本文下列容量、资产数量及整理动作是2026年12月4日的历史记录，不是新增Gen+RaSR和US-DT更新后的实时统计；当日整理不改变算法、实验配置或指标。

## 当前项目的入口

- `smartgen.py` 是日常运行入口；使用 `status` 查看资源，使用 `verify --full` 核验正式文件。
- `SmartGen/` 是核心算法与基础流程，`rasr_research/` 保存融合流程、评估和维护代码；旧运行材料已移到项目外。
- `formal_experiments/` 集中保存正式组的数据、模型、报告与配置，不放第二套项目代码。
- `configs/`、`docs/`、`tools/` 和 `tests/` 分别保存配置、说明、维护工具及当前测试。
- `rasr_research/backups/` 保留基础迁移包及正式组增量，不重命名。

## 项目外的历史归档

历史材料分两批移动到项目旁的本地归档，均按原来的项目相对路径保存，没有复制第二套当前项目。第一批为旧探索、非正式结果和旧发布包：

```text
C:\Users\heyang\Documents\smartgen-gcad-local-archive\2026-12-04\
├── legacy_code\              旧context、relation、TOF探索及退出流程的代码
├── other_experiments\        非正式实验结果
├── rasr_research\
│   ├── runs\                 已停用的试验与旧环境缓存
│   ├── evaluation\           未采用的FR-MT试验脚本
│   └── backups\              已被当前发布包替代的旧ZIP
├── runs\                     FR-MT未采用试验的运行材料
├── tests\                    与上述退役试验对应的测试
└── RESTORE_MAP.json           每项原位置、新位置、数量与大小
```

第二批为此前保守保留的历史运行目录：

```text
C:\Users\heyang\Documents\smartgen-gcad-local-archive\2026-12-04-history-runs\
├── rasr_research\runs\       29个历史运行目录，保留原始层级
└── RESTORE_MAP.json           原位置、新位置及逐文件SHA256
```

第二批共4,649个文件、6,922,889,430字节（约6.923 GB），包含早期小规模实验、各组原始运行、中间模型、US-MT训练与校准过程等。移动前后逐文件核对SHA256，未删除历史文件。主项目的 `rasr_research/runs/` 只保留归档说明。

当时18组基础配置中的219项资产引用和124份Prompt模板均位于 `formal_experiments/`，不依赖上述历史运行目录。正式组的数据、已选模型、报告和配置保持原位，按当前结果索引复评无需恢复这些旧目录。

旧维护脚本仍保留当时的默认路径。若需要重新执行旧的训练搜索、原始运行整理或从历史目录重建发布包，应先按恢复清单恢复所需目录；这些旧维护入口不等同于当前统一运行入口。

## 删除的重复文件与缓存

仅删除已经通过 SHA256 核对的迁移重建 ZIP、传输分片，以及可以自动重建的 Python 和 pytest 缓存。保留的完整 `smartgen-formal-17-gen-gcad-20261129.zip` 可用于重新产生被清除的传输分片。

第一批清理记录位于 `runs/project-cleanup-20261204/`，第二批计划、逐文件校验、移动记录及测试结果位于 `runs/history-cleanup-20261204/`。项目外归档采用同盘移动，归档容量表示从项目目录移出的文件大小，不等于释放了同样多的硬盘空间。

当日保留的四个发布ZIP共约2.409 GB，按用户要求留在 `rasr_research/backups/`，文件内容和校验值未变。当日历史运行移出后主项目约5.14 GB，其中正式结果约2.725 GB；这些不是当前实时容量。

## 为什么还保留少量历史路径

`legacy_code/diagnostics/` 的两个辅助模块仍被当前测试直接导入，因此保留。`publication/` 与 `migration_check/` 中少量原发布记录仍被维护工具读取，也保留原路径；大型临时重建副本不再保留。

这些兼容文件不是新增方法模块，日常运行仍使用统一入口，不需要进入历史探索目录。

## 恢复某项历史材料

先查询对应批次外部归档的 `RESTORE_MAP.json`，在 `moves` 中找到所需项的 `source`（原位置）与 `target`（归档位置）。确认原位置尚未被新运行占用后，将所需项从归档位置移动回原位置即可；不要整体覆盖当前项目。第二批清单还保存每个文件的大小和SHA256，可核对恢复内容。已删除的缓存由程序重建，重复分片从保留的完整ZIP重建。

外部归档是本机历史备份，不属于 GitHub 项目的运行依赖，也不应随正式项目一起上传。
