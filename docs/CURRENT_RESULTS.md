# 当前正式实验结果

当前选择为27个“方法×场景”组合：9组Gen+GCAD、9组Gen+RaSR、9组Gen+GCAD+RaSR。原SmartGen单独比较，不计入这27组。统一机器可读入口是 [current_results.json](../formal_experiments/current_results.json)，逐组结果、配置、报告路径见 [current_directory.txt](../formal_experiments/current_directory.txt)。

每个组合只采用索引指定的一个版本，不将不同版本重复计数，也不拼接不同运行的指标、配置、数据和模型。旧的`results.json`、`registry.json`、`index.html`及基础配置是历史快照，不覆盖当前选择。

## 结果和命名

| 仓库场景 | 论文场景 | Gen+GCAD F1 | Gen+RaSR F1 | 完整模型 F1 |
|---|---|---:|---:|---:|
| SP-ST | SP-ST | 97.112156% | 96.483826% | 98.201936% |
| SP-DT | SP-TT | 98.442008% | 96.684613% | 99.128414% |
| SP-MT | SP-NT | 91.329480% | 93.491124% | 94.047619% |
| US-ST | US-ST | 95.337463% | 95.746032% | 95.974543% |
| US-DT | US-TT | 90.358710% | 97.019499% | 99.656652% |
| US-MT | US-NT | 94.174615% | 92.199397% | 95.250816% |
| FR-ST | FR-ST | 96.174863% | 96.174863% | 98.876404% |
| FR-DT | FR-TT | 97.192445% | 98.499741% | 99.166667% |
| FR-MT | FR-NT | 97.826087% | 97.826087% | 98.360656% |

完整模型指Gen+GCAD+RaSR。数值保留六位小数，精确值及其余指标读各组JSON。

论文正文、图表、图注、实验组名称使用ST（季节）、TT（时段）、NT（人数）。仓库代码、目录、配置、命令保留ST/DT/MT，DT→TT、MT→NT；本次不移动或重命名目录。

## 三个必须注意的正式选择

### FR-MT Gen+GCAD

只采用 **97.8260869565%（p85）**，称为正式实验组。当前阅读入口为 [result.json](../formal_experiments/current/Gen_GCAD/FR-MT/result.json)、[config.json](../formal_experiments/current/Gen_GCAD/FR-MT/config.json) 和 [report.txt](../formal_experiments/current/Gen_GCAD/FR-MT/report.txt)。该视图不复制数据或模型，实际参数、资产、指标来自同一p85记录。

原99.447514%版本仅作历史存档，不再用于当前论文、汇总或默认比较。封存来源`Gen_GCAD/FR-MT/variants/p85/`和原始历史文件保持不变；历史称谓不覆盖这里的当前选择。`_internal/source.json`保存来源及校验值。

### US-DT Gen+GCAD+RaSR

采用 **99.656652%**，阅读 [variants/coverage-20261207/](../formal_experiments/Gen_GCAD_RaSR/US-DT/variants/coverage-20261207/)。该组使用自己的所选检测器和配置；旧根目录92.300557%仅是历史记录。

### FR-ST Gen+RaSR

采用 **96.174863%**，阅读 [Gen_RaSR/FR-ST/](../formal_experiments/Gen_RaSR/FR-ST/)。其他98.876404%的Gen+RaSR尝试不作为正式选择。完整模型FR-ST的98.876404%是独立正式组，不受影响。

不同方法即便F1相同，也不能互换数据、响应、模型或阈值。

## 读哪些配置

- 通常的Gen+GCAD和完整模型：当前索引指向`result.json`、`config.json`、`report.txt`。
- FR-MT Gen+GCAD：读上面的当前视图，资产仍指向原封存位置。
- US-DT完整模型：读所选版本的`portable.json`及报告。
- Gen+RaSR：读各场景的`portable.json`、`recipe.json`、`calibration.json`及报告，不假设存在`config.json`。

`smartgen.py status/evaluate`仍兼容基础快照，其FR-MT Gen+GCAD和US-DT完整模型默认值没有随本次文档更新改变。按当前索引中的`replay`命令核对所选组，不将旧默认输出当成新选择。

## 换电脑恢复与核验

以下为恢复手册，不表示自动启动实验。已有文件先校验，不重复下载。所有大附件沿用已发布内容，本次没有重新打包。

1. 克隆`codex/smartgen-gcad-rasr`分支，按 [MIGRATION.md](MIGRATION.md) 准备现有软件环境。
2. 基础数据使用根目录`release.json`列出的三个ZIP。放到项目上一级后执行：

```bash
python tools/restore_incremental.py --metadata release.json --directory ..
python smartgen.py verify --full
```

3. FR-MT Gen+GCAD所选p85的小附件沿用[已发布补充包](https://github.com/heyanggg/genGcad/releases/download/smartgen-fr-mt-gcad-parameter-20261129/smartgen-fr-mt-gcad-p85-20261129.zip)，仅12,785字节；其模型和共用数据在基础包中。将该ZIP放到项目上一级，再运行：

```bash
python tools/restore_incremental.py --metadata formal_experiments/current/Gen_GCAD/FR-MT/release.json --directory .. --check-only
python tools/restore_incremental.py --metadata formal_experiments/current/Gen_GCAD/FR-MT/release.json --directory ..
python tools/fr_mt_parameter_variant.py verify --variant p85
```

最后一条加载已有模型，核对资产并复评所选指标，不训练、不生成。

4. US-DT完整模型更新包及核验：按 [US_DT_UPDATE.txt](US_DT_UPDATE.txt) 下载所选ZIP，然后：

```bash
python tools/us_dt_formal.py restore --directory .. --check-only
python tools/us_dt_formal.py restore --directory ..
python tools/us_dt_formal.py verify
python tools/us_dt_formal.py replay --device cuda --output runs/us-dt-complete-selected-check.json
```

5. Gen+RaSR九组的增量包见`formal_experiments/Gen_RaSR/release.json`及 [GEN_RASR.md](GEN_RASR.md)：

```bash
python tools/gen_rasr_release.py restore --directory .. --check-only
python tools/gen_rasr_release.py restore --directory ..
python tools/gen_rasr_release.py verify
```

各组的只读复评命令保存在当前索引`replay`字段；输出使用新的`runs/`路径。上述核验不调用生成服务、不训练新模型、不改正式记录。
