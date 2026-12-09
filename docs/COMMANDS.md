# 入口与命令手册

所有命令在项目根目录执行。旧电脑先 `conda activate smartguard_env`；新电脑按迁移指南创建并激活 `smartgen-rasr`。
统一入口 `python smartgen.py`，不带子命令只显示帮助。

当前27组正式选择以 [CURRENT_RESULTS.md](CURRENT_RESULTS.md) 和 `formal_experiments/current_results.json` 为准。仓库命令维持ST/DT/MT，论文写ST/TT/NT。下列统一入口的基础配置保留历史阈值；FR-MT Gen+GCAD所选97.826087%用 `python tools/fr_mt_parameter_variant.py verify --variant p85` 核验，US-DT完整模型和Gen+RaSR用当前索引的专用入口，不用历史默认结果替代。

## 查看与核验，不启动实验

```bash
python smartgen.py --help
python smartgen.py status
python smartgen.py doctor
python smartgen.py verify --full
python smartgen.py evaluate --scenario US-MT --limit 32 --output runs/us-mt-restore-check.json
```

`status` 列 F1、固定预算与文件状态；`doctor` 检查环境但不安装；`verify` 校验哈希；`evaluate` 读已有模型推理。
可用场景：`SP-ST SP-DT SP-MT US-ST US-DT US-MT FR-ST FR-DT FR-MT`。
以上默认方法为Gen+GCAD+RaSR，加 `--method Gen_GCAD` 选择Gen+GCAD。`status`和基础`verify --full`检查基础18组及文件清单；它们不是当前27组结果汇总的替代入口。
去掉 `--limit` 即完整评估，`--device cpu` 强制 CPU，`--output` 保存额外 JSON，不改正式报告。

## A. 复用已有生成数据，只训练检测器

```bash
python smartgen.py prepare --scenario US-ST --run us-st-next
python smartgen.py train --run us-st-next --archived-data
python smartgen.py evaluate --scenario US-ST --run us-st-next
```

不运行 SSC，不重新生成，不重新做 TOF。不做参数搜索，使用该场景已保存的训练、输入字段、评分、校准配置。
校准只用生成正常数据或已确定的真实源 TSS；测试数据只由独立 `evaluate` 读取。
`prepare` 建立暂停队列，沿用既有实际 SSC 示例，没有发出请求。

## B. 以后明确运行一次完整 B3

这是操作手册，本轮没有执行生成或训练。不要复制整段盲跑。
要重新按原机制执行 I+J 联合 SSC，显式添加 `--rerun-ssc`：

```bash
python smartgen.py prepare --scenario SP-ST --run sp-st-new-b3 --rerun-ssc
```

使用当前固定 C/T/S 与增强样本，真实源数据及 GSS/GCAD 提示不变。
保留原 SSC 贪心选择、dropout 状态、阈值和按天示例上限，不强制 50% J、不补造示例。
不加 `--rerun-ssc` 则直接复用归档的实际 SSC 示例和提示，不是重新计算 SSC。

如需从同一真实源数据重新计算当前 RaSR 增强（可选，无生成调用、无训练）：

```bash
python smartgen.py augment --scenario SP-ST --run sp-st-augmentation
python smartgen.py prepare --scenario SP-ST --run sp-st-rebuilt --augmentation-run sp-st-augmentation --rerun-ssc
```

调用的仍是当前 C/T/S、插入与替换实现，父序列先划分再建关系，不使用目标环境数据。固定存档不会改写。

先看 `runs/sp-st-new-b3/selection.json` 与 `calls/call-00/prompt.txt`，再明确允许生成：

若项目来自直接解压 ZIP 而非 clone，先在根目录执行 `git init`；只是本地初始化，不上传。还需按迁移指南安装 Codex 并登录。

```bash
python smartgen.py generate --run sp-st-new-b3 --allow-generation --max-calls 1
```

本次最多调用一次，不是把正式规模缩成一条。重复同一命令处理剩余未尝试调用，成功响应校验后跳过。
也可以将本次上限设为剩余调用数，但不会超出固定队列。失败不自动重试，保留现场并停止。

| 场景 | 固定调用数 |
| --- | ---: |
| SP-ST | 16 |
| SP-DT | 13 |
| SP-MT | 8 |
| US-ST | 11 |
| US-DT | 18 |
| US-MT | 26 |
| FR-ST | 16 |
| FR-DT | 7 |
| FR-MT | 9 |

所有调用都有有效响应后，执行转换、原 TOF，再训练与评估：

```bash
python smartgen.py postprocess --run sp-st-new-b3
python smartgen.py train --run sp-st-new-b3
python smartgen.py evaluate --scenario SP-ST --run sp-st-new-b3
```

`postprocess` 调用原 Extract、Transnum、TOF，会训练原 TOF，但不调用 Codex。
`train` 只训练原检测器，不新增网络/损失，不读目标测试集。训练目录已存在时拒绝覆盖。
`evaluate --run` 读该 run 的权重及校准阈值，保存 `result.json` 和连续分数。

## 新输出目录

```text
runs/<名称>/
  run.json                    场景、版本指纹、调用预算
  selection.json              I/J 输入及实际 Prompt、J 数量
  calls/call-*/
    prompt.txt                真正输入的提示
    input_audit.json           示例与 I/J 来源
    request.json / attempt.json
    response.txt              真实成功响应
    exit.json / stdout.txt / stderr.txt
  runtime/                    转换与 TOF 独立工作目录
  tof.json / tof.log
  detector/
    train.pkl / validation.pkl
    detector.pth / train.log
    calibration.json / validation_scores.npz / continuous_scores.npz
  result.json
```

新 `runs/` 不自动登记为正式组，也不自动上传。正式归档不会被覆盖。
当前分支有27个所选组合：三种方法各9组。基础ZIP、所选更新及Gen+RaSR增量分开保存；不包含未采用尝试。

新增9组可直接加载已有模型，或只复用其已有数据继续训练，不重新调用生成端：

```bash
python smartgen.py evaluate --method Gen_GCAD --scenario SP-ST --limit 32 --output runs/gen-gcad-sp-st-check.json
python smartgen.py prepare --method Gen_GCAD --scenario SP-ST --run gen-gcad-sp-st-next
python smartgen.py train --run gen-gcad-sp-st-next --archived-data
python smartgen.py evaluate --method Gen_GCAD --scenario SP-ST --run gen-gcad-sp-st-next
```

有原训练/验证划分时直接使用该划分。9组的暂停目录不创建新生成队列，不能通过 `generate` 自动扩展实验。

需要把既有真实响应恢复到新工作目录，可在 `prepare` 时加 `--reuse-responses`（不能与重新选 SSC 混用）：

```bash
python smartgen.py prepare --scenario FR-DT --run fr-dt-replay --reuse-responses
python smartgen.py postprocess --run fr-dt-replay --convert-only
```

以上只重做文本到四元组转换，不调用生成、不训练 TOF，`conversion.json` 会记录是否与归档原数值数据一致。
不带 `--convert-only` 的 `postprocess` 才会训练 TOF。`lineage.json` 记录实际示例、J ID、真实响应与数值/TOF 数据的对应信息。

## 数据与实现位置

- `configs/portable.json`：九组完整模型基础相对路径、文件哈希、固定上限及参数；US-DT所选更新另读当前索引。
- `configs/gen_gcad.json`：另外九组Gen+GCAD的相对路径、模型、数据与保存的阈值。
- `formal_experiments/datasets/augmentation/<场景>/`：当前 I、B3_J、C/T/S 和父序列划分。
- `SmartGen/rasr.py`：当前增强算法，本轮未改。
- `rasr_research/pipeline/formal_experiment.py`：新入口复用的原联合 SSC 和提示拼接函数。
- `SmartGen/security_check.py`：原 TOF；`baseline1.py / models1.py`：原检测器。

历史工作脚本保留用于维护；部分旧审计入口需原工作目录，换电脑不要从这些旧脚本开始。
新入口不依赖旧 checkout、旧 Git 对象、旧环境名称，无独立再生成器。

## 发布版自带测试

```bash
python -m pytest tests/test_formal_organization.py tests/test_project_layout.py tests/test_active_assets.py tests/test_portable_project.py -q
```

不启动实验。旧电脑可另跑 `tests legacy_code/tests`，发布版不带退役源码和对应测试。
`tools/build_portable.py` 与 `tools/organize_formal.py --action bundle` 是维护工具，不是日常入口。
