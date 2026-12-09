# 换电脑恢复指南

当前采用27组所选正式结果，先看 [当前结果说明](CURRENT_RESULTS.md) 和 `formal_experiments/current_results.json`。其中FR-MT Gen+GCAD只用97.826087%（p85），US-DT完整模型只用99.656652%。下列三个基础ZIP恢复的是历史基础快照及共用资产，之后还需恢复所选增量。先 clone `codex/smartgen-gcad-rasr` 分支，将17组基础Release的两个ZIP和FR-MT Release的补充ZIP放在项目上一级目录，再执行：

```bash
python tools/restore_incremental.py --metadata release.json --directory ..
python smartgen.py verify --full
```

如果已经恢复过17组，只下载FR-MT补充包，在恢复命令中添加 `--increment-only` 即可，不必重新下载旧包。具体下载位置和更新步骤见 [FR-MT补充包说明](FR_MT_RELEASE.txt)。下文保留17组基础包的环境安装与运行说明；18组版本优先使用上面的增量恢复入口。

统一入口是项目根目录的 `smartgen.py`。不必恢复旧电脑的用户名、目录或 Git 历史。
当前项目为 Gen+GCAD+RaSR；没有独立 RaSR 再生成器。

## 要带走什么

| 内容 | 保存位置 | 用途 |
| --- | --- | --- |
| 代码、入口、说明、相对路径配置 | GitHub 指定分支 | 阅读、修改、运行 |
| 17组结果、源/测试数据、C/T/S、语义向量、生成响应、SSC/TOF/检测器模型 | 同版本 Release 的两个互补ZIP | 恢复当前进度，不必重新生成 |
| Python/PyTorch 环境 | 新电脑安装一次 | 实际运行模型 |
| Codex 登录 | 新电脑单独登录 | 只有再次生成时需要 |

只 clone 可以看代码和报告，不能直接运行模型；还需解压同版本 Release。
核心ZIP含代码，补充ZIP含9组Gen+GCAD；将两者解压到同一空目录即可使用。不要混用旧8组版与新17组版。
代码和附件已经发布。基础ZIP含旧版代码，不要直接解压覆盖新clone；使用上述校验恢复器保留分支中的新版说明。

## 1. 准备环境

推荐 Windows + WSL2 Ubuntu 或 Linux。当前正式运行环境为 Ubuntu 22.04、Python 3.8.20、PyTorch 2.2.0、CUDA 11.8 运行库。
旧电脑继续用现有 `smartguard_env`，不用重装。新电脑环境名为 `smartgen-rasr`，名字不影响运行。
GPU 需要主机 NVIDIA 驱动正常，WSL 中 `nvidia-smi` 能显示设备；无需另装整套 CUDA Toolkit。

新电脑安装好 Conda 后，在项目根目录执行：

```bash
conda env create -f environment.yml
conda activate smartgen-rasr
python smartgen.py doctor
```

环境文件没有旧用户名和绝对 prefix。只在创建环境时下载一次依赖，不必每次实验重建。
只用 CPU 的新电脑可改用：

```bash
conda create -n smartgen-rasr-cpu python=3.8.20 pip=24.3.1
conda activate smartgen-rasr-cpu
python -m pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-runtime.txt
python smartgen.py doctor
```

CPU 可推理自检；完整 SSC/训练推荐 GPU。不同设备可能有浮点差异，遇到临界判定变化先检查环境，不覆盖旧结果。
安装组合核对自 [PyTorch 官方历史版本说明](https://pytorch.org/get-started/previous-versions/)。

## 2. 获取代码与同版本数据

仓库 `heyanggg/genGcad`，分支 `codex/smartgen-gcad-rasr`，基础 Release tag `smartgen-formal-17-portable-20261129`，FR-MT增量tag `smartgen-formal-18-fr-mt-20261129`。main不作为项目入口。

在新电脑 WSL/Linux 终端执行：

```bash
git clone --branch codex/smartgen-gcad-rasr --single-branch https://github.com/heyanggg/genGcad.git
cd genGcad
```

从同一个Release下载 `smartgen-formal-17-core-20261129.zip` 和 `smartgen-formal-17-gen-gcad-20261129.zip`，例如都放到项目上一级目录。缺少任何一个都不能恢复完整17组。
仓库根目录 `release.json` 保存三个基础附件的文件名、大小、SHA256和下载位置；当前27组增量及复评方法见 [CURRENT_RESULTS.md](CURRENT_RESULTS.md)。
在已安装的 Python 环境下，校验并恢复：

```bash
python tools/restore_incremental.py --metadata release.json --directory ..
python smartgen.py verify --full
python smartgen.py status
```

PowerShell 示例（按你的实际目录调整）：

```powershell
Set-Location C:\Projects\genGcad
python tools/restore_incremental.py --metadata release.json --directory ..
python smartgen.py verify --full
python smartgen.py status
```

`restore_incremental.py`先检查附件摘要和冲突，再恢复；只接受明确校验过的旧文档，不覆盖未知本地修改。
另一种方法：两个ZIP依次解压到同一个全新空目录，再安装环境、执行 `verify --full`。ZIP不含 `.git`，离线运行不受影响。
只加载自己的可信 `.pkl/.pth` 文件，它们不是安全的通用交换格式。

## 3. 不消耗生成额度的恢复检查

```bash
python smartgen.py doctor
python smartgen.py status
python smartgen.py verify --full
python smartgen.py evaluate --scenario SP-ST --limit 32 --output runs/sp-st-restore-check.json
```

最后一条读取已有检测器，对固定抽样的 32 条数据推理，与存档分数和判定比较。它不训练、不生成，也不是新的正式实验组。
去掉 `--limit 32` 即评估完整固定测试集；默认仍用存好的模型及阈值。
报告在 `formal_experiments/Gen_GCAD_RaSR/<场景>/report.txt`，指标在 `result.json`，参数在 `config.json`。
17组都是完成状态，不是需要从头重跑的队列。9组Gen+GCAD报告在 `formal_experiments/Gen_GCAD/<场景>/`；通过 `--method Gen_GCAD` 选择它们：

```bash
python tools/fr_mt_parameter_variant.py verify --variant p85
```

以上FR-MT命令校验所选p85资产，加载已有模型重新推理并核对指标，不训练、不生成。`smartgen.py status/evaluate`的基础配置仍保存旧选择，不能用它的FR-MT默认值代替当前p85；US-DT完整模型和Gen+RaSR同样按当前索引使用专用复评入口。其余组加载保存模型推理并另存结果，不改写正式报告。

## 4. 从当前进度继续

优先复用已有最终生成数据，完全不调用 Codex：

```bash
python smartgen.py prepare --scenario SP-ST --run sp-st-next
python smartgen.py train --run sp-st-next --archived-data
python smartgen.py evaluate --scenario SP-ST --run sp-st-next
```

其中只有 `train` 会训练现有检测器。输出均在 `runs/sp-st-next/`，不会改正式存档。
完整的新 B3 流程及预算说明见 [COMMANDS.md](COMMANDS.md)，不要为了确认恢复就重新生成。

以后明确要生成新数据时才需要安装并登录 Codex CLI。已有 Node/npm 时：

```bash
npm install -g @openai/codex
codex login
codex login status
```

安装与登录依据 [Codex 官方安装页](https://learn.chatgpt.com/docs/cli)和[认证说明](https://learn.chatgpt.com/docs/auth)。
不把 `auth.json`、API Key 或整个 `.codex` 放入项目/迁移包。
保留当前模型 `gpt-5.6-sol`。新账号无权限时先停止核实，不自动换模型、扩预算或重试失败调用。

如果直接使用 ZIP、没有 clone，离线核验、推理、SSC、TOF 和训练都能使用；仅再次调用 Codex 时还需要在项目根目录执行一次：

```bash
git init
```

这只是本地初始化，不上传任何内容。clone 得到的目录不需要这一步。
[Codex 非交互运行说明](https://learn.chatgpt.com/docs/non-interactive-mode)要求 Git 工作目录；新入口会在发请求前检查并提示，不绕过这一检查。

## 5. 可选：连 WSL 环境一起搬，避免重复下载

本轮未下载、重装或更换现有环境。标准项目 ZIP 不含安装好的环境。
同为 Windows + WSL2 时，也可之后自行将整个 Linux 发行版另备份到移动硬盘：

```powershell
wsl --list --verbose
wsl --export Ubuntu-22.04 D:\Backups\smartgen-ubuntu.tar
```

先结束正在运行的实验。新电脑安装 WSL 后，用新名称导入，避免影响已有发行版：

```powershell
wsl --import SmartGen-Ubuntu D:\WSL\SmartGen-Ubuntu E:\Backups\smartgen-ubuntu.tar --version 2
wsl -d SmartGen-Ubuntu --user heyang
```

发行版备份含用户目录及可能的登录凭据，只能私人保管，不上传 GitHub，也可能有数十 GB。
Windows Documents 下的项目不在 Linux 发行版中，仍需单独带 ZIP 或 clone + Release。
这个可选备份本轮没有导出。

## 6. 遇到问题

- `MISSING`：代码齐了但没解压对应附件，或混用了 ZIP 版本。
- `Existing file differs`：不要强制覆盖，改用空目录或匹配版本。
- `No module named torch/sklearn`：先激活环境，再运行 `doctor`。
- WSL 路径：`C:\Projects\genGcad` 对应 `/mnt/c/Projects/genGcad`；先进入项目根目录。
- CUDA 不可用：看 `nvidia-smi`，不随意更新 torch，可先用 `evaluate --device cpu --limit 32`。
- SSC 显存不足：保留现场，可先沿用保存的 SSC（不加 `--rerun-ssc`），不自动换算法。
- 旧日志仍有绝对路径：它们是历史记录，新入口只用 `configs/portable.json` 的相对路径。
- 生成失败/中断：看 `runs/<名称>/calls/call-*/` 的 stdout、stderr、exit、attempt；不会自动重试扣额度。
- 训练中途恢复：现有正式模型没有优化器中途状态，不能从半个 epoch 无缝续训；可直接评估已完成模型，或复用 TOF 数据重新训练。生成端会跳过成功调用，继续未尝试调用。

上传安排见 [PUBLICATION.md](PUBLICATION.md)，代码层次见 [../project_directory.txt](../project_directory.txt)。
