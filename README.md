# SmartGen · GCAD · RaSR

用已有生成数据运行 9 个场景、3 种方法的异常检测实验。数据、划分、检测器权重和逐样本得分随仓库提供。完成安装后可离线运行，无需 API 密钥。

## 在 Linux 服务器上运行

使用普通 Git 拉取，权重随分支下载。建议为克隆、环境和重训输出预留 10 GB 以上空间。

```bash
git clone --depth 1 --single-branch --branch codex/offline-experiments https://github.com/heyanggg/genGcad.git
cd genGcad
conda create -n smartgen python=3.10 -y
conda activate smartgen
python -m pip install numpy==1.24.4
python run.py verify
python run.py list
python run.py replay
```

以上命令先核对文件，再列出 27 组并用保存的得分复算指标。要加载模型或重训，请继续安装 PyTorch。以下示例适用于支持 CUDA 11.8 的 NVIDIA 环境。

```bash
python -m pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cu118
python -c "import torch; print(torch.cuda.is_available())"
python run.py evaluate --scenario FR-TT --method full --device cuda
```

仅用 CPU 时可改用 `python -m pip install torch==2.2.0 --index-url https://download.pytorch.org/whl/cpu`，并将设备设为 `cpu`。也可用 `python -m pip install -r requirements.txt` 安装默认依赖。

## 运行范围

```bash
# 用保存的 27 份权重重新计算校准阈值和测试得分
python run.py evaluate --device auto

# 用指定场景已有数据重训三种检测器
python run.py train --scenario US-NT --device cuda

# 只重训一个场景的一种方法
python run.py train --scenario SP-ST --method rasr --device cuda

# 重训全部 27 组
python run.py train --device auto
```

省略场景或方法会选中对应的全部组。方法参数为 `gcad`（Gen+GCAD）、`rasr`（Gen+RaSR）、`full`（Gen+GCAD+RaSR）。ST 表示季节迁移，TT 表示时段迁移，NT 表示人数迁移。目录中的 DT、MT 分别对应 TT、NT，命令接受两种写法。

每次运行都新建 `outputs/时间戳/`，也可以用 `--output` 指定尚不存在的目录。查看 `summary.json` 汇总和各组的 `result.json`、`predictions.npz`。评估和重训还保存校准误差，重训另外保存新权重。原数据和模型保持不变。

## 数据和方法

真实源行为经 TSS 切分。RaSR 利用共现、时间和语义关系插入或替换动作，再由 SSC 选择示例。GSS 从真实源序列统计转移。GCAD 通过预测式梯度生成、梯度方向关系发现和关系图稀疏化提取方向依赖，用于指导生成。生成序列经 TOF 筛选后用于训练 Transformer 自编码器。

`SmartGen/` 包含上述处理算法和检测器。离线入口 `run.py` 从保存的生成序列与 TOF 选择结果开始，直接恢复划分，不再调用生成服务或重新筛选。

- `formal_experiments/final_results.json` 列出全部组及结果。
- 各场景的 `evaluation.json` 存放三种方法共用的正常和异常测试序列。异常为 SmartGen 提供的构造样本。US-NT 另含源验证集。
- 各方法目录的 `sequences.json` 保存生成序列、TOF 保留索引、筛选后训练和验证索引，以及需要时的训练顺序。索引从 0 开始。
- `config.json` 包含训练参数、检测特征和校准规则。校准按各组配置读取，不用测试数据定阈值。
- `detector.pth` 为模型参数，`scores.npy` 按正常在前、异常在后的顺序保存得分。`result.json` 和 `report.txt` 提供各组结果。

## F1

| 场景 | Gen+GCAD | Gen+RaSR | Gen+GCAD+RaSR |
|---|---:|---:|---:|
| SP-ST | 97.112156% | 96.483826% | 98.201936% |
| US-ST | 95.974543% | 93.504883% | 94.575102% |
| FR-ST | 89.340102% | 90.256410% | 95.652174% |
| SP-TT | 90.312335% | 90.336246% | 98.612717% |
| US-TT | 97.878320% | 98.459364% | 99.244907% |
| FR-TT | 97.641026% | 98.043254% | 98.755187% |
| SP-NT | 85.405405% | 91.329480% | 90.804598% |
| US-NT | 93.701858% | 92.199397% | 95.250816% |
| FR-NT | 99.447514% | 96.774194% | 98.360656% |

核对上表推荐使用 `replay` 或 `evaluate`。在 Linux、PyTorch 2.2.0、CUDA 11.8 的验证环境中，两者均复现 27 组指标。独立重训时 24 组全部指标一致。Gen+GCAD 的 SP-ST 和 US-NT 重训 F1 分别为 96.486486% 和 95.548608%，FR-NT 的 F1 一致，AUROC 和 AUPRC 有差异。`matches_archive` 比较全部指标，跨设备计算也可能产生数值差异。
