# 五种异常检测方法对比

各场景的 F1 如下。每个场景和方法只保留一项结果。[详细结果](results.csv) 包含精确率、召回率、F1 和混淆矩阵。

| 场景 | LOF | IF | Aegis | ARGUS | TransAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| FR-ST | 6.3492% | 53.3708% | 19.4286% | 64.3750% | 66.6667% |
| FR-TT | 27.6423% | 34.2152% | 26.0116% | 1.9268% | 32.5733% |
| FR-NT | 9.3929% | 21.1255% | 0.0000% | 66.3866% | 65.2542% |
| SP-ST | 24.7331% | 46.9430% | 37.0246% | 64.9050% | 66.0682% |
| SP-TT | 30.7263% | 37.7593% | 47.0320% | 25.5856% | 6.4000% |
| SP-NT | 7.1749% | 13.5889% | 0.0000% | 66.1312% | 64.7829% |
| US-ST | 26.2407% | 47.8894% | 19.1862% | 60.0396% | 66.1077% |
| US-TT | 21.6016% | 27.1756% | 53.1388% | 2.3943% | 1.7614% |
| US-NT | 17.3516% | 16.2352% | 26.9381% | 66.5332% | 66.5332% |

## 在仓库根目录运行

使用项目 README 的环境。复算只需 NumPy。完整评估另需 PyTorch 和 scikit-learn。

```bash
python comparison/run.py replay
python -m pip install scikit-learn==1.3.2
python comparison/run.py evaluate --scene SP-NT --method TransAE --device cuda
python comparison/run.py evaluate
```

replay 核对权重文件、样本数并从混淆矩阵复算指标。evaluate 运行传统方法或加载对应神经网络权重，重新校准并评估。省略场景和方法时运行全部 45 项。支持 --device cpu。结果写入新建的 outputs 子目录，match 表示混淆矩阵与存档是否一致。硬件和数值精度可能影响临界样本的判定。

## 数据和设置

数据与模型定义来自 [SmartGen](https://github.com/horizonsinzqs/SmartGen/tree/c2ed36c3b63be7d48393deacc12a431d57cf4383/anomaly_detection_baseline)，许可见 LICENSE。data 中每个场景一个 NPZ，保存 baseline_data 的训练、验证、正常测试和异常序列，按原顺序读取。该数据划分与项目完整模型不同。

LOF 和 IF 在合并的训练与测试样本上拟合并计分。Aegis 对应作者代码中的 MC，使用正常训练样本估计转移，在合并集计分，概率小于 1e-50 判为正常。ARGUS 和 TransAE 按 ST、TT、NT 分别读取动作、时间槽和设备，用验证误差 P90 校准，仅在目标测试集计分。权重文件来源和校验值见 [清单](weights/manifest.json)。
