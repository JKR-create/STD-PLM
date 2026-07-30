# MCC-STD / STD-PLM

本仓库在 [STD-PLM](https://github.com/Hyheng/STD-PLM) 的基础上实现 MCC-STD：面向交通流预测的多尺度互补预训练模型融合与节点-预测步校准。

MCC-STD 独立训练严格复现的 STD-PLM 和结构异质的多尺度候选模型。候选模型包含自适应节点-时间 Token 与多尺度残差解码器；两模型采用预先固定的等权融合，随后仅使用独立校准时段估计节点-预测步残差中位数。训练、模型选择、校准和测试按时间严格隔离。

![MCC-STD framework](paper/figures/fig1_mcc_std_framework.png)

## 严格结果

固定随机种子为 2026，历史窗口与预测窗口均为 12，数据按 60%/10%/10%/20% 划分为训练、模型选择、校准和测试时段。

| 数据集 | 方法 | MAE | RMSE | MAPE |
|---|---|---:|---:|---:|
| PeMS04 | 严格复现 STD-PLM | 18.0298 | 30.1923 | 11.7654% |
| PeMS04 | MCC-STD | **17.7669** | **29.7796** | 11.7261% |
| PeMS08 | 严格复现 STD-PLM | 13.2212 | 23.3816 | 8.7565% |
| PeMS08 | MCC-STD | **13.0084** | **23.0534** | **8.5785%** |

相对基线的 MAE 降幅分别为 1.46% 和 1.61%。约 24 h 移动块 bootstrap 的 95% 置信区间分别为 `[0.2282, 0.2968]` 和 `[0.1737, 0.2564]`。

## 环境

- Python 3.9
- PyTorch 2.7.1 + CUDA 11.8
- NVIDIA GeForce RTX 4060 Laptop GPU
- `ms-swift==2.6.1`
- `transformers==4.47.1`
- `peft==0.12.0`
- `numpy==1.26.4`

完整环境与协议见 [REPRODUCE.md](REPRODUCE.md)。

## 运行

从仓库根目录执行：

```powershell
# 依次训练 PeMS08/PeMS04 的基线与多尺度候选模型
powershell -NoProfile -ExecutionPolicy Bypass `
  -File .\code\STD-PLM\run_strict_paper_experiments.ps1

# 生成固定融合、独立校准、预测步、节点和时间块统计
powershell -NoProfile -ExecutionPolicy Bypass `
  -File .\code\STD-PLM\finalize_strict_paper_results.ps1

# 测量单模型 GPU 延迟、显存和参数量
powershell -NoProfile -ExecutionPolicy Bypass `
  -File .\code\STD-PLM\benchmark_strict_efficiency.ps1

# 从严格结果重新生成论文图及 CSV 源数据
conda run -n t-gcn1.0 python .\paper\make_submission_figures.py
```

## 测试

```powershell
conda run -n t-gcn1.0 python -m pytest -q
```

## 目录

- `code/STD-PLM/src/`：模型、训练和严格数据切分实现。
- `code/STD-PLM/results/`：最终严格统计与效率 JSON。
- `tests/`：自适应 Token、多尺度解码、融合与验证协议测试。
- `paper/manuscript_zh.md`：中文论文主稿。
- `paper/figures/`：投稿图的 SVG、PDF、TIFF 和 PNG。
- `paper/figure_source_data/`：量化图对应的 CSV。

## 结果边界

- 仅报告 PeMS04 和 PeMS08。
- 按研究设定只运行随机种子 2026，不报告跨种子均值和标准差。
- 时间块统计支持当前测试时段内的配对改善，不估计训练随机性。
- 当前效率表为两个单模型的实测值，不能解释为完整双模型端到端延迟。

## 致谢

本项目基于 STD-PLM 官方实现开发。原论文：

Y. Huang et al., “STD-PLM: Understanding Both Spatial and Temporal Properties of Spatial-Temporal Data with PLM,” AAAI 2025. DOI: [10.1609/aaai.v39i11.33286](https://doi.org/10.1609/aaai.v39i11.33286).
