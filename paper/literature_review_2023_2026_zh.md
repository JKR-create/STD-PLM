# 2023-2026 年交通流预测 SCI Q1/Q2 文献清单

## 1. 筛选口径

- 时间范围：2023 年 1 月至 2026 年 7 月。
- 文献类型：正式期刊论文，包含已获得卷期页码或文章号的在线发表论文。
- 期刊范围：最新可核验 JCR Q1 或 Q2；不把会议论文和仅有 arXiv 版本的预印本计入正式清单。
- 主题范围：交通流预测、时空图学习、预训练模型、多尺度融合、动态图、不确定性和误差校准。
- 分区说明：JCR 分区会随年份和学科类别变化。本文采用检索时可核验的最新分区；投稿前仍需按学校采用的 JCR 或中科院分区版本复核。

## 2. 核心必读文献

| 年份 | 文献 | 期刊与分区 | 与 STD-PLM 的关系 | 阅读重点 |
|---|---|---|---|---|
| 2023 | Wang, Y., Jing, C., Huang, W., Jin, S., & Lv, X. Adaptive Spatiotemporal InceptionNet for Traffic Flow Forecasting. DOI: [10.1109/TITS.2023.3237205](https://doi.org/10.1109/TITS.2023.3237205) | IEEE T-ITS, 24(4), 3882-3907，JCR Q1 | 多尺度局部/全局时空特征和自适应图学习，可作为多尺度结构创新的直接依据 | 如何把“单一感受野不足”转化为多分支结构，并用四个数据集和消融证明有效性 |
| 2024 | Wang, Z., Wang, Y., Jia, F., et al. Spatiotemporal Fusion Transformer for Large-Scale Traffic Forecasting. DOI: [10.1016/j.inffus.2024.102293](https://doi.org/10.1016/j.inffus.2024.102293) | Information Fusion, 107, 102293，JCR Q1 | 与当前双模型融合思路最接近，强调互补信息、周期编码、融合位置和计算效率 | 如何把“融合”写成核心科学问题，而不是简单平均；同时报告精度、速度和规模扩展性 |
| 2024 | Kong, J., Fan, X., Zuo, M., et al. ADCT-Net: Adaptive Traffic Forecasting Neural Network via Dual-Graphic Cross-Fused Transformer. DOI: [10.1016/j.inffus.2023.102122](https://doi.org/10.1016/j.inffus.2023.102122) | Information Fusion, 103, 102122，JCR Q1 | 双图表示和时空交叉注意力可用于改造 STD-PLM 的空间编码与融合层 | 双图分别承载什么关系，交叉注意力为何比拼接或固定加权更合理 |
| 2024 | Chen, M., Han, L., Xu, Y., et al. Temporal-Aware Structure-Semantic-Coupled Graph Network for Traffic Forecasting. DOI: [10.1016/j.inffus.2024.102339](https://doi.org/10.1016/j.inffus.2024.102339) | Information Fusion, 107, 102339，JCR Q1 | 解决静态或不可区分图表示问题，适合发展“时间感知动态图”创新点 | 结构图与语义图耦合、时间相关历史采样、稀疏图约束及其可解释性证据 |
| 2024 | Li, Q., Xu, P., He, D., Wu, Y., Tan, H., & Yang, X. Multi-Source Information Fusion Graph Convolution Network for Traffic Flow Prediction. DOI: [10.1016/j.eswa.2024.124288](https://doi.org/10.1016/j.eswa.2024.124288) | Expert Systems with Applications, 252, 124288，JCR Q1 | 同时覆盖多尺度时间建模、动态图和多源信息融合，与降低 MAE 的目标高度相关 | 下采样交互学习、动态融合图以及天气/速度辅助信息如何共同发挥作用 |
| 2024 | Mallick, T., Macfarlane, J., & Balaprakash, P. Uncertainty Quantification for Traffic Forecasting Using Deep-Ensemble-Based Spatiotemporal Graph Neural Networks. DOI: [10.1109/TITS.2024.3381099](https://doi.org/10.1109/TITS.2024.3381099) | IEEE T-ITS, 25(8), 9141-9152，JCR Q1 | 为当前候选模型残差互补、集成和校准提供严谨依据 | 分位数损失、深度集成、数据不确定性与模型不确定性的分解，以及为何不能只报告 best checkpoint |
| 2025 | Fang, L., Xiang, W., Pan, S., Salim, F. D., & Chen, Y.-P. P. Spatiotemporal Pretrained Large Language Model for Forecasting With Missing Values. DOI: [10.1109/JIOT.2024.3524030](https://doi.org/10.1109/JIOT.2024.3524030) | IEEE Internet of Things Journal, 12(10), 13838-13850，JCR Q1 | 与 STD-PLM 的预训练语言模型主线最直接，增加了缺失数据鲁棒性场景 | 时空 GCN 到 LLM 的输入适配、FFN 微调、最终融合层和缺失率压力测试 |
| 2026 | Zhao, Z., Shen, G., Zhou, W., et al. Generative Adversarial Pre-Training Enabled Spatial-Temporal Graph Modeling of Traffic Data. DOI: [10.1109/TITS.2025.3633688](https://doi.org/10.1109/TITS.2025.3633688) | IEEE T-ITS, 27(2), 2056-2071，JCR Q1 | 提供“交通领域预训练 + 下游适配器”的新近方案，可用于增强 STD-PLM 的交通知识适配 | 对抗式预训练、交通领域知识编码、时间门控和下游 adapter 的贡献如何拆分验证 |
| 2026 | Zhang, D., Wang, Y., & Wang, P. Adaptive Graph-Aware Contrasting for Heterogeneous Traffic Flow Forecasting. DOI: [10.1016/j.trc.2026.105685](https://doi.org/10.1016/j.trc.2026.105685) | Transportation Research Part C, 188, 105685，JCR Q1 | 将多尺度周期、图层次结构和对比学习统一起来，适合形成结构性创新 | 自适应周期嵌入、多层图聚类和跨层对比学习如何处理节点与时间异质性 |
| 2026 | Li, H., Fu, J., Zhang, H., Liu, W., & Sun, S. Multi-Spatio-Temporal Information Fusion Neural Network for Traffic Flow Forecasting. DOI: [10.1016/j.ins.2026.123628](https://doi.org/10.1016/j.ins.2026.123628) | Information Sciences, 753, 123628，JCR Q1 | 在 PeMS08 报告 MAE 15.39，直接对应本项目的数据集和主要优化指标 | 近期/中期/长期并行分支、节点特定参数、正交时空建模和自适应融合 |

## 3. 辅助阅读文献

| 年份 | 文献 | 期刊与分区 | 用途 |
|---|---|---|---|
| 2024 | Ma, J., Zhao, J., & Hou, Y. Spatial-Temporal Transformer Networks for Traffic Flow Forecasting Using a Pre-Trained Language Model. DOI: [10.3390/s24175502](https://doi.org/10.3390/s24175502) | Sensors, 24(17), 5502，JCR Q2 | 与 STD-PLM 主题高度接近，可用于梳理“时空编码器 + 预训练语言模型解码器”的已有工作边界 |
| 2024 | Liu, Y., Rasouli, S., Wong, M., Feng, T., & Huang, T. RT-GCN: Gaussian-Based Spatiotemporal Graph Convolutional Network for Robust Traffic Prediction. DOI: [10.1016/j.inffus.2023.102078](https://doi.org/10.1016/j.inffus.2023.102078) | Information Fusion, 102, 102078，JCR Q1 | 高斯节点表示、方差注意力和随机噪声训练，可用于鲁棒性实验和异常节点误差分析 |
| 2025 | Yan, Y., Cui, S., Liu, J., et al. Multimodal Fusion for Large-Scale Traffic Prediction With Heterogeneous Retentive Networks. DOI: [10.1016/j.inffus.2024.102695](https://doi.org/10.1016/j.inffus.2024.102695) | Information Fusion, 114, 102695，JCR Q1 | 展示多源城市数据与交通序列的融合写法，适合未来加入天气、POI 或事件变量时参考 |
| 2025 | Shao, F., Shao, H., Wu, X., Cheng, Q., & Lam, W. H. K. A Physics-Informed Machine Learning Framework for Speed-Flow Prediction. DOI: [10.1016/j.trc.2025.105362](https://doi.org/10.1016/j.trc.2025.105362) | Transportation Research Part C, 180, 105362，JCR Q1 | 若后续希望提升论文层次，可将交通流基本图约束加入损失函数，增强可解释性和缺失数据泛化 |

## 4. 综述入口

1. Ahmed, S. F., Kuldeep, S. A., Rafa, S. J., et al. Enhancement of Traffic Forecasting Through Graph Neural Network-Based Information Fusion Techniques. *Information Fusion*, 110, 102466, 2024. DOI: [10.1016/j.inffus.2024.102466](https://doi.org/10.1016/j.inffus.2024.102466)。
   - 适合搭建相关工作框架：图结构融合、时空融合、多源数据融合和混合模型。
2. Kou, F., Zhang, Z., Yao, Y., et al. A Survey on Long-Term Traffic Prediction From the Information Fusion Perspective: Requirements, Methods, Applications, and Outlooks. *Information Fusion*, 127, 103677, 2026. DOI: [10.1016/j.inffus.2025.103677](https://doi.org/10.1016/j.inffus.2025.103677)。
   - 适合写长时预测挑战、数据集、评价指标、效率、适应性和可信性研究空白。

## 5. 对当前模型最有价值的三条结构改进线

### 5.1 多尺度残差互补融合

依据 AST-InceptionNet、STFT、MIFGCN 和 MSTIFNN，将历史序列拆成不同时间尺度并独立编码，再让门控网络按节点和预测步自适应融合。当前固定权重融合只能利用模型的平均互补性，节点-预测步门控更可能直接降低总体 MAE。

可包装为：

> A node- and horizon-adaptive multi-scale complementary fusion framework.

必须验证：固定平均、全局可学习权重、仅按预测步、仅按节点、节点-预测步联合门控五组消融。

### 5.2 时间感知动态图与双图交互

依据 ADCT-Net、TASSGN、MIFGCN 和 AGAC，同时保留物理邻接图与数据驱动语义图，并依据当前时间窗口生成动态修正项。该方向比单纯增加 Transformer 层更有交通领域解释，也更适合解释 PeMS04 与 PeMS08 的差异。

可包装为：

> A temporally conditioned structure-semantic dual-graph interaction module.

必须验证：静态物理图、静态双图、动态图、动态图加稀疏约束，以及高峰/平峰和不同预测步的误差变化。

### 5.3 预训练表示的交通域适配与残差校准

依据 SPLLM、GAPSTGCN 和不确定性集成研究，不直接堆叠更大的 PLM，而是在 PLM 与交通编码器之间加入轻量 adapter，并用候选模型残差、不确定性或缺失掩码指导融合。该方向既保持 STD-PLM 主线，也能避免“仅使用 PLM 名称但缺少领域适配”的审稿质疑。

可包装为：

> Uncertainty-guided traffic-domain adaptation for spatiotemporal pretrained models.

必须验证：冻结 PLM、仅 FFN 微调、adapter、adapter 加残差校准；同时报告 MAE、RMSE、MAPE、参数量、训练时间和缺失数据压力测试。

## 6. 推荐阅读顺序

1. 先读 STFT、MIFGCN、TASSGN，确定融合与动态图的结构设计。
2. 再读 SPLLM、GAPSTGCN，明确 STD-PLM 与已有预训练模型工作的区别。
3. 阅读 T-ITS 不确定性论文，完善融合和校准的统计依据。
4. 用两篇综述搭建引言和相关工作，不直接把综述中的二手结论当作实验比较结果。
5. 最后读 AGAC 和 MSTIFNN，校准 2026 年最新方法的实验标准和创新表达。

## 7. 对投稿写作的直接要求

- 引言不再笼统写“现有模型不能充分提取时空特征”，而应明确写出多尺度异质性、动态图不可区分、PLM 交通域错配和固定融合无法适应节点/预测步差异。
- 贡献点应与模块和证据一一对应，每个创新点至少有一组消融和一类机制分析。
- 主要结果不能只选 best checkpoint。正式表格应使用预先规定的验证集选模规则，并在同一测试协议下报告最终模型。
- 若不做多随机种子，至少固定随机种子、记录完整配置，并避免声称微小差异具有统计显著性。
- PeMS04 和 PeMS08 必须采用相同数据划分、归一化、预测长度和评价代码；原论文报告值与本地复现值应分栏展示。
