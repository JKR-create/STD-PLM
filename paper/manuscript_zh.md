# MCC-STD：面向交通流预测的多尺度互补预训练模型融合与节点-预测步校准

## 摘要

基于预训练语言模型的交通预测方法能够迁移通用序列表示，但单一预测路径难以在不同时间尺度、传感器节点和预测时距上保持一致优势。本文提出 MCC-STD，一种面向 STD-PLM 的多尺度互补模型融合与节点-预测步校准方法。MCC-STD 独立训练原始预测模型和结构异质的多尺度候选模型。候选模型使用交通状态与节点身份共同调节空间 Token，并根据最近状态、短中期均值和趋势残差对各预测步进行修正。两个模型采用预先固定的等权融合，以利用其预测误差差异；随后，仅在时间上早于测试集的独立校准集上估计节点-预测步残差中位数，修正融合结果的系统偏差。模型选择、校准和测试阶段严格隔离。在 PeMS04 和 PeMS08 上，MCC-STD 的 MAE 分别为 17.7669 和 13.0084，相比本地严格复现的 STD-PLM 基线降低 1.46% 和 1.61%。第 12 个预测步的 MAE 分别降低 0.4157 和 0.3343，93.49% 和 79.41% 的传感器节点获得改善。约 24 h 时间块 bootstrap 的 95% 置信区间均高于零。进一步分析发现，多尺度候选模型的独立 MAE 虽高于基线，其预测仍能通过结构异质性形成有效互补，而独立残差校准在融合基础上带来较小但方向一致的进一步改善。结果说明，模型的融合价值不能仅由单模型排名判断，还取决于其误差在空间位置和预测时距上的互补结构。

**关键词：** 交通流量预测；预训练语言模型；模型融合；多尺度建模；残差校准；时空预测

## 1 引言

短时交通流量预测为拥堵监测、交通诱导、信号控制和网络运行管理提供前瞻信息。路网流量同时受到空间传播、通勤周期、局部扰动和传感器异质性的影响，其统计规律随节点和时间变化；预测时距增加还会放大局部偏差。因此，网络级多步预测不仅要提取一般时空依赖，还要处理时间尺度、空间位置和预测步之间的非均匀误差。

时空图神经网络和 Transformer 已成为交通预测的主要技术路线。DCRNN、STGCN、Graph WaveNet 和 AGCRN 分别从有向扩散、时空卷积、自适应图学习和节点特定参数等角度描述交通依赖 [1]-[4]。后续研究进一步使用动态图、信号解耦、传播时延和自适应时空嵌入增强单模型表示 [6]-[10]。近三年的工作更加重视多尺度与多关系信息：AST-InceptionNet 联合局部和全局感受野 [20]，ADCT-Net 通过双图交叉注意力融合不同关系 [21]，TASSGN 显式耦合结构图、语义图与时间信息 [22]，MIFGCN 则将多分辨率时间学习和多源动态图生成统一到同一框架 [23]。这些方法说明交通模式具有多尺度和多表示特征，但研究重点仍主要是构造更强的单一预测器。

预训练语言模型为时空预测提供了不同的表示范式。STTLM 将时空嵌入输入预训练语言模型以增强交通预测 [24]；SPLLM 进一步通过时空图融合和轻量微调处理缺失观测 [25]；STD-PLM 则以空间和时间 Token、拓扑感知节点嵌入及沙漏注意力激活预训练模型的时空表示能力 [11]。然而，预训练主干的统一输出并不意味着所有节点、时间尺度和预测步具有一致误差。扩大模型或增加单一路径容量，也不能保证剩余误差同步下降。

信息融合研究表明，多种表示或预测器的组合可以提高交通预测精度和鲁棒性 [15], [19], [26]。但现有深度融合通常将互补性隐含在特征拼接、交叉注意力或端到端门控中，较少直接回答两个问题：其一，独立精度较弱但结构不同的模型是否仍具有可利用的预测价值；其二，总体 MAE 掩盖的节点-预测步系统偏差能否在不接触测试标签的条件下得到稳健修正。若融合权重或偏差直接依据测试结果确定，性能提升还可能混入后验选择。

针对上述问题，本文研究结构异质性而非单纯模型容量。我们保留本地严格复现的 STD-PLM 作为主预测器，构造包含自适应节点-时间 Token 和多尺度残差解码器的候选模型，并将两者的误差差异视为可检验的互补信息。为控制额外自由度，两个模型使用跨数据集一致的等权规则；融合后的节点-预测步偏差仅由独立时间校准集估计。本文关注三个研究问题：异质候选模型能否通过误差互补改善强基线；无测试泄漏的节点-预测步校准能否进一步降低 MAE；这些收益是否能够在数据集、预测步、节点和测试窗口层面得到一致支持。

本文的主要贡献如下。

1. 提出多尺度互补预训练模型融合框架。该框架使用自适应节点-时间 Token 和多尺度残差预测构造结构异质的第二预测源，并将其价值定义为与主模型的误差互补，而非独立精度排名。
2. 提出严格隔离的节点-预测步稳健校准。该方法仅从按时间顺序划分的独立校准集估计残差中位数，使模型选择、偏差估计和最终测试具有明确数据边界。
3. 建立覆盖组件贡献、误差互补性、预测时距、传感器节点、测试窗口和推理开销的证据体系。实验不仅报告性能提升，也揭示候选模型独立退化、校准收益较小和双模型计算成本等适用边界。

## 2 相关工作

### 2.1 时空交通预测

早期时空图模型主要解决路网上的空间传播与时间演化联合编码问题。DCRNN 以扩散卷积和序列到序列学习描述有向交通传播 [1]；STGCN 以图卷积和门控时间卷积替代循环单元 [2]；Graph WaveNet 引入自适应邻接矩阵和扩张时间卷积 [3]。AGCRN 使用节点自适应参数和数据自适应图刻画传感器差异 [4]，MTGNN 则将图学习、混合跳传播与多尺度时间卷积统一到端到端框架 [5]。期刊研究还分别从轨迹驱动的 CNN-LSTM、实时动态空间相关、多图卷积和公共交通客流多图建模等角度扩展时空预测 [12], [13], [14], [16]。这些研究奠定了空间结构和时间模式协同学习的基本范式。

后续方法开始处理关系动态性、长距离依赖和时空异质性。D2STGNN 将交通信号分为扩散成分与内生成分并学习动态交通图 [6]；DSTAGNN 联合动态空间依赖和多尺度时间相关性 [7]；PDFormer 通过局部/全局图掩码和传播时延建模远距离影响 [9]。STID 与 STAEformer 分别说明，节点时间身份和自适应时空嵌入本身也能形成有效预测表示 [8], [10]。这些方法主要在一个端到端模型内部强化表示能力。

近三年的期刊研究进一步强调多关系和多尺度融合。AST-InceptionNet 组合多个全局尺度与局部图特征 [20]；ADCT-Net 使用自适应双图和时空交叉注意力学习隐式关系 [21]；TASSGN 通过时间感知的结构-语义耦合缓解图表示趋同 [22]；MIFGCN 以多源动态图和下采样交互学习同时描述空间变化与多分辨率时间规律 [23]。STFT 通过季节性编码、Tubelet 嵌入和 Token 置换提升大规模协同预测的精度与效率 [15]。上述研究共同说明，不同尺度和关系承载的信息并不完全重合。本文不再把这些信息压入单一预测路径，而是保留两个独立模型的结构差异，并直接检验它们的误差能否形成可利用的互补。

### 2.2 预训练模型与交通预测

将预训练语言模型迁移到交通序列的关键，是把连续时空观测转换为与语言模型兼容的表示。STTLM 以时空嵌入和预训练语言模型解码器处理交通流 [24]；SPLLM 在语言模型之前加入时空图融合模块，并以 FFN 微调适应缺失数据预测 [25]。STD-PLM 为预测和插补任务设计空间、时间 Token，通过拓扑感知嵌入和沙漏注意力将路网信息输入预训练语言模型 [11]。

这些工作验证了预训练表示的可迁移性，但领域适配主要发生在单一网络内部。对于多步交通预测，不同 Token 设计和解码结构可能形成不同误差，而单模型平均精度无法揭示这种差异。本文不宣称重新设计 PLM 主干，而是研究如何在保留其主要表示能力的同时，通过结构异质候选模型和独立偏差校准降低剩余 MAE。

### 2.3 预测融合与校准

预测组合研究指出，只要成员误差并非完全相关，组合预测就可能优于单个预测器 [17]；简单平均在有限样本和模型不确定条件下通常具有较好的稳健性 [18]。交通预测中的深度集成进一步将多个时空图模型用于精度提升和不确定性分解 [19]。信息融合综述也将多源数据、异质表示和混合模型视为提高交通预测可靠性的主要方向 [26]。

本文与上述工作的区别在于，研究对象不是随机初始化产生的同构模型，而是原始 STD-PLM 与多尺度候选模型之间的结构异质性。若两者在节点、预测步或交通状态上产生不同方向的误差，即使候选模型的总体 MAE 较高，固定融合仍可能有效。本文预先规定等权融合，并以时间上独立的校准集估计节点-预测步残差中位数。该设计不是新的通用集成理论，而是一种面向交通误差异质性、数据边界清晰且可审计的组合策略。

## 3 方法

MCC-STD 包含四个连续阶段：原始 STD-PLM 预测、多尺度候选模型预测、固定互补融合和节点-预测步校准。前两个模型使用相同训练数据但独立优化，结构差异由候选模型中的自适应 Token 和多尺度残差解码器产生。融合规则在查看测试结果前固定，校准参数仅由独立校准时段估计。整体结构与数据边界如图 1 所示。

![图1 MCC-STD框架与严格时间协议](figures/fig1_mcc_std_framework.png)

**图 1. MCC-STD 框架与严格时间协议。** (a) 严格复现 STD-PLM 与多尺度候选模型独立训练，预测结果通过固定等权融合组合，再使用节点-预测步残差中位数进行校准；校准偏置在测试前固定。(b) 原始训练、验证和测试比例为 6:2:2，验证区间按时间等分为模型选择段和校准段，最终形成 60%/10%/10%/20% 的顺序数据边界。箭头只表示前向数据流，不表示两个预测分支共享参数或联合优化。

### 3.1 问题定义与数据阶段

设交通网络为 $G=(V,E,A)$，其中 $V$ 表示传感器节点集合，$A$ 表示邻接关系。给定过去 $T=12$ 个时间步的流量序列 $X_{t-T+1:t}$，目标是预测未来 $H=12$ 个时间步：

$$
\hat{Y}_{t+1:t+H}=f(X_{t-T+1:t},G).
$$

为避免后验校准泄漏，时间序列依次划分为训练集、模型选择集、校准集和测试集。训练集用于参数优化，模型选择集用于早停和检查点选择，校准集仅用于估计后续定义的残差偏置，测试集只用于最终评估。

### 3.2 原始预测模型

原始分支沿用本地严格复现的 STD-PLM 配置。输入序列首先结合观测掩码形成节点状态，通过空间 Token、时间 Token 和拓扑感知节点嵌入转换到语言模型表示空间；沙漏注意力用于在进入预训练主干前交换时空信息。本文使用 GPT-2 前三层，并以 LoRA 更新低秩参数，同时训练任务映射层与归一化参数。解码器将每个节点的最终隐状态映射为未来 $H$ 个时间步。记原始预测为

$$
\hat{Y}^{(o)}=f_o(X,G;\theta_o).
$$

该模型作为双模型框架中的主预测器，同时也是所有改进的比较基线。

### 3.3 多尺度候选模型

候选模型保留相同预训练主干，但在空间 Token 和输出解码两个位置引入结构差异。设原始节点 Token 为 $\mathbf{s}_v$，历史交通和观测掩码为 $\mathbf{x}_v$ 与 $\mathbf{m}_v$，当前时间嵌入和节点嵌入分别为 $\mathbf{e}_t$ 与 $\mathbf{e}_v$。交通状态与节点身份被编码为

$$
\mathbf{q}_v=\phi_x([\mathbf{x}_v,\mathbf{m}_v]),\qquad
\mathbf{i}_v=\phi_i([\mathbf{e}_t,\mathbf{e}_v]).
$$

将 $\mathbf{s}_v$、$\mathbf{q}_v$ 和 $\mathbf{i}_v$ 拼接后，计算门控残差：

$$
\mathbf{g}_v=\sigma\left(W_g[\mathbf{s}_v,\mathbf{q}_v,\mathbf{i}_v]+\mathbf{b}_g\right),
$$

$$
\mathbf{s}'_v=\mathbf{s}_v+\mathbf{g}_v\odot
\phi_\Delta([\mathbf{s}_v,\mathbf{q}_v,\mathbf{i}_v]).
$$

该设计保留原始 Token 作为恒等路径，只在历史状态和节点身份共同支持时加入自适应修正。门控偏置被初始化为负值，残差映射的输出层采用零初始化，使候选模型在训练初期接近原始路径，减少预训练表示被突然扰动。

在输出端，多尺度残差解码器从长度为 $T$ 的节点历史中构造六类统计量：

$$
\mathbf{z}_v=[
\mathbf{x}_{v,t},
\overline{\mathbf{x}}^{(3)}_v,
\overline{\mathbf{x}}^{(6)}_v,
\overline{\mathbf{x}}^{(T)}_v,
\mathbf{x}_{v,t}-\overline{\mathbf{x}}^{(3)}_v,
\overline{\mathbf{x}}^{(3)}_v-\overline{\mathbf{x}}^{(6)}_v].
$$

其中，最近观测描述当前状态，3 步、6 步和全历史均值分别提供短期、中期与窗口级参考，两个差分项描述局部偏离和中期趋势。残差网络生成逐预测步修正：

$$
\mathbf{r}_v=\phi_r(\mathbf{z}_v),\qquad
\hat{\mathbf{Y}}^{(m)}_v=\hat{\mathbf{Y}}^{(b)}_v+
\sigma(\boldsymbol{\gamma})\odot\mathbf{r}_v,
$$

其中 $\hat{\mathbf{Y}}^{(b)}_v$ 是候选模型预训练主干的基础输出，$\boldsymbol{\gamma}$ 是逐预测步可学习门控。残差输出层同样采用零初始化。候选模型的最终预测记为

$$
\hat{Y}^{(m)}=f_m(X,G;\theta_m).
$$

两个模型独立训练，以保留 Token 化、解码和优化过程带来的误差差异。候选模型的目标不是替换原始模型，而是生成结构异质的第二预测源。其是否有价值最终由融合后的误差变化判断，而不是由候选模型单独的 MAE 排名判断。

### 3.4 独立训练目标

两个分支分别最小化有效预测元素上的 L1 损失，并保留 STD-PLM 的沙漏注意力约束项。对分支 $k\in\{o,m\}$，训练目标写为

$$
\mathcal{L}^{(k)}=
\frac{1}{|\Omega_{\mathrm{tr}}|}
\sum_{(h,v)\in\Omega_{\mathrm{tr}}}
\left|Y_{h,v}-\hat{Y}^{(k)}_{h,v}\right|
+\sum_j\lambda_j\mathcal{L}^{(k)}_{\mathrm{aux},j},
$$

其中 $\Omega_{\mathrm{tr}}$ 表示训练批次中的有效预测位置，$\mathcal{L}_{\mathrm{aux},j}$ 表示原 STD-PLM 空间聚合模块的图结构与分布约束。两个分支不共享优化器状态，也不通过融合损失联合训练。固定融合和残差校准均在两个分支的最佳检查点确定后执行，不参与神经网络参数的反向传播。

### 3.5 固定互补融合

为避免针对数据集拟合额外融合参数，所有严格实验预先规定两个模型等权：

$$
\hat{Y}^{(f)}=0.5\hat{Y}^{(o)}+0.5\hat{Y}^{(m)}.
$$

该权重在 PeMS04 和 PeMS08 上保持一致，也不根据测试结果重新选择。固定规则降低了后验调参空间，使融合收益主要反映两个模型的误差互补。

### 3.6 节点-预测步残差校准

固定融合仍可能在特定节点和预测步上产生方向一致的误差。对校准集 $\mathcal{C}$ 中的每个节点 $v$ 和预测步 $h$，计算

$$
b_{h,v}=\operatorname{median}_{(X,Y)\in\mathcal{C}}
\left(Y_{h,v}-\hat{Y}^{(f)}_{h,v}\right).
$$

最终预测为

$$
\hat{Y}^{(c)}_{h,v}=\hat{Y}^{(f)}_{h,v}+b_{h,v}.
$$

中位数降低了少量异常交通状态对偏置估计的影响。所有 $b_{h,v}$ 均在测试前固定，测试标签不参与校准。

## 4 实验设计

### 4.1 数据集与设置

实验使用两个公开高速公路传感器数据集。数据概况如下。

| 数据集 | 时间范围 | 时间片数量 | 节点数 | 采样间隔 | 使用变量 |
|---|---|---:|---:|---:|---|
| PeMS04 | 2018年1月至2月 | 16,992 | 307 | 5 min | 流量 |
| PeMS08 | 2016年7月至8月 | 17,856 | 170 | 5 min | 流量 |

历史窗口和预测窗口均为 12，即使用过去 60 min 预测未来 60 min。原始时间序列按照 6:2:2 依次划分为训练、验证和测试区间，不随机打乱时间顺序。为避免早停与后验校准共享标签，验证区间再按时间顺序等分为模型选择段和校准段。模型选择段只用于早停与检查点确定，校准段只用于估计节点-预测步偏置。PeMS04 和 PeMS08 分别包含 1,687 和 1,774 个校准窗口，以及 3,375 和 3,548 个测试窗口。

所有实验固定随机种子 2026，batch size 为 32，初始学习率为 $5\times10^{-4}$，最大训练轮数为 500，早停耐心值为 80。模型使用 GPT-2 前三层、LoRA、64 维时间表示和 64 维节点嵌入，在 NVIDIA GeForce RTX 4060 Laptop GPU 上训练。

### 4.2 比较方案

组件实验包含四个层级：

1. 本地严格复现的 STD-PLM 基线；
2. 独立多尺度候选模型；
3. 原始模型与候选模型的固定等权融合；
4. 固定融合加节点-预测步校准。

为说明方法在现有交通预测模型中的性能位置，本文同时整理 STD-PLM 原论文 [11] 在相同两个数据集上报告的九类代表性基线，包括循环模型 LSTM、图时空模型 ASTGCN、AGCRN、SSTBAN 和 PDFormer，时间序列 Transformer iTransformer，以及基于预训练模型的 OFA、STGLLM 和 STLLM。由于这些数值来自原论文的训练环境与实现，仅用于文献层面的性能参照；MCC-STD 的组件贡献统一由本地严格协议下的配对实验确定。

评估指标为 MAE、RMSE 和 MAPE。设有效测试元素数为 $M$，真实值与预测值分别为 $y_i$ 和 $\hat y_i$，则

$$
\mathrm{MAE}=\frac{1}{M}\sum_{i=1}^{M}|y_i-\hat y_i|,\qquad
\mathrm{RMSE}=\sqrt{\frac{1}{M}\sum_{i=1}^{M}(y_i-\hat y_i)^2},
$$

$$
\mathrm{MAPE}=\frac{100\%}{M}\sum_{i=1}^{M}
\left|\frac{y_i-\hat y_i}{y_i}\right|.
$$

MAPE 仅在代码定义的有效非零元素上计算。进一步报告 12 个预测步的 MAE、节点级 MAE 改善比例、测试窗口级配对增益、推理延迟和峰值显存。

### 4.3 统计检验

对每个测试窗口，先在所有有效节点和预测步上计算基线与完整方法的 MAE 差。由于相邻滑动窗口共享大量观测，不能将其简单视为相互独立。本文采用适用于相关序列的移动块 bootstrap [27]，块长度设为 288 个连续窗口，对应约 24 h；每个数据集重复抽样 20,000 次以估计平均增益的 95% 置信区间。进一步将完整非重叠时间块作为符号翻转单元，对块平均增益执行精确双侧检验。逐窗口正增益比例仅作为效应分布描述，不作为独立样本显著性证据。上述检验衡量当前测试时段内的配对差异，不能替代跨随机种子的重复训练。

## 5 结果

### 5.1 总体预测性能

首先给出 STD-PLM 原论文 [11] 的公开基准结果，以确认本地复现所处的性能量级。

| 方法 | PeMS04 MAE | PeMS04 RMSE | PeMS04 MAPE | PeMS08 MAE | PeMS08 RMSE | PeMS08 MAPE |
|---|---:|---:|---:|---:|---:|---:|
| LSTM | 26.81 | 40.74 | 22.33% | 22.19 | 33.59 | 18.74% |
| ASTGCN | 22.42 | 34.75 | 15.87% | 18.86 | 28.55 | 12.50% |
| AGCRN | 19.83 | 32.26 | 12.97% | 15.95 | 25.22 | 10.09% |
| SSTBAN | 18.88 | 31.10 | 12.56% | 14.39 | 24.19 | 10.06% |
| PDFormer | 18.31 | **29.97** | 12.10% | 13.58 | 23.51 | 9.05% |
| iTransformer | 22.56 | 35.21 | 16.29% | 20.05 | 31.90 | 11.99% |
| OFA | 27.37 | 42.99 | 17.97% | 21.89 | 34.63 | 13.30% |
| STGLLM | 20.00 | 32.11 | 13.69% | 15.53 | 24.74 | 10.15% |
| STLLM | 19.00 | 30.35 | 13.55% | 14.67 | 23.50 | 10.63% |
| STD-PLM [11] | **18.16** | 30.21 | **11.89%** | **13.31** | **23.19** | **8.84%** |

在该文献表中，STD-PLM 在 PeMS04 上取得最低 MAE 和 MAPE，在 PeMS08 上取得三项最低误差，说明其适合作为本文的强预训练基线。需要强调的是，下表的本地结果采用更严格的模型选择段、校准段和测试段隔离。MCC-STD 的 MAE 为 17.7669 和 13.0084，数值上低于文献报告的 18.16 和 13.31；但由于代码版本、训练设备、优化器设置和验证集用途不同，本文不把跨表差值直接解释为受控模型增益。

| 数据集 | 方法 | MAE | RMSE | MAPE |
|---|---|---:|---:|---:|
| PeMS04 | 严格复现 STD-PLM | 18.0298 | 30.1923 | 11.7654% |
| PeMS04 | 多尺度候选模型 | 18.1973 | 30.4026 | 11.7136% |
| PeMS04 | 固定融合 | 17.8097 | 29.8179 | **11.5464%** |
| PeMS04 | 完整方法 | **17.7669** | **29.7796** | 11.7261% |
| PeMS08 | 严格复现 STD-PLM | 13.2212 | 23.3816 | 8.7565% |
| PeMS08 | 多尺度候选模型 | 13.3842 | 23.8415 | 8.8076% |
| PeMS08 | 固定融合 | 13.0389 | 23.1105 | 8.6152% |
| PeMS08 | 完整方法 | **13.0084** | **23.0534** | **8.5785%** |

完整方法相对严格复现基线在 PeMS04 和 PeMS08 上分别降低 MAE 0.2629 和 0.2128，对应相对降幅为 1.46% 和 1.61%。RMSE 同样下降。PeMS04 的最低 MAPE 出现在固定融合而不是校准后，这表明针对绝对误差拟合的中位数校准不保证同步优化百分比误差。

### 5.2 异质候选模型为何能够改善融合

多尺度候选模型单独使用时，在两个数据集上的 MAE 均高于严格复现基线。然而，固定融合分别将 MAE 降至 17.8097 和 13.0389（图 2a）。为检验这一收益是否与预测差异有关，我们进一步在严格测试缓存上计算两模型的误差相关和逐点胜率（图 2c）。

| 数据集 | 有符号误差相关 | 绝对误差相关 | 候选逐点胜率 | 误差异号比例 | 平均预测分歧 |
|---|---:|---:|---:|---:|---:|
| PeMS04 | 0.9377 | 0.9192 | 49.36% | 13.37% | 6.1163 |
| PeMS08 | 0.9159 | 0.8990 | 50.15% | 17.71% | 4.8526 |

两模型误差总体高度相关，说明它们仍共享同一预训练主干的主要行为；但相关系数并未达到 1，且候选模型在约一半有效预测点上具有更小绝对误差。PeMS04 和 PeMS08 分别有 13.37% 和 17.71% 的有效预测点呈现相反误差方向，为平均预测抵消局部偏差提供了条件。因此，候选模型的融合价值来源于局部预测差异，而不是更低的总体 MAE。该结果也说明，仅按单模型排行榜筛除较弱候选模型可能损失有用的互补信息。

### 5.3 校准的增量贡献与指标权衡

| 数据集 | 固定融合 MAE | 校准后 MAE | MAE额外降低 | 固定融合 RMSE | 校准后 RMSE | 固定融合 MAPE | 校准后 MAPE |
|---|---:|---:|---:|---:|---:|---:|---:|
| PeMS04 | 17.8097 | **17.7669** | 0.0428 | 29.8179 | **29.7796** | **11.5464%** | 11.7261% |
| PeMS08 | 13.0389 | **13.0084** | 0.0305 | 23.1105 | **23.0534** | 8.6152% | **8.5785%** |

节点-预测步校准在固定融合基础上继续降低两个数据集的 MAE 和 RMSE，说明校准时段中存在可迁移到测试时段的方向性偏差。与此同时，PeMS04 的 MAPE 回升 0.1797 个百分点。中位残差直接优化绝对偏差而非相对偏差，因此这种指标分化符合校准目标，也限制了“所有指标同步改善”的结论。图 2d 对总增益进行分解，表明主要收益来自异质模型融合，校准只提供较小的增量改进。

### 5.4 分预测步性能

| 数据集 | 预测步 | 基线 MAE | 完整方法 MAE | 降幅 |
|---|---:|---:|---:|---:|
| PeMS04 | 3 | 17.2310 | 17.0465 | 0.1845 |
| PeMS04 | 6 | 18.0444 | 17.8022 | 0.2422 |
| PeMS04 | 9 | 18.6563 | 18.3407 | 0.3156 |
| PeMS04 | 12 | 19.2732 | 18.8575 | 0.4157 |
| PeMS08 | 3 | 12.3835 | 12.2421 | 0.1414 |
| PeMS08 | 6 | 13.2553 | 13.0471 | 0.2083 |
| PeMS08 | 9 | 13.8898 | 13.6349 | 0.2549 |
| PeMS08 | 12 | 14.4337 | 14.0994 | 0.3343 |

两个数据集上的 MAE 降幅均随预测范围整体增大（图 2b）。第 12 个预测步的改善约为第 3 个预测步的 2.25 倍（PeMS04）和 2.36 倍（PeMS08）。由于表中比较的是完整方法与基线，该趋势反映融合和校准的共同作用，不能单独归因于校准模块。它表明结构异质预测在较长时距上具有更明显的互补空间。

![图2 误差互补与预测性能](figures/fig2_complementarity_performance.png)

**图 2. 误差互补机制与预测性能。** (a) 候选模型、固定融合和完整 MCC-STD 相对严格复现基线的 MAE 增益，正值表示误差降低；候选模型的负值保留显示其独立退化。(b) 完整方法在 12 个预测步上的 MAE 增益。(c) 候选模型逐点胜率、两模型误差异号比例和有符号误差相关系数。(d) 固定融合与节点-预测步校准对总 MAE 增益的分解。所有结果来自固定随机种子 2026 的严格测试缓存。

### 5.5 节点与窗口级分析

在 PeMS04 上，完整方法改善 287/307 个节点，比例为 93.49%；平均和中位节点增益分别为 0.2629 和 0.1699。在 PeMS08 上，135/170 个节点得到改善，比例为 79.41%；平均和中位节点增益分别为 0.2128 和 0.1166。图 3a 给出所有节点的排序增益，并保留负增益节点。PeMS08 的最大节点退化为 1.0098，说明方法并非对每个节点都有效，后续可以研究节点自适应融合或退化保护机制。

测试窗口级结果与节点分析一致。PeMS04 的平均窗口增益为 0.2629，约 24 h 移动块 bootstrap 的 95% 置信区间为 [0.2282, 0.2968]，88.18% 的窗口具有正增益；11 个用于精确符号翻转的完整时间块均为正增益，双侧 $p=0.00098$。PeMS08 的平均窗口增益为 0.2128，分块置信区间为 [0.1737, 0.2564]，正增益窗口比例为 75.68%；12 个完整时间块均为正增益，双侧 $p=0.00049$。图 3b 显示完整时间块增益及总体均值置信区间。分块区间比逐窗口独立抽样更宽，但仍不跨越零，说明平均改善不是由少量相邻窗口重复放大造成的。

### 5.6 推理效率

| 数据集 | 模型 | 平均批延迟（ms） | 峰值显存（MB） |
|---|---|---:|---:|
| PeMS04 | 严格复现 STD-PLM | 80.12 | 5089.1 |
| PeMS04 | 多尺度候选模型 | 94.50 | 5160.5 |
| PeMS08 | 严格复现 STD-PLM | 77.01 | 3486.2 |
| PeMS08 | 多尺度候选模型 | 86.19 | 3545.4 |

严格复现基线和多尺度候选模型的总参数量约为 66.15M 和 71.63M，可训练参数量分别为 3.13M 和 8.61M；双模型合计约为 137.77M 总参数和 11.74M 可训练参数。图 3c 对比两个单模型的实测批延迟。完整方法需要两次模型前向计算，因此表中和图中的单模型延迟不能直接视为完整系统延迟。该开销是当前框架最主要的部署限制，后续可通过共享 PLM 主干、蒸馏或低秩融合减少重复计算。

![图3 空间覆盖时间稳健性与效率](figures/fig3_robustness_efficiency.png)

**图 3. 空间覆盖、时间稳健性与效率。** (a) 按增益从高到低排列的节点级 MAE 变化，绿色和红色分别表示改善与退化。(b) 约 24 h 完整时间块的平均 MAE 增益；圆点表示各完整块，菱形表示全部测试窗口的平均增益，误差线表示 20,000 次循环移动块 bootstrap 的 95% 置信区间。(c) batch size 32 下两个单模型的 GPU 批推理延迟，包含 3 个预热批次和 20 个测量批次。双模型总参数量为 137.77M；完整双模型端到端延迟尚未实测，不由单模型柱值推断。

## 6 讨论

本研究最重要的结果不是候选模型取得更低的独立误差，而是一个独立性能略弱的模型仍可提供有价值的互补预测。该结果提示，交通预测模型筛选不应只依据单模型 MAE，还应分析误差相关性、节点差异和预测步差异。固定等权融合限制了参数自由度，使该互补性能够在两个数据集上以相同规则接受检验。

节点-预测步校准进一步改善 MAE 和 RMSE，但其贡献小于固定融合。该模块的价值主要有两点：一是针对传感器和预测范围的系统偏差进行显式修正；二是通过独立时间校准段形成可审计的数据边界。PeMS04 上 MAPE 在校准后略有回升，也说明单一残差校准目标不能同时保证所有误差指标最优。

结果还揭示了三个限制。首先，实验只包含 PeMS04 和 PeMS08，不能据此推断跨城市泛化能力。其次，用户设定为单随机种子实验，窗口级统计显著性不能代替跨训练重复的方差估计。最后，完整方法包含两个独立模型，精度收益伴随近似双模型规模和额外推理延迟。因而，当前结论应限定为：在固定种子和严格时间切分下，互补融合与独立校准能够稳定降低两个 PeMS 数据集的 MAE。

## 7 结论

本文提出一个面向 STD-PLM 交通预测的多尺度互补双模型框架，并使用独立节点-预测步残差校准修正融合偏差。严格无泄漏实验显示，完整方法在 PeMS04 和 PeMS08 上分别取得 17.7669 和 13.0084 的 MAE，相比严格复现基线降低 1.46% 和 1.61%。收益在较长预测步和多数节点上更明显，配对窗口检验也支持平均改善。与此同时，候选模型独立性能下降、PeMS04 的 MAPE 未在校准后达到最优、双模型推理成本增加。后续工作将研究共享主干和节点自适应融合，并在多随机种子和更多交通网络上检验结论。

## 参考文献

[1] Y. Li, R. Yu, C. Shahabi, and Y. Liu, “Diffusion convolutional recurrent neural network: Data-driven traffic forecasting,” in *Proc. Int. Conf. Learn. Representations (ICLR)*, 2018.

[2] B. Yu, H. Yin, and Z. Zhu, “Spatio-temporal graph convolutional networks: A deep learning framework for traffic forecasting,” in *Proc. 27th Int. Joint Conf. Artif. Intell. (IJCAI)*, pp. 3634-3640, 2018, doi: 10.24963/ijcai.2018/505.

[3] Z. Wu, S. Pan, G. Long, J. Jiang, and C. Zhang, “Graph WaveNet for deep spatial-temporal graph modeling,” in *Proc. 28th Int. Joint Conf. Artif. Intell. (IJCAI)*, pp. 1907-1913, 2019, doi: 10.24963/ijcai.2019/264.

[4] L. Bai, L. Yao, C. Li, X. Wang, and C. Wang, “Adaptive graph convolutional recurrent network for traffic forecasting,” in *Advances in Neural Information Processing Systems*, vol. 33, pp. 17804-17815, 2020.

[5] Z. Wu, S. Pan, G. Long, J. Jiang, X. Chang, and C. Zhang, “Connecting the dots: Multivariate time series forecasting with graph neural networks,” in *Proc. 26th ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining*, pp. 753-763, 2020, doi: 10.1145/3394486.3403118.

[6] Z. Shao, Z. Zhang, W. Wei, F. Wang, Y. Xu, X. Cao, and C. S. Jensen, “Decoupled dynamic spatial-temporal graph neural network for traffic forecasting,” *Proc. VLDB Endowment*, vol. 15, no. 11, pp. 2733-2746, 2022, doi: 10.14778/3551793.3551827.

[7] S. Lan, Y. Ma, W. Huang, W. Wang, H. Yang, and P. Li, “DSTAGNN: Dynamic spatial-temporal aware graph neural network for traffic flow forecasting,” in *Proc. 39th Int. Conf. Mach. Learn.*, vol. 162, pp. 11906-11917, 2022.

[8] Z. Shao, Z. Zhang, F. Wang, W. Wei, and Y. Xu, “Spatial-temporal identity: A simple yet effective baseline for multivariate time series forecasting,” in *Proc. 31st ACM Int. Conf. Inf. Knowl. Manage.*, pp. 4454-4458, 2022, doi: 10.1145/3511808.3557702.

[9] J. Jiang, C. Han, W. X. Zhao, and J. Wang, “PDFormer: Propagation delay-aware dynamic long-range Transformer for traffic flow prediction,” in *Proc. AAAI Conf. Artif. Intell.*, vol. 37, no. 4, pp. 4365-4373, 2023, doi: 10.1609/aaai.v37i4.25556.

[10] H. Liu, Z. Dong, R. Jiang, J. Deng, J. Deng, Q. Chen, and X. Song, “Spatio-temporal adaptive embedding makes vanilla Transformer SOTA for traffic forecasting,” in *Proc. 32nd ACM Int. Conf. Inf. Knowl. Manage.*, pp. 4125-4129, 2023, doi: 10.1145/3583780.3615160.

[11] Y. Huang, X. Mao, S. Guo, Y. Chen, J. Shen, T. Li, Y. Lin, and H. Wan, “STD-PLM: Understanding both spatial and temporal properties of spatial-temporal data with PLM,” in *Proc. AAAI Conf. Artif. Intell.*, vol. 39, no. 11, pp. 11817-11825, 2025, doi: 10.1609/aaai.v39i11.33286.

[12] T. Bogaerts, A. D. Masegosa, J. S. Angarita-Zapata, E. Onieva, and P. Hellinckx, “A graph CNN-LSTM neural network for short and long-term traffic forecasting based on trajectory data,” *Transportation Research Part C: Emerging Technologies*, vol. 112, pp. 62-77, 2020, doi: 10.1016/j.trc.2020.01.010.

[13] G. Li, V. L. Knoop, and H. van Lint, “Multistep traffic forecasting by dynamic graph convolution: Interpretations of real-time spatial correlations,” *Transportation Research Part C: Emerging Technologies*, vol. 128, Art. no. 103185, 2021, doi: 10.1016/j.trc.2021.103185.

[14] K. Lee and W. Rhee, “DDP-GCN: Multi-graph convolutional network for spatiotemporal traffic forecasting,” *Transportation Research Part C: Emerging Technologies*, vol. 134, Art. no. 103466, 2022, doi: 10.1016/j.trc.2021.103466.

[15] Z. Wang et al., “Spatiotemporal Fusion Transformer for large-scale traffic forecasting,” *Information Fusion*, vol. 107, Art. no. 102293, 2024, doi: 10.1016/j.inffus.2024.102293.

[16] Y. He, L. Li, X. Zhu, and K. L. Tsui, “Multi-Graph Convolutional-Recurrent Neural Network (MGC-RNN) for short-term forecasting of transit passenger flow,” *IEEE Transactions on Intelligent Transportation Systems*, vol. 23, no. 10, pp. 18155-18174, 2022, doi: 10.1109/TITS.2022.3150600.

[17] J. M. Bates and C. W. J. Granger, “The combination of forecasts,” *Operational Research Quarterly*, vol. 20, no. 4, pp. 451-468, 1969, doi: 10.1057/jors.1969.103.

[18] V. R. R. Jose and R. L. Winkler, “Simple robust averages of forecasts: Some empirical results,” *International Journal of Forecasting*, vol. 24, no. 1, pp. 163-169, 2008, doi: 10.1016/j.ijforecast.2007.06.001.

[19] T. Mallick, J. Macfarlane, and P. Balaprakash, “Uncertainty quantification for traffic forecasting using deep-ensemble-based spatiotemporal graph neural networks,” *IEEE Transactions on Intelligent Transportation Systems*, vol. 25, no. 8, pp. 9141-9152, 2024, doi: 10.1109/TITS.2024.3381099.

[20] Y. Wang, C. Jing, W. Huang, S. Jin, and X. Lv, “Adaptive spatiotemporal InceptionNet for traffic flow forecasting,” *IEEE Transactions on Intelligent Transportation Systems*, vol. 24, no. 4, pp. 3882-3907, 2023, doi: 10.1109/TITS.2023.3237205.

[21] J. Kong, X. Fan, M. Zuo, M. Deveci, X. Jin, and K. Zhong, “ADCT-Net: Adaptive traffic forecasting neural network via dual-graphic cross-fused Transformer,” *Information Fusion*, vol. 103, Art. no. 102122, 2024, doi: 10.1016/j.inffus.2023.102122.

[22] M. Chen, L. Han, Y. Xu, T. Zhu, J. Wang, and L. Sun, “Temporal-aware structure-semantic-coupled graph network for traffic forecasting,” *Information Fusion*, vol. 107, Art. no. 102339, 2024, doi: 10.1016/j.inffus.2024.102339.

[23] Q. Li, P. Xu, D. He, Y. Wu, H. Tan, and X. Yang, “Multi-source information fusion graph convolution network for traffic flow prediction,” *Expert Systems with Applications*, vol. 252, Art. no. 124288, 2024, doi: 10.1016/j.eswa.2024.124288.

[24] J. Ma, J. Zhao, and Y. Hou, “Spatial-temporal Transformer networks for traffic flow forecasting using a pre-trained language model,” *Sensors*, vol. 24, no. 17, Art. no. 5502, 2024, doi: 10.3390/s24175502.

[25] L. Fang, W. Xiang, S. Pan, F. D. Salim, and Y.-P. P. Chen, “Spatiotemporal pretrained large language model for forecasting with missing values,” *IEEE Internet of Things Journal*, vol. 12, no. 10, pp. 13838-13850, 2025, doi: 10.1109/JIOT.2024.3524030.

[26] S. F. Ahmed, S. A. Kuldeep, S. J. Rafa, J. Fazal, M. Hoque, G. Liu, and A. H. Gandomi, “Enhancement of traffic forecasting through graph neural network-based information fusion techniques,” *Information Fusion*, vol. 110, Art. no. 102466, 2024, doi: 10.1016/j.inffus.2024.102466.

[27] H. R. Künsch, “The jackknife and the bootstrap for general stationary observations,” *The Annals of Statistics*, vol. 17, no. 3, pp. 1217-1241, 1989, doi: 10.1214/aos/1176347265.
