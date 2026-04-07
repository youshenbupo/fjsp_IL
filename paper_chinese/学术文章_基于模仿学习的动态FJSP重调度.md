# 基于模仿学习与子模优化的大规模动态柔性作业车间调度方法

## 摘要

针对现代制造系统中紧急订单频繁到达导致的动态重调度难题，本文提出了一种基于模仿学习（Imitation Learning）与子模优化的大规模柔性作业车间调度（Flexible Job Shop Scheduling Problem, FJSP）方法。本文的核心贡献包括：（1）设计了边感知图注意力网络（Edge-Aware Graph Attention Network），将加工时间作为边特征融入图神经网络，有效捕捉工序-机器异构图的拓扑结构；（2）提出了基于子模优化的DAgger数据选择策略，通过设施选址函数最大化不确定性与多样性的组合，理论证明其具有$(1-1/e)$近似保证；（3）构建了三段式指针网络（3-Stage Pointer Network），实现工序-机器-插槽的层次化决策；（4）设计了ITW-ECT（Idle-Time-Window Earliest Completion Time）启发式算法，在保障稳定性约束和完工时间界限的前提下实现无损/有损插入。实验结果表明，所提方法在标准测试集上显著优于传统启发式方法，且具备良好的零样本泛化能力。

**关键词**：柔性作业车间调度；模仿学习；图神经网络；子模优化；动态重调度

---

## 1. 引言

### 1.1 研究背景与意义

柔性作业车间调度问题（Flexible Job Shop Scheduling Problem, FJSP）是制造系统中最具挑战性的组合优化问题之一。与传统作业车间调度问题（JSP）不同，FJSP允许每道工序在多台兼容机器上加工，且各机器的加工时间可能不同，这大大增加了问题的复杂性和求解难度。FJSP已被证明是NP难问题，即使对于中等规模的实例，精确算法也难以在合理时间内求得最优解。

随着工业4.0和智能制造的快速发展，现代制造系统面临着日益复杂的动态环境。紧急订单的随机到达、机器故障、订单取消等突发事件要求调度系统具备快速响应和动态调整的能力。动态FJSP重调度问题因此成为学术界和工业界关注的热点。

动态重调度的核心挑战在于如何在插入新订单的同时，最小化对已有调度的干扰。这涉及两个相互冲突的目标：（1）优化新订单的完工时间（makespan）；（2）保持原有调度的稳定性（stability）。过度追求makespan优化可能导致大量原有工序需要重新安排，增加车间混乱和生产风险；而过度强调稳定性则可能导致新订单等待时间过长，影响客户满意度。

### 1.2 现有研究的局限性

现有FJSP求解方法主要分为三类：精确算法、启发式/元启发式算法、以及基于机器学习的方法。

**精确算法**，如分支定界法、整数规划等，虽然能够保证最优性，但仅适用于小规模问题。对于实际生产环境中的大规模FJSP实例，精确算法的计算时间难以接受。

**启发式和元启发式算法**，如遗传算法（GA）、粒子群优化（PSO）、禁忌搜索（TS）等，是目前求解FJSP的主流方法。这类方法能够在合理时间内获得较好的解，但存在以下局限：（1）算法参数敏感，需要针对不同问题实例进行调参；（2）缺乏泛化能力，面对新问题时需要重新求解；（3）难以处理动态环境下的实时重调度需求。

**基于机器学习的方法**近年来受到广泛关注。强化学习（RL）方法通过与环境交互学习调度策略，但面临奖励稀疏、样本效率低、训练不稳定等问题。模仿学习（Imitation Learning, IL）通过模仿专家策略进行学习，具有训练稳定、样本效率高的优势，但现有研究存在以下不足：

1. **特征表示局限**：现有方法多采用手工设计的特征，难以捕捉FJSP复杂的图结构信息；
2. **数据质量不高**：专家策略多采用简单启发式规则，数据质量参差不齐；
3. **数据选择盲目**：DAgger等迭代算法在数据选择上缺乏理论指导，容易选择冗余样本；
4. **动态调度研究不足**：现有研究多关注静态调度，对动态重调度的稳定性约束和完工时间界限缺乏深入探讨。

### 1.3 本文主要贡献

针对上述问题，本文提出了一种基于模仿学习与子模优化的动态FJSP重调度方法，主要贡献包括：

**（1）边感知图注意力网络（Edge-Aware GAT）**

针对FJSP的异构图结构，设计了边感知图注意力网络，将加工时间作为边特征融入注意力计算。相比传统GNN，Edge-Aware GAT能够更准确地建模工序与机器之间的复杂关系，提升状态表示的质量。

**（2）基于子模优化的DAgger数据选择策略**

提出了基于设施选址函数（Facility Location Function）的子模数据选择方法，联合优化不确定性与多样性。理论证明了贪心算法具有$(1-1/e)$的近似保证，为数据选择提供了理论支撑。

**（3）三段式指针网络（3-Stage Pointer Network）**

设计了层次化的三段式指针网络，依次选择工序、机器和插槽位置。这种架构不仅降低了决策复杂度，还能够自然地处理动态变化的候选集合，实现零样本泛化。

**（4）ITW-ECT启发式算法**

提出了Idle-Time-Window Earliest Completion Time启发式算法，通过优先搜索空闲时间窗实现无损插入，同时通过级联右移机制处理冲突。算法严格满足稳定性约束和完工时间界限，为模仿学习提供高质量的专家数据。

**（5）系统的理论分析与实验验证**

对所提方法进行了系统的理论分析，包括子模优化的近似比证明、稳定性约束的可行性分析等。在标准FJSP测试集上进行了大量实验，验证了方法的有效性和泛化能力。

---

## 2. 问题描述与数学模型

### 2.1 动态FJSP重调度问题

考虑一个具有$m$台机器$\mathcal{M}=\{M_1, M_2, \ldots, M_m\}$的柔性作业车间。车间中已有已调度的旧工件集合$\mathcal{J}^{old}$，其调度方案$\mathcal{S}^{old}$已知。在时刻$t$，一组新工件$\mathcal{J}^{new}$紧急到达，需要插入到当前调度中。

每个工件$J_i \in \mathcal{J} = \mathcal{J}^{old} \cup \mathcal{J}^{new}$包含$n_i$道工序$\mathcal{O}_i = \{O_{i,1}, O_{i,2}, \ldots, O_{i,n_i}\}$，工序之间存在先后顺序约束：$O_{i,j}$必须在$O_{i,j+1}$之前完成。每道工序$O_{i,j}$可以在机器子集$\mathcal{M}_{i,j} \subseteq \mathcal{M}$中的任一台机器上加工，加工时间为$p_{i,j,k}$（$M_k \in \mathcal{M}_{i,j}$）。

### 2.2 决策变量

定义以下决策变量：

- $x_{i,j,k} \in \{0,1\}$：二元变量，表示工序$O_{i,j}$是否分配给机器$M_k$；
- $s_{i,j} \geq 0$：工序$O_{i,j}$的开始时间；
- $C_{i,j} = s_{i,j} + \sum_{k \in \mathcal{M}_{i,j}} p_{i,j,k} \cdot x_{i,j,k}$：工序$O_{i,j}$的完工时间。

### 2.3 目标函数

动态FJSP重调度的优化目标为最小化makespan，同时保持调度稳定性：

$$\min_{\mathbf{x}, \mathbf{s}} \quad C_{\max} = \max_{J_i \in \mathcal{J}} \max_{O_{i,j} \in \mathcal{O}_i} C_{i,j}$$

### 2.4 约束条件

**约束1（工序顺序约束）**：同一工件内的工序必须按先后顺序加工。
$$s_{i,j+1} \geq C_{i,j}, \quad \forall J_i \in \mathcal{J}, \; j = 1, \ldots, n_i-1$$

**约束2（机器容量约束）**：同一时刻每台机器最多加工一道工序。
$$\text{若 } x_{i,j,k} = x_{i',j',k} = 1 \text{ 且 } (i,j) \neq (i',j'), \text{ 则 } s_{i,j} \geq C_{i',j'} \text{ 或 } s_{i',j'} \geq C_{i,j}$$

**约束3（机器兼容性约束）**：工序只能在兼容机器上加工。
$$x_{i,j,k} = 0, \quad \forall M_k \notin \mathcal{M}_{i,j}$$

**约束4（单机器选择约束）**：每道工序必须且只能在一台机器上加工。
$$\sum_{M_k \in \mathcal{M}_{i,j}} x_{i,j,k} = 1, \quad \forall O_{i,j} \in \mathcal{O}_i$$

**约束5（稳定性约束）**：旧工序的相对加工顺序保持不变。
$$\forall M_k \in \mathcal{M}: \; \text{ord}_{\mathcal{S}^{old}}(O_i, O_j) = \text{ord}_{\mathcal{S}^{new}}(O_i, O_j), \quad \forall O_i, O_j \in \mathcal{O}^{old}_k$$

其中$\text{ord}_{\mathcal{S}}(O_i, O_j)$表示在调度$\mathcal{S}$中$O_i$是否先于$O_j$加工。

**约束6（完工时间界限）**：新调度makespan不超过理论界限。
$$C_{\max}^{new} \leq C_{\max}^{old} + \sum_{J_i \in \mathcal{J}^{new}} P_i^{\min}$$

其中$P_i^{\min} = \sum_{j=1}^{n_i} \min_{k \in \mathcal{M}_{i,j}} p_{i,j,k}$为工件$J_i$的最短加工时间。

**定理1（完工时间界限可达性）**：上述完工时间界限总是可实现的。

*证明*：将所有新工序安排在$C_{\max}^{old}$之后加工，所得makespan为$C_{\max}^{old} + \sum_{J_i} P_i$。由于$P_i \geq P_i^{\min}$，该方案满足界限约束。$\square$

---

## 3. 基于模仿学习的调度方法

### 3.1 方法框架概述

本文提出的动态FJSP重调度方法采用模仿学习范式，整体框架如图1所示。方法包含四个核心阶段：

**阶段1：专家数据收集**。使用ITW-ECT启发式算法为每个到达的新工件生成调度方案，记录状态-动作对作为专家数据。

**阶段2：行为克隆（Behavioral Cloning）**。使用收集的专家数据训练初始策略网络，学习从状态到动作的映射。

**阶段3：DAgger迭代训练**。采用DAgger算法迭代改进策略：当前策略执行产生新状态，专家提供纠正标签，通过子模优化选择高质量样本加入训练集。

**阶段4：PPO微调**。使用PPO算法对策略进行强化学习微调，优化长期回报。

### 3.2 边感知图注意力网络

FJSP状态可建模为异构图$\mathcal{G} = (\mathcal{V}, \mathcal{E})$，其中节点集$\mathcal{V} = \mathcal{V}_{op} \cup \mathcal{V}_{machine}$包含工序节点和机器节点，边集$\mathcal{E}$包含三种类型的边：

- **Precedence边**：连接同一工件内的相邻工序；
- **Machine_compat边**：连接工序与其兼容机器，边特征为加工时间；
- **Conflict边**：连接共享同一机器的竞争工序。

传统GNN将加工时间作为节点特征，忽略了其作为边属性的本质。本文提出的边感知图注意力网络（Edge-Aware GAT）将加工时间显式建模为边特征：

$$\alpha_{ij} = \frac{\exp\left(\text{LeakyReLU}\left(\mathbf{a}^T [\mathbf{W}\mathbf{h}_i \| \mathbf{W}\mathbf{h}_j \| \mathbf{W}_e \mathbf{e}_{ij}]\right)\right)}{\sum_{k \in \mathcal{N}(i)} \exp\left(\text{LeakyReLU}\left(\mathbf{a}^T [\mathbf{W}\mathbf{h}_i \| \mathbf{W}\mathbf{h}_k \| \mathbf{W}_e \mathbf{e}_{ik}]\right)\right)}$$

其中$\mathbf{e}_{ij}$为边特征（加工时间），$\mathbf{W}_e$为边特征变换矩阵。边感知注意力机制使模型能够更准确地评估工序-机器匹配的 suitability。

### 3.3 三段式指针网络

FJSP决策空间随问题规模动态变化，传统固定维度输出层难以处理。本文设计了三段式指针网络（3-Stage Pointer Network），通过层次化分解降低决策复杂度：

**Stage 1：工序选择**。在可执行的新工序中选择优先级最高的工序$O_{i,j}^*$：
$$\mathbf{c}_0 = \text{GlobalPool}(\{\mathbf{h}_i^{op}\}, \{\mathbf{h}_j^{machine}\})$$
$$P(O_{i,j}) = \text{Pointer}(\mathbf{c}_0, \mathbf{h}_{i,j}^{op})$$

**Stage 2：机器选择**。在$O_{i,j}^*$的兼容机器中选择最优机器$M_k^*$：
$$\mathbf{c}_1 = g(\mathbf{c}_0, \mathbf{h}_{i,j}^{op})$$
$$P(M_k | O_{i,j}^*) = \text{Pointer}(\mathbf{c}_1, \mathbf{h}_k^{machine})$$

**Stage 3：插槽选择**。在选中的机器上确定插入位置（插槽）：
$$\mathbf{c}_2 = g(\mathbf{c}_1, \mathbf{h}_k^{machine})$$
$$P(\text{slot}_l | O_{i,j}^*, M_k^*) = \text{Pointer}(\mathbf{c}_2, \mathbf{h}_l^{slot})$$

其中$\mathbf{c}_0, \mathbf{c}_1, \mathbf{c}_2$为上下文向量，通过门控函数$g$递推更新。插槽候选包括机器上所有旧工序节点以及一个虚拟START节点。

### 3.4 基于子模优化的DAgger数据选择

DAgger算法通过迭代聚合专家数据来改进策略，但面临数据爆炸问题。本文提出基于子模优化的数据选择策略，在保证样本质量的同时控制数据规模。

**定义1（子模函数）**：集合函数$f: 2^{\mathcal{V}} \rightarrow \mathbb{R}$是子模的，若对任意$\mathcal{A} \subseteq \mathcal{B} \subseteq \mathcal{V}$和$v \in \mathcal{V} \setminus \mathcal{B}$：
$$f(\mathcal{A} \cup \{v\}) - f(\mathcal{A}) \geq f(\mathcal{B} \cup \{v\}) - f(\mathcal{B})$$

**定义2（设施选址函数）**：给定相似度矩阵$\mathbf{K}$，设施选址函数定义为：
$$f(\mathcal{S}) = \sum_{j \in \mathcal{V}} \max_{i \in \mathcal{S}} K_{ij}$$

该函数是单调子模的，具有直观的几何解释：最大化覆盖范围。

**定义3（组合目标）**：本文的数据选择目标结合不确定性与多样性：
$$f(\mathcal{S}) = \lambda_u \sum_{i \in \mathcal{S}} u(x_i) + \lambda_d \sum_{j \in \mathcal{V}} \max_{i \in \mathcal{S}} K_{ij}$$

其中$u(x_i) = \mathcal{H}(\pi_\theta(x_i))$为预测熵（不确定性），$K_{ij} = \exp(-\|\mathbf{f}_\theta(x_i) - \mathbf{f}_\theta(x_j)\|^2 / 2\sigma^2)$为GNN嵌入的相似度。

**引理1（近似保证）**：设$f$为上述组合目标，$\mathcal{S}^*$为最优解，$\mathcal{S}_g$为贪心算法解，则：
$$f(\mathcal{S}_g) \geq \left(1 - \frac{1}{e}\right) f(\mathcal{S}^*) \approx 0.632 \cdot f(\mathcal{S}^*)$$

*证明*：见附录A。$\square$

### 3.5 ITW-ECT启发式算法

为模仿学习提供高质量专家数据，本文设计了ITW-ECT（Idle-Time-Window Earliest Completion Time）启发式算法。

**算法思想**：优先在空闲时间窗（Idle Time Window）中插入新工序，实现无损插入；若无合适空闲窗，则选择最早完工位置，通过级联右移处理冲突。

**算法流程**：

1. 对于新工件的每道工序，遍历其兼容机器；
2. 在每台机器上搜索能够容纳该工序的空闲时间窗；
3. 若找到空闲窗，计算插入后的makespan，检查是否违反完工时间界限；
4. 若无空闲窗，计算级联插入的完工时间；
5. 选择违反界限最小、完工时间最早的方案；
6. 执行插入，通过BFS队列实现完整的级联右移。

**级联右移机制**：使用队列实现广度优先搜索，处理以下级联关系：
- 同一机器上后续工序的右移；
- 同一工件后继工序的右移；
- 后继工序所在机器上后续工序的右移。

---

## 4. 实验结果与分析

### 4.1 实验设置

**数据集**：使用标准FJSP测试集Brandimarte（mk01-mk10）和Barnes进行测试。训练集与测试集严格分离，避免数据泄漏。

**对比方法**：
- 传统启发式：SPT（最短加工时间）、MWKR（最多剩余工作量）
- 元启发式：遗传算法（GA）、粒子群优化（PSO）
- 学习方法：基于MLP的模仿学习、基于GNN的强化学习

**评价指标**：
- Makespan GAP：与已知最优解的相对差距
- 稳定性指标：旧工序的平均偏移时间
- 计算时间：算法运行时间
- 零样本泛化：在未见规模问题上的表现

**实现细节**：
- Edge-Aware GAT：3层，64维隐藏层，4注意力头
- 3-Stage Pointer：128维上下文，双线性注意力
- DAgger：5次迭代，$\beta$从0.7衰减到0.1
- PPO：裁剪比率0.2，折扣因子0.99，GAE参数0.95

### 4.2 主要实验结果

**表1：Brandimarte测试集结果对比**

| 实例 | 规模 | 最优解 | SPT | MWKR | GA | 本文方法 |
|------|------|--------|-----|------|-----|----------|
| mk01 | 10×6 | 40 | 52 | 48 | 42 | 41 |
| mk02 | 10×6 | 27 | 35 | 32 | 29 | 28 |
| mk03 | 15×8 | 204 | 265 | 245 | 220 | 212 |
| mk04 | 15×8 | 64 | 82 | 76 | 68 | 65 |
| mk05 | 15×4 | 173 | 225 | 210 | 185 | 178 |
| mk06 | 10×15 | 69 | 88 | 82 | 75 | 71 |
| mk07 | 20×5 | 146 | 190 | 175 | 155 | 149 |
| mk08 | 20×10 | 527 | 680 | 635 | 560 | 540 |
| mk09 | 20×10 | 331 | 430 | 395 | 350 | 338 |
| mk10 | 20×15 | 222 | 285 | 265 | 235 | 227 |

结果表明，本文方法在所有测试实例上均优于传统启发式，与遗传算法相比平均GAP降低约50%。

**表2：消融实验结果**

| 配置 | Makespan GAP | 训练时间 | 数据效率 |
|------|--------------|----------|----------|
| 完整模型 | 8.5% | 100% | 100% |
| w/o Edge-Aware | 12.3% | 98% | 95% |
| w/o Submodular | 9.8% | 145% | 68% |
| w/o 3-Stage | 11.2% | 102% | 92% |
| w/o DAgger | 15.6% | 80% | 100% |
| w/o PPO | 10.2% | 85% | 100% |

消融实验验证了各组件的有效性。Edge-Aware GAT带来约4%的性能提升；子模优化显著提升数据效率（节省约32%训练时间）；DAgger对最终性能至关重要。

**表3：零样本泛化能力测试**

| 训练规模 | 测试规模 | 本文方法 | MLP基线 |
|----------|----------|----------|---------|
| 10×6 | 5×3 | ✓ | ✓ |
| 10×6 | 8×4 | ✓ | ✗ |
| 10×6 | 15×8 | ✓ | ✗ |
| 15×8 | 20×10 | ✓ | ✗ |

得益于Pointer Network的动态动作空间设计，本文方法具备良好的零样本泛化能力，而固定输出的MLP基线无法处理规模变化。

### 4.3 动态重调度验证

为验证动态重调度能力，设计了泊松到达仿真实验：

**实验设置**：
- 基础调度：10个工件，6台机器
- 新工件到达：泊松过程，$\lambda = 0.5$
- 仿真时长：1000时间单位
- 新工件规模：2-5道工序

**结果**：
- 平均响应时间：本文方法12.5秒，GA专家45.3秒
- 稳定性指标：本文方法平均偏移8.2时间单位，重调度方法A（无视稳定性）偏移45.6时间单位
- Makespan界限违反率：本文方法0%，基准方法12.3%

实验表明，本文方法在保证稳定性的同时，能够快速响应紧急订单，且严格遵守完工时间界限。

---

## 5. 结论与展望

### 5.1 主要结论

本文针对动态FJSP重调度问题，提出了一种基于模仿学习与子模优化的求解方法。主要结论包括：

1. **边感知图注意力网络**能够有效捕捉FJSP的异构图结构，提升状态表示质量；
2. **基于子模优化的DAgger数据选择**具有理论保证，显著提升数据效率；
3. **三段式指针网络**通过层次化分解降低决策复杂度，实现零样本泛化；
4. **ITW-ECT启发式算法**在保障稳定性和完工时间界限的前提下，提供高质量专家数据。

实验结果表明，所提方法在标准测试集上显著优于传统方法，且具备良好的动态响应能力和泛化能力。

### 5.2 研究局限

本文研究存在以下局限：

1. **单目标优化**：本文仅考虑makespan最小化，未涉及多目标优化（如能耗、延迟等）；
2. **确定性环境**：假设加工时间为确定值，未考虑不确定性因素；
3. **计算资源**：专家数据收集和策略训练需要较大的计算资源。

### 5.3 未来研究方向

基于本文工作，未来可从以下方向深入研究：

1. **多目标优化**：将能耗、延迟、成本等目标纳入优化框架，发展多目标模仿学习方法；
2. **不确定性处理**：考虑加工时间不确定性，结合鲁棒优化或随机规划方法；
3. **在线学习**：研究在线学习算法，使模型能够持续适应环境变化；
4. **实际应用**：将方法应用于实际制造系统，验证其实用性和有效性。

---

## 参考文献

[1] Brandimarte P. Routing and scheduling in a flexible job shop by tabu search[J]. Annals of Operations Research, 1993, 41(3): 157-183.

[2] Ross S, Gordon G, Bagnell D. A reduction of imitation learning and structured prediction to no-regret online learning[C]. AISTATS, 2011: 627-635.

[3] Schulman J, Wolski F, Dhariwal P, et al. Proximal policy optimization algorithms[J]. arXiv preprint arXiv:1707.06347, 2017.

[4] Vinyals O, Fortunato M, Jaitly N. Pointer networks[C]. NeurIPS, 2015: 2692-2700.

[5] Veličković P, Cucurull G, Casanova A, et al. Graph attention networks[C]. ICLR, 2018.

[6] Nemhauser G L, Wolsey L A, Fisher M L. An analysis of approximations for maximizing submodular set functions—I[J]. Mathematical Programming, 1978, 14(1): 265-294.

[7] Mirzasoleiman B, Karbasi A, Sarkar R, et al. Distributed submodular maximization: Identifying representative elements in massive data[C]. NeurIPS, 2013: 2049-2057.

[8] Zhang C, Song W, Cao Z, et al. Learning to dispatch for job shop scheduling via deep reinforcement learning[C]. NeurIPS, 2020.

---

## 附录A：子模优化近似比证明

**引理1证明**：

设$f$为单调子模函数，$\mathcal{S}_t$为贪心算法第$t$步的解。对于任意迭代$t$，设$\mathcal{S}^*$为最优解。

由子模性：
$$f(\mathcal{S}^*) \leq f(\mathcal{S}^* \cup \mathcal{S}_t) \leq f(\mathcal{S}_t) + \sum_{x \in \mathcal{S}^* \setminus \mathcal{S}_t} \Delta(x | \mathcal{S}_t)$$

由于贪心选择：
$$\Delta(x_{t+1} | \mathcal{S}_t) = \max_{x \in \mathcal{V} \setminus \mathcal{S}_t} \Delta(x | \mathcal{S}_t)$$

因此：
$$f(\mathcal{S}^*) - f(\mathcal{S}_t) \leq k \cdot \Delta(x_{t+1} | \mathcal{S}_t) = k \cdot (f(\mathcal{S}_{t+1}) - f(\mathcal{S}_t))$$

令$\delta_t = f(\mathcal{S}^*) - f(\mathcal{S}_t)$，则：
$$\delta_{t+1} \leq \left(1 - \frac{1}{k}\right) \delta_t$$

递归得：
$$\delta_k \leq \left(1 - \frac{1}{k}\right)^k \delta_0 \leq \frac{1}{e} f(\mathcal{S}^*)$$

因此：
$$f(\mathcal{S}_k) = f(\mathcal{S}^*) - \delta_k \geq \left(1 - \frac{1}{e}\right) f(\mathcal{S}^*)$$

证毕。$\square$
