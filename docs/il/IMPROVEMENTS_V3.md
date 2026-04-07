# FJSP IL 改进版本 V3 - 博弈论创新

**基于**: improve_3.txt  
**核心主题**: 双重"边际贡献"驱动的模仿-强化学习调度算法

---

## 核心故事线

从数据获取到策略微调，全面引入基于博弈论与运筹学的"边际贡献"评估机制。

---

## 改进5: Shapley Value边际贡献奖励 (PPO阶段)

### 理论背景

**合作博弈 (Cooperative Game)**
- 玩家：每个被调度的工序
- 联盟：已调度的工序集合
- 联盟价值：最终Makespan的缩减

**Shapley Value**
```
φ_i(v) = Σ_{S⊆N\{i}} [|S|!(|N|-|S|-1)!/|N|!] * [v(S∪{i}) - v(S)]
```

### 核心创新

打破传统PPO只能在回合结束给一个极其稀疏的全局Reward的痛点。通过Shapley Value计算当前动作对最终Makespan缩减的**精确边际贡献**。

### 工程实现

**文件**: `core/shapley_reward.py`

**关键类**:
- `MonteCarloShapleyReward`: Monte Carlo近似Shapley计算
- `ApproximateShapleyBuffer`: Shapley值缓存

**算法流程**:
1. 随机采样联盟大小
2. 计算"有当前动作"的Rollout结果 v(S∪{i})
3. 计算"无当前动作"的Rollout结果 v(S)
4. 边际贡献 = v(S∪{i}) - v(S)
5. 多次采样取平均

**复杂度优化**:
- 精确计算：O(n!) - NP-Hard
- Monte Carlo近似：O(k·n)，k为采样次数

### 使用方式

```python
from core.shapley_reward import MonteCarloShapleyReward

shapley = MonteCarloShapleyReward(n_rollouts=5)
reward = shapley.compute_shapley_reward(
    env, state, action, current_makespan, remaining_ops
)
```

---

## 改进6: 子模优化数据选择 (DAgger阶段)

### 理论背景

**子模函数 (Submodular Function)**
满足边际效益递减性质：
```
f(A∪{x}) - f(A) ≥ f(B∪{x}) - f(B), 当 A⊆B
```

**贪心算法近似保证**
- 贪心算法达到 (1-1/e) ≈ 63% 的最优解
- 多项式时间复杂度

### 核心创新

在DAgger阶段，不要把模型探索出的所有新状态都喂给GA专家（这会浪费大量算力）。将"挑选最值得打标签的状态子集S"建模为最大化一个子模效用函数f(S)。

### 工程实现

**文件**: `core/submodular_selection.py`

**关键类**:
- `SubmodularFunction`: 子模函数基类
- `FacilityLocationFunction`: 设施选址函数
- `UncertaintyCoverageFunction`: 不确定性覆盖函数
- `GreedySubmodularOptimizer`: 贪心优化器
- `DAggerSubmodularSelector`: DAgger数据选择器

**子模函数定义**:

1. **设施选址函数**
   ```
   f(S) = Σ_{i∈V} max_{j∈S} sim(i,j)
   ```
   最大化覆盖所有数据点的代表性

2. **不确定性覆盖函数**
   ```
   f(S) = λ·Σ_{x∈S} uncertainty(x) + (1-λ)·diversity(S)
   ```
   平衡不确定性和多样性

**贪心算法**:
```python
S = ∅
for i in range(budget):
    x* = argmax_{x∉S} [f(S∪{x}) - f(S)]
    S = S ∪ {x*}
return S
```

### 使用方式

```python
from core.submodular_selection import DAggerSubmodularSelector

selector = DAggerSubmodularSelector(
    model=model,
    budget_per_iteration=50,
    lambda_param=0.5
)

selected_indices = selector.select_states_for_labeling(explored_states)
```

---

## 整合训练流程 V3

**文件**: `train_unified_v3.py`

### 阶段划分

```
阶段1: 多目标数据收集 (改进1)
    ↓
阶段2: 行为克隆预训练
    ↓
阶段3: DAgger + 子模优化 (改进3+6)
    - 不确定性感知
    - 子模数据选择
    ↓
阶段4: PPO + Shapley奖励 (改进5)
    - 密集奖励信号
    - 精确信用分配
    ↓
阶段5: MCTS评估 (改进4)
    - Test-Time Compute优化
```

### 学术价值

1. **数学审美的统一**
   - DAgger阶段：如何衡量**数据**的边际贡献（子模优化）
   - PPO阶段：如何衡量**动作**的边际贡献（Shapley Value）
   - 展示了博弈论核心概念的深刻理解

2. **直击痛点**
   - 子模优化：解决GA专家求解太慢的工程痛点
   - Shapley Value：解决FJSP RL极其难收敛的信用分配痛点

3. **梯度稳定性**
   - 子模优化发生在**数据收集层**
   - Shapley密集奖励发生在**RL环境交互层**
   - 一前一后，完美错开，无梯度冲突

---

## 数学公式汇总

### Shapley Value
```
φ_i(v) = Σ_{S⊆N\{i}} [|S|!(|N|-|S|-1)!/|N|!] * [v(S∪{i}) - v(S)]

Monte Carlo近似:
φ_i ≈ (1/k) * Σ_{j=1}^k [v(S_j∪{i}) - v(S_j)]
其中 S_j 是随机采样的联盟
```

### 子模函数
```
边际增益: Δ(x|S) = f(S∪{x}) - f(S)

子模性: Δ(x|A) ≥ Δ(x|B), ∀A⊆B

设施选址: f(S) = Σ_{i∈V} max_{j∈S} sim(i,j)

不确定性覆盖: f(S) = λ·Σ_{x∈S} u(x) + (1-λ)·div(S)
```

### 贪心近似保证
```
f(S_greedy) ≥ (1 - 1/e) * f(S_optimal) ≈ 0.63 * f(S_optimal)
```

---

## 实验建议

### 改进5 (Shapley) 实验

1. **对比实验**
   - Baseline: 稀疏回合奖励
   - Shapley: 密集步骤奖励
   - 指标：收敛速度、最终性能

2. **消融实验**
   - 不同rollout次数：1, 5, 10, 20
   - 分析：计算成本 vs 奖励质量

3. **可视化**
   - Shapley奖励分布
   - 信用分配热图

### 改进6 (子模优化) 实验

1. **对比实验**
   - 随机选择
   - 仅不确定性
   - 仅多样性
   - 子模优化（不确定性+多样性）

2. **效率分析**
   - 专家调用次数减少比例
   - 性能保持率

3. **可视化**
   - 选中样本的t-SNE分布
   - 边际增益曲线

---

## 文件清单

### 博弈论核心
- `core/shapley_reward.py` - Shapley Value计算
- `core/submodular_selection.py` - 子模优化
- `core/ppo_shapley_trainer.py` - PPO+Shapley训练器

### 整合流程
- `train_unified_v3.py` - 完整训练流程V3

### 文档
- `IMPROVEMENTS_V3.md` - 本文档

---

## 总结

### 6个改进总览

| 改进 | 名称 | 理论基础 | 解决痛点 |
|------|------|----------|----------|
| 1 | 多目标优化 | 多目标优化 | 单一目标局限 |
| 2 | 边感知GNN | 图神经网络 | 加工时间建模 |
| 3 | 不确定性DAgger | 主动学习 | 专家调用频繁 |
| 4 | MCTS | 树搜索 | 推理性能 |
| 5 | **Shapley奖励** | **合作博弈论** | **信用分配** |
| 6 | **子模优化** | **算法博弈论** | **数据效率** |

### 核心贡献

1. **理论深度**: 博弈论框架统一解释数据选择和信用分配
2. **工程实用**: 近似算法保证可计算性
3. **性能提升**: 密集奖励+数据选择，双管齐下
4. **学术价值**: 高水平论文的核心创新点
