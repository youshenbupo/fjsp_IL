# FJSP IL 改进版本 V2 说明

本文档说明基于improve_2.txt的四个核心改进。

---

## 改进概览

| 改进 | 名称 | 核心文件 | 学术价值 |
|------|------|----------|----------|
| 改进1 | 条件驱动的多目标调度 | `data/multi_objective_collect.py` | Zero-shot偏好泛化 |
| 改进2 | 边属性的图注意力机制 | `core/edge_aware_gnn.py` | 物理逻辑更准确的调度 |
| 改进3 | 不确定性感知的DAgger | `core/uncertainty_estimator.py` | 高效数据聚合策略 |
| 改进4 | 基于价值引导的树搜索 | `core/mcts_search.py` | Test-Time Compute优化 |

---

## 改进1: 条件驱动的多目标调度

### 核心思想
训练一个**条件偏好模型**，通过输入偏好权重向量，实现不同优化目标的Zero-shot泛化。

### 实现文件
- `data/multi_objective_collect.py`: 多目标GA数据收集
- `core/unified_model_v2.py`: 支持偏好输入的模型

### 关键特性
```python
# 定义多目标偏好
preference = [w_makespan, w_energy, w_tardiness]  # sum=1

# 模型根据偏好输出不同调度方案
model(state, preference=preference)
```

### 使用方式
```bash
# 收集多目标数据
cd IL
python -m data.multi_objective_collect

# 训练时指定偏好
python train_unified_v2.py --stages collect train
```

---

## 改进2: 边属性的图注意力机制

### 核心思想
将加工时间作为**边特征**，使用边感知的图注意力网络（Edge-Aware GAT）进行消息传递。

### 实现文件
- `core/edge_aware_gnn.py`: 边感知GNN层和模型

### 关键公式
```
a_ij = softmax(LeakyReLU(W_a [h_i || h_j || e_ij]))
```
其中 `e_ij` 是工序i和机器j之间的加工时间。

### 关键特性
- `EdgeAwareGATLayer`: 支持边特征的注意力层
- `EdgeAwareHeterogeneousGNN`: 异构边感知GNN
- 自动提取加工时间作为边特征

### 使用方式
```python
from core.edge_aware_gnn import EdgeAwareHeterogeneousGNN

model = EdgeAwareHeterogeneousGNN(
    op_feature_dim=16,
    machine_feature_dim=16,
    hidden_dim=64,
    num_heads=4,  # 多头注意力
    use_edge_aware=True
)
```

---

## 改进3: 不确定性感知的DAgger

### 核心思想
引入主动学习思想，**只在模型不确定时调用GA专家**，大幅减少专家计算代价。

### 实现文件
- `core/uncertainty_estimator.py`: 不确定性估计和DAgger

### 不确定性估计方法

#### 方法1: Monte Carlo Dropout
```python
estimator = UncertaintyEstimator(method='mc_dropout', mc_samples=10)
uncertainty, is_uncertain = estimator.estimate_uncertainty(model, state, actions)
```

#### 方法2: 熵计算（默认）
```python
estimator = UncertaintyEstimator(method='entropy', entropy_threshold=0.5)
```

### 关键特性
- `UncertaintyEstimator`: 支持MC Dropout和熵两种方法
- `UncertaintyAwareDAgger`: 不确定性感知的DAgger
- 自动统计专家调用次数和比例

### 使用方式
```python
from core.uncertainty_estimator import UncertaintyAwareDAgger

dagger = UncertaintyAwareDAgger(
    model=model,
    expert=ga_expert,
    uncertainty_estimator=estimator,
    beta=0.7
)

action, used_expert = dagger.select_action(state, valid_actions)
```

---

## 改进4: 基于价值引导的树搜索

### 核心思想
在推理阶段结合AlphaGo思路，使用**MCTS或Beam Search**利用价值网络进行搜索优化。

### 实现文件
- `core/mcts_search.py`: MCTS和集束搜索实现

### 关键组件

#### MCTS节点
```python
@dataclass
class MCTSNode:
    state: Dict
    visit_count: int = 0
    value_sum: float = 0.0
    prior_prob: float = 0.0
    
    def uct_score(self, c_puct=1.5):
        # UCT = Q + c_puct * P * sqrt(N_parent) / (1 + N)
```

#### Value-Guided MCTS
```python
mcts = ValueGuidedMCTS(
    model,
    n_simulations=100,
    c_puct=1.5,
    temperature=1.0
)

action, info = mcts.search(env, state)
```

#### Beam Search（轻量级替代）
```python
beam_search = BeamSearch(model, beam_width=3)
action_sequence, value = beam_search.search(env, state)
```

### 使用方式
```python
from core.mcts_search import ValueGuidedMCTS

# 使用MCTS推理
model.select_action(state, use_mcts=True, env=env)

# 或在评估时
python eval_unified.py --use_mcts --mcts_sims 100
```

---

## 统一模型 V2

### 文件
- `core/unified_model_v2.py`: 整合所有改进的统一模型
- `train_unified_v2.py`: 完整的训练流程

### 新特性
1. **多目标偏好输入**: `preference_encoder`
2. **边感知GNN**: `EdgeAwareHeterogeneousGNN`
3. **MC Dropout支持**: `forward(use_dropout=True)`
4. **MCTS集成**: `select_action(use_mcts=True)`
5. **增强Value Head**: 用于MCTS评估

### 架构图
```
Input: FJSP State + Preference Weight [w1, w2, w3]
  ↓
Preference Encoder → 16-dim
  ↓
Graph Builder → Heterogeneous Graph + Edge Features (processing time)
  ↓
Edge-Aware GNN → Node Embeddings + Global Feature
  ↓
Context Encoder (concatenate GNN + Preference + Global Stats)
  ↓
Pointer Networks → Job/Operation Selection + Machine Selection
  ↓
Value Head → State Value (for MCTS)
  ↓
Output: (job_id, op_idx, machine_id), value
```

---

## 快速开始

### 完整训练流程
```bash
cd IL

# 完整流程（所有4个改进）
python train_unified_v2.py --stages collect train dagger mcts

# 或分阶段执行
python train_unified_v2.py --stages collect    # 多目标数据收集
python train_unified_v2.py --stages train      # 边感知GNN训练
python train_unified_v2.py --stages dagger     # 不确定性感知DAgger
python train_unified_v2.py --stages mcts       # MCTS评估
```

### 配置参数
在 `config.json` 中添加：
```json
{
  "multi_objective": {
    "enabled": true,
    "objectives": ["makespan", "energy", "tardiness"],
    "preference_samples": 10
  },
  "gnn": {
    "use_edge_aware": true,
    "num_heads": 4
  },
  "dagger": {
    "uncertainty_method": "entropy",
    "entropy_threshold": 0.5
  },
  "mcts": {
    "n_simulations": 100,
    "c_puct": 1.5,
    "beam_width": 3
  }
}
```

---

## 学术价值总结

### 改进1: 多目标优化
- **创新点**: 单一网络实现多目标Zero-shot泛化
- **实验**: 展示不同偏好下的帕累托前沿
- **可视化**: 帕累托前沿图、偏好-性能关系图

### 改进2: 边感知GAT
- **创新点**: 加工时间作为边特征，更符合物理逻辑
- **实验**: 对比标准GNN和边感知GNN的性能
- **可视化**: 注意力权重热力图

### 改进3: 不确定性感知DAgger
- **创新点**: 主动学习减少专家调用次数
- **实验**: 对比传统DAgger的 expert calls vs performance
- **可视化**: 不确定性分布、专家调用比例

### 改进4: 价值引导MCTS
- **创新点**: Test-Time Compute提升推理性能
- **实验**: 对比贪婪、Beam Search、MCTS的性能
- **可视化**: 搜索树、价值估计准确性

---

## 文件清单

### 核心实现
- `core/edge_aware_gnn.py` - 边感知GNN
- `core/uncertainty_estimator.py` - 不确定性估计
- `core/mcts_search.py` - MCTS搜索
- `core/unified_model_v2.py` - 统一模型V2

### 数据收集
- `data/multi_objective_collect.py` - 多目标数据收集

### 训练脚本
- `train_unified_v2.py` - 完整训练流程V2

### 文档
- `IMPROVEMENTS_V2.md` - 本文档
