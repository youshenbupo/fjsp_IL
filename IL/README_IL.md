# IL - Imitation Learning for FJSP

FJSP模仿学习模块详细文档 - **整合所有改进的版本**

## 概述

本模块实现了基于模仿学习的FJSP求解，并整合了4个关键改进：

1. **GA专家数据** - 使用遗传算法生成高质量训练数据
2. **GNN状态编码** - 使用图神经网络捕捉FJSP拓扑结构
3. **Pointer Network** - 动态动作空间，支持零样本泛化
4. **DAgger + PPO** - 进阶训练范式，突破专家性能上限

## 模块结构

```
IL/
├── config.py                 # 全局配置
├── environment.py            # FJSP环境模拟
├── feature_extractor.py      # 状态特征提取 (64维) - 兼容旧版本
├── utils.py                  # 工具函数
│
├── graph_builder.py          # 【改进2】GNN图构建器
├── pointer_network.py        # 【改进3】Pointer Network
├── unified_model.py          # 【统一】整合所有改进的模型
│
├── network.py                # 【旧版】基础神经网络 (3层MLP)
├── network_gnn.py            # 【旧版】GNN版本网络
│
├── data/
│   └── collect.py            # 【改进1】GA专家数据收集
│
├── train_unified.py          # 【改进4】完整训练流程 (BC + DAgger + PPO)
├── eval_unified.py           # 【新】统一模型评估
│
├── train/                    # 旧版训练脚本（兼容）
│   ├── train.py              # 基础BC训练
│   ├── train_gnn.py          # GNN训练
│   └── train_dagger.py       # DAgger训练
│
├── eval/                     # 旧版评估脚本（兼容）
│   └── test.py               # 基础测试
│
├── tests/                    # 测试脚本
│   ├── test_graph.py         # GNN测试
│   ├── test_pointer.py       # Pointer Network测试
│   ├── test_dagger.py        # DAgger演示
│   └── test_bugfixes.py      # Bug修复验证
│
├── models/                   # 模型权重保存目录
└── visualizations/           # 可视化输出目录
    ├── data/                 # 数据收集可视化
    ├── train/                # 训练过程可视化
    └── eval/                 # 测试结果可视化
```

### 文件分类说明

| 类别 | 文件 | 说明 |
|------|------|------|
| **核心模块** | `config.py`, `environment.py`, `utils.py`, `feature_extractor.py` | 基础功能，所有版本共用 |
| **改进模块** | `graph_builder.py`, `pointer_network.py`, `unified_model.py` | 新架构实现 |
| **旧版模块** | `network.py`, `network_gnn.py` | 兼容旧版本，不再维护 |
| **数据收集** | `data/collect.py` | GA专家数据收集 |
| **训练脚本** | `train_unified.py`, `train/*.py` | 训练流程 |
| **评估脚本** | `eval_unified.py`, `eval/test.py` | 模型评估 |
| **测试脚本** | `test_*.py` | 功能测试和验证 |

## 核心组件

### 1. 专家数据收集 (data/collect.py) 【改进1】

**GAExpert类**
- 使用遗传算法作为专家策略
- 生成最优调度序列
- 重放调度收集(State, Action)对

**关键特性**
- 可配置GA参数（迭代次数、种群大小等）
- 根据问题规模自动调整参数
- 支持保存完整状态用于GNN训练

**输出格式**

```python
# expert_data.pkl: List of (features, action, env_state, parm_mk) tuples
[
    (array([0.1, 0.2, ...]), (job_id, op_idx, machine_id), env_state, parm_mk),
    ...
]

# expert_results.json: 详细调度结果
{
    "expert_type": "GA",
    "stats": {...},
    "total_samples": 10000,
    "results": [...]
}
```

**运行**
```bash
cd data
python collect.py
```

### 2. GNN图构建器 (graph_builder.py) 【改进2】

**FJSPGraphBuilder类**
- 将FJSP状态构建为异构图
- 节点类型：工序节点 + 机器节点
- 边类型：Precedence + Machine_compat + Conflict

**HeterogeneousGNN类**
- 3层异构图神经网络
- 分别处理不同类型的边
- 消息传递 + LayerNorm归一化

**图结构**
```
Input: FJSP State
  ↓
工序节点 (Operation Nodes)
  - 特征：加工时间、就绪状态、全局进度
  - 数量：总工序数

机器节点 (Machine Nodes)
  - 特征：负载、利用率、可用时间
  - 数量：机器数

边类型：
  - Precedence: 同一工件内工序先后
  - Machine_compat: 工序-机器兼容性
  - Conflict: 机器上工序的竞争
```

**使用示例**
```python
from graph_builder import FJSPGraphBuilder, HeterogeneousGNN

builder = FJSPGraphBuilder(max_jobs=50, max_machines=30)
graph_data = builder.build_from_env(env_state, parm_mk)

gnn = HeterogeneousGNN(
    op_feature_dim=16,
    machine_feature_dim=16,
    hidden_dim=64,
    output_dim=64,
    num_layers=3
)

global_feature = gnn(graph_data)  # [64]
op_emb, machine_emb = gnn.get_node_embeddings(graph_data)
```

### 3. Pointer Network (pointer_network.py) 【改进3】

**BilinearPointer类**
- 双线性注意力机制
- 计算query与candidates的相似度
- 支持mask屏蔽非法动作

**FJSPPointerPolicy类**
- 分层动作选择：先选工序，再选机器
- 动态动作空间，支持任意规模
- 零样本泛化能力

**动作选择流程**
```
Step 1: 选择工序
  - 获取所有可选工序的嵌入
  - Pointer Network计算注意力分数
  - 选择得分最高的工序

Step 2: 选择机器
  - 基于选中工序获取可选机器
  - Pointer Network选择机器
```

**使用示例**
```python
from pointer_network import FJSPPointerPolicy

policy = FJSPPointerPolicy(
    gnn_hidden_dim=64,
    pointer_hidden_dim=64
)

state_dict = {'env_state': env_state, 'parm_mk': parm_mk}
op_logits, machine_logits, value, info = policy(state_dict)

# 选择动作
job_id, op_idx, machine_id = policy.select_action(state_dict)
```

### 4. 统一模型 (unified_model.py) 【统一】

**UnifiedFJSPModel类**
- 整合GNN + Pointer Network
- 支持两种模式：'pointer' 和 'traditional'
- 包含Value Head用于RL训练

**架构**
```
Input: FJSP State
  ↓
Graph Builder → Heterogeneous Graph
  ↓
GNN Encoder → Node Embeddings + Global Feature [64]
  ↓
Context Encoder → Context Vector [64]
  ↓
Pointer Networks
  - Operation Pointer → op_logits [num_eligible_ops]
  - Machine Pointer → machine_logits [num_eligible_machines]
  ↓
Value Head → value [1]
```

**使用示例**
```python
from unified_model import UnifiedFJSPModel, create_unified_model

# 创建模型
model = create_unified_model(
    device='cuda',
    gnn_hidden_dim=64,
    gnn_output_dim=64,
    gnn_layers=3
)

# 前向传播
state_dict = {'env_state': env_state, 'parm_mk': parm_mk}
op_logits, machine_logits, info, value = model(state_dict, mode='pointer')

# 选择动作
job_id, op_idx, machine_id = model.select_action(state_dict)
```

### 5. 完整训练流程 (train_unified.py) 【改进4】

**TrainingPipeline类**
- 阶段1: BC预训练（Behavior Cloning）
- 阶段2: DAgger训练（Dataset Aggregation）
- 阶段3: PPO微调（Proximal Policy Optimization）

**训练流程**
```
Stage 1: BC Pretraining
  - 使用专家数据预训练
  - GNN编码 + Pointer选择
  - 保存: best_bc.pt

Stage 2: DAgger Training
  - 模型自主执行
  - 查询专家纠正
  - 聚合数据重新训练
  - 保存: dagger_iter_{i}.pt

Stage 3: PPO Finetuning
  - 收集轨迹
  - 计算GAE优势
  - PPO更新策略
  - 保存: ppo_iter_{i}.pt
```

**运行**
```bash
# 基础训练 (BC)
python train_unified.py --stages bc

# 使用DAgger
python train_unified.py --stages bc dagger

# 完整训练
python train_unified.py --stages bc dagger ppo
```

### 6. 评估脚本 (eval_unified.py) 【新】

**功能**
- 在Brandimarte基准上评估模型
- 计算GAP to SOTA
- 生成可视化图表
- 支持多模型比较

**运行**
```bash
# 评估单个模型
python eval_unified.py --model models/unified_final.pt

# 比较多个模型
python eval_unified.py --compare models/bc.pt models/dagger.pt --labels "BC" "DAgger"
```

## 配置参数 (config.py)

```python
# 网络结构
GNN_HIDDEN_DIM = 64
GNN_OUTPUT_DIM = 64
GNN_LAYERS = 3
MAX_JOBS = 50
MAX_MACHINES = 30

# 训练
BATCH_SIZE = 256
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50

# GA参数（数据收集）
GA_ITERATIONS = 30
GA_POP_SIZE = 30

# DAgger参数
DAGGER_ITERATIONS = 3
DAGGER_BETA_INITIAL = 0.7
DAGGER_BETA_DECAY = 0.8

# PPO参数
PPO_ITERATIONS = 10
PPO_LR = 3e-4
PPO_GAMMA = 0.99
PPO_LAMBDA = 0.95
PPO_CLIP = 0.2
```

## 快速开始

### 1. 收集专家数据

```bash
cd IL
data/collect.py
# 或
python -m data.collect
```

### 2. 训练模型

```bash
cd IL

# 基础训练
python train_unified.py --stages bc

# 完整训练
python train_unified.py --stages bc dagger ppo
```

### 3. 评估模型

```bash
cd IL
python eval_unified.py --model models/unified_final.pt
```

### 4. 快速启动（推荐）

```bash
# 从项目根目录
python run_pipeline.py --stage all
```

## 可视化输出

详细说明见 [VISUALIZATION.md](VISUALIZATION.md)

### 数据收集
- `visualizations/data/collection_stats.png`
- 各数据源样本数量、平均makespan、文件数

### 训练过程
- `visualizations/train/training_curves.png`
- 损失曲线、作业选择准确率、机器选择准确率

### 评估结果
- `visualizations/eval/unified_model_results.png`
- GAP对比、makespan对比、分布直方图、统计摘要
- `visualizations/eval/model_comparison.png`
- 多模型GAP对比

### GA求解过程
- `data/images/gantt/gantt_*.png` - 调度甘特图
- `data/images/curve/iter_image_*.png` - 收敛曲线

## 性能对比

| 方法 | 平均GAP | 特点 |
|------|---------|------|
| 原始BC (64维MLP) | 50-80% | 简单快速，专家质量低 |
| +改进1 (GA专家) | ~30% | 专家质量高 |
| +改进2 (GNN) | ~25% | 结构感知 |
| +改进3 (Pointer) | ~25% | 动态空间，零样本泛化 |
| +改进4 (DAgger) | ~20% | 减少误差 |
| +改进4 (PPO) | ~15% | 突破专家上限 |

## 常见问题

**Q: 训练准确率很低？**

A: 检查以下几点：
1. 专家数据质量（确保使用GA而非启发式）
2. 学习率是否合适（尝试1e-4到1e-3）
3. 模型是否过拟合（增加dropout）
4. 数据是否包含完整状态（用于GNN）

**Q: 如何改进结果？**

A: 建议方向：
1. 增加GA迭代次数和种群大小
2. 使用更深的GNN（增加层数或隐藏维度）
3. 增加DAgger迭代次数
4. 尝试不同的PPO超参数
5. 增加训练数据量

**Q: 模型泛化能力差？**

A: 使用Pointer Network架构，确保：
1. 训练数据覆盖不同规模的问题
2. 使用DAgger增加状态覆盖
3. 避免过拟合到特定实例
4. 使用PPO微调提升泛化能力

**Q: GA运行太慢？**

A: 优化建议：
1. 减少GA迭代次数（如从50减到30）
2. 减少种群大小（如从50减到30）
3. 使用单个子种群（subpopulations=1）
4. 在快速模式下收集数据

**Q: 显存不足？**

A: 解决方案：
1. 减少GNN隐藏维度（如从64减到32）
2. 减少GNN层数（如从3减到2）
3. 减小batch size
4. 使用CPU训练（速度较慢）

## 文件说明

### 目录结构

```
IL/
├── config.py                    # 配置管理
├── config.json                  # JSON配置文件
├── logger_config.py             # 日志配置
├── README_IL.md                 # 本文档
│
├── core/                        # 核心模块
│   ├── __init__.py
│   ├── environment.py           # FJSP环境
│   ├── rescheduling_env.py      # 动态重调度环境
│   ├── feature_extractor.py     # 特征提取
│   ├── graph_builder.py         # GNN图构建
│   ├── rescheduling_graph_builder.py  # 重调度图构建
│   ├── edge_aware_gnn.py        # 边感知GNN
│   ├── pointer_network.py       # Pointer Network
│   ├── pointer_network_3stage.py # 三段式Pointer
│   ├── unified_model.py         # 统一模型V1
│   ├── unified_model_v2.py      # 统一模型V2（多目标）
│   ├── shapley_reward.py        # Shapley奖励
│   ├── shapley_reward_v2.py     # 快速Shapley
│   ├── submodular_selection.py  # 子模优化
│   ├── submodular_selection_v2.py # 整合子模选择
│   ├── uncertainty_estimator.py # 不确定性估计
│   ├── mcts_search.py           # MCTS搜索
│   ├── ppo_shapley_trainer.py   # PPO训练器
│   └── utils.py                 # 工具函数
│
├── data/                        # 数据收集
│   ├── __init__.py
│   ├── collect.py               # GA数据收集（静态）
│   ├── multi_objective_collect.py # 多目标数据收集
│   ├── dynamic_collect.py       # 动态数据收集V1
│   ├── dynamic_collect_v2.py    # 动态数据收集V2
│   └── test_collect.py          # 测试数据收集
│
├── train/                       # 旧版训练（兼容）
│   ├── __init__.py
│   ├── train.py                 # 基础BC训练
│   ├── network.py               # 基础MLP网络
│   └── network_gnn.py           # GNN网络
│
├── tests/                       # 测试脚本
│   ├── __init__.py
│   ├── test_graph.py            # GNN测试
│   ├── test_pointer.py          # Pointer Network测试
│   ├── test_dagger.py           # DAgger演示
│   ├── test_bugfixes.py         # Bug修复验证
│   ├── test_dynamic_collect.py  # 动态数据收集测试
│   ├── test_dynamic_collect_extreme.py # 极限测试
│   ├── test_rescheduling.py     # 重调度测试
│   ├── test_full_rescheduling_pipeline.py # 完整流程测试
│   ├── nightly_stress_test.py   # 夜间压力测试
│   └── verify_pkl_data.py       # 数据验证
│
├── eval/                        # 评估相关
│   └── __init__.py
│
├── models/                      # 模型保存目录
└── visualizations/              # 可视化输出目录
```

### 核心文件 (core/)

#### 基础模块
| 文件 | 说明 | 改进 |
|------|------|------|
| `core/environment.py` | FJSP环境模拟器 | - |
| `core/rescheduling_env.py` | 动态重调度环境 | 动态重调度 |
| `core/feature_extractor.py` | 64维手工特征提取 | - |
| `core/graph_builder.py` | GNN图构建和编码 | 改进2 |
| `core/rescheduling_graph_builder.py` | 重调度专用图构建器 | 动态重调度 |
| `core/utils.py` | 工具函数 | - |

#### 模型架构
| 文件 | 说明 | 改进 |
|------|------|------|
| `core/unified_model.py` | 统一模型V1（单目标） | 统一 |
| `core/unified_model_v2.py` | 统一模型V2（多目标） | 改进1 |
| `core/pointer_network.py` | Pointer Network实现 | 改进3 |
| `core/pointer_network_3stage.py` | 三段式Pointer Network | 改进3+ |
| `core/edge_aware_gnn.py` | 边感知GNN | 改进2 |

#### 博弈论创新
| 文件 | 说明 | 改进 |
|------|------|------|
| `core/shapley_reward.py` | Shapley值奖励计算 | 改进5 |
| `core/shapley_reward_v2.py` | 快速Shapley计算（实验B） | 改进5+ |
| `core/submodular_selection.py` | 子模优化数据选择 | 改进6 |
| `core/submodular_selection_v2.py` | 整合子模选择器（实验A） | 改进6+ |

#### 训练与搜索
| 文件 | 说明 | 改进 |
|------|------|------|
| `core/uncertainty_estimator.py` | 不确定性估计 | 改进3 |
| `core/mcts_search.py` | MCTS和Beam Search | 改进4 |
| `core/ppo_shapley_trainer.py` | PPO+Shapley训练器 | 改进5 |

#### 注释版文件（带详细学术注释）
| 文件 | 说明 |
|------|------|
| `core/*_annotated.py` | 带详细学术注释的版本 |

### 数据收集 (data/)

| 文件 | 说明 | 改进 |
|------|------|------|
| `data/collect.py` | GA专家数据收集（静态） | 改进1 |
| `data/multi_objective_collect.py` | 多目标GA数据收集 | 改进1 |
| `data/dynamic_collect.py` | 动态数据收集V1 | 动态重调度 |
| `data/dynamic_collect_v2.py` | 动态数据收集V2（修复版） | 动态重调度 |
| `data/test_collect.py` | 数据收集测试 | - |

#### 注释版文件
| 文件 | 说明 |
|------|------|
| `data/dynamic_collect_v2_annotated.py` | 带详细学术注释的版本 |

### 测试文件 (tests/)

| 文件 | 说明 | 功能 |
|------|------|------|
| `tests/test_graph.py` | GNN测试 | 测试FJSP图构建、节点特征编码、批次处理 |
| `tests/test_pointer.py` | Pointer Network测试 | 测试Pointer Network前向传播、mask机制 |
| `tests/test_dagger.py` | DAgger演示 | 演示DAgger完整流程（数据收集+训练+评估） |
| `tests/test_bugfixes.py` | Bug修复验证 | 验证所有bug修复是否正常工作 |
| `tests/test_dynamic_collect.py` | 动态数据收集测试 | 测试泊松生成器和ITW-ECT启发式 |
| `tests/test_dynamic_collect_extreme.py` | 极限压力测试 | 5组极端场景测试 |
| `tests/test_rescheduling.py` | 重调度环境测试 | 测试重调度环境功能 |
| `tests/test_full_rescheduling_pipeline.py` | 完整流程测试 | 端到端重调度流程验证 |
| `tests/nightly_stress_test.py` | 夜间压力测试 | 自动化压力测试脚本 |
| `tests/verify_pkl_data.py` | 数据验证工具 | 验证pickle数据完整性 |

#### test_graph.py 详细说明

**功能**: 验证GNN图构建模块

**测试内容**:
- 简单FJSP实例（3个作业，3台机器）的图构建
- 节点特征维度验证（64维手工特征）
- 边类型验证（同作业边、同机器边）
- 批次处理测试（2个实例）
- 设备自动选择（CUDA/CPU）

**运行**:
```bash
cd IL
python tests/test_graph.py
```

#### test_pointer.py 详细说明

**功能**: 验证Pointer Network模块

**测试内容**:
- Pointer Network前向传播
- 作业选择概率计算
- Mask机制（过滤不可选作业）
- 贪婪解码策略
- 维度兼容性检查

**运行**:
```bash
cd IL
python tests/test_pointer.py
```

#### test_dagger.py 详细说明

**功能**: 演示DAgger完整流程

**测试内容**:
- 加载预训练模型（如果存在）
- 使用当前策略生成轨迹
- 查询GA专家获取标签
- 混合数据训练
- 评估性能提升

**运行**:
```bash
cd IL
python tests/test_dagger.py
```

#### test_bugfixes.py 详细说明

**功能**: 验证所有bug修复

**测试内容**:
- 导入修复（所有模块可正常导入）
- 设备处理修复（CPU/CUDA兼容）
- 维度匹配修复（张量形状检查）
- 索引修复（数组越界检查）
- 数据类型修复（float32/int64）

**运行**:
```bash
cd IL
python tests/test_bugfixes.py
```

### 旧版文件（兼容）(train/)

| 文件 | 说明 | 状态 | 用途 |
|------|------|------|------|
| `train/network.py` | 基础MLP网络 | 兼容 | 旧版BC训练 |
| `train/network_gnn.py` | GNN网络 | 兼容 | 旧版GNN训练 |
| `train/train.py` | 基础BC训练 | 兼容 | 旧版训练流程 |

#### network.py 详细说明

**功能**: 基础MLP神经网络（旧版实现）

**类**:
- `FeatureNetwork`: 3层MLP，输入64维手工特征，输出动作概率

**特点**:
- 简单直接，易于理解
- 仅支持固定规模问题
- 需要手工特征工程

**使用场景**:
- 快速原型验证
- 与新版Pointer Network对比
- 教学演示

#### network_gnn.py 详细说明

**功能**: GNN-based网络（旧版实现）

**类**:
- `GNNFeatureNetwork`: 结合GNN编码和MLP决策

**特点**:
- 使用GNN编码作业关系
- 支持变长输入
- 需要预构建图结构

**使用场景**:
- GNN效果验证
- 与unified_model.py对比

#### train/train.py 详细说明

**功能**: 基础BC训练脚本

**流程**:
1. 加载专家数据
2. 训练MLP网络
3. 保存模型

**特点**:
- 仅支持行为克隆
- 简单直接
- 适合入门

#### eval/test.py 详细说明

**功能**: 基础评估脚本

**流程**:
1. 加载训练好的模型
2. 在测试集上评估
3. 输出平均makespan

**特点**:
- 支持单模型评估
- 输出详细统计

## 更新日志

### v2.0 (2026-04-02)
- 整合所有4个改进
- 添加统一模型架构
- 完善训练流程（BC + DAgger + PPO）
- 添加完整评估脚本
- 修复已知bug
- 更新文档

### v1.0 (初始版本)
- 基础模仿学习实现
- 64维手工特征
- 启发式专家策略
- 基础神经网络（3层MLP）

## 参考文献

1. **DAgger**: Ross, S., et al. (2011). A reduction of imitation learning and structured prediction to no-regret online learning.
2. **GNN for Scheduling**: Zhang, C., et al. (2020). Learning to dispatch for job shop scheduling via deep reinforcement learning.
3. **Pointer Network**: Vinyals, O., et al. (2015). Pointer networks.
4. **PPO**: Schulman, J., et al. (2017). Proximal policy optimization algorithms.

## 更多信息

- 项目根目录README: `../README.md`
- 快速启动脚本: `../run_pipeline.py`
