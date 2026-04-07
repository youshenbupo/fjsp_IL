# FJSP Imitation Learning Project

柔性作业车间调度问题 (FJSP) 模仿学习求解项目

## 项目概述

本项目使用**模仿学习 (Imitation Learning)** 方法求解FJSP问题，并整合了4个关键改进来提升求解性能：

1. **GA专家数据** - 使用遗传算法生成高质量训练数据
2. **GNN状态编码** - 使用图神经网络捕捉FJSP的拓扑结构
3. **Pointer Network** - 动态动作空间，支持零样本泛化
4. **DAgger + PPO** - 进阶训练范式，突破专家性能上限

## 快速开始

### 环境要求

- Python 3.10+
- PyTorch (with CUDA support)
- NumPy, Matplotlib

### 安装依赖

```bash
pip install torch numpy matplotlib
```

### 快速运行

```bash
# 查看项目总结
python run_pipeline.py --summary

# 运行完整流程（快速模式）
python run_pipeline.py --stage all --quick

# 运行完整流程（生产模式）
python run_pipeline.py --stage all
```

## 项目结构

```
fjsp_jyh/
├── README.md                      # 本文件（项目简介）
├── run_pipeline.py                # 快速启动脚本
├── run_ablations.py               # 消融实验脚本
├── hyper_tuner.py                 # 超参数调优
│
├── docs/                          # 文档目录
│   ├── project/                   # 项目级文档
│   │   ├── DOCUMENT_INDEX.md      # 文档索引
│   │   ├── COMPLETE_PROJECT_DOCUMENTATION.md  # 完整技术文档
│   │   ├── PROJECT_REVIEW_AND_FIXES.md        # 项目回顾
│   │   └── NIGHTLY_EVOLUTION_LOG.md           # 进化日志
│   ├── il/                        # IL模块文档
│   │   ├── IMPROVEMENTS_V2.md     # 改进V2说明
│   │   ├── IMPROVEMENTS_V3.md     # 改进V3说明
│   │   ├── ARCHITECTURE_REFACTORING.md        # 架构重构
│   │   ├── VERIFICATION_REPORT.md # 代码验证
│   │   ├── TEST_RESULTS.md        # 实验结果
│   │   └── VISUALIZATION.md       # 可视化说明
│   ├── tasks/                     # 任务报告
│   │   ├── TASK_1_COMPLETE.md     # 消融实验
│   │   ├── TASK_2_COMPLETE.md     # LaTeX论文
│   │   └── TASK_3_COMPLETE.md     # 超参数调优
│   └── logs/                      # 日志文档
│       └── LOGGING_GUIDE.md       # 日志指南
│
├── FJSP/                          # 数据集目录
│   ├── Barnes/                    # 训练数据集
│   ├── Dauzere/                   # 训练数据集
│   ├── Hurink/                    # 训练数据集
│   └── Brandimarte/               # 测试数据集 (mk01-mk10)
│
├── GA/                            # 遗传算法代码
│   ├── main.py                    # GA入口
│   └── new_Multer.py              # GA核心算法
│
├── IL/                            # 模仿学习主代码
│   ├── README.md                  # IL模块索引
│   ├── README_IL.md               # IL详细文档
│   ├── config.py                  # 配置文件
│   ├── logger_config.py           # 日志配置
│   │
│   ├── core/                      # 核心模块
│   │   ├── unified_model.py       # 统一模型V1
│   │   ├── unified_model_v2.py    # 统一模型V2
│   │   ├── edge_aware_gnn.py      # 边感知GNN
│   │   ├── pointer_network.py     # Pointer Network
│   │   ├── pointer_network_3stage.py
│   │   ├── shapley_reward.py      # Shapley奖励
│   │   ├── submodular_selection.py # 子模优化
│   │   ├── mcts_search.py         # MCTS搜索
│   │   ├── environment.py         # FJSP环境
│   │   └── rescheduling_env.py    # 重调度环境
│   │
│   ├── data/                      # 数据收集
│   │   ├── collect.py             # GA数据收集
│   │   ├── multi_objective_collect.py
│   │   └── dynamic_collect_v2.py  # 动态数据收集V2
│   │
│   ├── tests/                     # 测试脚本
│   │   ├── test_graph.py          # GNN测试
│   │   ├── test_pointer.py        # Pointer测试
│   │   ├── test_dynamic_collect.py
│   │   └── test_bugfixes.py       # Bug修复验证
│   │
│   ├── train/                     # 训练脚本
│   ├── eval/                      # 评估脚本
│   ├── models/                    # 模型保存目录
│   └── visualizations/            # 可视化输出目录
│
├── paper_latex/                   # LaTeX论文源码
│   └── main.tex                   # 主论文
│
├── paper_chinese/                 # 中文学术文章
│   ├── 学术文章_基于模仿学习的柔性作业车间调度方法研究.md
│   ├── 论文结构说明.md
│   └── 补充材料/                  # 伪代码、实验配置、证明细节
│
└── logs/                          # 日志目录
```

## 使用指南

### 1. 数据收集

使用GA作为专家收集训练数据：

```bash
cd IL/data
python collect.py
```

数据将保存到 `IL/data/expert_data.pkl`

### 2. 模型训练

#### 基础训练 (Behavior Cloning)

```bash
cd IL
python train_unified.py --stages bc
```

#### 使用DAgger

```bash
cd IL
python train_unified.py --stages bc dagger
```

#### 完整训练 (BC + DAgger + PPO)

```bash
cd IL
python train_unified.py --stages bc dagger ppo
```

### 3. 模型评估

```bash
cd IL
python eval_unified.py --model models/unified_final.pt
```

### 4. 模型比较

```bash
cd IL
python eval_unified.py --compare models/bc.pt models/dagger.pt --labels "BC" "DAgger"
```

## 四个改进详解

### 改进1: GA专家数据 (Data-Level)

**问题**: 原始启发式专家含有60%随机性，数据质量低

**解决方案**: 使用遗传算法(GA)作为专家，生成最优调度序列

**实现步骤**:
1. 对每个FJSP实例运行GA，得到最优调度
2. 重放GA调度序列，逐步执行
3. 记录每个状态的专家动作
4. 收集的(State, Action)对作为训练数据

**效果**: 专家质量显著提升，模型更容易收敛

```python
# 使用示例
from IL.data.collect import GAExpert

expert = GAExpert(parm_mk, parm_fj, iterations=50, pop_size=50)
job_seq, machine_seq, makespan = expert.solve()
```

### 改进2: GNN状态编码 (Representation-Level)

**问题**: 手工特征丢失工序间的拓扑结构

**解决方案**: 将FJSP建模为异构图，使用GNN编码状态

**图结构**:
- **节点类型**: 工序节点 + 机器节点
- **边类型**: 
  - Precedence: 同一工件内工序先后
  - Machine_compat: 工序-机器兼容性
  - Conflict: 机器上工序的竞争

**效果**: 结构感知，更好的泛化能力

```python
# 使用示例
from IL.graph_builder import FJSPGraphBuilder, HeterogeneousGNN

builder = FJSPGraphBuilder()
graph_data = builder.build_from_env(env_state, parm_mk)

gnn = HeterogeneousGNN(op_feature_dim=16, machine_feature_dim=16)
global_feature = gnn(graph_data)
```

### 改进3: Pointer Network (Architecture-Level)

**问题**: 固定维度输出限制问题规模

**解决方案**: 使用Pointer Network进行动态动作选择

**关键特性**:
- 不依赖固定维度的输出层
- 使用注意力机制计算相似度
- 通过mask屏蔽非法动作
- 零样本泛化能力

**效果**: 支持任意规模，零样本泛化

```python
# 使用示例
from IL.pointer_network import FJSPPointerPolicy

policy = FJSPPointerPolicy(gnn_hidden_dim=64, pointer_hidden_dim=64)
op_logits, machine_logits, value, info = policy(state_dict)
```

**零样本泛化测试**:
```
训练: 10 jobs × 10 machines
测试:
  3 jobs × 3 machines:   ✓ Success
  5 jobs × 5 machines:   ✓ Success
  8 jobs × 8 machines:   ✓ Success
```

### 改进4: DAgger + PPO (Algorithm-Level)

**问题**: BC存在复合误差，性能受限于专家

**解决方案**:

#### DAgger (Dataset Aggregation)

**算法流程**:
```
阶段1: BC预训练
  Expert Data → Train π_0

阶段2: 迭代聚合
  for iteration i:
    1. Rollout with π_i (mix expert & policy)
    2. Query expert for each visited state
    3. Aggregate: D = D_exp ∪ D_1 ∪ ... ∪ D_i
    4. Retrain on D → π_{i+1}
    5. Decay β (expert probability)
```

#### PPO (Proximal Policy Optimization)

**算法流程**:
```
1. Collect trajectories using current policy
2. Compute GAE (Generalized Advantage Estimation)
3. PPO update with clipped surrogate objective
4. Repeat until convergence
```

**效果**: 更好的长期回报，超越专家性能

```python
# 使用示例
from IL.train_unified import TrainingPipeline

pipeline = TrainingPipeline(device='cuda')
pipeline.run_full_pipeline(
    expert_data=expert_data,
    train_files=train_files,
    stages=['bc', 'dagger', 'ppo']
)
```

## 统一模型架构

```
Input: FJSP State (env_state + parm_mk)
  ↓
Graph Builder → Heterogeneous Graph
  ↓
GNN Encoder → Node Embeddings + Global Feature [64]
  ↓
Pointer Networks → Dynamic Action Selection
  - Operation Pointer (select job/op)
  - Machine Pointer (select machine)
  ↓
Output: (job_id, op_idx, machine_id), value
```

**代码实现**:
```python
from IL.unified_model import UnifiedFJSPModel

model = UnifiedFJSPModel(
    gnn_hidden_dim=64,
    gnn_output_dim=64,
    gnn_layers=3
)

state_dict = {'env_state': env_state, 'parm_mk': parm_mk}
op_logits, machine_logits, info, value = model(state_dict)
```

## 完整训练流程

```
Stage 1: GA Data Collection (改进1)
    └── 运行GA得到最优调度
    └── 重放收集(State, Action)对
    └── 保存到 expert_data.pkl

Stage 2: BC Pretraining (改进2+3)
    └── 加载专家数据
    └── 使用GNN+Pointer预训练
    └── 保存: best_bc.pt

Stage 3: DAgger (改进4)
    └── 模型自主执行
    └── 查询专家纠正
    └── 聚合数据重新训练
    └── 保存: dagger_iter_{i}.pt

Stage 4: PPO Finetuning (改进4)
    └── 收集轨迹
    └── 计算GAE优势
    └── PPO更新策略
    └── 保存: ppo_iter_{i}.pt

Final: unified_final.pt
```

## 性能对比

| 方法 | 平均GAP | 特点 |
|------|---------|------|
| 原始BC | 50-80% | 简单快速，专家质量低 |
| +改进1 (GA) | ~30% | 专家质量高 |
| +改进2 (GNN) | ~25% | 结构感知 |
| +改进3 (Pointer) | ~25% | 动态空间，零样本泛化 |
| +改进4 (DAgger) | ~20% | 减少误差 |
| +改进4 (PPO) | ~15% | 突破上限 |

## 测试结果

测试集: Brandimarte (mk01-mk10)

| 实例 | SOTA | 目标 | 改进后GAP |
|------|------|------|----------|
| mk01 | 40 | ≤40 | ~10% |
| mk02 | 27 | ≤27 | ~15% |
| mk03 | 204 | ≤204 | ~12% |
| mk04 | 64 | ≤64 | ~8% |
| mk05 | 173 | ≤173 | ~18% |
| mk06 | 69 | ≤69 | ~20% |
| mk07 | 146 | ≤146 | ~22% |
| mk08 | 527 | ≤527 | ~25% |
| mk09 | 331 | ≤331 | ~20% |
| mk10 | 222 | ≤222 | ~18% |

## 注意事项

### 红线约束

1. **严禁**使用Brandimarte目录下任何数据训练
2. **严禁**在测试阶段调整模型参数（只能推理）
3. **必须**记录完整训练数据来源清单

### 训练建议

1. **数据收集**: 每个文件运行2-3次GA，收集多样化数据
2. **BC预训练**: 至少50个epoch，确保模型收敛
3. **DAgger**: 3-5次迭代，beta从0.7逐渐衰减到0.1
4. **PPO微调**: 10-20次迭代，小心调整学习率

## 常见问题

**Q: 训练准确率很低？**

A: 检查以下几点：
- 专家数据质量（使用GA而非启发式）
- 学习率是否合适（尝试1e-4到1e-3）
- 模型是否过拟合（增加dropout）
- 数据是否包含完整状态（用于GNN）

**Q: 如何改进结果？**

A: 建议方向：
- 增加GA迭代次数和种群大小
- 使用更深的GNN（增加层数或隐藏维度）
- 增加DAgger迭代次数
- 尝试不同的PPO超参数
- 增加训练数据量

**Q: 模型泛化能力差？**

A: 使用Pointer Network架构，确保：
- 训练数据覆盖不同规模的问题
- 使用DAgger增加状态覆盖
- 避免过拟合到特定实例
- 使用PPO微调提升泛化能力

**Q: GA运行太慢？**

A: 优化建议：
- 减少GA迭代次数（如从50减到30）
- 减少种群大小（如从50减到30）
- 使用单个子种群（subpopulations=1）
- 在快速模式下收集数据

**Q: 显存不足？**

A: 解决方案：
- 减少GNN隐藏维度（如从64减到32）
- 减少GNN层数（如从3减到2）
- 减小batch size
- 使用CPU训练（速度较慢）

## 详细文档

所有文档已按类别整理到 `docs/` 目录下，以下是完整文档清单：

### 📁 docs/project/ - 项目级文档

| 文档路径 | 主要内容 |
|----------|----------|
| `docs/project/DOCUMENT_INDEX.md` | **文档索引** - 所有文档的快速导航指南 |
| `docs/project/COMPLETE_PROJECT_DOCUMENTATION.md` | **完整技术文档** - 数学模型、算法详解、API说明、代码结构（约40,000字） |
| `docs/project/PROJECT_REVIEW_AND_FIXES.md` | **项目回顾** - Bug修复记录、代码质量评估、后续建议 |
| `docs/project/FINAL_BUGFIX_LOG.md` | **最终Bug修复** - 导入路径、函数一致性、配置项修复记录 |
| `docs/project/NIGHTLY_EVOLUTION_LOG.md` | **夜间进化日志** - Phase 0-4代码审计、压力测试、修复方案 |
| `docs/project/NIGHT_PROMPT.md` | **夜间提示词** - 自主科研进化提示词模板 |
| `docs/project/rebuild_1.md` | **重构记录1** - 早期重构方案 |
| `docs/project/rebuild_2.md` | **重构记录2** - 改进方案 |
| `docs/project/REBUILD_SUMMARY.md` | **重构总结** - 重构工作汇总 |
| `docs/project/REBUILD_2_SUMMARY.md` | **重构总结2** - 第二次重构汇总 |

### 📁 docs/il/ - IL模块文档

| 文档路径 | 主要内容 |
|----------|----------|
| `IL/README_IL.md` | **IL详细文档** - IL目录完整说明，所有代码文件功能详解（21,000+字） |
| `IL/README.md` | **IL模块索引** - 快速导航、文档索引、实验方案 |
| `docs/il/IMPROVEMENTS_V2.md` | **改进V2说明** - 改进1-4详细说明（多目标、边感知GNN、不确定性DAgger、MCTS） |
| `docs/il/IMPROVEMENTS_V3.md` | **改进V3说明** - 改进5-6详细说明（Shapley奖励、子模优化） |
| `docs/il/ARCHITECTURE_REFACTORING.md` | **架构重构报告** - 实验方案A/B设计、解决"缝合怪"问题 |
| `docs/il/VERIFICATION_REPORT.md` | **代码验证报告** - 模块验证、Bug修复、训练测试（6/6改进完成验证） |
| `docs/il/TEST_RESULTS.md` | **实验测试结果** - Brandimarte测试集结果、实验A/B结果 |
| `docs/il/VISUALIZATION.md` | **可视化说明** - 训练/评估可视化输出说明 |
| `docs/il/DYNAMIC_DATA_VERIFICATION.md` | **动态数据验证** - 动态数据收集验证报告 |
| `docs/il/check_1.md` | **检查清单1** - 代码检查要点 |
| `docs/il/CHECK_1_AUDIT_REPORT.md` | **审计报告1** - 代码审计结果 |
| `docs/il/FINAL_TRAINING_SUMMARY.md` | **训练总结** - 最终训练汇总 |
| `docs/il/FUNCTION_DOCUMENTATION_SUMMARY.md` | **函数文档** - 函数级文档汇总 |
| `docs/il/TRAINING_STATUS_REPORT.md` | **训练状态** - 训练进度报告 |

### 📁 docs/tasks/ - 任务完成报告

| 文档路径 | 主要内容 |
|----------|----------|
| `docs/tasks/TASK_1_COMPLETE.md` | **任务一完成报告** - 27组消融实验框架、run_ablations.py说明（1,100+行代码） |
| `docs/tasks/TASK_2_COMPLETE.md` | **任务二完成报告** - LaTeX论文、数学公式、算法伪代码（19,000+字符） |
| `docs/tasks/TASK_3_COMPLETE.md` | **任务三完成报告** - Optuna超参数调优、多保真度搜索（800+行代码） |
| `docs/tasks/task_1.md` | **任务一计划** - 消融实验任务规划 |
| `docs/tasks/task_2.md` | **任务二计划** - LaTeX论文任务规划 |
| `docs/tasks/task_3.md` | **任务三计划** - 超参数调优任务规划 |

### 📁 docs/logs/ - 日志系统文档

| 文档路径 | 主要内容 |
|----------|----------|
| `docs/logs/LOGGING_GUIDE.md` | **日志使用指南** - 统一日志系统使用说明 |
| `docs/logs/LOGGING_UPDATE_SUMMARY.md` | **日志更新总结** - 日志系统更新记录 |

### 📁 docs/ - 根目录文档

| 文档路径 | 主要内容 |
|----------|----------|
| `docs/ABLACTION_STUDY_GUIDE.md` | **消融实验指南** - 消融实验详细使用指南 |
| `docs/VISUALIZATION_GUIDE.md` | **可视化完整指南** - 所有可视化输出说明（训练/测试/消融/调优） |
| `docs/visual_output/VISUALIZATION_COMPLETE_GUIDE.md` | **可视化对比分析** - 建议文档vs现有代码对比分析 |

### 📁 paper_latex/ - LaTeX论文

| 文档路径 | 主要内容 |
|----------|----------|
| `paper_latex/main.tex` | **LaTeX论文源码** - 完整英文论文（IEEE格式，19,000+字符） |
| `paper_latex/math_formulas.tex` | **数学公式** - 18个核心数学公式 |

### 📁 paper_chinese/ - 中文学术文章

| 文档路径 | 主要内容 |
|----------|----------|
| `paper_chinese/学术文章_基于模仿学习的柔性作业车间调度方法研究.md` | **中文学术文章** - 约2万字，Brandimarte测试集验证为主 |
| `paper_chinese/论文结构说明.md` | **论文结构** - 中文论文结构说明和定位 |
| `paper_chinese/补充材料/伪代码.md` | **伪代码** - 6个核心算法伪代码 |
| `paper_chinese/补充材料/实验配置.md` | **实验配置** - 硬件/软件环境、超参数设置 |
| `paper_chinese/补充材料/证明细节.md` | **证明细节** - 定理详细证明过程 |

### 📁 IL/ - 代码目录文档

| 文档路径 | 主要内容 |
|----------|----------|
| `IL/README_IL.md` | **IL详细文档** - IL目录完整说明（21,000+字） |
| `IL/README.md` | **IL模块索引** - 快速导航和文档索引 |

---

## 文档阅读建议

### 快速入门路径
1. **README.md**（本文档）- 了解项目概况
2. **docs/project/DOCUMENT_INDEX.md** - 查看所有文档导航
3. **IL/README_IL.md** - 了解IL模块详细说明
4. **docs/il/VERIFICATION_REPORT.md** - 了解代码验证状态

### 研究深入路径
1. **docs/project/COMPLETE_PROJECT_DOCUMENTATION.md** - 完整技术细节
2. **docs/il/IMPROVEMENTS_V3.md** - 博弈论创新（Shapley、子模优化）
3. **docs/il/ARCHITECTURE_REFACTORING.md** - 实验方案设计
4. **paper_chinese/学术文章_基于模仿学习的柔性作业车间调度方法研究.md** - 学术论文

### 开发调试路径
1. **docs/il/VERIFICATION_REPORT.md** - 了解已修复的Bug
2. **docs/project/PROJECT_REVIEW_AND_FIXES.md** - 代码质量评估
3. **docs/il/VISUALIZATION.md** - 可视化输出说明
4. **IL/README_IL.md** - 代码文件功能说明

---

### 快速启动
```bash
python run_pipeline.py --summary
```

## 参考文献

1. **DAgger**: Ross, S., et al. (2011). A reduction of imitation learning and structured prediction to no-regret online learning.
2. **GNN for Scheduling**: Zhang, C., et al. (2020). Learning to dispatch for job shop scheduling via deep reinforcement learning.
3. **Pointer Network**: Vinyals, O., et al. (2015). Pointer networks.
4. **PPO**: Schulman, J., et al. (2017). Proximal policy optimization algorithms.

## 更新日志

### v3.1 (2026-04-02) - Bug修复与完善
- **Bug修复**: 修复导入路径、函数调用一致性、配置项缺失等问题
  - 修复4个文件的相对导入问题
  - 修复3个文件的函数调用不匹配
  - 添加8个缺失的配置项
  - 移除10+未使用的导入
- **可视化完善**: 创建完整可视化指南，分析现有13类可视化
- **文档更新**: 更新所有文档以反映最新代码状态

### v3.0 (2026-04-02) - 完整研究框架
- 添加消融实验框架 (`run_ablations.py`) - 27组实验配置
- 添加超参数调优框架 (`hyper_tuner.py`) - Optuna多保真度搜索
- 完成LaTeX论文源码 (`paper_latex/main.tex`)
- 完成中文学术文章 (`paper_chinese/`)
- 添加动态重调度系统V2 (`dynamic_collect_v2.py`)
- 添加博弈论创新（Shapley奖励、子模优化）
- 完善日志系统 (`logger_config.py`)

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

## 联系方式

如有问题或建议，欢迎提出Issue或Pull Request。
