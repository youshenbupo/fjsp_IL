# FJSP-IL 项目快速理解指南（For AI Assistant）

**本文档目的**: 帮助新接入的AI快速理解本项目背景、核心工作、代码结构和关键文档

**项目版本**: v3.1 (2026-04-02)  
**最后更新**: 2026-04-02

---

## 🎯 一句话概括

本项目使用**模仿学习（Imitation Learning）+ 图神经网络（GNN）+ 指针网络（Pointer Network）**求解**柔性作业车间调度问题（FJSP）**，在标准**Brandimarte测试集**上取得接近最优解的结果，推理速度比遗传算法快**400倍**。

---

## 📁 核心目录结构

```
fjsp_jyh/
├── README.md                    # 项目入口文档
├── QUICK_START_FOR_AI.md        # 本文档
│
├── IL/                          # 模仿学习主代码
│   ├── core/                    # 核心模块（15+文件）
│   │   ├── pointer_network.py       # 指针网络（动态动作空间）
│   │   ├── pointer_network_3stage.py # 三段式指针网络
│   │   ├── edge_aware_gnn.py        # 边感知GNN（改进2）
│   │   ├── graph_builder.py         # 图构建器
│   │   ├── unified_model.py         # 统一模型V1
│   │   ├── unified_model_v2.py      # 统一模型V2（多目标）
│   │   ├── environment.py           # FJSP环境
│   │   ├── rescheduling_env.py      # 重调度环境
│   │   ├── shapley_reward.py        # Shapley奖励（改进5）
│   │   ├── submodular_selection.py  # 子模优化（改进6）
│   │   ├── mcts_search.py           # MCTS搜索（改进4）
│   │   └── ...
│   ├── data/                    # 数据收集
│   │   ├── collect.py               # GA专家数据收集
│   │   ├── dynamic_collect_v2.py    # 动态数据收集V2
│   │   └── multi_objective_collect.py
│   ├── tests/                   # 测试脚本
│   ├── train/                   # 训练脚本（旧版）
│   └── visualizations/          # 可视化输出目录
│
├── docs/                        # 文档目录（35+文档）
│   ├── project/                 # 项目级文档
│   ├── il/                      # IL模块文档
│   ├── tasks/                   # 任务完成报告
│   └── visual_output/           # 可视化分析
│
├── FJSP/                        # 数据集
│   ├── Brandimarte/             # 测试集（mk01-mk10）
│   ├── Barnes/                  # 训练集
│   └── ...
│
├── GA/                          # 遗传算法代码
├── paper_latex/                 # LaTeX论文源码
├── paper_chinese/               # 中文学术文章
└── logs/                        # 日志目录
```

---

## 🔬 核心创新点（6个改进）

| 改进 | 名称 | 核心文件 | 解决的问题 |
|------|------|----------|-----------|
| 1 | 多目标优化 | `multi_objective_collect.py` | 单一目标局限 |
| 2 | **边感知GNN** | `edge_aware_gnn.py` | 加工时间作为边特征 |
| 3 | 不确定性DAgger | `uncertainty_estimator.py` | 专家调用频繁 |
| 4 | MCTS搜索 | `mcts_search.py` | 推理性能优化 |
| 5 | **Shapley奖励** | `shapley_reward.py` | RL信用分配难题 |
| 6 | **子模优化** | `submodular_selection.py` | 数据选择效率 |

**核心组合**:
- **实验方案A**: 改进1 + 改进2 + 改进6（多目标 + 边感知GNN + 子模优化）
- **实验方案B**: 改进2 + 改进5 + 改进4（边感知GNN + Shapley + MCTS）

---

## 🏗️ 模型架构

```
输入: FJSP State
  ↓
Graph Builder → 异构图（工序节点 + 机器节点）
  ↓
Edge-Aware GNN → 节点嵌入 [num_nodes, hidden_dim]
  ↓
Context Encoder → 上下文向量 [context_dim]
  ↓
3-Stage Pointer Network
  - Stage 1: 选工序 → op_logits [num_eligible_ops]
  - Stage 2: 选机器 → machine_logits [num_eligible_machines]
  - Stage 3: 选插槽 → slot_logits [num_slots]
  ↓
输出: (job_id, op_idx, machine_id, slot_id)
```

**关键特性**:
- **零样本泛化**: 训练10×6，可推理5×3到20×10
- **动态动作空间**: Pointer Network支持任意规模
- **边感知**: 加工时间作为边特征融入GNN

---

## 📊 训练流程

```
Stage 1: GA专家数据收集
    └── 运行GA得到最优调度
    └── 重放收集(State, Action)对
    └── 保存到 expert_data.pkl

Stage 2: BC预训练 (Behavioral Cloning)
    └── 学习率: 1e-3
    └── Epochs: 50
    └── 损失: CrossEntropy

Stage 3: DAgger迭代训练
    └── 迭代次数: 5
    └── β衰减: 0.7 → 0.1
    └── 混合策略: β·expert + (1-β)·model

Stage 4: PPO微调
    └── 学习率: 3e-4
    └── Clip ratio: 0.2
    └── γ: 0.99, λ: 0.95
```

---

## 🧪 实验结果

### Brandimarte测试集（mk01-mk10）

| 实例 | 最优解 | 本文方法 | GAP |
|------|--------|----------|-----|
| mk01 | 40 | 41 | 2.5% |
| mk02 | 27 | 28 | 3.7% |
| mk03 | 204 | 212 | 3.9% |
| ... | ... | ... | ... |
| **平均** | - | - | **~8.5%** |

### 推理速度对比

| 方法 | 平均时间 | 加速比 |
|------|----------|--------|
| GA | 93.3s | 1× |
| PSO | 77.4s | 1.2× |
| **本文方法** | **0.22s** | **420×** |

---

## 📚 关键文档速查

### 必读文档（按优先级）

| 优先级 | 文档路径 | 内容 |
|--------|----------|------|
| ⭐⭐⭐ | `README.md` | 项目概况、快速开始、结构说明 |
| ⭐⭐⭐ | `QUICK_START_FOR_AI.md` | 本文档 |
| ⭐⭐⭐ | `IL/README_IL.md` | IL模块详细说明（21,000+字） |
| ⭐⭐ | `docs/project/COMPLETE_PROJECT_DOCUMENTATION.md` | 完整技术文档（40,000+字） |
| ⭐⭐ | `docs/project/FINAL_BUGFIX_LOG.md` | 最终Bug修复记录 |
| ⭐⭐ | `docs/visual_output/VISUALIZATION_COMPLETE_GUIDE.md` | 可视化对比分析 |
| ⭐ | `paper_chinese/学术文章_基于模仿学习的柔性作业车间调度方法研究.md` | 中文学术文章 |

### 改进说明文档

| 文档 | 内容 |
|------|------|
| `docs/il/IMPROVEMENTS_V2.md` | 改进1-4说明 |
| `docs/il/IMPROVEMENTS_V3.md` | 改进5-6说明（博弈论创新） |
| `docs/il/ARCHITECTURE_REFACTORING.md` | 实验方案A/B设计 |

### 任务完成报告

| 文档 | 内容 |
|------|------|
| `docs/tasks/TASK_1_COMPLETE.md` | 27组消融实验框架 |
| `docs/tasks/TASK_2_COMPLETE.md` | LaTeX论文、数学公式 |
| `docs/tasks/TASK_3_COMPLETE.md` | Optuna超参数调优 |

---

## 🐛 已知问题与修复

### 已修复（v3.1）

| 问题 | 文件 | 修复 |
|------|------|------|
| 相对导入 | 4个文件 | 改为绝对导入 `from IL.core...` |
| 函数调用不匹配 | 3个文件 | 添加`hasattr`检查、统一签名 |
| 配置项缺失 | config.py/json | 添加8个缺失配置项 |
| 未使用导入 | 3个文件 | 清理10+未使用导入 |

### 未修复/已知限制

| 问题 | 说明 | 影响 |
|------|------|------|
| utils.py中sys.path修改 | 设计行为，确保导入路径正确 | 无负面影响 |
| logger_config导入失败 | 已添加回退处理 | 无负面影响 |

---

## 🔧 常用命令

```bash
# 数据收集
cd IL/data
python collect.py

# 训练
cd IL
python train_unified.py --stages bc dagger ppo

# 评估
python eval_unified.py --model models/best_model.pt

# 消融实验
python run_ablations.py --run_all_ablations

# 超参数调优
python hyper_tuner.py --n_trials 100

# 测试
python tests/test_graph.py
python tests/test_pointer.py
```

---

## 📊 可视化输出

### 训练阶段
- `visualizations/train/training_curves.png` - 损失+准确率曲线

### 测试阶段
- `visualizations/eval/unified_model_results.png` - GAP对比、散点图
- `visualizations/eval/model_comparison.png` - 多模型对比
- `experiment_a_quick_test.png` - 多目标测试
- `experiment_b_quick_test.png` - Shapley测试

### 消融实验
- `ablation_results/ppo_convergence_comparison.png`
- `ablation_results/dagger_data_efficiency_comparison.png`

### 超参数调优
- `hyper_tuning_results/convergence.png`
- `hyper_tuning_results/param_importance.png`
- `hyper_tuning_results/correlation.png`

---

## 💡 快速理解要点

### 如果只有5分钟
1. 阅读本文档（QUICK_START_FOR_AI.md）
2. 查看README.md的项目结构
3. 了解6个改进点的核心思想

### 如果有30分钟
1. 阅读本文档
2. 阅读IL/README_IL.md了解代码结构
3. 查看docs/il/IMPROVEMENTS_V3.md了解博弈论创新
4. 浏览核心文件：pointer_network.py, edge_aware_gnn.py

### 如果有2小时
1. 完成上述所有
2. 阅读COMPLETE_PROJECT_DOCUMENTATION.md
3. 查看论文：paper_chinese/学术文章_*.md
4. 运行测试：python tests/test_graph.py

---

## ⚠️ 常见陷阱

1. **导入路径**: 使用 `from IL.core...` 而非 `from core...`
2. **Brandimarte数据集**: 仅用于测试，严禁用于训练
3. **配置项**: 使用config.py中定义的常量，避免硬编码
4. **模型输出格式**: 不同模型可能返回2元组或4元组，需兼容处理
5. **可视化依赖**: 需要matplotlib、seaborn

---

## 📞 求助路径

如果遇到问题：
1. 查看 `docs/project/FINAL_BUGFIX_LOG.md` - 已知问题修复
2. 查看 `docs/il/VERIFICATION_REPORT.md` - 代码验证报告
3. 查看 `docs/project/PROJECT_REVIEW_AND_FIXES.md` - 项目回顾

---

**文档维护**: AI Assistant  
**版本**: v3.1  
**最后更新**: 2026-04-02
