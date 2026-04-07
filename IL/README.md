# FJSP Imitation Learning (FJSP-IL) - 项目文档索引

**项目目标**: 基于模仿学习和强化学习的柔性作业车间调度问题求解器  
**核心创新**: 6个改进点，分为两个独立实验方案  
**最后更新**: 2026-04-02

---

## 📚 文档索引

### 1. 项目概述文档

| 文档 | 作用 | 主要内容 |
|------|------|----------|
| [README.md](README.md) | **本文档** | 项目文档索引，快速导航 |
| [README_IL.md](README_IL.md) | 详细技术文档 | 完整技术说明、架构设计、API文档 |
| [IMPROVEMENTS_V2.md](IMPROVEMENTS_V2.md) | 改进1-4说明 | improve_2.txt的4个基础改进 |
| [IMPROVEMENTS_V3.md](IMPROVEMENTS_V3.md) | 改进5-6说明 | improve_3.txt的2个博弈论创新 |
| [ARCHITECTURE_REFACTORING.md](ARCHITECTURE_REFACTORING.md) | 架构重构报告 | 解决"缝合怪"问题，拆分实验方案 |
| [VERIFICATION_REPORT.md](VERIFICATION_REPORT.md) | 验证报告 | 代码验证、bug修复、测试结果 |
| [TEST_RESULTS.md](TEST_RESULTS.md) | 实验测试结果 | Brandimarte测试集验证结果 |
| [VISUALIZATION.md](VISUALIZATION.md) | 可视化说明 | 训练/评估过程的可视化输出 |

### 2. 核心代码文档（带详细注释）

| 文档 | 作用 | 主要内容 |
|------|------|----------|
| [core/unified_model_annotated.py](core/unified_model_annotated.py) | 统一模型（注释版） | GNN+Pointer Network架构、动作选择、多目标支持 |
| [core/shapley_reward_annotated.py](core/shapley_reward_annotated.py) | Shapley奖励（注释版） | 合作博弈论、边际贡献计算、Monte Carlo近似 |
| [core/submodular_selection_annotated.py](core/submodular_selection_annotated.py) | 子模优化（注释版） | 子模函数、贪心算法、(1-1/e)近似保证 |

---

## 🧪 实验方案

### 实验方案A：多目标 + 子模优化

**主攻方向**: 运筹优化与数据效率  
**核心模块**: 改进1 + 改进2 + 改进6  
**故事线**: 利用子模理论高效提取Pareto前沿数据，训练零样本泛化的多目标调度器

**关键文件**:
- `train_experiment_a.py` - 完整训练流程
- `core/submodular_selection_v2.py` - 整合的子模选择器（消除不确定性冗余）
- `test_experiment_a_quick.py` - 快速测试脚本
- `test_experiment_a_pareto.py` - 帕累托前沿完整测试

**运行命令**:
```bash
cd IL
python train_experiment_a.py --device cuda
python test_experiment_a_quick.py
```

---

### 实验方案B：单目标 + Shapley + MCTS

**主攻方向**: 纯RL痛点与博弈论  
**核心模块**: 改进2 + 改进5 + 改进4  
**故事线**: 解决传统RL在长序列调度中的信用分配难题

**关键文件**:
- `train_experiment_b.py` - 完整训练流程
- `core/shapley_reward_v2.py` - 快速Shapley计算器（O(n)复杂度）
- `test_experiment_b_quick.py` - 快速对比测试
- `test_experiment_b_ppo_convergence.py` - PPO收敛完整测试

**运行命令**:
```bash
cd IL
python train_experiment_b.py --device cuda
python test_experiment_b_quick.py
```

---

## 📁 项目结构

```
IL/
├── README.md                          # 本文档：项目文档索引
├── README_IL.md                       # 详细技术文档
├── IMPROVEMENTS_V2.md                 # 改进1-4说明
├── IMPROVEMENTS_V3.md                 # 改进5-6说明
├── ARCHITECTURE_REFACTORING.md        # 架构重构报告
├── VERIFICATION_REPORT.md             # 代码验证报告
├── TEST_RESULTS.md                    # 实验测试结果
├── VISUALIZATION.md                   # 可视化说明
│
├── config.py                          # 配置管理
├── config.json                        # JSON配置文件
│
├── core/                              # 核心模块
│   ├── unified_model.py               # 统一模型V1（单目标）
│   ├── unified_model_v2.py            # 统一模型V2（多目标）
│   ├── unified_model_annotated.py     # 【注释版】统一模型详解
│   ├── graph_builder.py               # GNN图构建
│   ├── pointer_network.py             # Pointer Network
│   ├── edge_aware_gnn.py              # 边感知GNN（改进2）
│   ├── uncertainty_estimator.py       # 不确定性估计（改进3）
│   ├── mcts_search.py                 # MCTS搜索（改进4）
│   ├── shapley_reward.py              # Shapley奖励（改进5）
│   ├── shapley_reward_v2.py           # 快速Shapley（实验B）
│   ├── shapley_reward_annotated.py    # 【注释版】Shapley详解
│   ├── submodular_selection.py        # 子模优化（改进6）
│   ├── submodular_selection_v2.py     # 整合子模优化（实验A）
│   ├── submodular_selection_annotated.py  # 【注释版】子模优化详解
│   ├── ppo_shapley_trainer.py         # PPO+Shapley训练器
│   ├── environment.py                 # FJSP环境
│   ├── feature_extractor.py           # 特征提取
│   └── utils.py                       # 工具函数
│
├── data/                              # 数据收集
│   ├── collect.py                     # GA数据收集
│   └── multi_objective_collect.py     # 多目标数据收集（改进1）
│
├── tests/                             # 测试脚本
│   ├── test_bugfixes.py               # Bug修复验证
│   ├── test_graph.py                  # GNN测试
│   ├── test_pointer.py                # Pointer Network测试
│   └── test_dagger.py                 # DAgger测试
│
├── train_experiment_a.py              # 实验A训练脚本
├── train_experiment_b.py              # 实验B训练脚本
├── test_experiment_a_quick.py         # 实验A快速测试
├── test_experiment_a_pareto.py        # 实验A帕累托测试
├── test_experiment_b_quick.py         # 实验B快速测试
└── test_experiment_b_ppo_convergence.py  # 实验B收敛测试
```

---

## 🎯 6个改进点总览

| 改进 | 名称 | 理论基础 | 所属实验 | 关键文件 |
|------|------|----------|----------|----------|
| 1 | 多目标优化 | 多目标优化 | A | `multi_objective_collect.py` |
| 2 | 边感知GNN | 图神经网络 | A+B | `edge_aware_gnn.py` |
| 3 | 不确定性DAgger | 主动学习 | - | `uncertainty_estimator.py` |
| 4 | MCTS | 树搜索 | B | `mcts_search.py` |
| 5 | **Shapley奖励** | **合作博弈论** | B | `shapley_reward_v2.py` |
| 6 | **子模优化** | **算法博弈论** | A | `submodular_selection_v2.py` |

**注意**: 改进3已整合到改进6中，消除冗余

---

## 🚀 快速开始

### 环境要求
- Python 3.10+
- PyTorch 2.0+ with CUDA
- NumPy, Matplotlib

### 安装
```bash
cd IL
pip install torch numpy matplotlib
```

### 运行测试
```bash
# 基础测试
python tests/test_bugfixes.py
python tests/test_graph.py
python tests/test_pointer.py

# 实验A测试
python test_experiment_a_quick.py

# 实验B测试
python test_experiment_b_quick.py
```

### 运行完整实验
```bash
# 实验方案A
python train_experiment_a.py --device cuda

# 实验方案B
python train_experiment_b.py --device cuda
```

---

## 📖 推荐阅读顺序

### 对于初学者
1. [README.md](README.md) - 本文档，了解项目结构
2. [IMPROVEMENTS_V2.md](IMPROVEMENTS_V2.md) - 了解基础改进
3. [core/unified_model_annotated.py](core/unified_model_annotated.py) - 理解核心模型
4. [tests/test_graph.py](tests/test_graph.py) - 运行测试，直观感受

### 对于研究者
1. [ARCHITECTURE_REFACTORING.md](ARCHITECTURE_REFACTORING.md) - 理解架构设计决策
2. [IMPROVEMENTS_V3.md](IMPROVEMENTS_V3.md) - 理解博弈论创新
3. [core/shapley_reward_annotated.py](core/shapley_reward_annotated.py) - 深入Shapley
4. [core/submodular_selection_annotated.py](core/submodular_selection_annotated.py) - 深入子模优化
5. [TEST_RESULTS.md](TEST_RESULTS.md) - 查看实验结果

### 对于开发者
1. [VERIFICATION_REPORT.md](VERIFICATION_REPORT.md) - 了解代码验证
2. [README_IL.md](README_IL.md) - 详细技术文档
3. [core/](core/) - 核心代码实现
4. [train_experiment_*.py](train_experiment_a.py) - 训练流程

---

## 🔬 核心数学公式

### Shapley Value（实验B）
```
φ_i(v) = Σ_{S⊆N\{i}} [|S|!(|N|-|S|-1)!/|N|!] × [v(S∪{i}) - v(S)]

直观：每个玩家的公平贡献 = 对所有可能联盟的边际贡献的加权平均
```

### 子模函数（实验A）
```
边际效益递减：f(A∪{x}) - f(A) ≥ f(B∪{x}) - f(B), 当A⊆B

贪心近似保证：f(S_greedy) ≥ (1-1/e) × f(S_optimal) ≈ 0.63 × f(S_optimal)
```

---

## 📊 测试结果摘要

| 实验 | 测试内容 | 结果 | 状态 |
|------|----------|------|------|
| A | 多目标框架 | 代码正确 | ✅ |
| A | 帕累托前沿 | 需训练后验证 | ⏳ |
| B | Shapley密集奖励 | 计算开销14.9% | ✅ |
| B | 收敛速度 | 需完整训练验证 | ⏳ |

---

## 📝 引用

如果使用了本项目，请引用：

```bibtex
@software{fjsp_il_2026,
  title={FJSP Imitation Learning with Game Theory Innovations},
  author={AI Assistant},
  year={2026},
  url={https://github.com/your-repo/fjsp-il}
}
```

---

## 📧 联系方式

如有问题，请通过GitHub Issues联系。

---

**最后更新**: 2026-04-02  
**版本**: v3.0 (Architecture Refactored)
