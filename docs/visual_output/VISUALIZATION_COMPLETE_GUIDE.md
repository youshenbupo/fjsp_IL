# FJSP IL 可视化输出完整指南（对比分析与补充）

本文档对比分析建议文档 `visual_adverse.md` 与现有代码实现，按实际代码情况整理可视化功能。

---

## 📊 一、现有可视化输出（已存在）

### 1.1 训练与数据阶段

| 可视化 | 代码位置 | 状态 | 说明 |
|--------|----------|------|------|
| `plot_training_curves` | `train/train.py`, `train/train_gnn.py` | ✅ 已存在 | 4子图：损失、作业准确率、机器准确率、综合准确率 |
| `plot_ppo_convergence` | `run_ablations.py:661` | ✅ 已存在 | 4子图：GNN效果、采样策略、奖励设计、最终性能对比 |
| `plot_dagger_data_efficiency` | `run_ablations.py:756` | ✅ 已存在 | DAgger数据效率曲线对比 |
| `visualize_collection_stats` | `data/collect.py:528` | ✅ 已存在 | 4子图：样本数、GA运行次数、平均makespan、处理文件数 |

### 1.2 静态测试与评估阶段

| 可视化 | 代码位置 | 状态 | 说明 |
|--------|----------|------|------|
| `visualize_results` | `eval_unified.py:150` | ✅ 已存在 | 4子图：GAP对比、Makespan对比、散点图、统计摘要 |
| `visualize_comparison` | `eval_unified.py:272` | ✅ 已存在 | 2子图：各实例GAP对比、平均GAP对比 |
| `visualize_pareto_front` | `test_experiment_a_pareto.py:113` | ✅ 已存在 | 2×5子图：多目标帕累托前沿（注意：是2D散点图，非3D） |

### 1.3 动态插单重调度阶段

| 可视化 | 代码位置 | 状态 | 说明 |
|--------|----------|------|------|
| 无专门可视化函数 | - | ⚠️ 缺失 | 动态重调度暂无独立可视化模块 |

### 1.4 消融实验阶段

| 可视化 | 代码位置 | 状态 | 说明 |
|--------|----------|------|------|
| `plot_ppo_convergence` | `run_ablations.py:661` | ✅ 已存在 | 已包含消融对比（GNN/采样/奖励） |
| `plot_dagger_data_efficiency` | `run_ablations.py:756` | ✅ 已存在 | 已包含数据效率对比 |

### 1.5 超参数调优阶段

| 可视化 | 代码位置 | 状态 | 说明 |
|--------|----------|------|------|
| `plot_convergence` | `hyper_tuner_analysis.py:45` | ✅ 已存在 | 优化收敛曲线 |
| `plot_param_importance` | `hyper_tuner_analysis.py:104` | ✅ 已存在 | 参数重要性散点图 |
| `plot_correlation` | `hyper_tuner_analysis.py:141` | ✅ 已存在 | 参数相关性热力图 |

### 1.6 GA求解过程可视化

| 可视化 | 代码位置 | 状态 | 说明 |
|--------|----------|------|------|
| 甘特图 | `data/images/gantt/` | ✅ 已存在 | GA自动生成，静态PNG和SVG |
| 收敛曲线 | `data/images/curve/` | ✅ 已存在 | GA迭代收敛过程 |

---

## 🔍 二、建议文档 vs 现有代码对比分析

### 2.1 建议存在但代码中缺失的可视化

| 建议功能 | 建议文档位置 | 实际代码状态 | 评估意见 |
|----------|--------------|--------------|----------|
| `plot_submodular_efficiency` | 训练阶段 | ❌ 不存在 | **建议添加** - 子模优化 vs 随机采样的效率对比有学术价值 |
| `plot_pareto_front_3d` | 静态测试 | ⚠️ 部分存在 | `visualize_pareto_front` 存在但为2D，**3D版本可选添加** |
| `plot_high_res_gantt` | 静态测试 | ⚠️ 部分存在 | GA已生成甘特图，但**学术级高分辨率版本建议添加** |
| `plot_reschedule_before_after` | 动态重调度 | ❌ 不存在 | **建议添加** - 动态重调度核心可视化，证明稳定性 |
| `plot_stability_vs_makespan` | 动态重调度 | ❌ 不存在 | **建议添加** - 权衡分析可视化 |
| `plot_sota_gap_comparison` | 静态测试 | ✅ 已存在 | `visualize_results` 和 `visualize_comparison` 已实现 |
| `plot_ablation_comparison` | 消融实验 | ✅ 已存在 | `plot_ppo_convergence` 已实现 |

### 2.2 建议添加的理由

#### 1. `plot_submodular_efficiency` ⭐ 高优先级
**理由**：
- 子模优化是核心创新点（改进6）
- 需要量化证明其数据效率优势
- 审稿人可能质疑："子模优化真的比随机采样好吗？"
- 实现简单：对比两种方法的样本数-计算时间曲线

**建议实现位置**：`core/visualizer.py` 或 `run_ablations.py`

#### 2. `plot_reschedule_before_after` ⭐ 高优先级
**理由**：
- 动态重调度是项目的重要组成部分
- 需要直观证明"稳定性约束"得到满足
- 上下对比图能清晰展示：
  - 旧工单顺序保持不变
  - 新工单插入位置
  - 空闲时间窗利用
- 审稿人可能要求可视化证明稳定性

**建议实现位置**：`core/visualizer.py`，在 `rescheduling_env.py` 中调用

#### 3. `plot_stability_vs_makespan` ⭐ 高优先级
**理由**：
- 动态调度需要在稳定性和makespan之间权衡
- 双Y轴图能清晰展示这种权衡关系
- 不同到达率λ下的性能曲线有学术价值
- 证明模型在极端压力下的鲁棒性

**建议实现位置**：`core/visualizer.py`，在动态仿真实验后调用

#### 4. `plot_high_res_gantt` ⭐ 中优先级
**理由**：
- 现有GA生成的甘特图可能不够学术规范
- 需要统一配色、字体、分辨率
- 同一Job同色、关键工序标注等细节
- 但现有甘特图基本可用，非核心缺失

**建议实现位置**：`core/visualizer.py`，替代或增强现有甘特图生成

#### 5. `plot_pareto_front_3d` ⭐ 低优先级
**理由**：
- 现有2D帕累托前沿已能展示多目标效果
- 3D版本视觉效果更好但信息量未必增加
- 实现复杂度较高（3D交互、视角选择）
- 如时间紧张可暂缓

**建议实现位置**：`core/visualizer.py`，可选添加

---

## 📝 三、实际代码中已存在的可视化（保留）

以下可视化功能已在代码中完整实现，应予以保留：

### 训练阶段
1. **training_curves.png** - 训练曲线（损失+准确率）
2. **collection_stats.png** - 数据收集统计

### 测试阶段
3. **unified_model_results.png** - 统一模型评估结果（GAP+Makespan+散点+统计）
4. **model_comparison.png** - 多模型对比
5. **experiment_a_quick_test.png** - 实验A帕累托前沿
6. **experiment_b_quick_test.png** - 实验B Shapley对比

### 消融实验
7. **ppo_convergence_comparison.png** - PPO收敛对比（4子图）
8. **dagger_data_efficiency_comparison.png** - DAgger效率对比

### 超参数调优
9. **convergence.png** - 优化收敛曲线
10. **param_importance.png** - 参数重要性
11. **correlation.png** - 参数相关性

### GA求解
12. **gantt_*.png/svg** - 甘特图
13. **iter_image_*.png** - 收敛曲线

---

## 🎯 四、建议实现的可视化功能清单

基于实际代码分析，建议按以下优先级实现缺失的可视化：

### 高优先级（建议立即实现）

```python
# 1. 子模优化效率对比
plot_submodular_efficiency(random_stats, submodular_stats)
# 用途：证明子模优化的数据效率优势
# 调用位置：run_ablations.py 或 collect.py

# 2. 重调度前后对比
plot_reschedule_before_after(base_gantt_data, new_gantt_data, new_job_ids)
# 用途：证明稳定性约束满足
# 调用位置：rescheduling_env.py 或 test_rescheduling.py

# 3. 稳定性与makespan权衡
plot_stability_vs_makespan(lambda_rates, shift_penalties, makespans)
# 用途：展示不同压力下的权衡能力
# 调用位置：dynamic_collect_v2.py 或测试脚本
```

### 中优先级（建议后续实现）

```python
# 4. 学术级高分辨率甘特图
plot_high_res_gantt(job_seq, machine_seq, start_times, proc_times)
# 用途：论文插图质量
# 调用位置：替代现有GA甘特图生成
```

### 低优先级（可选实现）

```python
# 5. 3D帕累托前沿
plot_pareto_front_3d(ga_solutions, model_solutions)
# 用途：视觉效果增强
# 调用位置：test_experiment_a_pareto.py
```

---

## 📁 五、可视化输出目录结构（建议）

```
IL/visualizations/
├── data/                              # 数据收集可视化
│   └── collection_stats.png
├── train/                             # 训练过程可视化
│   └── training_curves.png
├── eval/                              # 评估结果可视化
│   ├── unified_model_results.png
│   └── model_comparison.png
├── ablation/                          # 消融实验可视化
│   ├── ppo_convergence_comparison.png
│   └── dagger_data_efficiency_comparison.png
├── dynamic/                           # 动态重调度可视化 [建议添加]
│   ├── reschedule_before_after.png    # 重调度前后对比
│   └── stability_vs_makespan.png      # 稳定性权衡
└── pareto/                            # 帕累托前沿可视化
    └── pareto_front_2d.png            # 现有2D版本
    └── pareto_front_3d.png            # 可选3D版本 [建议添加]
```

---

## ⚠️ 六、不采纳的建议及理由

| 建议功能 | 不采纳理由 |
|----------|------------|
| `plot_ppo_convergence`（建议文档版本） | 已有更完善的版本在 `run_ablations.py:661`，包含4个子图对比不同消融维度 |
| `plot_sota_gap_comparison` | 已实现为 `visualize_results` 和 `visualize_comparison`，功能更完整 |
| `plot_ablation_comparison` | 已实现为 `plot_ppo_convergence`，包含误差棒和分组对比 |

---

## 🔧 七、建议的 `core/visualizer.py` 结构

基于实际代码分析，建议的可视化器结构：

```python
class FJSPVisualizer:
    """FJSP项目统一可视化器"""
    
    # 训练阶段
    def plot_training_curves(self, history, save_path)
    def plot_submodular_efficiency(self, random_stats, submodular_stats, save_path)  # [新增]
    
    # 评估阶段
    def plot_sota_gap_comparison(self, results, save_path)  # [已存在]
    def plot_pareto_front(self, results, save_path, dim=2)  # [已存在，支持3D可选]
    def plot_high_res_gantt(self, schedule, save_path)  # [新增]
    
    # 动态重调度 [新增模块]
    def plot_reschedule_before_after(self, base_data, new_data, save_path)
    def plot_stability_vs_makespan(self, lambda_rates, penalties, makespans, save_path)
    
    # 消融实验
    def plot_ablation_comparison(self, results, save_path)  # [已存在]
    
    # 数据收集
    def plot_collection_stats(self, stats, save_path)  # [已存在]
```

---

## 📌 八、总结

### 现有可视化（应保留）
- 训练曲线、评估结果、消融对比、超参数调优、GA甘特图
- 共13类可视化功能

### 建议添加（按优先级）
1. **高优先级**：子模效率对比、重调度前后对比、稳定性权衡分析
2. **中优先级**：学术级高分辨率甘特图
3. **低优先级**：3D帕累托前沿

### 实际代码与建议文档的差异
- 建议文档中约50%的功能已存在
- 核心缺失在**动态重调度可视化**模块
- 子模优化效率对比虽有数据但无专门可视化

---

**文档维护时间**: 2026-04-02  
**基于代码版本**: IL模块最新版本  
**建议文档**: docs/visual_output/visual_adverse.md
