# 硬核消融实验全自动流水线使用指南

## 📋 概述

本文档指导如何使用 `run_ablations.py` 脚本进行系统性的消融实验，验证各个创新模块的有效性。

## 🎯 消融维度

### 1. GNN 剥离
| 变体 | 描述 | 学术意义 |
|------|------|----------|
| `edge_gat` | 边感知图注意力网络 (完整模型) | 验证边特征(加工时间)的重要性 |
| `gcn` | 普通图卷积网络 | 验证注意力机制的必要性 |
| `mlp` | 纯多层感知机 | 验证图结构本身的必要性 |

### 2. 数据采样剥离
| 变体 | 描述 | 学术意义 |
|------|------|----------|
| `submodular` | 子模优化选择 (完整模型) | 不确定性与多样性的平衡 |
| `random` | 纯随机采样 | 验证智能选择的必要性 |
| `uncertainty` | 纯不确定性采样 | 验证多样性组件的必要性 |

### 3. 奖励机制剥离
| 变体 | 描述 | 学术意义 |
|------|------|----------|
| `shapley` | 近似Shapley密集奖励 (完整模型) | 理论基础的密集奖励 |
| `td` | 单步时间差奖励 | 简单的中间信号 |
| `sparse` | 回合末稀疏奖励 | 最基础的延迟奖励 |

## 🚀 使用方法

### 方法1: 运行单个消融实验

```bash
python run_ablations.py \
    --ablation_gnn edge_gat \
    --ablation_sampling submodular \
    --ablation_reward shapley \
    --experiment_name "my_experiment" \
    --n_iterations 50
```

### 方法2: 运行所有消融组合 (推荐)

```bash
python run_ablations.py --run_all_ablations --n_iterations 50
```

这将运行 3×3×3 = 27 组实验，覆盖所有组合。

### 方法3: 仅生成报告

```bash
python run_ablations.py --generate_report
```

### 方法4: 使用示例脚本

```bash
bash run_ablations_example.sh
```

## 📊 输出结果

运行完成后，结果保存在 `ablation_results/` 目录：

```
ablation_results/
├── edge_gat_submodular_shapley/
│   └── results.pkl
├── edge_gat_random_shapley/
│   └── results.pkl
├── ...
├── ppo_convergence_comparison.png
├── dagger_data_efficiency_comparison.png
└── statistics_table.json
```

### 图表说明

1. **PPO收敛曲线对比图** (`ppo_convergence_comparison.png`)
   - 4个子图展示不同消融维度的影响
   - 包含最终性能对比柱状图

2. **DAgger数据效率对比图** (`dagger_data_efficiency_comparison.png`)
   - 数据效率曲线
   - 达到目标性能所需样本数

3. **统计表格** (`statistics_table.json`)
   - 所有实验的最终性能指标

## 🔬 学术写作建议

### 消融实验表格模板

```markdown
| GNN | Sampling | Reward | Makespan | Reward | Data Efficiency |
|-----|----------|--------|----------|--------|-----------------|
| Edge-GAT | Submodular | Shapley | 85.2 | -85.2 | 0.85 |
| GCN | Submodular | Shapley | 92.5 | -92.5 | 0.78 |
| MLP | Submodular | Shapley | 105.3 | -105.3 | 0.65 |
| Edge-GAT | Random | Shapley | 88.7 | -88.7 | 0.72 |
| Edge-GAT | Uncertainty | Shapley | 87.3 | -87.3 | 0.75 |
| Edge-GAT | Submodular | TD | 89.5 | -89.5 | 0.80 |
| Edge-GAT | Submodular | Sparse | 95.1 | -95.1 | 0.70 |
```

### 关键发现描述模板

1. **GNN模块贡献**: "边感知GAT相比普通GCN提升了X%的makespan，相比纯MLP提升了Y%，证明了边特征和注意力机制的重要性。"

2. **数据采样贡献**: "子模优化采样相比随机采样减少了Z%的样本需求，相比纯不确定性采样提升了W%的最终性能。"

3. **奖励设计贡献**: "Shapley密集奖励相比稀疏奖励收敛速度提升了V倍，证明了中间信号的重要性。"

## 🛠️ 自定义扩展

### 添加新的GNN变体

在 `GNNAblationVariants` 类中添加新方法：

```python
@staticmethod
def create_my_gnn(op_dim: int, machine_dim: int, hidden_dim: int,
                  output_dim: int, num_layers: int = 3) -> nn.Module:
    """创建自定义GNN"""
    return MyCustomGNN(...)
```

### 添加新的采样策略

在 `SamplingAblationVariants` 类中添加新方法：

```python
@staticmethod
def create_my_selector() -> 'DataSelectorInterface':
    """创建自定义选择器"""
    return MySelector()
```

### 添加新的奖励机制

在 `RewardAblationVariants` 类中添加新方法：

```python
@staticmethod
def create_my_reward() -> 'RewardCalculatorInterface':
    """创建自定义奖励"""
    return MyReward()
```

## 📚 参考文献格式

在论文中引用消融实验时：

```bibtex
@article{fjsp_ablation_2026,
  title={Ablation Study on Dynamic FJSP Rescheduling},
  author={...},
  journal={...},
  year={2026},
  note={All ablation experiments were conducted using the automated pipeline described in Appendix A}
}
```

## ⚙️ 高级配置

使用YAML配置文件：

```bash
python run_ablations.py --config ablation_config.yaml
```

修改 `ablation_config.yaml` 中的参数以自定义实验设置。

## 🐛 故障排查

| 问题 | 解决方案 |
|------|----------|
| CUDA内存不足 | 减小batch_size或使用CPU |
| 实验运行太慢 | 减少n_iterations或使用并行运行 |
| 图表中文乱码 | 安装SimHei字体或修改plt.rcParams |

## 📞 支持

如有问题，请查看：
- 代码注释：`run_ablations.py` 中有详细的学术注释
- 日志文件：`logs/` 目录下的详细运行日志
- 示例脚本：`run_ablations_example.sh`
