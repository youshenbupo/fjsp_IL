# FJSP IL 可视化结果完整指南

本文档详细说明项目中所有训练和测试过程中生成的可视化结果。

---

## 📁 可视化输出目录结构

```
IL/visualizations/
├── data/                          # 数据收集可视化
│   ├── collection_stats.png       # 数据收集统计
│   └── data_collection_stats.png  # 数据收集统计（新版）
├── train/                         # 训练过程可视化
│   └── training_curves.png        # 训练曲线
└── eval/                          # 评估结果可视化
    ├── unified_model_results.png  # 统一模型结果
    └── model_comparison.png       # 多模型对比

IL/data/images/
├── gantt/                         # 甘特图
│   ├── gantt_{makespan}.png      # 静态甘特图
│   └── gantt_svg_{makespan}.svg  # 可交互SVG甘特图
└── curve/                         # 收敛曲线
    └── iter_image_*.png          # GA迭代收敛曲线

项目根目录（测试脚本生成）:
├── experiment_a_quick_test.png    # 实验A快速测试结果
├── experiment_b_quick_test.png    # 实验B快速测试结果
└── ablation_results/              # 消融实验结果
    ├── ppo_convergence_comparison.png
    └── dagger_data_efficiency_comparison.png

hyper_tuning_results/              # 超参数调优结果
├── convergence.png                # 优化收敛曲线
├── param_importance.png           # 参数重要性
└── correlation.png                # 参数相关性
```

---

## 🏋️ 训练输出可视化

### 1. 训练曲线 (training_curves.png)

**生成位置**: `IL/visualizations/train/training_curves.png`

**生成代码**: 
- `IL/train/train.py` → `visualize_training()`
- `IL/train/train_gnn.py` → `visualize_training()`

**触发命令**:
```bash
cd IL
python train/train.py
# 或
python train/train_gnn.py
```

**包含图表** (2×2子图):

| 子图位置 | 内容 | 说明 |
|----------|------|------|
| 左上 | Training and Validation Loss | 训练和验证损失曲线，监控收敛 |
| 右上 | Job Selection Accuracy | 作业选择准确率 |
| 左下 | Machine Selection Accuracy | 机器选择准确率 |
| 右下 | Combined Accuracy | 综合准确率（作业+机器的平均） |

**用途**:
- ✅ 监控训练是否收敛
- ✅ 检查过拟合/欠拟合
- ✅ 评估模型学习效果
- ✅ 判断是否需要调整学习率

---

## 🧪 测试输出可视化

### 1. 统一模型评估结果 (unified_model_results.png)

**生成位置**: `IL/visualizations/eval/unified_model_results.png`

**生成代码**: `IL/eval_unified.py` → `visualize_results()`

**触发命令**:
```bash
cd IL
python eval_unified.py --model models/best_model.pt
```

**包含图表** (2×2子图):

| 子图位置 | 内容 | 说明 |
|----------|------|------|
| 左上 | GAP to SOTA | 与SOTA的GAP对比（负值更好） |
| 右上 | Makespan Comparison | 模型 vs SOTA的makespan对比 |
| 左下 | GAP Distribution | GAP分布直方图 |
| 右下 | Statistics | 统计摘要（均值、标准差等） |

**指标说明**:
- **GAP**: `(model_makespan - sota_makespan) / sota_makespan * 100%`
- 绿色柱: 优于SOTA
- 红色柱: 劣于SOTA

**用途**:
- ✅ 评估模型在Brandimarte测试集上的性能
- ✅ 与已知最优解对比
- ✅ 分析GAP分布情况

---

### 2. 多模型对比 (model_comparison.png)

**生成位置**: `IL/visualizations/eval/model_comparison.png`

**生成代码**: `IL/eval_unified.py` → `visualize_comparison()`

**触发命令**:
```bash
cd IL
python eval_unified.py --compare models/bc.pt models/dagger.pt models/ppo.pt \
    --labels "BC" "DAgger" "PPO"
```

**包含图表** (1×2子图):

| 子图位置 | 内容 | 说明 |
|----------|------|------|
| 左 | GAP Comparison | 各模型在每个实例上的GAP对比 |
| 右 | Average GAP Comparison | 各模型的平均GAP对比 |

**用途**:
- ✅ 对比不同训练阶段的模型（BC vs DAgger vs PPO）
- ✅ 对比不同架构的模型
- ✅ 选择最佳模型

---

### 3. 实验A测试结果 (experiment_a_quick_test.png)

**生成位置**: 项目根目录 `experiment_a_quick_test.png`

**生成代码**: `IL/test_experiment_a_quick.py`

**触发命令**:
```bash
cd IL
python test_experiment_a_quick.py
```

**包含内容**:
- 多目标帕累托前沿测试
- 不同偏好权重下的makespan分布
- 多样性指数

**用途**:
- ✅ 验证多目标框架
- ✅ 展示不同偏好的调度效果

---

### 4. 实验B测试结果 (experiment_b_quick_test.png)

**生成位置**: 项目根目录 `experiment_b_quick_test.png`

**生成代码**: `IL/test_experiment_b_quick.py`

**触发命令**:
```bash
cd IL
python test_experiment_b_quick.py
```

**包含内容**:
- Shapley奖励 vs 稀疏奖励对比
- 计算时间对比
- 奖励分布

**用途**:
- ✅ 验证Shapley密集奖励的有效性
- ✅ 评估计算开销

---

## 📊 数据收集可视化

### 1. 数据收集统计 (collection_stats.png)

**生成位置**: `IL/visualizations/data/collection_stats.png`

**生成代码**: `IL/data/collect.py` → `visualize_collection_stats()`

**触发命令**:
```bash
cd IL
python -m data.collect
```

**包含图表** (2×2子图):

| 子图位置 | 内容 | 说明 |
|----------|------|------|
| 左上 | Samples per Source | 每个数据源的样本数量 |
| 右上 | GA Runs per Source | 每个数据源的GA运行次数 |
| 左下 | Average GA Makespan | 每个数据源的平均makespan |
| 右下 | Files Processed | 每个数据源处理的文件数 |

**用途**:
- ✅ 监控数据收集进度
- ✅ 检查各数据源的样本分布
- ✅ 评估GA求解质量

---

## 🔬 消融实验可视化

### 1. PPO收敛曲线对比 (ppo_convergence_comparison.png)

**生成位置**: `ablation_results/ppo_convergence_comparison.png`

**生成代码**: `IL/run_ablations.py` → `visualize_ppo_convergence()`

**触发命令**:
```bash
cd IL
python run_ablations.py --run_all_ablations
```

**包含内容**:
- 4个子图展示不同消融维度的影响
- GNN变体对比（edge_gat vs gcn vs mlp）
- 采样策略对比（submodular vs random vs uncertainty）
- 奖励机制对比（shapley vs td vs sparse）
- 最终性能对比柱状图

**用途**:
- ✅ 量化各组件的贡献
- ✅ 验证设计选择的有效性

---

### 2. DAgger数据效率对比 (dagger_data_efficiency_comparison.png)

**生成位置**: `ablation_results/dagger_data_efficiency_comparison.png`

**生成代码**: `IL/run_ablations.py` → `visualize_dagger_efficiency()`

**包含内容**:
- 数据效率曲线（带标准差阴影）
- 达到目标性能所需样本数对比

**用途**:
- ✅ 评估不同采样策略的数据效率
- ✅ 验证子模优化的有效性

---

## 🎯 超参数调优可视化

### 1. 优化收敛曲线 (convergence.png)

**生成位置**: `hyper_tuning_results/convergence.png`

**生成代码**: `IL/hyper_tuner_analysis.py` → `plot_optimization_history()`

**触发命令**:
```bash
cd IL
python hyper_tuner_analysis.py --results_dir hyper_tuning_results/baseline
```

**包含内容**:
- 优化历史（所有trial的值）
- 累积最优曲线
- Trial持续时间
- 剪枝统计饼图

**用途**:
- ✅ 监控超参数搜索进度
- ✅ 评估收敛情况

---

### 2. 参数重要性 (param_importance.png)

**生成位置**: `hyper_tuning_results/param_importance.png`

**生成代码**: `IL/hyper_tuner_analysis.py` → `plot_param_importance()`

**包含内容**:
- 各参数与目标值的散点图
- 最优值标记

**用途**:
- ✅ 识别最重要的超参数
- ✅ 指导参数调整方向

---

### 3. 参数相关性 (correlation.png)

**生成位置**: `hyper_tuning_results/correlation.png`

**生成代码**: `IL/hyper_tuner_analysis.py` → `plot_correlation()`

**包含内容**:
- 参数间相关性热力图
- 高相关性参数对识别

**用途**:
- ✅ 发现参数间的依赖关系
- ✅ 避免冗余搜索

---

## 📈 GA求解过程可视化

### 1. 甘特图 (gantt_*.png / gantt_svg_*.svg)

**生成位置**: `IL/data/images/gantt/`

**生成代码**: GA求解过程中自动生成

**文件命名**:
- `gantt_{makespan}.png`: 静态甘特图
- `gantt_svg_{makespan}.svg`: 可交互SVG甘特图
- `gantt_op_labels_*.png`: 带操作标签的甘特图

**用途**:
- ✅ 直观展示调度方案
- ✅ 验证GA求解结果
- ✅ 分析机器利用率

---

### 2. 收敛曲线 (iter_image_*.png)

**生成位置**: `IL/data/images/curve/`

**生成代码**: GA求解过程中自动生成

**内容**: GA迭代过程中的makespan收敛曲线

**用途**:
- ✅ 监控GA收敛情况
- ✅ 评估GA参数设置
- ✅ 判断是否需要增加迭代次数

---

## 📋 可视化汇总表

### 训练阶段

| 可视化 | 文件路径 | 生成命令 | 内容 |
|--------|----------|----------|------|
| 训练曲线 | `visualizations/train/training_curves.png` | `python train/train.py` | 损失、准确率 |

### 测试/评估阶段

| 可视化 | 文件路径 | 生成命令 | 内容 |
|--------|----------|----------|------|
| 统一模型结果 | `visualizations/eval/unified_model_results.png` | `python eval_unified.py` | GAP对比、分布 |
| 多模型对比 | `visualizations/eval/model_comparison.png` | `python eval_unified.py --compare` | 模型间对比 |
| 实验A结果 | `experiment_a_quick_test.png` | `python test_experiment_a_quick.py` | 多目标测试 |
| 实验B结果 | `experiment_b_quick_test.png` | `python test_experiment_b_quick.py` | Shapley测试 |

### 数据收集阶段

| 可视化 | 文件路径 | 生成命令 | 内容 |
|--------|----------|----------|------|
| 数据收集统计 | `visualizations/data/collection_stats.png` | `python -m data.collect` | 样本统计 |
| 甘特图 | `data/images/gantt/*.png` | GA自动 | 调度方案 |
| 收敛曲线 | `data/images/curve/*.png` | GA自动 | GA收敛 |

### 消融实验

| 可视化 | 文件路径 | 生成命令 | 内容 |
|--------|----------|----------|------|
| PPO收敛对比 | `ablation_results/ppo_convergence_comparison.png` | `python run_ablations.py` | 消融维度对比 |
| DAgger效率 | `ablation_results/dagger_data_efficiency_comparison.png` | `python run_ablations.py` | 数据效率 |

### 超参数调优

| 可视化 | 文件路径 | 生成命令 | 内容 |
|--------|----------|----------|------|
| 收敛曲线 | `hyper_tuning_results/convergence.png` | `python hyper_tuner_analysis.py` | 优化历史 |
| 参数重要性 | `hyper_tuning_results/param_importance.png` | `python hyper_tuner_analysis.py` | 重要性排序 |
| 参数相关性 | `hyper_tuning_results/correlation.png` | `python hyper_tuner_analysis.py` | 相关性矩阵 |

---

## ⚙️ 可视化配置

在 `config.json` 中可配置可视化选项:

```json
{
  "evaluation": {
    "save_visualization": true,    // 是否保存可视化
    "compare_with_sota": true      // 是否与SOTA对比
  },
  "visualization": {
    "dpi": 150,                    // 图片分辨率
    "format": "png",               // 图片格式
    "style": "seaborn"             // 绘图风格
  }
}
```

---

## ❓ 常见问题

**Q: 可视化文件没有生成？**
- 检查 `matplotlib` 是否安装: `pip install matplotlib seaborn`
- 检查可视化目录是否存在
- 查看控制台是否有错误信息

**Q: 中文字体显示为方块？**
- 需要安装中文字体或修改代码使用英文字体
- 在代码中添加: `plt.rcParams['font.sans-serif'] = ['SimHei']`

**Q: 如何保存更高分辨率的图片？**
- 修改 `dpi` 参数（默认150）
- 例如: `plt.savefig(path, dpi=300)`

**Q: 如何修改图表样式？**
- 修改 `matplotlib` 的 `rcParams`
- 或使用 `seaborn` 的样式: `sns.set_style("whitegrid")`
