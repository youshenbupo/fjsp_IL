# FJSP IL 可视化结果说明

本文档详细说明训练和评估过程中生成的所有可视化结果。

## 目录结构

```
visualizations/
├── data/                    # 数据收集可视化
│   └── collection_stats.png # 数据收集统计
├── train/                   # 训练过程可视化
│   └── training_curves.png  # 训练曲线
└── eval/                    # 评估结果可视化
    ├── test_results.png           # 测试结果（旧版）
    ├── unified_model_results.png  # 统一模型结果
    └── model_comparison.png       # 多模型对比
```

---

## 1. 数据收集可视化 (data/)

### collection_stats.png

**生成位置**: `visualizations/data/collection_stats.png`

**生成代码**: `data/collect.py` → `visualize_collection_stats()`

**包含图表**:

| 子图 | 内容 | 说明 |
|------|------|------|
| 左上 | Samples per Source | 每个数据源的样本数量 |
| 右上 | GA Runs per Source | 每个数据源的GA运行次数 |
| 左下 | Average GA Makespan | 每个数据源的平均makespan |
| 右下 | Files Processed | 每个数据源处理的文件数 |

**用途**: 
- 监控数据收集进度
- 检查各数据源的样本分布
- 评估GA求解质量

---

## 2. 训练过程可视化 (train/)

### training_curves.png (旧版基础训练)

**生成位置**: `visualizations/train/training_curves.png`

**生成代码**: `train/train.py` → `visualize_training()`

**包含图表**:

| 子图 | 内容 | 说明 |
|------|------|------|
| 左上 | Training and Validation Loss | 训练和验证损失曲线 |
| 右上 | Job Selection Accuracy | 作业选择准确率 |
| 左下 | Machine Selection Accuracy | 机器选择准确率 |
| 右下 | Combined Accuracy | 综合准确率（作业+机器的平均） |

**用途**:
- 监控训练是否收敛
- 检查过拟合/欠拟合
- 评估模型学习效果

### training_curves_gnn.png (GNN训练)

**生成位置**: `visualizations/train/training_curves_gnn.png`

**生成代码**: `train/train_gnn.py` → `visualize_training()`

**内容**: 与`training_curves.png`相同，但用于GNN模型训练

---

## 3. 评估结果可视化 (eval/)

### test_results.png (旧版测试)

**生成位置**: `visualizations/eval/test_results.png`

**生成代码**: `eval/test.py` → `visualize_test_results()`

**包含图表**:

| 子图 | 内容 | 说明 |
|------|------|------|
| 左上 | GAP to SOTA | 与SOTA的GAP对比（负值更好） |
| 右上 | Makespan Comparison | 模型 vs SOTA的makespan对比 |
| 左下 | NN vs SOTA Scatter Plot | 散点图对比 |
| 右下 | Test Results Summary | 统计摘要文本 |

**指标说明**:
- **GAP**: `(model_makespan - sota_makespan) / sota_makespan * 100%`
- 绿色柱: 优于SOTA
- 红色柱: 劣于SOTA

### unified_model_results.png (统一模型评估)

**生成位置**: `visualizations/eval/unified_model_results.png`

**生成代码**: `eval_unified.py` → `visualize_results()`

**包含图表**:

| 子图 | 内容 | 说明 |
|------|------|------|
| 左上 | GAP to SOTA | 与SOTA的GAP对比 |
| 右上 | Makespan Comparison | 模型 vs SOTA的makespan对比 |
| 左下 | GAP Distribution | GAP分布直方图 |
| 右下 | Statistics | 统计摘要 |

**特点**:
- 支持多运行结果的统计（均值、标准差）
- 更详细的分布信息

### model_comparison.png (多模型对比)

**生成位置**: `visualizations/eval/model_comparison.png`

**生成代码**: `eval_unified.py` → `visualize_comparison()`

**使用场景**: 同时评估多个模型时使用

**包含图表**:

| 子图 | 内容 | 说明 |
|------|------|------|
| 左 | GAP Comparison | 各模型在每个实例上的GAP对比 |
| 右 | Average GAP Comparison | 各模型的平均GAP对比 |

**用途**:
- 对比不同训练阶段的模型
- 对比不同架构的模型
- 选择最佳模型

---

## 4. 甘特图 (data/images/gantt/)

**生成位置**: `data/images/gantt/gantt_*.png` 和 `data/images/gantt/gantt_svg_*.svg`

**生成代码**: GA求解过程中自动生成

**文件命名**:
- `gantt_{makespan}.png`: 静态甘特图
- `gantt_svg_{makespan}.svg`: 可交互SVG甘特图
- `gantt_op_labels_*.png`: 带操作标签的甘特图

**用途**:
- 直观展示调度方案
- 验证GA求解结果
- 分析机器利用率

---

## 5. 收敛曲线 (data/images/curve/)

**生成位置**: `data/images/curve/iter_image_*.png`

**生成代码**: GA求解过程中自动生成

**内容**: GA迭代过程中的makespan收敛曲线

**用途**:
- 监控GA收敛情况
- 评估GA参数设置
- 判断是否需要增加迭代次数

---

## 如何生成可视化

### 数据收集可视化
```bash
cd IL
python -m data.collect
# 自动生成 visualizations/data/collection_stats.png
```

### 训练可视化
```bash
cd IL
python train/train.py
# 自动生成 visualizations/train/training_curves.png

python train/train_gnn.py
# 自动生成 visualizations/train/training_curves_gnn.png
```

### 评估可视化
```bash
cd IL
python eval_unified.py --model models/best_model.pt
# 自动生成 visualizations/eval/unified_model_results.png

# 多模型对比
python eval_unified.py --compare models/model1.pt models/model2.pt --labels "Model1" "Model2"
# 自动生成 visualizations/eval/model_comparison.png
```

---

## 可视化配置

在 `config.json` 中可配置可视化选项:

```json
{
  "evaluation": {
    "save_visualization": true,    // 是否保存可视化
    "compare_with_sota": true      // 是否与SOTA对比
  }
}
```

---

## 常见问题

**Q: 可视化文件没有生成？**
- 检查 `matplotlib` 是否安装: `pip install matplotlib`
- 检查可视化目录是否存在
- 查看控制台是否有错误信息

**Q: 中文字体显示为方块？**
- 需要安装中文字体或修改代码使用英文字体
- 在代码中添加: `plt.rcParams['font.sans-serif'] = ['SimHei']`

**Q: 如何保存更高分辨率的图片？**
- 修改 `dpi` 参数（默认150）
- 例如: `plt.savefig(path, dpi=300)`
