# FJSP-IL 项目运行完整指南

**本文档**: 从零开始运行整个项目的步骤指南  
**适用版本**: v3.1 (2026-04-02)  
**预计时间**: 4-8小时（取决于硬件）

---

## 🚀 第一步：环境检查与准备（5分钟）

### 1.1 激活conda环境

```bash
conda activate rijia_gpu
```

### 1.2 验证环境

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.version.cuda}'); print(f'GPU: {torch.cuda.get_device_name(0)}')"
```

**预期输出**:
```
PyTorch: 2.9.1+cu128
CUDA: 12.8
GPU: NVIDIA RTX 4090
```

### 1.3 检查项目结构

```bash
cd D:\yolo\fjsp_jyh
ls
```

**应该看到**:
- README.md
- IL/
- FJSP/
- GA/
- docs/
- run_pipeline.py

---

## 📊 第二步：数据收集（1-2小时）

### 2.1 收集GA专家数据

**这是第一步，也是最重要的一步！**

```bash
cd IL
data\collect.py
```

**或者**:
```bash
cd IL/data
python collect.py
```

### 2.2 预期输出

```
Processing Barnes files...
  Processing vdata0.fjs: GA makespan = 1234.0
  Processing vdata1.fjs: GA makespan = 567.0
  ...
Processing Dauzere files...
...
Data collection complete!
Total samples: 50000
Saved to: D:\yolo\fjsp_jyh\IL\data\collected\expert_data.pkl
```

### 2.3 验证数据收集

```bash
python -c "import pickle; data = pickle.load(open('data/collected/expert_data.pkl', 'rb')); print(f'Total samples: {len(data)}')"
```

### 2.4 查看可视化

数据收集完成后，会自动生成:
- `IL/visualizations/data/collection_stats.png`

---

## 🏋️ 第三步：行为克隆（BC）预训练（30分钟-1小时）

### 3.1 运行BC训练

```bash
cd IL
python train_unified.py --stages bc --device cuda
```

### 3.2 预期输出

```
Loading expert data: 50000 samples
Initializing model...
Epoch 1/50: Loss = 2.345, Job Acc = 45.2%, Machine Acc = 38.7%
Epoch 2/50: Loss = 1.876, Job Acc = 52.1%, Machine Acc = 45.3%
...
Epoch 50/50: Loss = 0.123, Job Acc = 95.8%, Machine Acc = 92.4%
Model saved to: models/best_bc.pt
```

### 3.3 查看训练可视化

训练完成后，查看:
- `IL/visualizations/train/training_curves.png`

### 3.4 验证模型

```bash
python -c "import torch; model = torch.load('models/best_bc.pt'); print(f'Model loaded: {type(model)}')"
```

---

## 🔄 第四步：DAgger迭代训练（1-2小时）

### 4.1 运行DAgger

```bash
cd IL
python train_unified.py --stages dagger --device cuda --bc_model models/best_bc.pt
```

### 4.2 预期输出

```
Loading BC model: models/best_bc.pt
DAgger Iteration 1/5 (beta=0.7)
  Collecting trajectories...
  Querying expert...
  Aggregating data: 15000 new samples
  Retraining...
  Validation accuracy: 94.2%
DAgger Iteration 2/5 (beta=0.5)
...
Model saved to: models/dagger_iter_5.pt
```

---

## 🎯 第五步：PPO微调（1-2小时）

### 5.1 运行PPO微调

```bash
cd IL
python train_unified.py --stages ppo --device cuda --dagger_model models/dagger_iter_5.pt
```

### 5.2 预期输出

```
Loading DAgger model: models/dagger_iter_5.pt
PPO Training: 20 iterations
Iteration 1: Avg Reward = -45.2, Makespan = 567.3
Iteration 2: Avg Reward = -42.1, Makespan = 542.8
...
Iteration 20: Avg Reward = -35.6, Makespan = 498.2
Model saved to: models/unified_final.pt
```

---

## 🧪 第六步：Brandimarte测试集评估（10分钟）

### 6.1 运行评估

```bash
cd IL
python eval_unified.py --model models/unified_final.pt --device cuda
```

### 6.2 预期输出

```
Loading model: models/unified_final.pt
Evaluating on Brandimarte test set...

mk01: Makespan = 41, SOTA = 40, GAP = 2.5%
mk02: Makespan = 28, SOTA = 27, GAP = 3.7%
mk03: Makespan = 212, SOTA = 204, GAP = 3.9%
...

Average GAP: 8.5%
Better than SOTA: 2/10
Inference time: 0.22s (avg)
```

### 6.3 查看评估可视化

- `IL/visualizations/eval/unified_model_results.png`

---

## 🔬 第七步：消融实验（可选，2-4小时）

### 7.1 运行消融实验

```bash
cd IL
python run_ablations.py --run_all_ablations --n_iterations 50
```

### 7.2 预期输出

```
Running ablation study: 27 configurations
Configuration: edge_gat_submodular_shapley
  Training...
  Final reward: -35.2
...
All experiments complete!
Results saved to: ablation_results/
```

### 7.3 查看消融可视化

- `ablation_results/ppo_convergence_comparison.png`
- `ablation_results/dagger_data_efficiency_comparison.png`

---

## 🎯 第八步：超参数调优（可选，4-8小时）

### 8.1 运行超参数搜索

```bash
cd IL
python hyper_tuner.py --n_trials 100 --device cuda
```

### 8.2 分析结果

```bash
python hyper_tuner_analysis.py --results_dir hyper_tuning_results/baseline
```

### 8.3 查看可视化

- `hyper_tuning_results/convergence.png`
- `hyper_tuning_results/param_importance.png`
- `hyper_tuning_results/correlation.png`

---

## 📋 快速命令汇总

```bash
# 完整流程（推荐）
cd IL
python run_pipeline.py --stage all --device cuda

# 分阶段运行
python train_unified.py --stages bc                    # 仅BC
python train_unified.py --stages bc dagger             # BC + DAgger
python train_unified.py --stages bc dagger ppo         # 完整训练

# 评估
python eval_unified.py --model models/unified_final.pt

# 消融实验
python run_ablations.py --run_all_ablations

# 超参数调优
python hyper_tuner.py --n_trials 100
```

---

## ⚠️ 常见问题

### Q1: 数据收集很慢？
**A**: GA求解需要时间，可以:
- 减少GA迭代次数（修改collect.py中的参数）
- 使用快速模式（如果可用）
- 先收集少量数据测试流程

### Q2: 显存不足？
**A**: 
- 减小batch size
- 减小GNN隐藏维度
- 使用CPU训练（慢但省显存）

### Q3: 训练准确率很低？
**A**: 
- 检查专家数据质量
- 增加训练epoch
- 调整学习率

### Q4: 导入错误？
**A**: 
- 确保在正确目录运行（IL/）
- 检查conda环境是否激活
- 查看FINAL_BUGFIX_LOG.md

---

## 📊 预期结果

### 训练完成后您应该得到：

**模型文件**:
- `IL/models/best_bc.pt` - BC预训练模型
- `IL/models/dagger_iter_*.pt` - DAgger迭代模型
- `IL/models/unified_final.pt` - 最终模型

**可视化文件**:
- `IL/visualizations/train/training_curves.png`
- `IL/visualizations/eval/unified_model_results.png`
- `IL/visualizations/data/collection_stats.png`

**测试结果**:
- Brandimarte测试集平均GAP: ~8-15%
- 推理速度: ~0.2秒/实例
- 优于传统启发式，接近GA质量

---

## 🎉 成功标志

当您在Brandimarte测试集上获得以下结果时，说明运行成功：

```
Average GAP to SOTA: < 20%
Inference time: < 1s per instance
All visualizations generated successfully
```

---

**下一步**: 根据评估结果，可以调整超参数重新训练，或进行消融实验分析各组件贡献。
