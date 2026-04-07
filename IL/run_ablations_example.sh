#!/bin/bash
# 消融实验运行示例脚本

echo "=========================================="
echo "硬核消融实验全自动流水线"
echo "=========================================="

# 1. 运行完整模型（所有模块启用）
echo "[1/5] 运行完整模型..."
python run_ablations.py \
    --ablation_gnn edge_gat \
    --ablation_sampling submodular \
    --ablation_reward shapley \
    --experiment_name "full_model" \
    --n_iterations 50 \
    --seed 42

# 2. GNN消融实验
echo "[2/5] 运行GNN消融实验..."
# 2.1 普通GCN
python run_ablations.py \
    --ablation_gnn gcn \
    --ablation_sampling submodular \
    --ablation_reward shapley \
    --experiment_name "ablation_gcn" \
    --n_iterations 50

# 2.2 纯MLP
python run_ablations.py \
    --ablation_gnn mlp \
    --ablation_sampling submodular \
    --ablation_reward shapley \
    --experiment_name "ablation_mlp" \
    --n_iterations 50

# 3. 数据采样消融实验
echo "[3/5] 运行数据采样消融实验..."
# 3.1 随机采样
python run_ablations.py \
    --ablation_gnn edge_gat \
    --ablation_sampling random \
    --ablation_reward shapley \
    --experiment_name "ablation_random" \
    --n_iterations 50

# 3.2 纯不确定性采样
python run_ablations.py \
    --ablation_gnn edge_gat \
    --ablation_sampling uncertainty \
    --ablation_reward shapley \
    --experiment_name "ablation_uncertainty" \
    --n_iterations 50

# 4. 奖励机制消融实验
echo "[4/5] 运行奖励机制消融实验..."
# 4.1 单步TD奖励
python run_ablations.py \
    --ablation_gnn edge_gat \
    --ablation_sampling submodular \
    --ablation_reward td \
    --experiment_name "ablation_td" \
    --n_iterations 50

# 4.2 稀疏奖励
python run_ablations.py \
    --ablation_gnn edge_gat \
    --ablation_sampling submodular \
    --ablation_reward sparse \
    --experiment_name "ablation_sparse" \
    --n_iterations 50

# 5. 生成完整报告
echo "[5/5] 生成消融实验报告..."
python run_ablations.py --generate_report --output_dir ablation_results

echo "=========================================="
echo "消融实验全部完成!"
echo "结果保存在: ablation_results/"
echo "=========================================="
