#!/bin/bash
# 超参数调优运行示例脚本

echo "=========================================="
echo "超参数演化搜索框架 - 运行示例"
echo "=========================================="

# 创建输出目录
mkdir -p hyper_tuning_results

# 示例1: 基础单进程搜索
echo "[示例1] 基础搜索 (100 trials, TPE采样器)"
python hyper_tuner.py \
    --study_name fjsp_baseline \
    --n_trials 100 \
    --sampler TPE \
    --pruner Median \
    --output_dir hyper_tuning_results/baseline \
    --visualize

# 示例2: 使用CMA-ES采样器
echo "[示例2] CMA-ES采样器 (适合连续参数空间)"
python hyper_tuner.py \
    --study_name fjsp_cmaes \
    --n_trials 100 \
    --sampler CMA-ES \
    --pruner Hyperband \
    --output_dir hyper_tuning_results/cmaes \
    --visualize

# 示例3: 分布式搜索 (4个并行工作进程)
echo "[示例3] 分布式搜索 (4 workers)"
python hyper_tuner.py \
    --study_name fjsp_distributed \
    --n_trials 200 \
    --distributed \
    --storage sqlite:///hyper_tuning_results/optuna.db \
    --n_workers 4 \
    --output_dir hyper_tuning_results/distributed \
    --visualize

# 示例4: 长时间精细搜索
echo "[示例4] 长时间精细搜索 (500 trials)"
python hyper_tuner.py \
    --study_name fjsp_fine_tuning \
    --n_trials 500 \
    --timeout 86400 \
    --sampler TPE \
    --pruner Patient \
    --output_dir hyper_tuning_results/fine_tuning \
    --visualize

# 示例5: 仅生成可视化 (已有study)
echo "[示例5] 生成可视化报告"
python hyper_tuner.py \
    --study_name fjsp_baseline \
    --visualize_only \
    --output_dir hyper_tuning_results/baseline

echo "=========================================="
echo "所有示例运行完成!"
echo "结果保存在: hyper_tuning_results/"
echo "=========================================="

# 打印最优结果
echo ""
echo "查看最优结果:"
for dir in hyper_tuning_results/*/; do
    if [ -f "$dir/best_params.json" ]; then
        echo ""
        echo "Study: $(basename $dir)"
        cat "$dir/best_params.json"
    fi
done
