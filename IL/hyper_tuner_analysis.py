"""
超参数调优结果分析工具

提供以下功能:
1. 参数重要性分析
2. 收敛曲线绘制
3. 参数相关性分析
4. 最优参数推荐
"""

import os
import sys
import json
import argparse
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 设置样式
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def load_results(results_dir: str) -> Tuple[pd.DataFrame, Dict]:
    """加载调优结果"""
    trials_path = os.path.join(results_dir, 'trials.csv')
    best_params_path = os.path.join(results_dir, 'best_params.json')
    
    if not os.path.exists(trials_path):
        raise FileNotFoundError(f"未找到结果文件: {trials_path}")
    
    # 加载trials数据
    df = pd.read_csv(trials_path)
    
    # 加载最优参数
    with open(best_params_path, 'r') as f:
        best_params = json.load(f)
    
    return df, best_params


def plot_convergence(df: pd.DataFrame, output_path: str):
    """绘制收敛曲线"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Hyperparameter Tuning Convergence Analysis', fontsize=14)
    
    # 1. 优化历史
    ax = axes[0, 0]
    ax.plot(df['number'], df['value'], 'b-', alpha=0.3, label='Trial Value')
    
    # 计算累积最优
    if 'value' in df.columns:
        cumulative_best = df['value'].cummax() if df['value'].mean() > 0 else df['value'].cummin()
        ax.plot(df['number'], cumulative_best, 'r-', linewidth=2, label='Cumulative Best')
    
    ax.set_xlabel('Trial Number')
    ax.set_ylabel('Objective Value')
    ax.set_title('Optimization History')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. 值的分布
    ax = axes[0, 1]
    ax.hist(df['value'], bins=30, alpha=0.7, edgecolor='black')
    ax.axvline(df['value'].mean(), color='r', linestyle='--', label=f'Mean: {df["value"].mean():.2f}')
    ax.axvline(df['value'].median(), color='g', linestyle='--', label=f'Median: {df["value"].median():.2f}')
    ax.set_xlabel('Objective Value')
    ax.set_ylabel('Frequency')
    ax.set_title('Value Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. 迭代时间
    ax = axes[1, 0]
    if 'datetime_start' in df.columns and 'datetime_complete' in df.columns:
        df['datetime_start'] = pd.to_datetime(df['datetime_start'])
        df['datetime_complete'] = pd.to_datetime(df['datetime_complete'])
        df['duration'] = (df['datetime_complete'] - df['datetime_start']).dt.total_seconds()
        
        ax.plot(df['number'], df['duration'], 'g-', alpha=0.5)
        ax.set_xlabel('Trial Number')
        ax.set_ylabel('Duration (seconds)')
        ax.set_title('Trial Duration Over Time')
        ax.grid(True, alpha=0.3)
    
    # 4. 剪枝统计
    ax = axes[1, 1]
    state_counts = df['state'].value_counts()
    colors = ['green', 'red', 'gray']
    ax.pie(state_counts.values, labels=state_counts.index, autopct='%1.1f%%', 
           colors=colors[:len(state_counts)])
    ax.set_title('Trial State Distribution')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"收敛曲线已保存: {output_path}")


def plot_param_importance(df: pd.DataFrame, best_params: Dict, output_path: str):
    """绘制参数重要性分析"""
    # 提取参数列
    param_cols = [col for col in df.columns if col.startswith('params_')]
    
    if len(param_cols) == 0:
        print("未找到参数列，跳过参数重要性分析")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Parameter Importance Analysis', fontsize=14)
    axes = axes.flatten()
    
    for idx, col in enumerate(param_cols[:6]):  # 最多显示6个参数
        ax = axes[idx]
        param_name = col.replace('params_', '')
        
        # 绘制散点图
        ax.scatter(df[col], df['value'], alpha=0.5)
        
        # 标记最优值
        if param_name in best_params:
            best_val = best_params[param_name]
            best_obj = df[df[col] == best_val]['value'].values
            if len(best_obj) > 0:
                ax.scatter(best_val, best_obj[0], color='red', s=100, 
                          marker='*', label='Best', zorder=5)
        
        ax.set_xlabel(param_name)
        ax.set_ylabel('Objective Value')
        ax.set_title(f'{param_name}')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"参数重要性图已保存: {output_path}")


def analyze_correlation(df: pd.DataFrame, output_path: str):
    """分析参数相关性"""
    # 提取参数列
    param_cols = [col for col in df.columns if col.startswith('params_')]
    
    if len(param_cols) < 2:
        print("参数太少，跳过相关性分析")
        return
    
    # 重命名列
    rename_dict = {col: col.replace('params_', '') for col in param_cols}
    df_params = df[param_cols + ['value']].rename(columns=rename_dict)
    
    # 计算相关性矩阵
    corr_matrix = df_params.corr()
    
    # 绘制热力图
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=0.5)
    plt.title('Parameter Correlation Matrix')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"相关性热力图已保存: {output_path}")
    
    # 打印高相关性参数对
    print("\n高相关性参数对 (|r| > 0.5):")
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > 0.5:
                print(f"  {corr_matrix.columns[i]} - {corr_matrix.columns[j]}: {corr_val:.3f}")


def generate_report(results_dir: str, output_dir: str):
    """生成完整分析报告"""
    print("="*60)
    print("超参数调优结果分析")
    print("="*60)
    
    # 加载结果
    df, best_params = load_results(results_dir)
    
    print(f"\n加载了 {len(df)} 个trials")
    print(f"最优参数:")
    for key, value in best_params.items():
        print(f"  {key}: {value}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成图表
    plot_convergence(df, os.path.join(output_dir, 'convergence.png'))
    plot_param_importance(df, best_params, os.path.join(output_dir, 'param_importance.png'))
    analyze_correlation(df, os.path.join(output_dir, 'correlation.png'))
    
    # 生成统计报告
    report = {
        'n_trials': len(df),
        'n_complete': len(df[df['state'] == 'COMPLETE']),
        'n_pruned': len(df[df['state'] == 'PRUNED']),
        'best_value': df['value'].max() if df['value'].mean() > 0 else df['value'].min(),
        'mean_value': df['value'].mean(),
        'std_value': df['value'].std(),
        'best_params': best_params
    }
    
    # 保存报告
    with open(os.path.join(output_dir, 'analysis_report.json'), 'w') as f:
        json.dump(report, f, indent=2)
    
    print("\n" + "="*60)
    print("分析完成!")
    print(f"报告保存在: {output_dir}/")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='超参数调优结果分析')
    parser.add_argument('--results_dir', type=str, required=True,
                       help='结果目录路径')
    parser.add_argument('--output_dir', type=str, default='hyper_tuning_analysis',
                       help='输出目录')
    
    args = parser.parse_args()
    
    generate_report(args.results_dir, args.output_dir)


if __name__ == '__main__':
    main()
