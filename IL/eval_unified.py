"""
Unified Evaluation Script for FJSP
评估统一模型的性能
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import json
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
import argparse
from datetime import datetime

from config import config
from core.unified_model import load_unified_model, create_unified_model
from core.utils import parse_fjs_file, save_json
from core.environment import FJSPEnv


def evaluate_on_instance(model, filepath: str, device='cpu', num_runs=10) -> Dict:
    """
    在单个实例上评估模型
    
    Args:
        model: 策略模型
        filepath: FJSP实例文件路径
        device: 计算设备
        num_runs: 运行次数
    
    Returns:
        results: 评估结果
    """
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
    
    makespans = []
    
    for run in range(num_runs):
        env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
        state = env.reset()
        
        done = False
        while not done:
            valid_actions = env.get_valid_actions()
            if len(valid_actions) == 0:
                break
            
            # 使用模型选择动作
            state_dict = {'env_state': state, 'parm_mk': parm_mk}
            
            try:
                with torch.no_grad():
                    job_id, op_idx, machine_id = model.select_action(state_dict, deterministic=True)
                
                # 找到匹配的动作
                action = None
                for a in valid_actions:
                    if a[0] == job_id and a[2] == machine_id:
                        action = a
                        break
                
                if action is None:
                    action = valid_actions[0]
                    
            except Exception as e:
                # 模型出错，使用第一个合法动作
                action = valid_actions[0]
            
            state, _, done, info = env.step(action)
        
        makespans.append(info['makespan'])
    
    return {
        'best': min(makespans),
        'mean': np.mean(makespans),
        'std': np.std(makespans),
        'all_runs': makespans
    }


def evaluate_on_benchmark(model, test_dir: str = None, 
                         num_runs=10, device='cpu') -> Dict:
    """
    在Brandimarte基准上评估
    
    Args:
        model: 策略模型
        test_dir: 测试目录（默认为config.TEST_DATA_DIR）
        num_runs: 每个实例运行次数
        device: 计算设备
    
    Returns:
        results: 所有实例的评估结果
    """
    if test_dir is None:
        test_dir = config.TEST_DATA_DIR
    
    print("="*70)
    print("Unified Model Evaluation on Brandimarte Benchmark")
    print("="*70)
    
    results = {}
    total_gap = 0
    
    print(f"\nTesting on {len(config.TEST_DATASETS)} instances ({num_runs} runs each):")
    print("-"*70)
    print(f"{'Instance':<10} {'Best':<8} {'Mean':<8} {'Std':<8} {'SOTA':<8} {'GAP%':<8}")
    print("-"*70)
    
    for filename in config.TEST_DATASETS:
        filepath = os.path.join(test_dir, filename)
        instance = filename.replace('.fjs', '')
        
        if not os.path.exists(filepath):
            print(f"{instance:<10} FILE NOT FOUND")
            continue
        
        try:
            result = evaluate_on_instance(model, filepath, device, num_runs)
            sota = config.SOTA[instance]
            gap = ((result['best'] - sota) / sota) * 100
            
            results[instance] = {
                'best': int(result['best']),
                'mean': float(result['mean']),
                'std': float(result['std']),
                'sota': sota,
                'gap': float(gap)
            }
            
            total_gap += gap
            
            print(f"{instance:<10} {result['best']:<8.0f} {result['mean']:<8.1f} "
                  f"{result['std']:<8.1f} {sota:<8} {gap:<8.1f}")
            
        except Exception as e:
            print(f"{instance:<10} ERROR: {e}")
    
    avg_gap = total_gap / len(config.TEST_DATASETS)
    results['summary'] = {'average_gap': float(avg_gap)}
    
    print("-"*70)
    print(f"Average GAP: {avg_gap:.2f}%")
    
    return results


def visualize_results(results: Dict, save_dir: str = None):
    """
    可视化评估结果
    
    Args:
        results: 评估结果字典
        save_dir: 保存目录
    """
    if save_dir is None:
        save_dir = config.VIZ_TEST_DIR
    
    os.makedirs(save_dir, exist_ok=True)
    
    instances = [k for k in results.keys() if k != 'summary']
    gaps = [results[i]['gap'] for i in instances]
    best_vals = [results[i]['best'] for i in instances]
    sota_vals = [results[i]['sota'] for i in instances]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. GAP对比
    colors = ['green' if g < 0 else 'red' for g in gaps]
    axes[0, 0].bar(instances, gaps, color=colors, alpha=0.7)
    axes[0, 0].axhline(y=0, color='black', linestyle='--', linewidth=1)
    axes[0, 0].set_ylabel('GAP %')
    axes[0, 0].set_title('GAP to SOTA (Unified Model)')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # 2. Makespan对比
    x = np.arange(len(instances))
    width = 0.35
    axes[0, 1].bar(x - width/2, best_vals, width, label='Unified Model', color='steelblue')
    axes[0, 1].bar(x + width/2, sota_vals, width, label='SOTA', color='coral')
    axes[0, 1].set_ylabel('Makespan')
    axes[0, 1].set_title('Makespan Comparison')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(instances, rotation=45)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # 3. 散点图
    axes[1, 0].scatter(sota_vals, best_vals, s=100, alpha=0.6, color='purple')
    min_val = min(min(sota_vals), min(best_vals))
    max_val = max(max(sota_vals), max(best_vals))
    axes[1, 0].plot([min_val, max_val], [min_val, max_val], 'k--', label='y=x')
    axes[1, 0].set_xlabel('SOTA Makespan')
    axes[1, 0].set_ylabel('Unified Model Makespan')
    axes[1, 0].set_title('Model vs SOTA Scatter Plot')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 统计信息
    better_than_sota = sum(1 for g in gaps if g < 0)
    worse_than_sota = sum(1 for g in gaps if g > 0)
    
    stats_text = f"""
    Unified Model Evaluation Results
    =================================
    Total Instances: {len(instances)}
    Average GAP: {results['summary']['average_gap']:.2f}%
    
    Better than SOTA: {better_than_sota}
    Worse than SOTA: {worse_than_sota}
    
    Best GAP: {min(gaps):.2f}%
    Worst GAP: {max(gaps):.2f}%
    """
    axes[1, 1].text(0.1, 0.5, stats_text, fontsize=12, family='monospace',
                   verticalalignment='center')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'unified_model_results.png')
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"\nVisualization saved to: {save_path}")


def compare_models(model_paths: List[str], labels: List[str], 
                   device='cpu', num_runs=5) -> Dict:
    """
    比较多个模型的性能
    
    Args:
        model_paths: 模型路径列表
        labels: 模型标签列表
        device: 计算设备
        num_runs: 每个实例运行次数
    
    Returns:
        comparison: 比较结果
    """
    print("="*70)
    print("Model Comparison")
    print("="*70)
    
    all_results = {}
    
    for path, label in zip(model_paths, labels):
        print(f"\nEvaluating {label}...")
        
        if not os.path.exists(path):
            print(f"  Model not found: {path}")
            continue
        
        try:
            model, _ = load_unified_model(path, device=device)
            results = evaluate_on_benchmark(model, num_runs=num_runs, device=device)
            all_results[label] = results
        except Exception as e:
            print(f"  Error loading/evaluating model: {e}")
    
    # 可视化比较
    if len(all_results) > 1:
        visualize_comparison(all_results)
    
    return all_results


def visualize_comparison(all_results: Dict):
    """可视化模型比较"""
    instances = [k for k in list(all_results.values())[0].keys() if k != 'summary']
    models = list(all_results.keys())
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # GAP对比
    x = np.arange(len(instances))
    width = 0.8 / len(models)
    
    for i, (model, results) in enumerate(all_results.items()):
        gaps = [results[inst]['gap'] for inst in instances]
        axes[0].bar(x + i * width, gaps, width, label=model, alpha=0.8)
    
    axes[0].axhline(y=0, color='black', linestyle='--', linewidth=1)
    axes[0].set_ylabel('GAP %')
    axes[0].set_title('GAP Comparison')
    axes[0].set_xticks(x + width * (len(models) - 1) / 2)
    axes[0].set_xticklabels(instances, rotation=45)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # 平均GAP对比
    avg_gaps = [results['summary']['average_gap'] for results in all_results.values()]
    axes[1].bar(models, avg_gaps, color='steelblue', alpha=0.7)
    axes[1].axhline(y=0, color='black', linestyle='--', linewidth=1)
    axes[1].set_ylabel('Average GAP %')
    axes[1].set_title('Average GAP Comparison')
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    save_path = os.path.join(config.VIZ_TEST_DIR, 'model_comparison.png')
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"\nComparison visualization saved to: {save_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Unified Model Evaluation')
    parser.add_argument('--model', default=None,
                       help='Path to model checkpoint')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use')
    parser.add_argument('--runs', type=int, default=10,
                       help='Number of runs per instance')
    parser.add_argument('--compare', nargs='+', default=None,
                       help='Paths to models for comparison')
    parser.add_argument('--labels', nargs='+', default=None,
                       help='Labels for comparison models')
    
    args = parser.parse_args()
    
    # 模型比较
    if args.compare:
        labels = args.labels or [f"Model_{i+1}" for i in range(len(args.compare))]
        results = compare_models(args.compare, labels, args.device, args.runs)
        
        # 保存比较结果
        save_path = os.path.join(config.TEST_RESULTS_DIR, 'model_comparison.json')
        save_json(results, save_path)
        return
    
    # 单个模型评估
    if args.model is None:
        # 使用默认模型
        default_model = os.path.join(config.MODEL_SAVE_DIR, 'unified_final.pt')
        if os.path.exists(default_model):
            args.model = default_model
        else:
            print("No model specified and no default model found.")
            print(f"Please provide a model path with --model")
            return
    
    print(f"Loading model from: {args.model}")
    
    try:
        model, checkpoint = load_unified_model(args.model, device=args.device)
        print(f"Model loaded successfully!")
        
        if 'metrics' in checkpoint:
            print(f"Checkpoint metrics: {checkpoint['metrics']}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # 评估
    results = evaluate_on_benchmark(model, num_runs=args.runs, device=args.device)
    
    # 保存结果
    results_path = os.path.join(config.TEST_RESULTS_DIR, 'unified_evaluation.json')
    save_json(results, results_path)
    
    # 可视化
    visualize_results(results)
    
    print("\n" + "="*70)
    print("Evaluation completed!")
    print(f"Results saved to: {results_path}")
    print("="*70)


if __name__ == '__main__':
    main()
