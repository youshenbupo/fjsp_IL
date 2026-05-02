"""
Unified Evaluation Script for FJSP
评估统一模型的性能
"""
import os
import sys
from pathlib import Path
SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, SCRIPT_DIR.as_posix())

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


def evaluate_on_instance(model, filepath: str, device='cpu', num_runs=10, 
                         save_schedule=False, save_dir=None) -> Dict:
    """
    在单个实例上评估模型
    
    Args:
        model: 策略模型
        filepath: FJSP实例文件路径
        device: 计算设备
        num_runs: 运行次数
        save_schedule: 是否保存最优调度的JSON和甘特图
        save_dir: 保存目录
    
    Returns:
        results: 评估结果
    """
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
    
    makespans = []
    best_schedule = None
    best_makespan = float('inf')
    total_fallback_actions = 0
    total_deadlock_advances = 0
    
    for run in range(num_runs):
        env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
        state = env.reset()
        
        # 记录调度序列
        schedule_log = []
        
        done = False
        fallback_actions_this_run = 0
        
        while not done:
            valid_actions = env.get_valid_actions()
            if len(valid_actions) == 0:
                # 与训练过程一致：若仍有未调度工序，先推进到下一就绪时刻再继续
                if env.scheduled_count < env.total_operations:
                    future_times = [t for t in env.job_ready_time if t > env.current_time]
                    if future_times:
                        env.current_time = min(future_times)
                        env._update_eligible_operations()
                        state = env.get_state()
                        total_deadlock_advances += 1
                        continue
                    print(f"  Warning: Deadlock at step {env.scheduled_count}/{env.total_operations}")
                break
            
            # 使用模型选择动作
            state_dict = {'env_state': state, 'parm_mk': parm_mk}
            
            try:
                with torch.no_grad():
                    job_id, op_idx, machine_id = model.select_action(state_dict, deterministic=True)
                
                # 找到匹配的动作（必须同时匹配job_id, op_idx, machine_id）
                action = None
                for a in valid_actions:
                    if a[0] == job_id and a[1] == op_idx and a[2] == machine_id:
                        action = a
                        break
                
                if action is None:
                    # Fallback: 先尝试匹配job_id和op_idx（机器可能不同）
                    for a in valid_actions:
                        if a[0] == job_id and a[1] == op_idx:
                            action = a
                            break
                
                if action is None:
                    # 最终fallback: 使用第一个合法动作
                    action = valid_actions[0]
                    fallback_actions_this_run += 1
                    
            except Exception as e:
                # 模型出错，使用第一个合法动作
                action = valid_actions[0]
                fallback_actions_this_run += 1
            
            # 记录调度动作（action现在是4元组: job_id, op_idx, machine_id, proc_time）
            schedule_log.append({
                'job_id': action[0],
                'op_idx': action[1],
                'machine_id': action[2],
                'proc_time': float(action[3]) if len(action) > 3 else 0.0
            })
            
            # env.step只接受3元组
            state, _, done, info = env.step(action[:3])
        
        makespan = info.get('makespan', env.current_makespan)
        makespans.append(makespan)
        total_fallback_actions += fallback_actions_this_run
        
        # 保存最优调度
        if makespan < best_makespan:
            best_makespan = makespan
            best_schedule = {
                'instance': os.path.basename(filepath),
                'makespan': makespan,
                'job_num': env.job_num,
                'machine_num': env.machine_num,
                'total_operations': env.total_operations,
                'schedule': schedule_log,
                'job_sequence': env.job_sequence,
                'machine_selection': env.machine_selection,
                'processing_times': env.processing_times,
                'job_completion_times': env.job_completion_times,
                'machine_available_time': env.machine_available_time,
                'job_ready_time': env.job_ready_time
            }
    
    result = {
        'best': min(makespans),
        'mean': np.mean(makespans),
        'std': np.std(makespans),
        'all_runs': makespans,
        'fallback_actions': int(total_fallback_actions),
        'deadlock_advances': int(total_deadlock_advances),
    }
    if total_fallback_actions > 0 or total_deadlock_advances > 0:
        print(
            f"  Debug: fallback_actions={total_fallback_actions}, "
            f"deadlock_advances={total_deadlock_advances}"
        )
    
    # 保存最优调度的JSON和甘特图
    if save_schedule and best_schedule and save_dir:
        instance_name = os.path.basename(filepath).replace('.fjs', '')
        _save_schedule_json(best_schedule, save_dir, instance_name)
        _save_gantt_chart(best_schedule, save_dir, instance_name)
    
    return result


def _save_schedule_json(schedule: Dict, save_dir: str, instance_name: str):
    """保存调度结果为JSON文件"""
    os.makedirs(save_dir, exist_ok=True)
    json_path = f"{save_dir}/{instance_name}_schedule.json"
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(schedule, f, indent=2, ensure_ascii=False)
    
    print(f"  Schedule JSON saved to: {json_path}")


def _save_gantt_chart(schedule: Dict, save_dir: str, instance_name: str):
    """保存甘特图"""
    os.makedirs(save_dir, exist_ok=True)
    
    job_num = schedule['job_num']
    machine_num = schedule['machine_num']
    
    # 重新计算每个操作的开始和结束时间
    # 需要从调度序列重建时间线
    machine_times = [0.0] * machine_num
    job_times = [0.0] * job_num
    
    operations = []
    for i, (job_id, machine_id, proc_time) in enumerate(
        zip(schedule['job_sequence'], schedule['machine_selection'], schedule['processing_times'])):
        machine_id = machine_id - 1  # 转为0-based
        start_time = max(job_times[job_id], machine_times[machine_id])
        finish_time = start_time + proc_time
        
        operations.append({
            'job_id': job_id,
            'machine_id': machine_id,
            'start': start_time,
            'finish': finish_time,
            'proc_time': proc_time
        })
        
        job_times[job_id] = finish_time
        machine_times[machine_id] = finish_time
    
    # 绘制甘特图
    fig, ax = plt.subplots(figsize=(14, max(6, machine_num * 0.8)))
    
    colors = plt.cm.tab20(np.linspace(0, 1, job_num))
    
    for op in operations:
        ax.barh(
            op['machine_id'],
            op['proc_time'],
            left=op['start'],
            height=0.6,
            color=colors[op['job_id'] % len(colors)],
            edgecolor='black',
            linewidth=0.5
        )
        # 添加文本标签
        ax.text(
            op['start'] + op['proc_time'] / 2,
            op['machine_id'],
            f"J{op['job_id']}",
            ha='center',
            va='center',
            fontsize=8,
            color='white' if op['proc_time'] > 5 else 'black'
        )
    
    ax.set_yticks(range(machine_num))
    ax.set_yticklabels([f'M{i+1}' for i in range(machine_num)])
    ax.set_xlabel('Time')
    ax.set_ylabel('Machine')
    ax.set_title(f'{instance_name} - Makespan: {schedule["makespan"]:.0f}')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    gantt_path = f"{save_dir}/{instance_name}_gantt.png"
    plt.savefig(gantt_path, dpi=150)
    plt.close()
    
    print(f"  Gantt chart saved to: {gantt_path}")


def evaluate_on_benchmark(model, test_dir: str = None,
                         num_runs=10, device='cpu', save_schedules=True,
                         output_dir: str = None) -> Dict:
    """
    在Brandimarte基准上评估
    
    Args:
        model: 策略模型
        test_dir: 测试目录（默认为config.TEST_DATA_DIR）
        num_runs: 每个实例运行次数
        device: 计算设备
        save_schedules: 是否保存每个实例的最优调度JSON和甘特图
    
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
    evaluated_count = 0
    
    # 创建调度保存目录
    if output_dir is None:
        output_dir = "IL/result/eval"
    schedule_dir = f"{output_dir}/schedules"
    if save_schedules:
        os.makedirs(schedule_dir, exist_ok=True)
    
    print(f"\nTesting on {len(config.TEST_DATASETS)} instances ({num_runs} runs each):")
    print("-"*70)
    print(f"{'Instance':<10} {'Best':<8} {'Mean':<8} {'Std':<8} {'SOTA':<8} {'GAP%':<8}")
    print("-"*70)
    
    for filename in config.TEST_DATASETS:
        filepath = f"{test_dir}/{filename}"
        instance = filename.replace('.fjs', '')
        
        if not os.path.exists(filepath):
            print(f"{instance:<10} FILE NOT FOUND")
            continue
        
        try:
            result = evaluate_on_instance(
                model, filepath, device, num_runs,
                save_schedule=save_schedules,
                save_dir=schedule_dir
            )
            sota = config.SOTA[instance]
            gap = ((result['best'] - sota) / sota) * 100
            
            results[instance] = {
                'best': int(result['best']),
                'mean': float(result['mean']),
                'std': float(result['std']),
                'sota': sota,
                'gap': float(gap),
                'fallback_actions': int(result.get('fallback_actions', 0)),
                'deadlock_advances': int(result.get('deadlock_advances', 0)),
            }
            
            total_gap += gap
            evaluated_count += 1
            
            print(f"{instance:<10} {result['best']:<8.0f} {result['mean']:<8.1f} "
                  f"{result['std']:<8.1f} {sota:<8} {gap:<8.1f}")
            
        except Exception as e:
            print(f"{instance:<10} ERROR: {e}")
    
    avg_gap = total_gap / evaluated_count if evaluated_count > 0 else float('nan')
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
        save_dir = "IL/result/eval"
    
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
    
    save_path = f"{save_dir}/unified_model_results.png"
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"\nVisualization saved to: {save_path}")


def compare_models(model_paths: List[str], labels: List[str],
                   device='cpu', num_runs=5, output_dir: str = None) -> Dict:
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
        visualize_comparison(all_results, output_dir=output_dir)
    
    return all_results


def visualize_comparison(all_results: Dict, output_dir: str = None):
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
    
    if output_dir is None:
        output_dir = "IL/result/eval"
    os.makedirs(output_dir, exist_ok=True)
    save_path = f"{output_dir}/model_comparison.png"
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
    parser.add_argument('--no-schedules', action='store_true',
                       help='Do not save individual schedule JSONs and Gantt charts')
    
    args = parser.parse_args()
    script_dir = SCRIPT_DIR.as_posix()
    eval_output_root = 'IL/result/eval'
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"{eval_output_root}/{run_id}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 模型比较
    if args.compare:
        labels = args.labels or [f"Model_{i+1}" for i in range(len(args.compare))]
        results = compare_models(args.compare, labels, args.device, args.runs, output_dir=output_dir)
        
        # 保存比较结果
        save_path = f"{output_dir}/model_comparison.json"
        save_json(results, save_path)
        latest_marker = f"{eval_output_root}/latest_eval_dir.txt"
        with open(latest_marker, 'w', encoding='utf-8') as f:
            f.write(output_dir)
        return
    
    # 单个模型评估
    if args.model is None:
        # 优先使用最近一次训练目录下的模型
        train_latest_marker = 'IL/result/train/latest_train_dir.txt'
        candidate_models = []
        if os.path.exists(train_latest_marker):
            with open(train_latest_marker, 'r', encoding='utf-8') as f:
                latest_train_dir = Path(f.read().strip()).as_posix()
            candidate_models.append(f"{latest_train_dir}/models/unified_final.pt")
        for p in candidate_models:
            if os.path.exists(p):
                args.model = p
                break
        if args.model is None:
            print("No model specified and no default model found.")
            print(f"Please provide a model path with --model")
            return
    else:
        args.model = Path(args.model).as_posix()
    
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
    results = evaluate_on_benchmark(
        model, num_runs=args.runs, device=args.device,
        save_schedules=not args.no_schedules,
        output_dir=output_dir
    )
    
    # 保存结果
    results_path = f"{output_dir}/unified_evaluation.json"
    save_json(results, results_path)
    
    # 可视化
    visualize_results(results, save_dir=output_dir)

    latest_marker = f"{eval_output_root}/latest_eval_dir.txt"
    with open(latest_marker, 'w', encoding='utf-8') as f:
        f.write(output_dir)
    
    print("\n" + "="*70)
    print("Evaluation completed!")
    print(f"Results saved to: {results_path}")
    print(f"Eval run directory: {output_dir}")
    print("="*70)


if __name__ == '__main__':
    main()
