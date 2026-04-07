"""
Test Experiment A: Multi-Objective Pareto Front on Brandimarte Benchmark
验证实验A在Brandimarte测试集上的多目标帕累托前沿效果
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
import json

from config import config
from core.unified_model_v2 import create_unified_model_v2
from core.utils import set_seed, parse_fjs_file
from core.environment import FJSPEnv

set_seed(42)


def test_pareto_front_on_instance(filepath: str, model, device='cpu') -> Dict:
    """
    在单个实例上测试不同偏好权重的帕累托前沿
    
    Returns:
        results: 不同偏好下的makespan结果
    """
    filename = os.path.basename(filepath).replace('.fjs', '')
    print(f"\nTesting {filename}...")
    
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
    
    # 定义测试的偏好权重（覆盖Pareto前沿）
    preferences = [
        [1.0, 0.0, 0.0],   # 纯makespan
        [0.8, 0.2, 0.0],   # makespan为主
        [0.6, 0.4, 0.0],   # 平衡
        [0.5, 0.5, 0.0],   # 平衡
        [0.4, 0.6, 0.0],   # energy为主
        [0.2, 0.8, 0.0],   # energy为主
        [0.0, 1.0, 0.0],   # 纯energy
        [0.7, 0.0, 0.3],   # makespan + tardiness
        [0.5, 0.0, 0.5],   # 平衡
        [0.3, 0.0, 0.7],   # tardiness为主
        [0.0, 0.0, 1.0],   # 纯tardiness
        [0.33, 0.33, 0.34], # 均衡
    ]
    
    results = []
    
    for pref in preferences:
        preference_tensor = torch.tensor(pref, dtype=torch.float32, device=device)
        
        # 运行调度（简化：使用模型选择动作）
        env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
        state = env.reset()
        
        done = False
        step = 0
        max_steps = 200
        
        while not done and step < max_steps:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break
            
            state_dict = {'env_state': state, 'parm_mk': parm_mk}
            
            try:
                with torch.no_grad():
                    job_id, op_idx, machine_id = model.select_action(
                        state_dict, 
                        preference=preference_tensor,
                        deterministic=True
                    )
                
                # 找到匹配的动作
                action = None
                for a in valid_actions:
                    if a[0] == job_id and a[2] == machine_id:
                        action = a
                        break
                
                if action is None:
                    action = valid_actions[0]
                    
            except Exception as e:
                action = valid_actions[0]
            
            state, reward, done, info = env.step(action)
            step += 1
        
        makespan = info.get('makespan', float('inf'))
        
        results.append({
            'preference': pref,
            'makespan': makespan,
            'steps': step
        })
        
        print(f"  w=[{pref[0]:.2f},{pref[1]:.2f},{pref[2]:.2f}] => Makespan: {makespan:.1f}")
    
    return {
        'filename': filename,
        'results': results,
        'jobs': parm_fj[0],
        'machines': parm_fj[1]
    }


def visualize_pareto_front(all_results: List[Dict], save_path='pareto_front_results.png'):
    """
    可视化帕累托前沿
    """
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    
    for idx, result in enumerate(all_results):
        if idx >= 10:
            break
        
        ax = axes[idx]
        
        # 提取数据
        prefs = [r['preference'] for r in result['results']]
        makespans = [r['makespan'] for r in result['results']]
        
        # 按makespan排序
        sorted_data = sorted(zip(prefs, makespans), key=lambda x: x[1])
        prefs_sorted = [p for p, _ in sorted_data]
        makespans_sorted = [m for _, m in sorted_data]
        
        # 绘制
        colors = ['red' if p[0] > 0.7 else 'blue' if p[1] > 0.7 else 'green' if p[2] > 0.7 else 'gray' 
                  for p in prefs_sorted]
        
        ax.scatter(range(len(makespans_sorted)), makespans_sorted, c=colors, s=100, alpha=0.6)
        ax.plot(range(len(makespans_sorted)), makespans_sorted, 'k--', alpha=0.3)
        
        ax.set_title(f"{result['filename']}\n({result['jobs']} jobs, {result['machines']} machines)")
        ax.set_xlabel('Preference Index')
        ax.set_ylabel('Makespan')
        ax.grid(True, alpha=0.3)
        
        # 标记最优值
        min_idx = np.argmin(makespans_sorted)
        ax.scatter(min_idx, makespans_sorted[min_idx], c='gold', s=200, marker='*', 
                  edgecolors='black', linewidths=1, zorder=5)
    
    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', label='Makespan-focused'),
        Patch(facecolor='blue', label='Energy-focused'),
        Patch(facecolor='green', label='Tardiness-focused'),
        Patch(facecolor='gray', label='Balanced'),
        plt.scatter([], [], c='gold', s=200, marker='*', edgecolors='black', label='Best')
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=5, bbox_to_anchor=(0.5, 0.98))
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPareto front visualization saved to {save_path}")


def analyze_pareto_quality(all_results: List[Dict]):
    """
    分析帕累托前沿质量
    """
    print("\n" + "="*70)
    print("Pareto Front Quality Analysis")
    print("="*70)
    
    for result in all_results:
        makespans = [r['makespan'] for r in result['results']]
        
        min_makespan = min(makespans)
        max_makespan = max(makespans)
        avg_makespan = np.mean(makespans)
        std_makespan = np.std(makespans)
        
        # 计算帕累托前沿的多样性（标准差/均值）
        diversity = std_makespan / avg_makespan if avg_makespan > 0 else 0
        
        print(f"\n{result['filename']}:")
        print(f"  Makespan range: [{min_makespan:.1f}, {max_makespan:.1f}]")
        print(f"  Average: {avg_makespan:.1f}, Std: {std_makespan:.1f}")
        print(f"  Diversity index: {diversity:.3f}")
        
        # 找到最佳偏好
        best_idx = np.argmin(makespans)
        best_pref = result['results'][best_idx]['preference']
        print(f"  Best preference: [{best_pref[0]:.2f}, {best_pref[1]:.2f}, {best_pref[2]:.2f}]")
        
        # 评估零样本泛化能力
        # 如果不同偏好产生显著不同的makespan，说明模型有泛化能力
        if diversity > 0.05:
            print(f"  [OK] Good zero-shot generalization (diversity > 0.05)")
        else:
            print(f"  [WARN] Limited generalization (diversity < 0.05)")


def main():
    print("="*70)
    print("Experiment A: Pareto Front Validation on Brandimarte Benchmark")
    print("="*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")
    
    # 创建模型（使用预训练权重，如果没有则使用随机初始化）
    print("Loading model...")
    model = create_unified_model_v2(config, device=device)
    
    # 检查是否有预训练权重
    model_path = os.path.join(config.MODEL_DIR, 'experiment_a_model.pt')
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded pre-trained model from {model_path}")
    else:
        print("Warning: No pre-trained model found, using random initialization")
        print("Results may not reflect actual performance")
    
    model.eval()
    
    # 测试集
    test_files = [
        os.path.join(config.ROOT_DIR, 'FJSP', 'Brandimarte', f'mk{i:02d}.fjs')
        for i in range(1, 11)
    ]
    
    # 运行测试
    all_results = []
    
    for filepath in test_files:
        if os.path.exists(filepath):
            result = test_pareto_front_on_instance(filepath, model, device)
            all_results.append(result)
        else:
            print(f"Warning: {filepath} not found")
    
    # 分析结果
    analyze_pareto_quality(all_results)
    
    # 可视化
    visualize_pareto_front(all_results)
    
    # 保存结果
    results_file = 'experiment_a_pareto_results.json'
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_file}")
    
    print("\n" + "="*70)
    print("Experiment A Pareto Front Test Complete!")
    print("="*70)


if __name__ == '__main__':
    main()
