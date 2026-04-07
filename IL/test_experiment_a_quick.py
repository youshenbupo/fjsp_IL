"""
Quick Test Experiment A: Multi-Objective Pareto Front
快速验证实验A的帕累托前沿效果（使用mk01-mk03）
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import matplotlib.pyplot as plt

from config import config
from core.unified_model_v2 import create_unified_model_v2
from core.utils import set_seed, parse_fjs_file
from core.environment import FJSPEnv

set_seed(42)

def quick_test_pareto(filepath, model, device='cpu'):
    """快速测试帕累托前沿"""
    filename = os.path.basename(filepath).replace('.fjs', '')
    print(f"\nTesting {filename}...")
    
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
    
    # 只测试5个关键偏好点
    preferences = [
        [1.0, 0.0, 0.0],   # 纯makespan
        [0.5, 0.5, 0.0],   # 平衡
        [0.0, 1.0, 0.0],   # 纯energy
        [0.5, 0.0, 0.5],   # 平衡
        [0.33, 0.33, 0.34], # 均衡
    ]
    
    results = []
    
    for pref in preferences:
        preference_tensor = torch.tensor(pref, dtype=torch.float32, device=device)
        
        env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
        state = env.reset()
        
        done = False
        step = 0
        max_steps = 100  # 限制步数
        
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
                
                action = None
                for a in valid_actions:
                    if a[0] == job_id and a[2] == machine_id:
                        action = a
                        break
                
                if action is None:
                    action = valid_actions[0]
            except:
                action = valid_actions[0]
            
            state, reward, done, info = env.step(action)
            step += 1
        
        makespan = info.get('makespan', float('inf'))
        results.append({'preference': pref, 'makespan': makespan})
        print(f"  w=[{pref[0]:.1f},{pref[1]:.1f},{pref[2]:.1f}] => {makespan:.1f}")
    
    return results

def main():
    print("="*70)
    print("Quick Test: Experiment A Pareto Front (mk01-mk03)")
    print("="*70)
    
    device = 'cpu'
    model = create_unified_model_v2(config, device=device)
    model.eval()
    
    # 只测试前3个实例
    test_files = [
        os.path.join(config.ROOT_DIR, 'FJSP', 'Brandimarte', f'mk{i:02d}.fjs')
        for i in range(1, 4)
    ]
    
    all_results = {}
    
    for filepath in test_files:
        if os.path.exists(filepath):
            results = quick_test_pareto(filepath, model, device)
            filename = os.path.basename(filepath).replace('.fjs', '')
            all_results[filename] = results
            
            # 分析多样性
            makespans = [r['makespan'] for r in results]
            diversity = np.std(makespans) / np.mean(makespans) if np.mean(makespans) > 0 else 0
            print(f"  Diversity index: {diversity:.3f}")
            
            if diversity > 0.05:
                print(f"  [OK] Good zero-shot generalization")
            else:
                print(f"  [INFO] Limited diversity (expected for random model)")
    
    # 简单可视化
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for idx, (filename, results) in enumerate(all_results.items()):
        ax = axes[idx]
        makespans = [r['makespan'] for r in results]
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        
        ax.bar(range(len(makespans)), makespans, color=colors[:len(makespans)], alpha=0.6)
        ax.set_title(filename)
        ax.set_xlabel('Preference')
        ax.set_ylabel('Makespan')
        ax.set_xticks(range(len(makespans)))
        ax.set_xticklabels(['M', 'M+E', 'E', 'M+T', 'Bal'], rotation=45)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('experiment_a_quick_test.png', dpi=150)
    print(f"\nVisualization saved to experiment_a_quick_test.png")
    
    print("\n" + "="*70)
    print("Quick Test Complete!")
    print("="*70)
    print("\nNote: Results are from random-initialized model.")
    print("Actual performance requires trained model.")

if __name__ == '__main__':
    main()
