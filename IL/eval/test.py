"""
Test Script for FJSP Policy Network
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib.pyplot as plt

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from network import load_model
from feature_extractor import StateFeatureExtractor
from environment import FJSPEnv
from utils import parse_fjs_file, save_json


def test_policy_on_file(model, filepath, device='cpu', num_runs=10):
    """Test policy on a single file"""
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
    
    extractor = StateFeatureExtractor()
    results = []
    
    for run in range(num_runs):
        env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
        state = env.reset()
        
        done = False
        while not done:
            valid_actions = env.get_valid_actions()
            if len(valid_actions) == 0:
                break
            
            features = extractor.extract(state)
            valid_jobs = list(set([a[0] for a in valid_actions]))
            valid_machines = [(a[0], a[2]) for a in valid_actions]
            
            with torch.no_grad():
                state_t = torch.FloatTensor(features).unsqueeze(0).to(device)
                job_logits, machine_logits, _ = model(state_t)
                
                job_mask = torch.full((config.MAX_JOBS,), float('-inf'), device=device)
                job_mask[valid_jobs] = 0
                masked_job_logits = job_logits[0] + job_mask
                job_id = masked_job_logits.argmax().item()
                
                machine_mask = torch.full((config.MAX_MACHINES,), float('-inf'), device=device)
                for j, m in valid_machines:
                    if j == job_id:
                        machine_mask[m] = 0
                
                masked_machine_logits = machine_logits[0] + machine_mask
                machine_id = masked_machine_logits.argmax().item()
            
            action = None
            for a in valid_actions:
                if a[0] == job_id and a[2] == machine_id:
                    action = a
                    break
            
            if action is None:
                action = valid_actions[0]
            
            state, _, done, info = env.step(action)
        
        results.append(info['makespan'])
    
    return min(results), np.mean(results), np.std(results)


def test_all():
    """Test on all Brandimarte benchmarks"""
    print("="*70)
    print("STEP 3: Testing on Brandimarte Benchmarks")
    print("="*70)
    
    # Load model
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    model_path = os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt')
    
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        print("Please train the model first")
        return
    
    model, checkpoint = load_model(model_path, device)
    metrics = checkpoint.get('metrics', {})
    
    print(f"Loaded model from {model_path}")
    print(f"Validation accuracy: Job={metrics.get('val_job_acc', 0):.4f}, "
          f"Machine={metrics.get('val_machine_acc', 0):.4f}")
    
    # Test each benchmark
    results = {}
    total_gap = 0
    all_makespans = []
    all_sotas = []
    
    print(f"\nTesting on Brandimarte benchmarks (10 runs each):")
    print("-" * 70)
    print(f"{'Instance':<10} {'Best':<8} {'Mean':<8} {'Std':<8} {'SOTA':<8} {'GAP%':<8}")
    print("-" * 70)
    
    for filename in config.TEST_DATASETS:
        filepath = os.path.join(config.TEST_DATA_DIR, filename)
        instance = filename.replace('.fjs', '')
        
        if not os.path.exists(filepath):
            print(f"{instance:<10} FILE NOT FOUND")
            continue
        
        best, mean, std = test_policy_on_file(model, filepath, device, num_runs=10)
        sota = config.SOTA[instance]
        gap = ((best - sota) / sota) * 100
        
        results[instance] = {
            'best': int(best),
            'mean': float(mean),
            'std': float(std),
            'sota': sota,
            'gap': float(gap)
        }
        
        total_gap += gap
        all_makespans.append(best)
        all_sotas.append(sota)
        
        print(f"{instance:<10} {int(best):<8} {mean:<8.1f} {std:<8.1f} {sota:<8} {gap:<8.1f}")
    
    avg_gap = total_gap / len(config.TEST_DATASETS)
    
    print("-" * 70)
    print(f"Average GAP: {avg_gap:.2f}%")
    
    # Save results
    results['summary'] = {'average_gap': float(avg_gap)}
    results_path = os.path.join(config.TEST_RESULTS_DIR, 'test_results.json')
    save_json(results, results_path)
    
    # Visualizations
    visualize_test_results(results, all_makespans, all_sotas)
    
    return results


def visualize_test_results(results, makespans, sotas):
    """Visualize test results"""
    viz_dir = config.VIZ_TEST_DIR
    
    instances = [k for k in results.keys() if k != 'summary']
    gaps = [results[i]['gap'] for i in instances]
    best_vals = [results[i]['best'] for i in instances]
    sota_vals = [results[i]['sota'] for i in instances]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. GAP comparison
    colors = ['green' if g < 0 else 'red' for g in gaps]
    axes[0, 0].bar(instances, gaps, color=colors, alpha=0.7)
    axes[0, 0].axhline(y=0, color='black', linestyle='--', linewidth=1)
    axes[0, 0].set_ylabel('GAP %')
    axes[0, 0].set_title('GAP to SOTA (Negative is Better)')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # 2. Makespan comparison
    x = np.arange(len(instances))
    width = 0.35
    axes[0, 1].bar(x - width/2, best_vals, width, label='NN Policy', color='steelblue')
    axes[0, 1].bar(x + width/2, sota_vals, width, label='SOTA', color='coral')
    axes[0, 1].set_ylabel('Makespan')
    axes[0, 1].set_title('Makespan Comparison')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(instances, rotation=45)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # 3. Scatter plot
    axes[1, 0].scatter(sota_vals, best_vals, s=100, alpha=0.6, color='purple')
    min_val = min(min(sota_vals), min(best_vals))
    max_val = max(max(sota_vals), max(best_vals))
    axes[1, 0].plot([min_val, max_val], [min_val, max_val], 'k--', label='y=x')
    axes[1, 0].set_xlabel('SOTA Makespan')
    axes[1, 0].set_ylabel('NN Policy Makespan')
    axes[1, 0].set_title('NN vs SOTA Scatter Plot')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Statistics
    stats_text = f"""
    Test Results Summary
    ===================
    Total Instances: {len(instances)}
    Average GAP: {results['summary']['average_gap']:.2f}%
    
    Better than SOTA: {sum(1 for g in gaps if g < 0)}
    Worse than SOTA: {sum(1 for g in gaps if g > 0)}
    
    Best GAP: {min(gaps):.2f}%
    Worst GAP: {max(gaps):.2f}%
    """
    axes[1, 1].text(0.1, 0.5, stats_text, fontsize=12, family='monospace',
                   verticalalignment='center')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'test_results.png'), dpi=150)
    plt.close()
    
    print(f"Test visualization saved to {viz_dir}/test_results.png")


if __name__ == '__main__':
    test_all()
