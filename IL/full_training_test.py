"""
Full training test with proper loss calculation and monitoring
完整训练测试，包含正确的损失计算和监控
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from typing import List, Tuple, Dict

from config import config
from core.unified_model import UnifiedFJSPModel, create_unified_model
from core.utils import parse_fjs_file, set_seed, save_pickle
from core.environment import FJSPEnv

# 设置随机种子
set_seed(42)


def collect_expert_data(num_episodes=5):
    """
    收集专家数据（简化版，使用随机策略模拟）
    """
    print("\nCollecting expert data...")
    
    test_file = os.path.join(config.ROOT_DIR, 'FJSP', 'Barnes', 'mt10c1.fjs')
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(test_file)
    
    data = []
    
    for episode in range(num_episodes):
        env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
        state = env.reset()
        
        done = False
        episode_data = []
        
        while not done:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break
            
            # 模拟专家：随机选择但偏向短加工时间
            action = valid_actions[np.random.randint(len(valid_actions))]
            
            # 记录状态-动作对
            state_copy = {k: v.copy() if isinstance(v, list) else v for k, v in state.items()}
            episode_data.append((state_copy, action, parm_mk))
            
            state, reward, done, info = env.step(action)
        
        data.extend(episode_data)
        print(f"  Episode {episode+1}: {len(episode_data)} steps, Makespan: {info.get('makespan', 'N/A')}")
    
    print(f"Total samples: {len(data)}")
    return data


def train_behavior_cloning(data: List, num_epochs=20, batch_size=8):
    """
    行为克隆训练
    """
    print("\n" + "="*70)
    print("Behavior Cloning Training")
    print("="*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # 创建模型
    model = create_unified_model(device=device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # 训练统计
    losses = []
    job_accs = []
    machine_accs = []
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_job_correct = 0
        epoch_machine_correct = 0
        epoch_total = 0
        
        # 随机打乱数据
        indices = np.random.permutation(len(data))
        
        for i in range(0, len(data), batch_size):
            batch_indices = indices[i:i+batch_size]
            batch_loss = 0.0
            
            optimizer.zero_grad()
            
            for idx in batch_indices:
                state, action, parm_mk = data[idx]
                job_id, op_idx, machine_id = action
                
                state_dict = {'env_state': state, 'parm_mk': parm_mk}
                
                # 前向传播
                op_logits, machine_logits, info, value = model(state_dict, mode='pointer')
                
                if 'error' in info:
                    continue
                
                # 获取eligible ops和machines
                eligible_ops = info['eligible_ops']
                eligible_machines = info['eligible_machines']
                
                # 找到目标在eligible中的索引
                if job_id not in eligible_ops:
                    continue
                target_op_idx = eligible_ops.index(job_id)
                
                if machine_id not in eligible_machines:
                    continue
                target_machine_idx = eligible_machines.index(machine_id)
                
                # 计算损失（交叉熵）
                op_loss = F.cross_entropy(op_logits.unsqueeze(0), 
                                         torch.tensor([target_op_idx], device=device))
                machine_loss = F.cross_entropy(machine_logits.unsqueeze(0),
                                              torch.tensor([target_machine_idx], device=device))
                
                loss = op_loss + machine_loss
                batch_loss += loss
                
                # 计算准确率
                pred_op = op_logits.argmax().item()
                pred_machine = machine_logits.argmax().item()
                
                if pred_op == target_op_idx:
                    epoch_job_correct += 1
                if pred_machine == target_machine_idx:
                    epoch_machine_correct += 1
                epoch_total += 1
            
            if len(batch_indices) > 0 and isinstance(batch_loss, torch.Tensor) and batch_loss.requires_grad:
                batch_loss = batch_loss / len(batch_indices)
                batch_loss.backward()
                optimizer.step()
                
                epoch_loss += batch_loss.item()
        
        # 记录统计
        avg_loss = epoch_loss / (len(data) / batch_size)
        losses.append(avg_loss)
        
        job_acc = epoch_job_correct / epoch_total if epoch_total > 0 else 0
        machine_acc = epoch_machine_correct / epoch_total if epoch_total > 0 else 0
        job_accs.append(job_acc)
        machine_accs.append(machine_acc)
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}: Loss={avg_loss:.4f}, "
                  f"Job Acc={job_acc:.4f}, Machine Acc={machine_acc:.4f}")
    
    # 绘制训练曲线
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(losses)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(job_accs, label='Job Accuracy')
    axes[1].plot(machine_accs, label='Machine Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_test_results.png', dpi=150)
    print(f"\nTraining curves saved to training_test_results.png")
    
    return model, losses, job_accs, machine_accs


def evaluate_model(model, num_episodes=5):
    """
    评估模型
    """
    print("\n" + "="*70)
    print("Model Evaluation")
    print("="*70)
    
    device = next(model.parameters()).device
    test_file = os.path.join(config.ROOT_DIR, 'FJSP', 'Barnes', 'mt10c1.fjs')
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(test_file)
    
    makespans = []
    
    for episode in range(num_episodes):
        env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
        state = env.reset()
        
        done = False
        step = 0
        
        while not done:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break
            
            state_dict = {'env_state': state, 'parm_mk': parm_mk}
            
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
            
            state, reward, done, info = env.step(action)
            step += 1
        
        makespan = info.get('makespan', float('inf'))
        makespans.append(makespan)
        print(f"  Episode {episode+1}: Makespan={makespan:.1f}, Steps={step}")
    
    avg_makespan = np.mean(makespans)
    print(f"\nAverage Makespan: {avg_makespan:.1f}")
    print(f"Best Makespan: {min(makespans):.1f}")
    
    return makespans


def main():
    """主函数"""
    print("="*70)
    print("Full Training Test")
    print("="*70)
    
    # 1. 收集数据
    data = collect_expert_data(num_episodes=10)
    
    # 2. 训练
    model, losses, job_accs, machine_accs = train_behavior_cloning(
        data, num_epochs=30, batch_size=8
    )
    
    # 3. 评估
    makespans = evaluate_model(model, num_episodes=5)
    
    # 4. 分析结果
    print("\n" + "="*70)
    print("Results Analysis")
    print("="*70)
    
    # 检查loss收敛
    if len(losses) >= 5:
        recent_loss = np.mean(losses[-5:])
        early_loss = np.mean(losses[:5])
        print(f"\nLoss Analysis:")
        print(f"  Early loss (avg first 5): {early_loss:.4f}")
        print(f"  Recent loss (avg last 5): {recent_loss:.4f}")
        print(f"  Loss reduction: {(early_loss - recent_loss) / early_loss * 100:.1f}%")
        
        if recent_loss < early_loss * 0.8:
            print("  [OK] Loss is converging well")
        elif recent_loss < early_loss:
            print("  [OK] Loss is decreasing")
        else:
            print("  [WARN] Loss may not be converging")
    
    # 检查准确率
    if len(job_accs) > 0:
        final_job_acc = job_accs[-1]
        final_machine_acc = machine_accs[-1]
        print(f"\nAccuracy Analysis:")
        print(f"  Final Job Accuracy: {final_job_acc:.4f}")
        print(f"  Final Machine Accuracy: {final_machine_acc:.4f}")
        
        if final_job_acc > 0.3:
            print("  [OK] Job accuracy is reasonable")
        else:
            print("  [WARN] Job accuracy is low")
    
    # 检查makespan
    if makespans:
        avg_makespan = np.mean(makespans)
        print(f"\nMakespan Analysis:")
        print(f"  Average: {avg_makespan:.1f}")
        print(f"  Std: {np.std(makespans):.1f}")
        
        # 与随机策略比较（简化）
        print(f"  (Compare with expert data to evaluate quality)")
    
    print("\n" + "="*70)
    print("Test Complete!")
    print("="*70)


if __name__ == '__main__':
    main()
