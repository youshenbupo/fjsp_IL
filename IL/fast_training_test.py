"""
Fast training test with minimal data
快速训练测试，使用最少数据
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

from config import config
from core.unified_model import create_unified_model
from core.utils import parse_fjs_file, set_seed
from core.environment import FJSPEnv

set_seed(42)

def main():
    print("="*70)
    print("Fast Training Test (Minimal Data)")
    print("="*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")
    
    # 加载数据
    test_file = os.path.join(config.ROOT_DIR, 'FJSP', 'Barnes', 'mt10c1.fjs')
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(test_file)
    print(f"Problem: {parm_fj[0]} jobs, {parm_fj[1]} machines")
    
    # 创建模型
    model = create_unified_model(device=device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}\n")
    
    # 收集少量数据（1个episode）
    print("Collecting data...")
    env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
    state = env.reset()
    
    data = []
    done = False
    while not done:
        valid_actions = env.get_valid_actions()
        if not valid_actions:
            break
        action = valid_actions[np.random.randint(len(valid_actions))]
        state_copy = {k: v.copy() if isinstance(v, list) else v for k, v in state.items()}
        data.append((state_copy, action, parm_mk))
        state, reward, done, info = env.step(action)
    
    print(f"Collected {len(data)} samples\n")
    
    # 训练
    print("Training...")
    num_epochs = 50
    losses = []
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for state, action, parm_mk in data:
            job_id, op_idx, machine_id = action
            
            state_dict = {'env_state': state, 'parm_mk': parm_mk}
            op_logits, machine_logits, info, value = model(state_dict, mode='pointer')
            
            if 'error' in info:
                continue
            
            eligible_ops = info['eligible_ops']
            eligible_machines = info['eligible_machines']
            
            if job_id not in eligible_ops or machine_id not in eligible_machines:
                continue
            
            target_op_idx = eligible_ops.index(job_id)
            target_machine_idx = eligible_machines.index(machine_id)
            
            # 损失
            op_loss = F.cross_entropy(op_logits.unsqueeze(0), 
                                     torch.tensor([target_op_idx], device=device))
            machine_loss = F.cross_entropy(machine_logits.unsqueeze(0),
                                          torch.tensor([target_machine_idx], device=device))
            loss = op_loss + machine_loss
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            # 准确率
            if op_logits.argmax().item() == target_op_idx:
                correct += 1
            total += 1
        
        avg_loss = epoch_loss / len(data)
        acc = correct / total if total > 0 else 0
        losses.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Acc={acc:.4f}")
    
    # 绘制结果
    plt.figure(figsize=(10, 4))
    plt.plot(losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss (Single Episode Overfitting)')
    plt.grid(True, alpha=0.3)
    plt.savefig('fast_training_test.png', dpi=150)
    print(f"\nPlot saved to fast_training_test.png")
    
    # 分析
    print("\n" + "="*70)
    print("Analysis")
    print("="*70)
    
    if len(losses) >= 10:
        early = np.mean(losses[:5])
        late = np.mean(losses[-5:])
        print(f"Early loss: {early:.4f}")
        print(f"Late loss: {late:.4f}")
        print(f"Improvement: {(early-late)/early*100:.1f}%")
        
        if late < early * 0.5:
            print("[OK] Model is learning well")
        elif late < early:
            print("[OK] Model is learning")
        else:
            print("[WARN] Model may not be learning")
    
    print("\nTest complete!")

if __name__ == '__main__':
    main()
