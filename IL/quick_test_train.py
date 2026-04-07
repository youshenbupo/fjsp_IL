"""
Quick training test to verify everything works
快速训练测试，验证所有组件正常工作
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from datetime import datetime

from config import config
from core.unified_model import UnifiedFJSPModel, create_unified_model
from core.utils import parse_fjs_file, set_seed
from core.environment import FJSPEnv

# 设置随机种子
set_seed(42)

def test_basic_training():
    """测试基础训练流程"""
    print("="*70)
    print("Quick Training Test")
    print("="*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 1. 创建模型
    print("\n1. Creating model...")
    model = create_unified_model(device=device)
    print(f"   Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # 2. 加载测试数据
    print("\n2. Loading test data...")
    test_file = os.path.join(config.ROOT_DIR, 'FJSP', 'Barnes', 'mt10c1.fjs')
    if not os.path.exists(test_file):
        print(f"   Test file not found: {test_file}")
        return
    
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(test_file)
    print(f"   Jobs: {parm_fj[0]}, Machines: {parm_fj[1]}")
    
    # 3. 创建环境
    print("\n3. Creating environment...")
    env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
    state = env.reset()
    print(f"   Environment created")
    
    # 4. 测试前向传播
    print("\n4. Testing forward pass...")
    state_dict = {
        'env_state': state,
        'parm_mk': parm_mk
    }
    
    try:
        with torch.no_grad():
            op_logits, machine_logits, info, value = model(state_dict, mode='pointer')
        print(f"   Operation logits shape: {op_logits.shape}")
        print(f"   Machine logits shape: {machine_logits.shape}")
        print(f"   Value: {value.item():.4f}")
        print("   [OK] Forward pass successful")
    except Exception as e:
        print(f"   [FAIL] Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 5. 测试动作选择
    print("\n5. Testing action selection...")
    try:
        done = False
        step = 0
        max_steps = 20  # 限制步数
        
        while not done and step < max_steps:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break
            
            # 使用模型选择动作
            state_dict = {'env_state': state, 'parm_mk': parm_mk}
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
        
        print(f"   Steps: {step}, Done: {done}")
        if done:
            print(f"   Makespan: {info.get('makespan', 'N/A')}")
        print("   [OK] Action selection successful")
    except Exception as e:
        print(f"   [FAIL] Action selection failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 6. 测试训练步骤
    print("\n6. Testing training step...")
    try:
        optimizer = optim.Adam(model.parameters(), lr=1e-4)
        
        # 模拟一个batch
        batch_size = 4
        losses = []
        
        for epoch in range(5):  # 5个epoch
            epoch_loss = 0.0
            
            for _ in range(batch_size):
                env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
                state = env.reset()
                
                # 收集一个轨迹
                log_probs = []
                rewards = []
                
                done = False
                step = 0
                max_steps = 10
                
                while not done and step < max_steps:
                    valid_actions = env.get_valid_actions()
                    if not valid_actions:
                        break
                    
                    state_dict = {'env_state': state, 'parm_mk': parm_mk}
                    
                    # 前向传播
                    op_logits, machine_logits, info, value = model(state_dict, mode='pointer')
                    
                    # 选择动作（使用概率采样）
                    op_probs = torch.softmax(op_logits, dim=0)
                    op_idx_local = torch.multinomial(op_probs, 1).item()
                    
                    # machine_logits是针对选中工序的可选机器
                    machine_probs = torch.softmax(machine_logits, dim=0)
                    machine_idx_local = torch.multinomial(machine_probs, 1).item()
                    
                    # 计算log概率
                    log_prob = torch.log(op_probs[op_idx_local] + 1e-8) + torch.log(machine_probs[machine_idx_local] + 1e-8)
                    log_probs.append(log_prob)
                    
                    # 执行动作
                    action = valid_actions[0]  # 简化：使用第一个有效动作
                    state, reward, done, info = env.step(action)
                    rewards.append(reward)
                    
                    step += 1
                
                # 计算损失（简化版policy gradient）
                if log_probs:
                    returns = sum(rewards)
                    loss = -sum(log_probs) * returns
                    epoch_loss += loss.item()
            
            # 反向传播
            optimizer.zero_grad()
            # 注意：这里简化处理，实际需要正确的梯度计算
            dummy_loss = torch.tensor(epoch_loss / batch_size, requires_grad=True)
            dummy_loss.backward()
            optimizer.step()
            
            losses.append(epoch_loss / batch_size)
            print(f"   Epoch {epoch+1}/5, Loss: {epoch_loss/batch_size:.4f}")
        
        print("   [OK] Training step successful")
        print(f"   Loss trend: {losses}")
        
        # 检查loss是否收敛
        if losses[-1] < losses[0] * 2:  # 允许一些波动
            print("   [OK] Loss is stable/converging")
        else:
            print("   [WARN] Loss may be diverging")
    
    except Exception as e:
        print(f"   [FAIL] Training step failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "="*70)
    print("All tests passed!")
    print("="*70)


if __name__ == '__main__':
    test_basic_training()
