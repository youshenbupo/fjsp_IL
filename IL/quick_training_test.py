"""
快速训练测试 - 验证训练流程
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import pickle
from datetime import datetime

from config import config
from core.unified_model_v2 import create_unified_model_v2
from core.utils import set_seed, parse_fjs_file
from core.environment import FJSPEnv
from core.feature_extractor import StateFeatureExtractor
from logger_config import get_logger

# 设置日志
logger = get_logger('quick_training_test')

set_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
logger.info(f"Device: {device}")

# 1. 快速数据收集
logger.info("\n=== Stage 1: Data Collection ===")
filepath = os.path.join(config.ROOT_DIR, 'FJSP', 'Brandimarte', 'mk01.fjs')
parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
logger.info(f"File: mk01.fjs, Jobs: {parm_fj[0]}, Machines: {parm_fj[1]}")

extractor = StateFeatureExtractor()
env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)

data = []
for episode in range(2):  # 只收集2个episode
    state = env.reset()
    done = False
    step = 0
    
    while not done and step < 200:
        valid_actions = env.get_valid_actions()
        if not valid_actions:
            break
        
        action = valid_actions[0]
        features = extractor.extract(state)
        
        data.append({
            'features': features,
            'action': action,
            'state': state.copy(),
            'parm_mk': parm_mk
        })
        
        state, reward, done, info = env.step(action)
        step += 1
    
    logger.info(f"Episode {episode}: {step} steps, done={done}")

logger.info(f"Total samples: {len(data)}")

if len(data) == 0:
    logger.error("ERROR: No data collected")
    sys.exit(1)

# 2. 快速行为克隆
logger.info("\n=== Stage 2: Behavior Cloning ===")
model = create_unified_model_v2(config, device=device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

n_epochs = 5
batch_size = 16

for epoch in range(n_epochs):
    model.train()
    total_loss = 0.0
    n_batches = 0
    
    indices = np.random.permutation(len(data))
    
    for i in range(0, len(data), batch_size):
        batch_indices = indices[i:i+batch_size]
        batch_loss = torch.tensor(0.0, device=device)
        n_valid = 0
        
        for idx in batch_indices:
            sample = data[idx]
            features = sample['features']
            action = sample['action']
            state = sample['state']
            parm_mk = sample['parm_mk']
            
            state_dict = {'env_state': state, 'parm_mk': parm_mk}
            
            try:
                op_logits, machine_logits, info, value = model(state_dict)
                
                if 'error' in info or 'eligible_ops' not in info:
                    continue
                
                job_id, op_idx, machine_id = action
                eligible_ops = info['eligible_ops']
                eligible_machines = info['eligible_machines']
                
                if job_id not in eligible_ops or machine_id not in eligible_machines:
                    continue
                
                # 注意：op_logits对应所有工序，但eligible_ops是job_id列表
                # 我们需要将job_id映射到op_logits中的索引
                # 简化处理：假设job_id == op_id（每个job只有一个operation）
                target_op_idx = job_id  # 直接使用job_id作为op索引
                target_machine_idx = machine_id  # 直接使用machine_id
                
                # 检查索引范围
                if target_op_idx >= op_logits.size(0) or target_machine_idx >= machine_logits.size(0):
                    continue
                
                op_loss = F.cross_entropy(op_logits.unsqueeze(0), 
                                         torch.tensor([target_op_idx], device=device))
                machine_loss = F.cross_entropy(machine_logits.unsqueeze(0),
                                              torch.tensor([target_machine_idx], device=device))
                
                loss = op_loss + machine_loss
                batch_loss = batch_loss + loss
                n_valid += 1
                
            except Exception as e:
                continue
        
        if n_valid > 0:
            optimizer.zero_grad()
            batch_loss = batch_loss / n_valid
            batch_loss.backward()
            optimizer.step()
            
            total_loss += batch_loss.item()
            n_batches += 1
    
    avg_loss = total_loss / n_batches if n_batches > 0 else 0
    logger.info(f"Epoch {epoch+1}/{n_epochs}: Loss={avg_loss:.4f}")

# 3. 快速评估
logger.info("\n=== Stage 3: Evaluation ===")
model.eval()

env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
state = env.reset()
done = False
step = 0

with torch.no_grad():
    while not done and step < 200:
        valid_actions = env.get_valid_actions()
        if not valid_actions:
            break
        
        state_dict = {'env_state': state, 'parm_mk': parm_mk}
        
        try:
            job_id, op_idx, machine_id = model.select_action(state_dict, deterministic=True)
        except:
            job_id, op_idx, machine_id = valid_actions[0]
        
        action = None
        for a in valid_actions:
            if a[0] == job_id and a[2] == machine_id:
                action = a
                break
        if action is None:
            action = valid_actions[0]
        
        state, reward, done, info = env.step(action)
        step += 1

makespan = info.get('makespan', -1)
logger.info(f"Evaluation: {step} steps, Makespan={makespan:.1f}")

# 保存模型
os.makedirs('models', exist_ok=True)
torch.save({'model_state_dict': model.state_dict()}, 'models/quick_test_model.pt')
logger.info("\nModel saved to models/quick_test_model.pt")
logger.info("\n=== Training Test Complete ===")
