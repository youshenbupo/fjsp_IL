"""
高效训练脚本 - 优化版本
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import json
import pickle
from datetime import datetime

from config import config
from core.unified_model_v2 import create_unified_model_v2
from core.utils import set_seed, parse_fjs_file
from core.environment import FJSPEnv
from core.feature_extractor import StateFeatureExtractor
from logger_config import get_logger

# 设置日志
logger = get_logger('train_efficient')

set_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
logger.info(f"Device: {device}")
if device == 'cuda':
    logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

def collect_data():
    """收集数据"""
    logger.info("\n=== Data Collection ===")
    train_files = [
        os.path.join(config.ROOT_DIR, 'FJSP', 'Brandimarte', f'mk{i:02d}.fjs')
        for i in range(1, 6)
    ]
    
    extractor = StateFeatureExtractor()
    all_data = []
    
    for filepath in train_files:
        if not os.path.exists(filepath):
            continue
        
        parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
        env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
        
        for episode in range(2):
            state = env.reset()
            done = False
            step = 0
            
            while not done and step < 300:
                valid_actions = env.get_valid_actions()
                if not valid_actions:
                    break
                
                action = valid_actions[0]
                features = extractor.extract(state)
                
                all_data.append({
                    'features': features,
                    'action': action,
                    'state': state.copy(),
                    'parm_mk': parm_mk
                })
                
                state, reward, done, info = env.step(action)
                step += 1
    
    logger.info(f"Collected {len(all_data)} samples")
    return all_data

def train_behavior_cloning(data, epochs=10):
    """行为克隆训练"""
    logger.info("\n=== Behavior Cloning ===")
    model = create_unified_model_v2(config, device=device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    logger.info(f"Parameters: {sum(p.numel() for p in model.parameters())}")
    logger.info(f"Samples: {len(data)}, Epochs: {epochs}")
    
    batch_size = 32
    
    for epoch in range(epochs):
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
                action = sample['action']
                state = sample['state']
                parm_mk = sample['parm_mk']
                
                state_dict = {'env_state': state, 'parm_mk': parm_mk}
                
                try:
                    op_logits, machine_logits, info, value = model(state_dict)
                    
                    if 'error' in info:
                        continue
                    
                    job_id, op_idx, machine_id = action
                    
                    # 直接使用job_id和machine_id作为索引
                    if job_id >= op_logits.size(0) or machine_id >= machine_logits.size(0):
                        continue
                    
                    op_loss = F.cross_entropy(op_logits.unsqueeze(0),
                                             torch.tensor([job_id], device=device))
                    machine_loss = F.cross_entropy(machine_logits.unsqueeze(0),
                                                  torch.tensor([machine_id], device=device))
                    
                    loss = op_loss + machine_loss
                    batch_loss = batch_loss + loss
                    n_valid += 1
                    
                except Exception as e:
                    continue
            
            if n_valid > 0:
                optimizer.zero_grad()
                batch_loss = batch_loss / n_valid
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                total_loss += batch_loss.item()
                n_batches += 1
        
        avg_loss = total_loss / n_batches if n_batches > 0 else 0
        if (epoch + 1) % 2 == 0:
            logger.info(f"Epoch {epoch+1}/{epochs}: Loss={avg_loss:.4f}")
    
    return model

def evaluate(model, test_files):
    """评估模型"""
    logger.info("\n=== Evaluation ===")
    model.eval()
    results = []
    
    for filepath in test_files:
        if not os.path.exists(filepath):
            continue
        
        try:
            parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
            env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
            state = env.reset()
            done = False
            step = 0
            
            with torch.no_grad():
                while not done and step < 300:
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
            filename = os.path.basename(filepath)
            results.append({'file': filename, 'makespan': makespan, 'steps': step})
            logger.info(f"{filename}: Makespan={makespan:.1f}, Steps={step}")
            
        except Exception as e:
            logger.error(f"Error: {e}")
    
    return results

def main():
    logger.info("="*60)
    logger.info("Efficient Training Pipeline")
    logger.info("="*60)
    
    # 数据收集
    data = collect_data()
    
    if len(data) == 0:
        logger.error("ERROR: No data")
        return
    
    # 训练
    model = train_behavior_cloning(data, epochs=10)
    
    # 评估
    test_files = [
        os.path.join(config.ROOT_DIR, 'FJSP', 'Brandimarte', f'mk{i:02d}.fjs')
        for i in range(1, 11)
    ]
    results = evaluate(model, test_files)
    
    # 保存
    os.makedirs('models', exist_ok=True)
    torch.save({'model_state_dict': model.state_dict()}, 'models/efficient_model.pt')
    
    with open('efficient_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info("\n=== Complete ===")
    logger.info(f"Model saved to models/efficient_model.pt")
    logger.info(f"Results saved to efficient_results.json")

if __name__ == '__main__':
    main()
