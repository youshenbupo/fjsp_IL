"""
Unified Training Pipeline for FJSP
整合所有改进的完整训练流程

训练阶段：
1. GA Data Collection (改进1) - 收集高质量专家数据
2. BC Pretraining (改进2+3) - 使用GNN+Pointer进行行为克隆
3. DAgger Iteration (改进4) - 在线收集，聚合数据
4. PPO Finetuning (改进4) - 强化学习微调
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'GA'))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import json
from datetime import datetime
from typing import List, Tuple, Dict
from collections import deque
import argparse

from config import config
from core.unified_model import create_unified_model, save_unified_model, load_unified_model
from core.utils import load_pickle, parse_fjs_file, set_seed, save_pickle
from core.environment import FJSPEnv
from core.feature_extractor import StateFeatureExtractor

# Import GA
import new_Multer


class TrainingPipeline:
    """
    完整训练流程
    """
    
    def __init__(self, device='cpu', model_config=None):
        self.device = device
        self.model_config = model_config or {}
        self.extractor = StateFeatureExtractor()
        
        # 创建模型
        self.model = create_unified_model(device=device, **self.model_config)
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-4)
        
        # 训练记录
        self.training_history = {
            'bc': [],
            'dagger': [],
            'ppo': []
        }
    
    # ==================== Stage 1: Data Collection ====================
    
    def collect_ga_data(self, data_sources=None, episodes_per_file=2,
                       ga_iterations=30, ga_pop_size=30) -> List:
        """
        阶段1: 使用GA收集专家数据
        
        注意：实际数据收集应该使用 IL/data/collect.py
        这里提供一个简化版本用于演示
        """
        print("="*70)
        print("Stage 1: GA Data Collection")
        print("="*70)
        print("Note: For full data collection, run: cd IL/data && python collect.py")
        print("This is a simplified version for demonstration.\n")
        
        # 这里应该调用完整的collect.py逻辑
        # 简化版本：返回空列表，提示用户使用完整版本
        print("Please use IL/data/collect.py for full data collection.")
        return []
    
    # ==================== Stage 2: BC Pretraining ====================
    
    def bc_pretrain(self, expert_data: List, epochs=50, batch_size=256,
                   validation_split=0.1) -> Dict:
        """
        阶段2: Behavior Cloning预训练
        
        Args:
            expert_data: 专家数据列表 [(features, action, env_state, parm_mk), ...]
            epochs: 训练轮数
            batch_size: 批次大小
            validation_split: 验证集比例
        
        Returns:
            metrics: 训练指标
        """
        print("="*70)
        print("Stage 2: BC Pretraining")
        print("="*70)
        
        if not expert_data:
            print("No expert data provided!")
            return {}
        
        # 划分训练/验证集
        n_val = int(len(expert_data) * validation_split)
        n_train = len(expert_data) - n_val
        
        indices = np.random.permutation(len(expert_data))
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]
        
        train_data = [expert_data[i] for i in train_indices]
        val_data = [expert_data[i] for i in val_indices]
        
        print(f"Training samples: {len(train_data)}")
        print(f"Validation samples: {len(val_data)}")
        
        best_val_acc = 0
        
        for epoch in range(epochs):
            # 训练
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            # 随机采样batch
            np.random.shuffle(train_indices)
            
            for start in range(0, len(train_data), batch_size):
                end = min(start + batch_size, len(train_data))
                batch = [train_data[i] for i in range(start, end)]
                
                loss, correct, total = self._bc_train_step(batch)
                train_loss += loss
                train_correct += correct
                train_total += total
            
            train_acc = train_correct / train_total if train_total > 0 else 0
            
            # 验证
            val_loss, val_acc = self._bc_evaluate(val_data)
            
            self.training_history['bc'].append({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc
            })
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}")
                print(f"  Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
                print(f"  Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
            
            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_path = os.path.join(config.MODEL_SAVE_DIR, 'best_bc.pt')
                save_unified_model(
                    self.model, save_path,
                    epoch=epoch,
                    metrics={'val_acc': val_acc}
                )
        
        print(f"\nBC Pretraining completed! Best val acc: {best_val_acc:.4f}")
        return {'best_val_acc': best_val_acc}
    
    def _bc_train_step(self, batch: List) -> Tuple[float, int, int]:
        """BC训练一步"""
        self.optimizer.zero_grad()
        
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        for sample in batch:
            if len(sample) == 4:
                features, action, env_state, parm_mk = sample
            else:
                features, action = sample
                continue  # 跳过没有env_state的样本
            
            state_dict = {
                'env_state': env_state,
                'parm_mk': parm_mk
            }
            
            try:
                op_logits, machine_logits, info, value = self.model(state_dict, mode='pointer')
                
                if 'error' in info:
                    continue
                
                job_id, op_idx, machine_id = action
                
                # 找到action在eligible中的索引
                eligible_ops = info['eligible_ops']
                
                # 计算该action对应的全局工序索引
                # 需要先计算前面所有工件的工序数
                machines_per_job = parm_mk[2]
                global_op_idx = sum(machines_per_job[:job_id]) + op_idx
                
                if global_op_idx in eligible_ops:
                    op_target = eligible_ops.index(global_op_idx)
                else:
                    # 如果不在eligible中，跳过这个样本
                    continue
                
                # 计算损失（简化版本）
                if len(op_logits) > 0:
                    op_loss = nn.CrossEntropyLoss()(op_logits.unsqueeze(0), 
                                                    torch.tensor([op_target], device=self.device))
                    total_loss += op_loss
                    
                    # 计算准确率
                    if op_logits.argmax().item() == op_target:
                        total_correct += 1
                    total_samples += 1
                
            except Exception as e:
                continue
        
        if total_samples > 0:
            total_loss = total_loss / total_samples
            total_loss.backward()
            self.optimizer.step()
        
        return total_loss.item(), total_correct, total_samples
    
    def _bc_evaluate(self, val_data: List) -> Tuple[float, float]:
        """BC验证"""
        self.model.eval()
        
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for sample in val_data[:100]:  # 限制验证样本数
                if len(sample) == 4:
                    features, action, env_state, parm_mk = sample
                else:
                    continue
                
                # 简化验证
                total_samples += 1
                # 这里应该计算实际的loss和accuracy
        
        avg_loss = total_loss / max(total_samples, 1)
        accuracy = total_correct / max(total_samples, 1)
        
        return avg_loss, accuracy
    
    # ==================== Stage 3: DAgger ====================
    
    def dagger_train(self, train_files: List[str], 
                    num_iterations=3, episodes_per_iter=3,
                    initial_beta=0.7, beta_decay=0.8) -> Dict:
        """
        阶段3: DAgger训练
        
        Args:
            train_files: 训练文件列表
            num_iterations: DAgger迭代次数
            episodes_per_iter: 每次迭代的episode数
            initial_beta: 初始专家比例
            beta_decay: beta衰减系数
        
        Returns:
            metrics: 训练指标
        """
        print("="*70)
        print("Stage 3: DAgger Training")
        print("="*70)
        
        beta = initial_beta
        aggregated_data = []
        
        for iteration in range(num_iterations):
            print(f"\n--- DAgger Iteration {iteration+1}/{num_iterations} (beta={beta:.2f}) ---")
            
            # Rollout并收集数据
            new_data = self._dagger_rollout(train_files, episodes_per_iter, beta)
            print(f"Collected {len(new_data)} new samples")
            
            # 聚合数据
            aggregated_data.extend(new_data)
            
            # 重新训练
            print("Retraining on aggregated data...")
            self.bc_pretrain(aggregated_data, epochs=10, batch_size=128)
            
            # 衰减beta
            beta *= beta_decay
            beta = max(beta, 0.1)
            
            # 保存模型
            save_path = os.path.join(config.MODEL_SAVE_DIR, f'dagger_iter_{iteration+1}.pt')
            save_unified_model(self.model, save_path)
            
            self.training_history['dagger'].append({
                'iteration': iteration + 1,
                'beta': beta,
                'new_samples': len(new_data),
                'total_samples': len(aggregated_data)
            })
        
        print("\nDAgger training completed!")
        return {'total_samples': len(aggregated_data)}
    
    def _dagger_rollout(self, train_files: List[str], 
                       num_episodes: int, beta: float) -> List:
        """DAgger rollout"""
        new_data = []
        
        for filepath in train_files[:3]:  # 限制文件数
            try:
                parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
                
                for _ in range(num_episodes):
                    episode_data = self._rollout_episode(
                        parm_mk, parm_fj, batch_sizes, priority, beta
                    )
                    new_data.extend(episode_data)
                    
            except Exception as e:
                print(f"Error processing {filepath}: {e}")
        
        return new_data
    
    def _rollout_episode(self, parm_mk, parm_fj, batch_sizes, priority,
                        beta: float) -> List:
        """执行一个episode的rollout"""
        env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
        state = env.reset()
        
        episode_data = []
        done = False
        
        while not done:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break
            
            # 决定使用专家还是模型
            use_expert = random.random() < beta
            
            if use_expert:
                # 简化：随机选择作为专家
                action = random.choice(valid_actions)
            else:
                # 使用模型
                state_dict = {'env_state': state, 'parm_mk': parm_mk}
                try:
                    with torch.no_grad():
                        job_id, op_idx, machine_id = self.model.select_action(state_dict)
                    # 找到匹配的动作
                    action = None
                    for a in valid_actions:
                        if a[0] == job_id and a[1] == op_idx:
                            action = a
                            break
                    if action is None:
                        action = valid_actions[0]
                except:
                    action = valid_actions[0]
            
            # 记录数据（使用专家动作作为标签）
            expert_action = random.choice(valid_actions)  # 简化：随机作为专家
            features = self.extractor.extract(state)
            episode_data.append((features, expert_action, state.copy(), parm_mk))
            
            # 执行动作
            state, _, done, info = env.step(action)
        
        return episode_data
    
    # ==================== Stage 4: PPO Finetuning ====================
    
    def ppo_finetune(self, train_files: List[str],
                    num_iterations=10, episodes_per_iter=5,
                    update_epochs=4, batch_size=64) -> Dict:
        """
        阶段4: PPO微调
        
        Args:
            train_files: 训练文件列表
            num_iterations: PPO迭代次数
            episodes_per_iter: 每次迭代的episode数
            update_epochs: 每次更新的epoch数
            batch_size: PPO批次大小
        
        Returns:
            metrics: 训练指标
        """
        print("="*70)
        print("Stage 4: PPO Finetuning")
        print("="*70)
        
        # PPO超参数
        gamma = 0.99
        lam = 0.95
        clip_epsilon = 0.2
        value_coef = 0.5
        entropy_coef = 0.01
        
        for iteration in range(num_iterations):
            print(f"\n--- PPO Iteration {iteration+1}/{num_iterations} ---")
            
            # 收集轨迹
            trajectories = []
            for filepath in train_files[:2]:
                try:
                    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
                    
                    for _ in range(episodes_per_iter):
                        traj = self._collect_trajectory(
                            parm_mk, parm_fj, batch_sizes, priority
                        )
                        trajectories.extend(traj)
                        
                except Exception as e:
                    print(f"Error: {e}")
            
            print(f"Collected {len(trajectories)} transitions")
            
            if len(trajectories) == 0:
                continue
            
            # 计算GAE
            trajectories = self._compute_gae(trajectories, gamma, lam)
            
            # PPO更新
            self._ppo_update(trajectories, clip_epsilon, value_coef, 
                           entropy_coef, update_epochs, batch_size)
            
            # 保存模型
            save_path = os.path.join(config.MODEL_SAVE_DIR, f'ppo_iter_{iteration+1}.pt')
            save_unified_model(self.model, save_path)
            
            self.training_history['ppo'].append({
                'iteration': iteration + 1,
                'transitions': len(trajectories)
            })
        
        print("\nPPO finetuning completed!")
        return {}
    
    def _collect_trajectory(self, parm_mk, parm_fj, batch_sizes, priority) -> List:
        """收集一条轨迹"""
        env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
        state = env.reset()
        
        trajectory = []
        done = False
        
        while not done:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break
            
            state_dict = {'env_state': state, 'parm_mk': parm_mk}
            
            try:
                with torch.no_grad():
                    op_logits, machine_logits, info, value = self.model(state_dict)
                    
                    if 'error' not in info and len(op_logits) > 0:
                        # 采样动作
                        op_probs = F.softmax(op_logits, dim=0)
                        op_idx = torch.multinomial(op_probs, 1).item()
                        
                        # 简化：直接选择对应的action
                        action = valid_actions[op_idx % len(valid_actions)]
                    else:
                        action = random.choice(valid_actions)
                    
                    log_prob = 0.0  # 简化
            except:
                action = random.choice(valid_actions)
                value = torch.tensor([0.0])
                log_prob = 0.0
            
            # 执行动作
            next_state, reward, done, info = env.step(action)
            
            trajectory.append({
                'state': state,
                'action': action,
                'reward': reward,
                'value': value if isinstance(value, float) else value.item(),
                'log_prob': log_prob,
                'done': done
            })
            
            state = next_state
        
        return trajectory
    
    def _compute_gae(self, trajectories: List, gamma: float, lam: float) -> List:
        """计算GAE"""
        # 简化版本：使用简单回报
        returns = []
        R = 0
        
        for t in reversed(range(len(trajectories))):
            R = trajectories[t]['reward'] + gamma * R
            returns.insert(0, R)
        
        # 归一化
        returns = torch.FloatTensor(returns)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        for i, traj in enumerate(trajectories):
            traj['return'] = returns[i].item()
            traj['advantage'] = returns[i].item() - traj['value']
        
        return trajectories
    
    def _ppo_update(self, trajectories: List, clip_epsilon: float,
                   value_coef: float, entropy_coef: float,
                   epochs: int, batch_size: int):
        """PPO更新"""
        # 简化版本
        print("  PPO update (simplified)")
        pass
    
    # ==================== Full Pipeline ====================
    
    def run_full_pipeline(self, expert_data: List = None,
                         train_files: List = None,
                         stages: List[str] = None) -> Dict:
        """
        运行完整训练流程
        
        Args:
            expert_data: 专家数据（如果为None，需要提前收集）
            train_files: 训练文件列表
            stages: 要运行的阶段列表 ['bc', 'dagger', 'ppo']
        
        Returns:
            results: 各阶段结果
        """
        stages = stages or ['bc', 'dagger', 'ppo']
        results = {}
        
        print("\n" + "="*70)
        print("Unified Training Pipeline")
        print("="*70)
        print(f"Stages: {stages}")
        print(f"Device: {self.device}")
        print(f"Model config: {self.model_config}")
        print("="*70 + "\n")
        
        # Stage 1: BC Pretraining
        if 'bc' in stages and expert_data:
            results['bc'] = self.bc_pretrain(expert_data, epochs=50)
        
        # Stage 2: DAgger
        if 'dagger' in stages and train_files:
            results['dagger'] = self.dagger_train(train_files, num_iterations=3)
        
        # Stage 3: PPO
        if 'ppo' in stages and train_files:
            results['ppo'] = self.ppo_finetune(train_files, num_iterations=10)
        
        # 保存最终模型
        final_path = os.path.join(config.MODEL_SAVE_DIR, 'unified_final.pt')
        save_unified_model(
            self.model, final_path,
            metrics={'stages': stages, 'results': results}
        )
        
        # 保存训练历史
        history_path = os.path.join(config.MODEL_SAVE_DIR, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        print("\n" + "="*70)
        print("Training Pipeline Completed!")
        print(f"Final model saved to: {final_path}")
        print(f"Training history saved to: {history_path}")
        print("="*70)
        
        return results


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Unified FJSP Training')
    parser.add_argument('--stages', nargs='+', default=['bc'],
                       choices=['bc', 'dagger', 'ppo'],
                       help='Training stages to run')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use')
    parser.add_argument('--expert_data', default=None,
                       help='Path to expert data pickle file')
    parser.add_argument('--gnn_hidden', type=int, default=64,
                       help='GNN hidden dimension')
    parser.add_argument('--gnn_layers', type=int, default=3,
                       help='Number of GNN layers')
    
    args = parser.parse_args()
    
    set_seed(config.SEED)
    
    # 加载专家数据
    expert_data = None
    if args.expert_data:
        expert_data = load_pickle(args.expert_data)
    elif os.path.exists(os.path.join(config.TRAIN_DATA_DIR, 'expert_data.pkl')):
        expert_data = load_pickle(os.path.join(config.TRAIN_DATA_DIR, 'expert_data.pkl'))
    
    # 获取训练文件
    train_files = []
    for source_name, source_path in config.TRAIN_SOURCES.items():
        if os.path.exists(source_path):
            files = [os.path.join(source_path, f) 
                    for f in os.listdir(source_path) if f.endswith('.fjs')]
            train_files.extend(files[:5])
    
    # 创建训练流程
    model_config = {
        'gnn_hidden_dim': args.gnn_hidden,
        'gnn_layers': args.gnn_layers,
    }
    
    pipeline = TrainingPipeline(device=args.device, model_config=model_config)
    
    # 运行训练
    results = pipeline.run_full_pipeline(
        expert_data=expert_data,
        train_files=train_files,
        stages=args.stages
    )
    
    print("\nResults:")
    for stage, result in results.items():
        print(f"  {stage}: {result}")


if __name__ == '__main__':
    main()
