"""
DAgger (Dataset Aggregation) Training for FJSP
结合模仿学习和在线探索，突破专家数据上限
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..', 'GA'))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import json
from datetime import datetime
from typing import List, Tuple, Dict
from collections import deque

from config import config
from train.network_gnn import create_policy_gnn, save_model, load_model
from core.pointer_network import create_pointer_policy
from core.utils import load_pickle, parse_fjs_file, set_seed
from core.environment import FJSPEnv
from core.feature_extractor import StateFeatureExtractor

# Import GA
import new_Multer


class GAExpertOnline:
    """
    在线GA专家
    在DAgger训练过程中，为模型遇到的新状态提供专家动作
    """
    
    def __init__(self, parm_mk, parm_fj, batch_sizes, priority,
                 quick_mode=True, iterations=10, pop_size=10):
        """
        Args:
            quick_mode: 如果为True，使用较快的GA参数
        """
        self.parm_mk = parm_mk
        self.parm_fj = parm_fj
        self.batch_sizes = batch_sizes
        self.priority = priority
        self.step = parm_mk[2].copy()
        
        # GA参数
        if quick_mode:
            self.parm_ga = [
                iterations,    # iterations
                pop_size,      # pop_size
                0.9,           # crossover_prob
                0.4,           # mutation_prob
                2,             # subpopulations
                1              # exchange_iterations
            ]
        else:
            self.parm_ga = [
                50,            # iterations
                50,            # pop_size
                0.9,           # crossover_prob
                0.4,           # mutation_prob
                3,             # subpopulations
                2              # exchange_iterations
            ]
        
        self.exchange_ratio = 0.2
        self.weight = 1.0
    
    def get_expert_action(self, env_state: dict, valid_actions: List[Tuple]) -> Tuple:
        """
        为当前状态获取专家动作
        
        策略：
        1. 从当前状态开始，运行GA得到最优调度
        2. 返回GA最优调度的第一个动作
        """
        if not valid_actions:
            return None
        
        try:
            # 运行GA（从当前状态开始）
            # 注意：这里我们简化处理，直接运行GA得到完整调度
            # 实际实现中可以考虑从当前状态继续优化
            
            job, machine, machine_time, all_best_individuals, best_ct = new_Multer.ga(
                self.parm_ga,
                self.parm_mk,
                self.parm_fj,
                self.batch_sizes,
                self.priority,
                self.weight,
                self.step,
                self.exchange_ratio,
                schedule_pkl_path=None
            )
            
            # 获取GA调度的第一个动作
            first_job = int(job[0])
            
            # 找到该job在valid_actions中的对应动作
            job_actions = [a for a in valid_actions if a[0] == first_job]
            if job_actions:
                # 选择加工时间最短的机器
                return min(job_actions, key=lambda a: a[3] if len(a) > 3 else 0)
            else:
                # 如果GA选择的job不在valid_actions中，选择第一个合法动作
                return valid_actions[0]
                
        except Exception as e:
            print(f"GA expert error: {e}")
            # GA失败，返回第一个合法动作
            return valid_actions[0] if valid_actions else None


class DAggerTrainer:
    """
    DAgger训练器
    
    算法流程：
    1. 用专家数据预训练模型（Behavior Cloning）
    2. 迭代：
       a. 使用当前模型在环境中执行
       b. 遇到每个状态时，查询专家获取最优动作
       c. 将(state, expert_action)加入数据集
       d. 在新数据集上重新训练模型
    3. 随着迭代进行，逐渐增加模型自主执行的比例
    """
    
    def __init__(self, model, device='cpu', beta_decay=0.9):
        """
        Args:
            model: 策略模型
            beta_decay: 专家动作比例衰减系数
        """
        self.model = model
        self.device = device
        self.beta_decay = beta_decay
        self.extractor = StateFeatureExtractor()
        
        # 数据集
        self.dataset = []
        
        # 优化器
        self.optimizer = optim.Adam(model.parameters(), lr=1e-4)
        
    def pretrain(self, expert_data: List, epochs=50, batch_size=256):
        """
        使用专家数据预训练（Behavior Cloning）
        """
        print("="*70)
        print("Phase 1: Pretraining with Expert Data (Behavior Cloning)")
        print("="*70)
        
        # 准备数据
        train_data = expert_data
        
        for epoch in range(epochs):
            # 随机采样batch
            if len(train_data) > batch_size:
                batch = random.sample(train_data, batch_size)
            else:
                batch = train_data
            
            loss = self._train_step(batch)
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {loss:.4f}")
        
        print("Pretraining completed!")
    
    def dagger_iteration(self, train_files: List[str], 
                        num_episodes=5, beta=0.5) -> List:
        """
        执行一次DAgger迭代
        
        Args:
            train_files: 训练文件列表
            num_episodes: 每个文件执行的episode数
            beta: 使用专家动作的概率
        
        Returns:
            new_data: 新收集的数据
        """
        print(f"\nDAgger Iteration (beta={beta:.2f})")
        print("-"*70)
        
        new_data = []
        
        for filepath in train_files[:3]:  # 限制文件数量以加快速度
            print(f"\nProcessing {os.path.basename(filepath)}...")
            
            try:
                parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
                
                # 创建在线专家
                expert = GAExpertOnline(
                    parm_mk, parm_fj, batch_sizes, priority,
                    quick_mode=True, iterations=5, pop_size=5
                )
                
                for episode in range(num_episodes):
                    episode_data = self._rollout(
                        parm_mk, parm_fj, batch_sizes, priority,
                        expert, beta
                    )
                    new_data.extend(episode_data)
                    print(f"  Episode {episode+1}: collected {len(episode_data)} samples")
                    
            except Exception as e:
                print(f"  Error: {e}")
        
        return new_data
    
    def _rollout(self, parm_mk, parm_fj, batch_sizes, priority,
                expert: GAExpertOnline, beta: float) -> List:
        """
        执行一次rollout，收集数据
        
        Args:
            expert: 在线专家
            beta: 使用专家动作的概率
        
        Returns:
            episode_data: 收集的(state_dict, action)对
        """
        env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
        state = env.reset()
        
        episode_data = []
        done = False
        
        while not done:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break
            
            # 构建状态字典
            state_dict = {
                'env_state': env.get_state(),
                'parm_mk': parm_mk,
                'eligible_ops': valid_actions,
                'eligible_machines': list(set(a[2] for a in valid_actions)) if valid_actions else []
            }
            
            # 决定使用专家还是模型
            use_expert = random.random() < beta
            
            if use_expert:
                # 查询专家
                action = expert.get_expert_action(state, valid_actions)
            else:
                # 使用模型
                action = self._get_model_action(env, valid_actions, parm_mk)
            
            if action is None:
                break
            
            # 记录数据（始终使用专家动作作为标签）
            expert_action = expert.get_expert_action(state, valid_actions)
            if expert_action is not None:
                # 保存状态字典和专家动作
                episode_data.append((state_dict, expert_action))
            
            # 执行动作
            state, _, done, info = env.step(action)
        
        return episode_data
    
    def _get_model_action(self, env, valid_actions, parm_mk) -> Tuple:
        """使用模型选择动作"""
        self.model.eval()
        
        with torch.no_grad():
            # 构建状态字典
            state_dict = {
                'env_state': env.get_state(),
                'parm_mk': parm_mk,
                'eligible_ops': valid_actions,
                'eligible_machines': list(set(a[2] for a in valid_actions)) if valid_actions else []
            }
            
            # 前向传播
            op_logits, machine_logits, _, info = self.model(state_dict)
            
            # 选择动作
            selected_op_idx = info['selected_op_idx']
            selected_machine_idx = info['selected_machine_idx']
            
            # 找到对应的动作
            if selected_op_idx < len(valid_actions):
                return valid_actions[selected_op_idx]
            else:
                return valid_actions[0] if valid_actions else None
    
    def _train_step(self, batch: List) -> float:
        """训练一步 - 适配pointer_network的状态字典格式"""
        self.model.train()
        self.optimizer.zero_grad()
        
        total_loss = 0.0
        
        for state_dict, action in batch:
            # state_dict 包含: env_state, parm_mk, eligible_ops, eligible_machines
            # action 是 (job_id, op_idx, machine_id)
            
            job_id, op_idx, machine_id = action
            
            # 前向传播
            op_logits, machine_logits, _, info = self.model(state_dict)
            
            # 找到目标在eligible列表中的索引
            eligible_ops = state_dict['eligible_ops']
            eligible_machines = state_dict['eligible_machines']
            
            # 找到目标工序的索引
            target_op_idx = None
            for i, (ej, eo) in enumerate(eligible_ops):
                if ej == job_id and eo == op_idx:
                    target_op_idx = i
                    break
            
            # 找到目标机器的索引
            target_machine_idx = None
            for i, em in enumerate(eligible_machines):
                if em == machine_id:
                    target_machine_idx = i
                    break
            
            if target_op_idx is not None and target_machine_idx is not None:
                # 计算损失
                op_loss = nn.CrossEntropyLoss()(op_logits.unsqueeze(0), 
                                                torch.tensor([target_op_idx], device=self.device))
                machine_loss = nn.CrossEntropyLoss()(machine_logits.unsqueeze(0),
                                                     torch.tensor([target_machine_idx], device=self.device))
                loss = op_loss + machine_loss
                total_loss += loss.item()
                
                # 反向传播
                loss.backward()
        
        self.optimizer.step()
        
        return total_loss / len(batch) if batch else 0.0
    
    def train(self, expert_data: List, train_files: List[str],
              num_iterations=5, episodes_per_iter=3):
        """
        完整DAgger训练流程
        
        注意：由于expert_data是旧格式（特征向量），而pointer_network需要状态字典，
        我们跳过预训练阶段，直接从DAgger迭代开始收集状态字典格式的数据。
        """
        print("="*70)
        print("DAgger Training (No Pretrain - Format Mismatch)")
        print("="*70)
        print("Note: Skipping BC pretrain due to data format mismatch.")
        print("DAgger will collect state-dict format data from scratch.\n")
        
        # 阶段1：跳过预训练（数据格式不匹配）
        # 直接开始DAgger迭代，从环境中收集状态字典格式的数据
        
        # 阶段2：DAgger迭代
        beta = 0.9  # 初始专家比例（较高，因为模型未预训练）
        
        for iteration in range(num_iterations):
            print(f"\n{'='*70}")
            print(f"DAgger Iteration {iteration+1}/{num_iterations}")
            print(f"{'='*70}")
            
            # 收集新数据
            new_data = self.dagger_iteration(
                train_files, 
                num_episodes=episodes_per_iter,
                beta=beta
            )
            
            print(f"\nCollected {len(new_data)} new samples")
            
            # 合并数据集（跳过expert_data，因为格式不匹配）
            self.dataset.extend(new_data)
            
            # 重新训练
            if len(self.dataset) > 0:
                print(f"Retraining on aggregated dataset ({len(self.dataset)} samples)...")
                # 使用小批量训练
                batch_size = min(256, len(self.dataset))
                for epoch in range(10):  # 每个迭代训练10个epoch
                    if len(self.dataset) > batch_size:
                        batch = random.sample(self.dataset, batch_size)
                    else:
                        batch = self.dataset
                    loss = self._train_step(batch)
                    if (epoch + 1) % 5 == 0:
                        print(f"  Epoch {epoch+1}/10, Loss: {loss:.4f}")
            
            # 衰减beta
            beta *= self.beta_decay
            beta = max(beta, 0.1)  # 保持至少10%的专家动作
            
            # 保存模型
            model_path = os.path.join(
                config.MODEL_SAVE_DIR, 
                f'dagger_iter_{iteration+1}.pt'
            )
            save_model(self.model, model_path, 
                      metrics={'beta': beta, 'dataset_size': len(self.dataset)})
        
        print("\nDAgger training completed!")


class PPOTrainer:
    """
    PPO (Proximal Policy Optimization) 微调
    在IL预训练后使用PPO进行强化学习微调
    """
    
    def __init__(self, model, device='cpu', 
                 lr=3e-4, gamma=0.99, lam=0.95,
                 clip_epsilon=0.2, value_coef=0.5, entropy_coef=0.01):
        """
        Args:
            model: 预训练的策略模型
            lr: 学习率
            gamma: 折扣因子
            lam: GAE lambda
            clip_epsilon: PPO裁剪参数
            value_coef: 价值函数损失系数
            entropy_coef: 熵正则化系数
        """
        self.model = model
        self.device = device
        self.gamma = gamma
        self.lam = lam
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.extractor = StateFeatureExtractor()
    
    def collect_trajectories(self, parm_mk, parm_fj, batch_sizes, priority,
                            num_episodes=10) -> List[Dict]:
        """
        收集轨迹数据
        
        Returns:
            trajectories: 列表，每个元素是一个episode的轨迹
        """
        trajectories = []
        
        for episode in range(num_episodes):
            env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
            state = env.reset()
            
            episode_data = []
            done = False
            
            while not done:
                valid_actions = env.get_valid_actions()
                if not valid_actions:
                    break
                
                # 获取模型输出
                features = self.extractor.extract(state)
                
                with torch.no_grad():
                    features_t = torch.FloatTensor(features).unsqueeze(0).to(self.device)
                    job_logits, machine_logits, value = self.model(features_t)
                    
                    # 采样动作
                    job_probs = torch.softmax(job_logits, dim=-1)
                    machine_probs = torch.softmax(machine_logits, dim=-1)
                    
                    job_id = torch.multinomial(job_probs, 1).item()
                    machine_id = torch.multinomial(machine_probs, 1).item()
                
                # 找到对应的动作
                action = None
                for a in valid_actions:
                    if a[0] == job_id and a[2] == machine_id:
                        action = a
                        break
                
                if action is None:
                    action = valid_actions[0]
                
                # 记录transition
                episode_data.append({
                    'state': features,
                    'action': action,
                    'job_logits': job_logits.cpu(),
                    'machine_logits': machine_logits.cpu(),
                    'value': value.cpu(),
                })
                
                # 执行动作
                state, reward, done, info = env.step(action)
                episode_data[-1]['reward'] = reward
                episode_data[-1]['done'] = done
            
            # 计算returns和advantages
            episode_data = self._compute_gae(episode_data)
            trajectories.extend(episode_data)
        
        return trajectories
    
    def _compute_gae(self, episode_data: List[Dict]) -> List[Dict]:
        """计算GAE（Generalized Advantage Estimation）"""
        # 简化版本：使用简单的回报计算
        returns = []
        R = 0
        
        for transition in reversed(episode_data):
            R = transition['reward'] + self.gamma * R
            returns.insert(0, R)
        
        # 归一化returns
        returns = torch.FloatTensor(returns)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        # 更新transition
        for i, transition in enumerate(episode_data):
            transition['return'] = returns[i]
            transition['advantage'] = returns[i] - transition['value'].item()
        
        return episode_data
    
    def update(self, trajectories: List[Dict], epochs=4, batch_size=64):
        """PPO更新"""
        # 准备数据
        states = torch.FloatTensor([t['state'] for t in trajectories]).to(self.device)
        old_job_logits = torch.stack([t['job_logits'] for t in trajectories]).to(self.device)
        old_machine_logits = torch.stack([t['machine_logits'] for t in trajectories]).to(self.device)
        actions = [t['action'] for t in trajectories]
        returns = torch.FloatTensor([t['return'] for t in trajectories]).to(self.device)
        advantages = torch.FloatTensor([t['advantage'] for t in trajectories]).to(self.device)
        
        # 标准化advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 多轮更新
        for epoch in range(epochs):
            # 随机打乱
            indices = torch.randperm(len(trajectories))
            
            for start in range(0, len(trajectories), batch_size):
                end = start + batch_size
                batch_idx = indices[start:end]
                
                # 获取当前策略输出
                job_logits, machine_logits, values = self.model(states[batch_idx])
                
                # 计算比率
                job_probs = torch.softmax(job_logits, dim=-1)
                machine_probs = torch.softmax(machine_logits, dim=-1)
                
                # 简化：计算策略损失（实际实现需要更复杂的逻辑）
                policy_loss = -advantages[batch_idx].mean()
                value_loss = ((values.squeeze() - returns[batch_idx]) ** 2).mean()
                
                loss = policy_loss + self.value_coef * value_loss
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
    
    def train(self, train_files: List[str], num_iterations=10, 
              episodes_per_iter=5, update_epochs=4):
        """
        PPO训练主循环
        """
        print("="*70)
        print("PPO Fine-tuning")
        print("="*70)
        
        for iteration in range(num_iterations):
            print(f"\nIteration {iteration+1}/{num_iterations}")
            
            # 收集轨迹
            all_trajectories = []
            for filepath in train_files[:2]:  # 限制文件数量
                parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
                trajectories = self.collect_trajectories(
                    parm_mk, parm_fj, batch_sizes, priority,
                    num_episodes=episodes_per_iter
                )
                all_trajectories.extend(trajectories)
            
            print(f"Collected {len(all_trajectories)} transitions")
            
            # 更新策略
            self.update(all_trajectories, epochs=update_epochs)
            
            # 保存模型
            model_path = os.path.join(
                config.MODEL_SAVE_DIR,
                f'ppo_iter_{iteration+1}.pt'
            )
            save_model(self.model, model_path)
        
        print("\nPPO training completed!")


def main():
    """主函数"""
    set_seed(config.SEED)
    
    # 加载专家数据
    expert_data_path = os.path.join(config.TRAIN_DATA_DIR, 'expert_data.pkl')
    if not os.path.exists(expert_data_path):
        print(f"Expert data not found: {expert_data_path}")
        print("Please run data collection first: cd IL/data && python collect.py")
        return
    
    expert_data = load_pickle(expert_data_path)
    print(f"Loaded {len(expert_data)} expert samples")
    
    # 获取训练文件列表
    train_files = []
    for source_name, source_path in config.TRAIN_SOURCES.items():
        if os.path.exists(source_path):
            files = [os.path.join(source_path, f) 
                    for f in os.listdir(source_path) if f.endswith('.fjs')]
            train_files.extend(files[:5])  # 每个源取前5个文件
    
    print(f"Found {len(train_files)} training files")
    
    # 创建模型
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 选择模型类型
    use_pointer = True  # 设置为True使用Pointer Network
    
    if use_pointer:
        model = create_pointer_policy(
            device=device,
            op_feature_dim=16,
            machine_feature_dim=16,
            gnn_hidden_dim=64,
            pointer_hidden_dim=64,
            gnn_layers=3
        )
    else:
        model = create_policy_gnn(
            device=device,
            max_jobs=config.MAX_JOBS,
            max_machines=config.MAX_MACHINES
        )
    
    # DAgger训练
    dagger_trainer = DAggerTrainer(model, device=device, beta_decay=0.8)
    dagger_trainer.train(
        expert_data,
        train_files,
        num_iterations=3,
        episodes_per_iter=2
    )
    
    # PPO微调（可选）
    # ppo_trainer = PPOTrainer(model, device=device)
    # ppo_trainer.train(train_files, num_iterations=5)
    
    print("\nTraining completed!")


if __name__ == '__main__':
    main()
