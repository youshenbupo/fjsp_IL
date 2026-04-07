"""
PPO Trainer with Shapley Value-based Rewards
使用Shapley Value边际贡献的PPO训练器
"""
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict
from collections import deque

from core.shapley_reward import MonteCarloShapleyReward


class PPOShapleyTrainer:
    """
    PPO训练器（使用Shapley Value作为密集奖励）
    
    核心创新：
    1. 使用Monte Carlo Shapley近似计算每个动作的边际贡献
    2. 将稀疏的回合奖励转换为密集的步骤奖励
    3. 结合GAE进行优势估计
    """
    
    def __init__(self,
                 model,
                 lr: float = 3e-4,
                 gamma: float = 0.99,
                 lambda_gae: float = 0.95,
                 clip_eps: float = 0.2,
                 value_coef: float = 0.5,
                 entropy_coef: float = 0.01,
                 max_grad_norm: float = 0.5,
                 use_shapley: bool = True,
                 shapley_rollouts: int = 5):
        """
        Args:
            model: 策略-价值模型
            lr: 学习率
            gamma: 折扣因子
            lambda_gae: GAE lambda
            clip_eps: PPO裁剪参数
            value_coef: 价值函数系数
            entropy_coef: 熵正则化系数
            max_grad_norm: 梯度裁剪阈值
            use_shapley: 是否使用Shapley奖励
            shapley_rollouts: Shapley估计的rollout次数
        """
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        
        # PPO参数
        self.gamma = gamma
        self.lambda_gae = lambda_gae
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        
        # Shapley奖励
        self.use_shapley = use_shapley
        if use_shapley:
            self.shapley_calculator = MonteCarloShapleyReward(
                n_rollouts=shapley_rollouts,
                use_heuristic_baseline=True
            )
        
        # 统计
        self.stats = {
            'episodes': 0,
            'total_steps': 0,
            'avg_shapley_reward': 0.0,
            'avg_makespan': 0.0
        }
    
    def collect_trajectory(self, env, parm_mk, max_steps: int = 200) -> Dict:
        """
        收集一个完整的轨迹
        
        Returns:
            trajectory: 包含states, actions, rewards, values, log_probs的字典
        """
        states = []
        actions = []
        rewards = []
        values = []
        log_probs = []
        dones = []
        
        state = env.reset()
        done = False
        step = 0
        
        while not done and step < max_steps:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break
            
            state_dict = {'env_state': state, 'parm_mk': parm_mk}
            
            # 获取动作和价值
            with torch.no_grad():
                op_logits, machine_logits, info, value = self.model(state_dict)
                
                # 采样动作
                op_probs = F.softmax(op_logits, dim=0)
                op_idx = torch.multinomial(op_probs, 1).item()
                
                machine_probs = F.softmax(machine_logits, dim=0)
                machine_idx = torch.multinomial(machine_probs, 1).item()
                
                # 计算log概率
                log_prob = (torch.log(op_probs[op_idx] + 1e-8) + 
                           torch.log(machine_probs[machine_idx] + 1e-8))
            
            # 获取实际动作
            eligible_ops = info['eligible_ops']
            eligible_machines = info['eligible_machines']
            
            if op_idx < len(eligible_ops) and machine_idx < len(eligible_machines):
                job_id = eligible_ops[op_idx]
                machine_id = eligible_machines[machine_idx]
                action = (job_id, 0, machine_id)  # op_idx简化处理
            else:
                action = valid_actions[0]
            
            # 执行动作
            next_state, env_reward, done, info_step = env.step(action)
            
            # 计算Shapley奖励（如果启用）
            if self.use_shapley and not done:
                remaining_ops = sum(state['job_remaining_ops'])
                current_makespan = max(state['machine_available_time'])
                
                shapley_reward = self.shapley_calculator.compute_shapley_reward(
                    env, state, action, current_makespan, remaining_ops
                )
            else:
                # 使用环境奖励或稀疏奖励
                shapley_reward = env_reward if done else 0.0
            
            # 存储
            states.append(state_dict)
            actions.append((op_idx, machine_idx))
            rewards.append(shapley_reward)
            values.append(value.item())
            log_probs.append(log_prob.item())
            dones.append(done)
            
            state = next_state
            step += 1
        
        # 计算最终价值
        with torch.no_grad():
            final_value = 0.0 if done else self.model(state_dict)[3].item()
        
        return {
            'states': states,
            'actions': actions,
            'rewards': rewards,
            'values': values + [final_value],
            'log_probs': log_probs,
            'dones': dones,
            'makespan': info_step.get('makespan', 0.0) if done else 0.0
        }
    
    def compute_gae(self, rewards: List[float], values: List[float], 
                   dones: List[bool]) -> Tuple[List[float], List[float]]:
        """
        计算GAE（Generalized Advantage Estimation）
        
        Args:
            rewards: 奖励列表
            values: 价值列表（包括最终价值）
            dones: 终止标志列表
            
        Returns:
            advantages: 优势估计
            returns: 回报估计
        """
        advantages = []
        gae = 0.0
        
        # 从后向前计算
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = values[t + 1]
                next_non_terminal = 1.0 - float(dones[t])
            else:
                next_value = values[t + 1]
                next_non_terminal = 1.0 - float(dones[t])
            
            # TD误差
            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            
            # GAE
            gae = delta + self.gamma * self.lambda_gae * next_non_terminal * gae
            advantages.insert(0, gae)
        
        # 回报 = 优势 + 价值
        returns = [adv + val for adv, val in zip(advantages, values[:-1])]
        
        return advantages, returns
    
    def update(self, trajectories: List[Dict], n_epochs: int = 4, 
              batch_size: int = 32) -> Dict:
        """
        使用收集的轨迹更新策略
        
        Args:
            trajectories: 轨迹列表
            n_epochs: 更新轮数
            batch_size: 批次大小
            
        Returns:
            stats: 训练统计
        """
        # 准备数据
        all_states = []
        all_actions = []
        all_old_log_probs = []
        all_advantages = []
        all_returns = []
        
        for traj in trajectories:
            advantages, returns = self.compute_gae(
                traj['rewards'], traj['values'], traj['dones']
            )
            
            all_states.extend(traj['states'])
            all_actions.extend(traj['actions'])
            all_old_log_probs.extend(traj['log_probs'])
            all_advantages.extend(advantages)
            all_returns.extend(returns)
        
        # 转换为张量
        old_log_probs = torch.FloatTensor(all_old_log_probs)
        advantages = torch.FloatTensor(all_advantages)
        returns = torch.FloatTensor(all_returns)
        
        # 标准化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 多轮更新
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        n_updates = 0
        
        for epoch in range(n_epochs):
            # 随机打乱
            indices = np.random.permutation(len(all_states))
            
            for start in range(0, len(all_states), batch_size):
                end = start + batch_size
                batch_indices = indices[start:end]
                
                batch_loss = 0.0
                batch_policy_loss = 0.0
                batch_value_loss = 0.0
                batch_entropy = 0.0
                
                for idx in batch_indices:
                    state = all_states[idx]
                    action = all_actions[idx]
                    old_log_prob = all_old_log_probs[idx]
                    advantage = advantages[idx]
                    ret = returns[idx]
                    
                    # 前向传播
                    op_logits, machine_logits, info, value = self.model(state)
                    
                    # 计算新的log概率
                    op_idx, machine_idx = action
                    op_probs = F.softmax(op_logits, dim=0)
                    machine_probs = F.softmax(machine_logits, dim=0)
                    
                    new_log_prob = (torch.log(op_probs[op_idx] + 1e-8) + 
                                   torch.log(machine_probs[machine_idx] + 1e-8))
                    
                    # 计算比率
                    ratio = torch.exp(new_log_prob - old_log_prob)
                    
                    # PPO损失
                    surr1 = ratio * advantage
                    surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantage
                    policy_loss = -torch.min(surr1, surr2)
                    
                    # 价值损失
                    value_loss = F.mse_loss(value.squeeze(), ret)
                    
                    # 熵奖励
                    entropy = -(op_probs * torch.log(op_probs + 1e-8)).sum()
                    
                    # 总损失
                    loss = (policy_loss + 
                           self.value_coef * value_loss - 
                           self.entropy_coef * entropy)
                    
                    batch_loss += loss
                    batch_policy_loss += policy_loss.item()
                    batch_value_loss += value_loss.item()
                    batch_entropy += entropy.item()
                
                # 反向传播
                if len(batch_indices) > 0:
                    self.optimizer.zero_grad()
                    batch_loss = batch_loss / len(batch_indices)
                    batch_loss.backward()
                    
                    # 梯度裁剪
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    
                    self.optimizer.step()
                    
                    total_loss += batch_loss.item()
                    total_policy_loss += batch_policy_loss / len(batch_indices)
                    total_value_loss += batch_value_loss / len(batch_indices)
                    total_entropy += batch_entropy / len(batch_indices)
                    n_updates += 1
        
        # 返回统计
        return {
            'loss': total_loss / n_updates if n_updates > 0 else 0.0,
            'policy_loss': total_policy_loss / n_updates if n_updates > 0 else 0.0,
            'value_loss': total_value_loss / n_updates if n_updates > 0 else 0.0,
            'entropy': total_entropy / n_updates if n_updates > 0 else 0.0
        }
    
    def train(self, env, parm_mk, n_iterations: int = 10, 
             trajectories_per_iter: int = 5) -> Dict:
        """
        完整训练流程
        
        Args:
            env: FJSP环境
            parm_mk: FJSP参数
            n_iterations: 迭代次数
            trajectories_per_iter: 每次迭代收集的轨迹数
            
        Returns:
            training_stats: 训练统计
        """
        all_stats = []
        
        for iteration in range(n_iterations):
            print(f"\nIteration {iteration + 1}/{n_iterations}")
            
            # 收集轨迹
            trajectories = []
            for _ in range(trajectories_per_iter):
                traj = self.collect_trajectory(env, parm_mk)
                trajectories.append(traj)
                
                self.stats['episodes'] += 1
                self.stats['total_steps'] += len(traj['rewards'])
                if traj['makespan'] > 0:
                    self.stats['avg_makespan'] = (
                        (self.stats['avg_makespan'] * (self.stats['episodes'] - 1) + 
                         traj['makespan']) / self.stats['episodes']
                    )
            
            # 更新策略
            update_stats = self.update(trajectories)
            all_stats.append(update_stats)
            
            print(f"  Loss: {update_stats['loss']:.4f}, "
                  f"Policy: {update_stats['policy_loss']:.4f}, "
                  f"Value: {update_stats['value_loss']:.4f}")
            print(f"  Avg Makespan: {self.stats['avg_makespan']:.1f}")
        
        return {
            'stats': all_stats,
            'final_stats': self.stats
        }


if __name__ == '__main__':
    print("PPO with Shapley Rewards - Module Test")
    print("This module should be used with a proper FJSP model and environment")
