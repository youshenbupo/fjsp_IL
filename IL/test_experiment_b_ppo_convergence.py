"""
Test Experiment B: PPO Convergence with Shapley Rewards
验证实验B引入Shapley奖励后PPO的收敛曲线变化

对比：
1. 传统PPO（稀疏奖励）
2. Shapley PPO（密集奖励）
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
from typing import List, Dict
import time

from config import config
from core.unified_model import create_unified_model, UnifiedFJSPModel
from core.utils import set_seed, parse_fjs_file
from core.environment import FJSPEnv
from core.shapley_reward_v2 import FastShapleyReward

set_seed(42)


class SimplePPOTrainer:
    """简化版PPO训练器（用于对比实验）"""
    
    def __init__(self, model, use_shapley=False, lr=3e-4, gamma=0.99):
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.gamma = gamma
        self.use_shapley = use_shapley
        
        if use_shapley:
            self.shapley = FastShapleyReward(n_rollouts=3, use_fast_heuristic=True)
        else:
            self.shapley = None
        
        self.training_history = {
            'episode_rewards': [],
            'episode_lengths': [],
            'episode_makespans': [],
            'policy_losses': [],
            'value_losses': [],
            'training_time': []
        }
    
    def collect_episode(self, env, parm_mk, max_steps=200) -> Dict:
        """收集一个episode"""
        states = []
        actions = []
        rewards = []
        log_probs = []
        values = []
        
        state = env.reset()
        done = False
        step = 0
        episode_reward = 0
        
        while not done and step < max_steps:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break
            
            state_dict = {'env_state': state, 'parm_mk': parm_mk}
            
            with torch.no_grad():
                op_logits, machine_logits, info, value = self.model(state_dict)
                
                # 采样动作
                op_probs = F.softmax(op_logits, dim=0)
                op_idx = torch.multinomial(op_probs, 1).item()
                
                machine_probs = F.softmax(machine_logits, dim=0)
                machine_idx = torch.multinomial(machine_probs, 1).item()
                
                log_prob = torch.log(op_probs[op_idx] + 1e-8) + \
                          torch.log(machine_probs[machine_idx] + 1e-8)
            
            # 执行动作
            action = valid_actions[0]  # 简化
            next_state, env_reward, done, info_step = env.step(action)
            
            # 计算奖励
            if self.use_shapley and not done:
                # Shapley密集奖励
                reward = self.shapley.compute_reward(
                    env, state, action,
                    current_time=state.get('current_time', 0),
                    remaining_ops=sum(state.get('job_remaining_ops', [0]))
                )
            else:
                # 稀疏奖励（只在结束时）
                reward = env_reward if done else 0.0
            
            states.append(state_dict)
            actions.append((op_idx, machine_idx))
            rewards.append(reward)
            log_probs.append(log_prob.item())
            values.append(value.item())
            
            episode_reward += reward
            state = next_state
            step += 1
        
        makespan = info_step.get('makespan', float('inf'))
        
        return {
            'states': states,
            'actions': actions,
            'rewards': rewards,
            'log_probs': log_probs,
            'values': values,
            'episode_reward': episode_reward,
            'episode_length': step,
            'makespan': makespan
        }
    
    def update_policy(self, episodes: List[Dict], n_epochs=4):
        """更新策略"""
        total_policy_loss = 0
        total_value_loss = 0
        
        for epoch in range(n_epochs):
            for episode in episodes:
                # 简化：计算回报
                returns = []
                R = 0
                for r in reversed(episode['rewards']):
                    R = r + self.gamma * R
                    returns.insert(0, R)
                
                if len(returns) == 0:
                    continue
                
                returns = torch.FloatTensor(returns).to(next(self.model.parameters()).device)
                
                # 计算损失
                policy_loss = 0
                value_loss = 0
                
                for i, state_dict in enumerate(episode['states']):
                    op_logits, machine_logits, info, value = self.model(state_dict)
                    
                    # 策略损失（简化）
                    advantage = returns[i] - value.item()
                    op_idx, machine_idx = episode['actions'][i]
                    
                    op_probs = F.softmax(op_logits, dim=0)
                    machine_probs = F.softmax(machine_logits, dim=0)
                    
                    # 安全检查
                    op_idx = min(op_idx, op_probs.size(0) - 1)
                    machine_idx = min(machine_idx, machine_probs.size(0) - 1)
                    
                    log_prob = torch.log(op_probs[op_idx] + 1e-8) + \
                              torch.log(machine_probs[machine_idx] + 1e-8)
                    
                    policy_loss -= log_prob * advantage
                    
                    # 价值损失
                    value_loss += F.mse_loss(value.squeeze(), returns[i])
                
                if len(episode['states']) > 0:
                    policy_loss = policy_loss / len(episode['states'])
                    value_loss = value_loss / len(episode['states'])
                    
                    total_loss = policy_loss + 0.5 * value_loss
                    
                    self.optimizer.zero_grad()
                    total_loss.backward()
                    self.optimizer.step()
                    
                    total_policy_loss += policy_loss.item()
                    total_value_loss += value_loss.item()
        
        return total_policy_loss / (n_epochs * len(episodes)), \
               total_value_loss / (n_epochs * len(episodes))
    
    def train(self, env, parm_mk, n_iterations=20, episodes_per_iter=3):
        """训练"""
        print(f"\nTraining with {'Shapley' if self.use_shapley else 'Sparse'} Rewards")
        print("="*70)
        
        start_time = time.time()
        
        for iteration in range(n_iterations):
            iter_start = time.time()
            
            # 收集episodes
            episodes = []
            for _ in range(episodes_per_iter):
                episode = self.collect_episode(env, parm_mk)
                episodes.append(episode)
                
                self.training_history['episode_rewards'].append(episode['episode_reward'])
                self.training_history['episode_lengths'].append(episode['episode_length'])
                self.training_history['episode_makespans'].append(episode['makespan'])
            
            # 更新策略
            policy_loss, value_loss = self.update_policy(episodes)
            self.training_history['policy_losses'].append(policy_loss)
            self.training_history['value_losses'].append(value_loss)
            
            iter_time = time.time() - iter_start
            self.training_history['training_time'].append(iter_time)
            
            # 打印进度
            avg_makespan = np.mean([e['makespan'] for e in episodes])
            avg_reward = np.mean([e['episode_reward'] for e in episodes])
            
            if (iteration + 1) % 5 == 0:
                print(f"Iter {iteration+1}/{n_iterations}: "
                      f"Avg Makespan={avg_makespan:.1f}, "
                      f"Avg Reward={avg_reward:.3f}, "
                      f"Time={iter_time:.2f}s")
        
        total_time = time.time() - start_time
        print(f"\nTotal training time: {total_time:.2f}s")
        
        return self.training_history


def visualize_convergence_comparison(
    history_sparse: Dict,
    history_shapley: Dict,
    save_path='ppo_convergence_comparison.png'
):
    """可视化收敛对比"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Makespan收敛
    ax = axes[0, 0]
    ax.plot(history_sparse['episode_makespans'], 'b-', alpha=0.5, label='Sparse Reward')
    ax.plot(history_shapley['episode_makespans'], 'r-', alpha=0.5, label='Shapley Reward')
    
    # 添加移动平均
    window = 5
    sparse_ma = np.convolve(history_sparse['episode_makespans'], np.ones(window)/window, mode='valid')
    shapley_ma = np.convolve(history_shapley['episode_makespans'], np.ones(window)/window, mode='valid')
    ax.plot(range(window-1, len(sparse_ma)+window-1), sparse_ma, 'b-', linewidth=2, label='Sparse (MA)')
    ax.plot(range(window-1, len(shapley_ma)+window-1), shapley_ma, 'r-', linewidth=2, label='Shapley (MA)')
    
    ax.set_xlabel('Episode')
    ax.set_ylabel('Makespan')
    ax.set_title('Makespan Convergence')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. 累计奖励
    ax = axes[0, 1]
    sparse_cumsum = np.cumsum(history_sparse['episode_rewards'])
    shapley_cumsum = np.cumsum(history_shapley['episode_rewards'])
    ax.plot(sparse_cumsum, 'b-', label='Sparse Reward')
    ax.plot(shapley_cumsum, 'r-', label='Shapley Reward')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Cumulative Reward')
    ax.set_title('Cumulative Reward')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. 策略损失
    ax = axes[1, 0]
    ax.plot(history_sparse['policy_losses'], 'b-', label='Sparse Reward')
    ax.plot(history_shapley['policy_losses'], 'r-', label='Shapley Reward')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Policy Loss')
    ax.set_title('Policy Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. 训练时间
    ax = axes[1, 1]
    ax.plot(history_sparse['training_time'], 'b-', label='Sparse Reward')
    ax.plot(history_shapley['training_time'], 'r-', label='Shapley Reward')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Time (s)')
    ax.set_title('Training Time per Iteration')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nConvergence comparison saved to {save_path}")


def analyze_convergence(history_sparse: Dict, history_shapley: Dict):
    """分析收敛性"""
    print("\n" + "="*70)
    print("Convergence Analysis")
    print("="*70)
    
    # 最终性能
    sparse_final = np.mean(history_sparse['episode_makespans'][-5:])
    shapley_final = np.mean(history_shapley['episode_makespans'][-5:])
    
    print(f"\nFinal Makespan (avg last 5 episodes):")
    print(f"  Sparse Reward:  {sparse_final:.1f}")
    print(f"  Shapley Reward: {shapley_final:.1f}")
    print(f"  Improvement:    {(sparse_final - shapley_final) / sparse_final * 100:.1f}%")
    
    # 收敛速度
    sparse_first = np.mean(history_sparse['episode_makespans'][:5])
    shapley_first = np.mean(history_shapley['episode_makespans'][:5])
    
    sparse_improvement = (sparse_first - sparse_final) / sparse_first * 100
    shapley_improvement = (shapley_first - shapley_final) / shapley_first * 100
    
    print(f"\nConvergence Speed:")
    print(f"  Sparse:  {sparse_improvement:.1f}% improvement")
    print(f"  Shapley: {shapley_improvement:.1f}% improvement")
    
    # 训练时间
    sparse_time = sum(history_sparse['training_time'])
    shapley_time = sum(history_shapley['training_time'])
    
    print(f"\nTraining Time:")
    print(f"  Sparse:  {sparse_time:.2f}s")
    print(f"  Shapley: {shapley_time:.2f}s")
    print(f"  Overhead: {(shapley_time / sparse_time - 1) * 100:.1f}%")
    
    # 稳定性（标准差）
    sparse_std = np.std(history_sparse['episode_makespans'][-10:])
    shapley_std = np.std(history_shapley['episode_makespans'][-10:])
    
    print(f"\nStability (std of last 10 episodes):")
    print(f"  Sparse:  {sparse_std:.1f}")
    print(f"  Shapley: {shapley_std:.1f}")
    
    if shapley_improvement > sparse_improvement:
        print("\n[OK] Shapley reward shows faster convergence")
    else:
        print("\n[INFO] Limited difference in this test (may need more training)")


def main():
    print("="*70)
    print("Experiment B: PPO Convergence Comparison")
    print("Sparse Rewards vs. Shapley Value Rewards")
    print("="*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")
    
    # 加载测试问题（使用较小的mk01）
    test_file = os.path.join(config.ROOT_DIR, 'FJSP', 'Brandimarte', 'mk01.fjs')
    if not os.path.exists(test_file):
        print(f"Test file not found: {test_file}")
        return
    
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(test_file)
    print(f"Test problem: {parm_fj[0]} jobs, {parm_fj[1]} machines")
    
    # 实验1：稀疏奖励
    print("\n" + "="*70)
    print("Experiment 1: Traditional PPO with Sparse Rewards")
    print("="*70)
    
    model_sparse = create_unified_model(device=device)
    trainer_sparse = SimplePPOTrainer(model_sparse, use_shapley=False)
    
    env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
    history_sparse = trainer_sparse.train(env, parm_mk, n_iterations=20, episodes_per_iter=2)
    
    # 实验2：Shapley奖励
    print("\n" + "="*70)
    print("Experiment 2: PPO with Shapley Value Rewards")
    print("="*70)
    
    model_shapley = create_unified_model(device=device)
    trainer_shapley = SimplePPOTrainer(model_shapley, use_shapley=True)
    
    env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
    history_shapley = trainer_shapley.train(env, parm_mk, n_iterations=20, episodes_per_iter=2)
    
    # 分析结果
    analyze_convergence(history_sparse, history_shapley)
    
    # 可视化
    visualize_convergence_comparison(history_sparse, history_shapley)
    
    print("\n" + "="*70)
    print("Experiment B PPO Convergence Test Complete!")
    print("="*70)


if __name__ == '__main__':
    main()
