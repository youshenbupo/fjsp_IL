"""
Shapley Value-based Reward Calculation for FJSP - Version 2
改进版：解决多目标与Shapley的数学冲突

方案B使用：单目标（Makespan）专用
"""
import numpy as np
import torch
from typing import List, Tuple, Dict, Callable
from copy import deepcopy


class FastShapleyReward:
    """
    快速Shapley Value计算（单目标专用）
    
    针对Makespan单目标优化，简化计算流程
    """
    
    def __init__(self, 
                 n_rollouts: int = 3,  # 减少rollout次数
                 use_fast_heuristic: bool = True):
        """
        Args:
            n_rollouts: Monte Carlo采样次数（减少以节省算力）
            use_fast_heuristic: 使用快速启发式替代完整rollout
        """
        self.n_rollouts = n_rollouts
        self.use_fast_heuristic = use_fast_heuristic
        
        # 统计
        self.stats = {
            'total_computations': 0,
            'avg_time': 0.0
        }
    
    def compute_reward(self, 
                      env, 
                      state: Dict, 
                      action: Tuple,
                      current_time: float,
                      remaining_ops: int) -> float:
        """
        计算Shapley奖励（简化版）
        
        对于单目标Makespan，使用简化的边际贡献估计
        """
        import time
        start = time.time()
        
        if remaining_ops <= 0:
            return 0.0
        
        # 快速启发式：估计当前动作的边际贡献
        if self.use_fast_heuristic:
            reward = self._fast_heuristic_estimate(env, state, action, current_time)
        else:
            reward = self._monte_carlo_estimate(env, state, action, current_time, remaining_ops)
        
        # 更新统计
        elapsed = time.time() - start
        self.stats['total_computations'] += 1
        self.stats['avg_time'] = (
            (self.stats['avg_time'] * (self.stats['total_computations'] - 1) + elapsed)
            / self.stats['total_computations']
        )
        
        return reward
    
    def _fast_heuristic_estimate(self, env, state, action, current_time) -> float:
        """
        快速启发式估计
        
        基于当前状态快速估计动作的边际贡献，避免完整rollout
        """
        job_id, op_idx, machine_id = action
        
        # 获取机器可用时间
        machine_avail = state.get('machine_available_time', [0])[machine_id]
        
        # 获取作业准备时间
        job_ready = state.get('job_ready_time', [0])[job_id]
        
        # 开始时间 = max(机器可用, 作业准备)
        start_time = max(machine_avail, job_ready)
        
        # 简化的加工时间估计（可以从parm_mk获取）
        proc_time = self._estimate_processing_time(env, job_id, op_idx, machine_id)
        
        # 完成时间
        completion_time = start_time + proc_time
        
        # 边际贡献 = 对makespan的减少量（负值越小越好）
        # 如果这个动作能尽早完成，奖励为正
        current_makespan = max(state.get('machine_available_time', [0]))
        
        # 启发式：如果完成时间小于当前makespan，给予正奖励
        if completion_time < current_makespan:
            reward = (current_makespan - completion_time) / max(current_makespan, 1.0)
        else:
            # 惩罚延长makespan的动作
            reward = -0.1
        
        return np.clip(reward, -1.0, 1.0)
    
    def _monte_carlo_estimate(self, env, state, action, current_time, remaining_ops) -> float:
        """Monte Carlo估计（保留但减少采样）"""
        contributions = []
        
        for _ in range(self.n_rollouts):
            # 简化：只比较"执行动作"vs"随机动作"的一次性差异
            v_with = self._quick_rollout(env, state, action, 3)  # 只rollout 3步
            v_without = self._quick_rollout(env, state, None, 3)  # 随机动作
            
            contrib = v_without - v_with  # makespan越小越好
            contributions.append(contrib)
        
        return np.mean(contributions)
    
    def _quick_rollout(self, env, state, action, max_steps):
        """快速rollout（限制步数）"""
        # 简化实现：返回启发式估计
        return self._fast_heuristic_estimate(env, state, action or (0,0,0), 0)
    
    def _estimate_processing_time(self, env, job_id, op_idx, machine_id):
        """估计加工时间"""
        # 简化：返回默认值
        return 10.0
    
    def get_stats(self):
        return self.stats.copy()


class BatchShapleyCalculator:
    """
    批量Shapley计算器
    
    一次性计算一批动作的Shapley值，提高效率
    """
    
    def __init__(self, n_samples: int = 3):
        self.n_samples = n_samples
    
    def compute_batch_rewards(self, 
                             env,
                             state: Dict,
                             actions: List[Tuple],
                             current_time: float) -> List[float]:
        """
        批量计算奖励
        
        对于多个候选动作，快速估计各自的边际贡献
        """
        rewards = []
        
        for action in actions:
            # 使用快速启发式
            estimator = FastShapleyReward(n_rollouts=1, use_fast_heuristic=True)
            reward = estimator.compute_reward(env, state, action, current_time, 10)
            rewards.append(reward)
        
        return rewards


if __name__ == '__main__':
    print("Fast Shapley Reward - Single Objective Version")
    print("Optimized for Makespan-only optimization (Experiment B)")
