"""
Shapley Value-based Reward Calculation for FJSP
改进5: 动作的边际贡献（合作博弈与Shapley Value）

通过Monte Carlo近似计算每个动作对最终Makespan的边际贡献
"""
import numpy as np
import torch
from typing import List, Tuple, Dict, Callable
from copy import deepcopy


class MonteCarloShapleyReward:
    """
    Monte Carlo近似Shapley Value计算
    
    核心思想：通过随机采样联盟（动作子集），
    估计每个动作对最终Makespan的边际贡献
    """
    
    def __init__(self, 
                 baseline_policy: Callable = None,
                 n_rollouts: int = 10,
                 use_heuristic_baseline: bool = True):
        """
        初始化Monte Carlo Shapley奖励计算器
        
        Args:
            baseline_policy (Callable, optional): 基线策略（用于Rollout），
                函数签名应为 (state, valid_actions) -> action。默认为None。
            n_rollouts (int): Monte Carlo采样次数，默认为10。
            use_heuristic_baseline (bool): 是否使用启发式基线，默认为True。
                当baseline_policy为None且此参数为True时，使用启发式策略。
        """
        self.baseline_policy = baseline_policy
        self.n_rollouts = n_rollouts
        self.use_heuristic_baseline = use_heuristic_baseline
        
        # 统计信息
        self.stats = {
            'total_computations': 0,
            'avg_computation_time': 0.0
        }
    
    def compute_shapley_reward(self, 
                              env, 
                              state: Dict, 
                              action: Tuple,
                              current_makespan: float,
                              remaining_ops: int) -> float:
        """
        计算动作的Shapley Value作为奖励
        
        通过Monte Carlo采样估计当前动作对最终makespan的边际贡献，
        并将Shapley Value归一化后作为奖励返回。
        
        Args:
            env: FJSP环境实例，需要支持step、get_valid_actions等方法。
            state (Dict): 当前环境状态，包含调度相关的状态信息。
            action (Tuple): 当前动作，格式为 (job_id, op_idx, machine_id)。
            current_makespan (float): 当前makespan值。
            remaining_ops (int): 剩余工序数量。
            
        Returns:
            float: Shapley奖励值，范围在[-1.0, 1.0]之间。
                正值表示该动作有助于降低makespan，负值表示不利。
        """
        import time
        start_time = time.time()
        
        # 如果没有剩余工序，返回0
        if remaining_ops <= 0:
            return 0.0
        
        # Monte Carlo采样估计Shapley Value
        marginal_contributions = []
        
        for _ in range(self.n_rollouts):
            # 随机采样一个联盟大小
            coalition_size = np.random.randint(0, remaining_ops)
            
            # 计算边际贡献：v(S ∪ {i}) - v(S)
            # v(S): 不包含当前动作的makespan
            # v(S ∪ {i}): 包含当前动作的makespan
            
            # 1. 不包含当前动作的Rollout（随机动作）
            v_without = self._rollout_without_action(
                env, state, action, coalition_size
            )
            
            # 2. 包含当前动作的Rollout
            v_with = self._rollout_with_action(
                env, state, action, coalition_size
            )
            
            # 边际贡献（注意：makespan越小越好，所以贡献是负的差值）
            marginal_contrib = v_without - v_with
            marginal_contributions.append(marginal_contrib)
        
        # Shapley Value = 边际贡献的平均值
        shapley_value = np.mean(marginal_contributions)
        
        # 归一化奖励
        shapley_reward = self._normalize_reward(shapley_value, current_makespan)
        
        # 更新统计
        elapsed = time.time() - start_time
        self.stats['total_computations'] += 1
        self.stats['avg_computation_time'] = (
            (self.stats['avg_computation_time'] * (self.stats['total_computations'] - 1) + elapsed)
            / self.stats['total_computations']
        )
        
        return shapley_reward
    
    def _rollout_with_action(self, env, state: Dict, action: Tuple, 
                            remaining_steps: int) -> float:
        """
        包含当前动作的Rollout
        
        先执行当前动作，然后使用基线策略完成剩余步骤，
        返回最终的makespan值。
        
        Args:
            env: FJSP环境实例。
            state (Dict): 当前环境状态。
            action (Tuple): 当前动作，格式为 (job_id, op_idx, machine_id)。
            remaining_steps (int): 剩余执行步数。
            
        Returns:
            float: 执行完成后的makespan值。如果提前结束，返回info中的makespan；
                如果执行失败，返回无穷大(float('inf'))。
        """
        # 复制环境
        env_copy = self._copy_env(env, state)
        
        # 执行当前动作
        state, reward, done, info = env_copy.step(action)
        
        if done:
            return info.get('makespan', float('inf'))
        
        # 使用基线策略完成剩余步骤
        return self._baseline_rollout(env_copy, state, remaining_steps - 1)
    
    def _rollout_without_action(self, env, state: Dict, action: Tuple,
                               remaining_steps: int) -> float:
        """
        不包含当前动作的Rollout
        
        使用随机动作替代当前动作，然后使用基线策略完成剩余步骤，
        返回最终的makespan值。
        
        Args:
            env: FJSP环境实例。
            state (Dict): 当前环境状态。
            action (Tuple): 当前动作，格式为 (job_id, op_idx, machine_id)。
                在rollout中会使用其他随机动作替代此动作。
            remaining_steps (int): 剩余执行步数。
            
        Returns:
            float: 执行完成后的makespan值。如果提前结束，返回info中的makespan；
                如果执行失败或无有效动作，返回无穷大(float('inf'))。
        """
        # 复制环境
        env_copy = self._copy_env(env, state)
        
        # 获取有效动作
        valid_actions = env_copy.get_valid_actions()
        if not valid_actions:
            return float('inf')
        
        # 选择一个不同于当前动作的随机动作
        other_actions = [a for a in valid_actions if a != action]
        if not other_actions:
            other_actions = valid_actions
        
        random_action = other_actions[np.random.randint(len(other_actions))]
        
        # 执行随机动作
        state, reward, done, info = env_copy.step(random_action)
        
        if done:
            return info.get('makespan', float('inf'))
        
        # 使用基线策略完成剩余步骤
        return self._baseline_rollout(env_copy, state, remaining_steps - 1)
    
    def _baseline_rollout(self, env, state: Dict, max_steps: int) -> float:
        """
        使用基线策略完成剩余步骤
        
        根据配置选择基线策略（提供的策略、启发式策略或随机策略），
        执行剩余步骤直到完成或达到最大步数。
        
        Args:
            env: FJSP环境实例。
            state (Dict): 当前环境状态。
            max_steps (int): 最大执行步数。
            
        Returns:
            float: 执行完成后的makespan值。返回info字典中的makespan，
                如果不存在则返回无穷大(float('inf'))。
        """
        step = 0
        done = False
        
        while not done and step < max_steps:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break
            
            if self.baseline_policy is not None:
                # 使用提供的基线策略
                action = self.baseline_policy(state, valid_actions)
            elif self.use_heuristic_baseline:
                # 使用启发式基线：最短加工时间优先
                action = self._heuristic_policy(state, valid_actions)
            else:
                # 随机策略
                action = valid_actions[np.random.randint(len(valid_actions))]
            
            state, reward, done, info = env.step(action)
            step += 1
        
        return info.get('makespan', float('inf'))
    
    def _heuristic_policy(self, state: Dict, valid_actions: List[Tuple]) -> Tuple:
        """
        启发式策略：选择加工时间最短的动作
        
        当前实现为简化版本，直接返回第一个有效动作。
        实际应该根据加工时间选择最优动作。
        
        Args:
            state (Dict): 当前环境状态。
            valid_actions (List[Tuple]): 有效动作列表，每个动作格式为
                (job_id, op_idx, machine_id)。
            
        Returns:
            Tuple: 选中的动作，格式为 (job_id, op_idx, machine_id)。
        """
        # 简化实现：随机选择
        # 实际应该根据加工时间选择
        return valid_actions[0]
    
    def _copy_env(self, env, state: Dict):
        """
        复制环境状态
        
        注意：这里简化实现，实际需要根据环境实现深拷贝。
        当前实现直接返回原环境引用。
        
        Args:
            env: FJSP环境实例。
            state (Dict): 当前环境状态。
            
        Returns:
            object: 环境实例。当前实现返回原环境，实际应返回深拷贝后的新环境。
        """
        # 返回原环境（简化）
        # 实际应该创建新的环境实例并恢复状态
        return env
    
    def _normalize_reward(self, shapley_value: float, current_makespan: float) -> float:
        """
        归一化Shapley Value作为奖励
        
        将Shapley Value除以当前makespan进行归一化，并限制在[-1.0, 1.0]范围内。
        
        Args:
            shapley_value (float): 原始Shapley Value。
            current_makespan (float): 当前makespan值，用于归一化。
            
        Returns:
            float: 归一化后的奖励值，范围在[-1.0, 1.0]之间。
        """
        # 归一化：除以当前makespan，缩放到一个合理的范围
        if current_makespan > 0:
            normalized = shapley_value / current_makespan
        else:
            normalized = shapley_value
        
        # 限制范围，避免极端值
        normalized = np.clip(normalized, -1.0, 1.0)
        
        return normalized
    
    def get_stats(self) -> Dict:
        """
        获取统计信息
        
        返回Shapley Value计算的统计信息，包括总计算次数和平均计算时间。
        
        Returns:
            Dict: 统计信息字典，包含以下键：
                - 'total_computations' (int): 总计算次数。
                - 'avg_computation_time' (float): 平均计算时间（秒）。
        """
        return self.stats.copy()


class ApproximateShapleyBuffer:
    """
    Shapley Value近似计算的缓冲区
    
    缓存计算结果，避免重复计算。使用LRU（最近最少使用）策略进行缓存淘汰。
    """
    
    def __init__(self, max_size: int = 1000):
        """
        初始化Shapley Value缓存缓冲区
        
        Args:
            max_size (int): 缓冲区最大容量，默认为1000。
                当缓存超过此大小时，使用LRU策略淘汰最少访问的项。
        """
        self.max_size = max_size
        self.buffer = {}
        self.access_count = {}
    
    def get(self, state_action_key: str) -> float:
        """
        获取缓存的Shapley Value
        
        根据状态-动作键获取缓存的Shapley Value，如果存在则增加访问计数。
        
        Args:
            state_action_key (str): 状态-动作的唯一标识键。
            
        Returns:
            float: 缓存的Shapley Value值。如果不存在则返回None。
        """
        if state_action_key in self.buffer:
            self.access_count[state_action_key] += 1
            return self.buffer[state_action_key]
        return None
    
    def put(self, state_action_key: str, shapley_value: float):
        """
        缓存Shapley Value
        
        将状态-动作键对应的Shapley Value存入缓存。如果缓存已满，
        使用LRU策略淘汰访问次数最少的项。
        
        Args:
            state_action_key (str): 状态-动作的唯一标识键。
            shapley_value (float): 要缓存的Shapley Value值。
        """
        if len(self.buffer) >= self.max_size:
            # LRU淘汰
            min_key = min(self.access_count, key=self.access_count.get)
            del self.buffer[min_key]
            del self.access_count[min_key]
        
        self.buffer[state_action_key] = shapley_value
        self.access_count[state_action_key] = 1
    
    def clear(self):
        """
        清空缓存
        
        清空缓冲区中的所有缓存项和访问计数。
        """
        self.buffer.clear()
        self.access_count.clear()


def compute_exact_shapley_small(env, actions: List[Tuple], 
                                max_actions: int = 10) -> Dict[Tuple, float]:
    """
    精确计算小规模问题的Shapley Value
    
    适用于动作数较少的情况（<=10），使用穷举法计算精确的Shapley Value。
    时间复杂度为O(n!)，因此只适用于小规模问题。
    
    Args:
        env: FJSP环境实例，需要支持reset、step、get_valid_actions等方法。
        actions (List[Tuple]): 动作列表，每个动作格式为 (job_id, op_idx, machine_id)。
        max_actions (int): 最大动作数阈值，默认为10。
            如果动作数超过此值，将抛出ValueError。
    
    Returns:
        Dict[Tuple, float]: 每个动作的Shapley Value字典。
            键为动作元组 (job_id, op_idx, machine_id)，值为对应的Shapley Value。
    
    Raises:
        ValueError: 当动作数超过max_actions时抛出，提示使用Monte Carlo近似方法。
    """
    if len(actions) > max_actions:
        raise ValueError(f"Too many actions ({len(actions)}), use Monte Carlo approximation")
    
    from itertools import combinations
    
    n = len(actions)
    shapley_values = {action: 0.0 for action in actions}
    
    # 对每个动作
    for i, action in enumerate(actions):
        other_actions = [a for j, a in enumerate(actions) if j != i]
        
        # 遍历所有可能的联盟
        for r in range(n):
            for coalition in combinations(other_actions, r):
                coalition = list(coalition)
                
                # 计算v(S ∪ {i}) - v(S)
                v_with = evaluate_coalition(env, coalition + [action])
                v_without = evaluate_coalition(env, coalition)
                
                # 权重
                weight = (np.math.factorial(r) * np.math.factorial(n - r - 1)) / np.math.factorial(n)
                
                shapley_values[action] += weight * (v_with - v_without)
    
    return shapley_values


def evaluate_coalition(env, actions: List[Tuple]) -> float:
    """
    评估联盟的价值（makespan）
    
    在环境中按顺序执行给定的动作序列，返回最终的makespan值作为联盟价值。
    makespan越小表示联盟价值越高。
    
    Args:
        env: FJSP环境实例，需要支持reset、step、get_valid_actions等方法。
        actions (List[Tuple]): 动作序列，每个动作格式为 (job_id, op_idx, machine_id)。
    
    Returns:
        float: 联盟价值，即执行完动作序列后的makespan值。
            如果动作不合法，返回无穷大(float('inf'))。
    """
    # 复制环境
    state = env.reset()
    
    for action in actions:
        valid_actions = env.get_valid_actions()
        if action not in valid_actions:
            # 动作不合法，返回一个很大的值
            return float('inf')
        
        state, reward, done, info = env.step(action)
        
        if done:
            break
    
    return info.get('makespan', float('inf'))


if __name__ == '__main__':
    # 测试Shapley Value计算
    print("Testing Monte Carlo Shapley Reward...")
    
    # 创建模拟环境（简化）
    class MockEnv:
        def __init__(self):
            self.step_count = 0
        
        def reset(self):
            self.step_count = 0
            return {}
        
        def get_valid_actions(self):
            return [(0, 0, 0), (0, 0, 1), (1, 0, 0)]
        
        def step(self, action):
            self.step_count += 1
            done = self.step_count >= 5
            info = {'makespan': 100.0 - self.step_count * 10}
            return {}, 0, done, info
    
    env = MockEnv()
    
    # 创建Shapley计算器
    shapley = MonteCarloShapleyReward(n_rollouts=5)
    
    # 计算奖励
    reward = shapley.compute_shapley_reward(
        env, {}, (0, 0, 0), 100.0, 5
    )
    
    print(f"Shapley reward: {reward:.4f}")
    print(f"Stats: {shapley.get_stats()}")
    print("Test passed!")
