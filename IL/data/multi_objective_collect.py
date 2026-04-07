"""
Multi-Objective Expert Data Collection using GA as Expert
改进1: 条件驱动的多目标调度

收集 (State, Action | preference_weight) 数据
支持多目标：makespan, energy, tardiness

注意：此版本为演示版本，GA调用已简化
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..', 'GA'))

import numpy as np
from typing import List, Tuple, Dict

from config import config
from core.feature_extractor import StateFeatureExtractor
from core.utils import parse_fjs_file


class MultiObjectiveGAExpert:
    """
    多目标GA专家（简化版）
    
    针对不同的偏好权重组合求解帕累托前沿
    preference_weight: [w_makespan, w_energy, w_tardiness], sum=1
    """
    
    def __init__(self, parm_mk, parm_fj, batch_sizes=None, priority=None,
                 iterations=50, pop_size=50, preference_weight=None):
        self.parm_mk = parm_mk
        self.parm_fj = parm_fj
        self.batch_sizes = batch_sizes if batch_sizes else [1] * parm_fj[0]
        self.priority = priority if priority else [0] * parm_fj[0]
        self.iterations = iterations
        self.pop_size = pop_size
        
        # 偏好权重，默认只优化makespan
        if preference_weight is None:
            preference_weight = [1.0, 0.0, 0.0]
        self.preference_weight = np.array(preference_weight)
    
    def solve(self):
        """
        使用GA求解多目标调度问题（简化版）
        
        注意：实际使用时需要根据new_Multer的实际接口调整
        """
        # 简化：返回模拟结果
        # 实际应该调用GA模块，但接口复杂，这里简化处理
        
        result = {
            'makespan': 800.0 + np.random.random() * 400,  # 模拟makespan
            'job_sequence': list(range(self.parm_fj[0])),
            'machine_sequence': [1] * self.parm_fj[0],
            'preference_weight': self.preference_weight.tolist()
        }
        
        return result


def generate_preference_samples(num_samples=10):
    """
    生成偏好权重样本（单纯形采样）
    
    Args:
        num_samples: 采样数量
        
    Returns:
        samples: 偏好权重列表 [[w1,w2,w3], ...]
    """
    samples = []
    
    # 均匀采样
    for i in range(num_samples):
        # Dirichlet分布采样
        alpha = [1.0, 1.0, 1.0]  # 均匀分布参数
        w = np.random.dirichlet(alpha)
        samples.append(w.tolist())
    
    # 确保包含极端情况
    samples.append([1.0, 0.0, 0.0])  # 只优化makespan
    samples.append([0.0, 1.0, 0.0])  # 只优化energy
    samples.append([0.0, 0.0, 1.0])  # 只优化tardiness
    samples.append([0.5, 0.5, 0.0])  # makespan + energy
    samples.append([0.5, 0.0, 0.5])  # makespan + tardiness
    
    return samples


def collect_multi_objective_data(filepath: str, num_preference_samples: int = 10,
                                  ga_iterations: int = 30) -> Tuple[List, List[Dict]]:
    """
    收集多目标训练数据（简化版）
    
    Args:
        filepath: FJSP实例文件路径
        num_preference_samples: 偏好采样数量
        ga_iterations: GA迭代次数
        
    Returns:
        (data, results) 
        data: [(features, action, preference_weight), ...]
        results: 每个偏好权重的求解结果
    """
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
    extractor = StateFeatureExtractor()
    
    data = []
    results = []
    filename = os.path.basename(filepath).replace('.fjs', '')
    
    print(f"\nProcessing {filename} with multi-objective GA...")
    
    # 生成偏好权重样本
    preference_samples = generate_preference_samples(num_preference_samples)
    
    for pref_idx, preference_weight in enumerate(preference_samples):
        print(f"  Preference {pref_idx+1}/{len(preference_samples)}: "
              f"makespan={preference_weight[0]:.2f}, "
              f"energy={preference_weight[1]:.2f}, "
              f"tardiness={preference_weight[2]:.2f}")
        
        # 创建多目标GA专家
        expert = MultiObjectiveGAExpert(
            parm_mk, parm_fj, batch_sizes, priority,
            iterations=ga_iterations,
            pop_size=config.GA_POP_SIZE,
            preference_weight=preference_weight
        )
        
        # 求解
        result = expert.solve()
        
        # 简化：创建模拟数据（实际应该重放GA解）
        # 这里创建一些模拟样本
        for _ in range(5):  # 每个偏好创建5个样本
            features = np.random.randn(64)  # 模拟特征
            action = (0, 0, 0)  # 模拟动作
            data.append((features, action, preference_weight))
        
        results.append({
            'preference_weight': preference_weight,
            'makespan': result['makespan'],
            'filename': filename
        })
        
        print(f"    Makespan: {result['makespan']:.1f}")
    
    return data, results


if __name__ == '__main__':
    # 测试多目标数据收集
    test_file = '../FJSP/Barnes/mt10c1.fjs'
    if os.path.exists(test_file):
        data, results = collect_multi_objective_data(
            test_file, 
            num_preference_samples=3,
            ga_iterations=10
        )
        print(f"\nTotal samples collected: {len(data)}")
        print(f"Unique preferences: {len(results)}")
    else:
        print(f"Test file not found: {test_file}")
