"""
Test script for DAgger (Dataset Aggregation)
演示DAgger算法的核心思想
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import random
from typing import List, Tuple


def demonstrate_dagger_concept():
    """
    演示DAgger算法的核心概念
    """
    print("="*70)
    print("DAgger Algorithm Demonstration")
    print("="*70)
    
    print("""
DAgger (Dataset Aggregation) 算法流程：

阶段1: 预训练 (Behavior Cloning)
  - 使用专家数据 D_exp 训练初始策略 π_0
  - 目标: 模仿专家行为

阶段2: 迭代聚合 (n iterations)
  对于每个迭代 i:
    a) 使用当前策略 π_i 在环境中执行
       - 以概率 β 使用专家动作
       - 以概率 1-β 使用策略动作
    
    b) 记录遇到的每个状态 s_t
    
    c) 查询专家，获取每个状态的最优动作 a*_t
    
    d) 将 (s_t, a*_t) 加入数据集 D_i
    
    e) 在聚合数据集 D = D_exp ∪ D_1 ∪ ... ∪ D_i 上重新训练策略
    
    f) 衰减 β ← β × decay_rate

关键优势：
- 策略探索的状态空间被专家纠正
- 逐步减少对专家的依赖
- 最终策略可以处理训练时未见过的状态
""")
    
    # 模拟演示
    print("\n" + "="*70)
    print("Simulation Demo")
    print("="*70)
    
    # 模拟参数
    num_iterations = 3
    initial_beta = 0.7
    decay_rate = 0.8
    
    # 模拟数据集
    expert_data_size = 1000
    aggregated_data = expert_data_size
    
    print(f"\nInitial Setup:")
    print(f"  Expert data size: {expert_data_size}")
    print(f"  Initial beta (expert probability): {initial_beta}")
    print(f"  Beta decay rate: {decay_rate}")
    
    beta = initial_beta
    
    for iteration in range(num_iterations):
        print(f"\n{'='*70}")
        print(f"Iteration {iteration + 1}")
        print(f"{'='*70}")
        
        # 模拟rollout
        num_states = random.randint(50, 100)
        expert_actions = int(num_states * beta)
        policy_actions = num_states - expert_actions
        
        print(f"  Rollout with β={beta:.2f}:")
        print(f"    - Visited {num_states} states")
        print(f"    - Expert actions: {expert_actions}")
        print(f"    - Policy actions: {policy_actions}")
        
        # 模拟数据收集
        new_data = num_states
        aggregated_data += new_data
        
        print(f"  Data Aggregation:")
        print(f"    - New samples: {new_data}")
        print(f"    - Total dataset: {aggregated_data}")
        
        # 模拟重训练
        accuracy = 0.6 + 0.1 * (iteration + 1) + random.random() * 0.05
        print(f"  Retraining:")
        print(f"    - Validation accuracy: {accuracy:.2%}")
        
        # 衰减beta
        beta *= decay_rate
        beta = max(beta, 0.1)
    
    print(f"\n{'='*70}")
    print("DAgger Training Completed!")
    print(f"{'='*70}")
    print(f"Final dataset size: {aggregated_data}")
    print(f"Final beta: {beta:.2f}")


def compare_il_rl_dagger():
    """
    比较不同训练范式
    """
    print("\n" + "="*70)
    print("Comparison: BC vs DAgger vs IL+RL")
    print("="*70)
    
    print("""
1. Behavior Cloning (BC)
   ┌─────────────────────────────────────────┐
   │  Expert Data → Train Model → Deploy     │
   └─────────────────────────────────────────┘
   
   优点: 简单，训练稳定
   缺点: 复合误差（Compounding Error），分布偏移

2. DAgger (Dataset Aggregation)
   ┌─────────────────────────────────────────┐
   │  Expert Data → Train Model              │
   │       ↓                                 │
   │  Model Rollout → Query Expert           │
   │       ↓                                 │
   │  Aggregate Data → Retrain               │
   │       ↓ (repeat)                        │
   │  Deploy                                 │
   └─────────────────────────────────────────┘
   
   优点: 减少分布偏移，逐步改进
   缺点: 需要在线专家，计算成本高

3. IL + RL (Pretrain + Finetune)
   ┌─────────────────────────────────────────┐
   │  Expert Data → Pretrain (BC)            │
   │       ↓                                 │
   │  Environment → PPO Finetune             │
   │       ↓                                 │
   │  Deploy                                 │
   └─────────────────────────────────────────┘
   
   优点: 结合两者优势，突破专家上限
   缺点: RL训练不稳定，需要大量交互

推荐策略：
- 先用DAgger收集更多数据
- 再用PPO微调突破专家性能
""")


def demonstrate_online_expert():
    """
    演示在线专家查询的概念
    """
    print("\n" + "="*70)
    print("Online Expert Query Demo")
    print("="*70)
    
    print("""
在DAgger中，当策略遇到新状态时，需要查询专家获取最优动作。

对于FJSP问题，在线专家可以是：

1. GA专家 (当前实现)
   - 从当前状态开始运行GA
   - 返回GA最优调度的第一个动作
   - 优点: 质量高
   - 缺点: 计算慢

2. 启发式专家 (快速备选)
   - 使用启发式规则（如最短加工时间）
   - 优点: 计算快
   - 缺点: 质量较低

3. 混合策略
   - 大部分时候使用启发式
   - 关键状态使用GA
   - 平衡质量和速度
""")
    
    # 模拟时间对比
    print("\nTime Comparison (per query):")
    methods = {
        'GA Expert (quick)': 50,      # 50ms
        'GA Expert (standard)': 200,   # 200ms
        'Heuristic Expert': 1,         # 1ms
        'Random': 0.1                  # 0.1ms
    }
    
    for method, time_ms in methods.items():
        bar = '█' * int(time_ms / 10)
        print(f"  {method:25s}: {time_ms:6.1f}ms {bar}")


def main():
    """主函数"""
    print("\nDAgger Algorithm Demonstration\n")
    
    # 演示1: DAgger概念
    demonstrate_dagger_concept()
    
    # 演示2: 方法对比
    compare_il_rl_dagger()
    
    # 演示3: 在线专家
    demonstrate_online_expert()
    
    print("\n" + "="*70)
    print("To run actual DAgger training:")
    print("  cd IL/train")
    print("  python train_dagger.py")
    print("="*70)


if __name__ == '__main__':
    main()
