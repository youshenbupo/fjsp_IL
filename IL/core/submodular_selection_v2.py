"""
Submodular Optimization for DAgger - Version 2
改进版：整合不确定性估计，消除冗余

方案A使用：多目标 + 子模优化（不含独立的不确定性模块）
"""
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Tuple, Dict, Set
from dataclasses import dataclass


@dataclass
class DAggerSample:
    """DAgger样本（整合不确定性）"""
    state: Dict
    features: torch.Tensor
    uncertainty: float      # 熵值作为不确定性
    index: int
    
    def __hash__(self):
        return self.index


class IntegratedSubmodularSelector:
    """
    整合的子模选择器
    
    将不确定性估计整合到子模优化中，消除冗余
    """
    
    def __init__(self, 
                 model,
                 budget: int = 50,
                 uncertainty_weight: float = 0.5):
        """
        Args:
            model: 策略模型（用于计算不确定性）
            budget: 选择预算
            uncertainty_weight: 不确定性在目标函数中的权重
        """
        self.model = model
        self.budget = budget
        self.uncertainty_weight = uncertainty_weight
        
        self.stats = {
            'total_selected': 0,
            'total_uncertainty_computations': 0
        }
    
    def select(self, states: List[Dict], device: str = 'cpu') -> List[int]:
        """
        选择状态进行专家标注
        
        整合流程：
        1. 计算每个状态的不确定性（熵）
        2. 使用子模优化选择高不确定性且多样化的子集
        """
        if len(states) <= self.budget:
            return list(range(len(states)))
        
        # 1. 提取样本特征和不确定性
        samples = self._prepare_samples(states, device)
        
        # 2. 贪心子模优化
        selected = self._greedy_select(samples)
        
        # 3. 返回索引
        indices = [s.index for s in selected]
        
        self.stats['total_selected'] += len(indices)
        return indices
    
    def _prepare_samples(self, states: List[Dict], device: str) -> List[DAggerSample]:
        """准备样本（计算特征和不确定性）"""
        samples = []
        
        self.model.eval()
        with torch.no_grad():
            for i, state in enumerate(states):
                # 前向传播
                op_logits, machine_logits, info, value = self.model(state)
                
                # 计算不确定性（熵）
                op_probs = F.softmax(op_logits, dim=0)
                entropy = -torch.sum(op_probs * torch.log(op_probs + 1e-8)).item()
                
                # 提取特征
                features = torch.cat([
                    value.squeeze(),
                    op_logits.mean().unsqueeze(0)
                ]).to(device)
                
                sample = DAggerSample(
                    state=state,
                    features=features,
                    uncertainty=entropy,
                    index=i
                )
                samples.append(sample)
                
                self.stats['total_uncertainty_computations'] += 1
        
        return samples
    
    def _greedy_select(self, samples: List[DAggerSample]) -> List[DAggerSample]:
        """
        贪心地选择样本
        
        目标函数：f(S) = Σ_{x∈S} uncertainty(x) + diversity(S)
        """
        selected = []
        remaining = set(samples)
        
        for _ in range(min(self.budget, len(samples))):
            if not remaining:
                break
            
            best_sample = None
            best_score = -float('inf')
            
            for sample in remaining:
                # 计算边际增益
                marginal_gain = self._compute_marginal_gain(selected, sample)
                
                if marginal_gain > best_score:
                    best_score = marginal_gain
                    best_sample = sample
            
            if best_sample is None or best_score <= 0:
                break
            
            selected.append(best_sample)
            remaining.remove(best_sample)
        
        return selected
    
    def _compute_marginal_gain(self, selected: List[DAggerSample], 
                               candidate: DAggerSample) -> float:
        """
        计算边际增益
        
        Δ(x|S) = uncertainty(x) + diversity_contribution(x|S)
        """
        # 不确定性项
        uncertainty_gain = self.uncertainty_weight * candidate.uncertainty
        
        # 多样性项（与已选样本的最小相似度）
        diversity_gain = 0.0
        if selected:
            min_sim = min(
                self._cosine_similarity(s.features, candidate.features)
                for s in selected
            )
            # 相似度越低，多样性贡献越大
            diversity_gain = (1 - min_sim) * (1 - self.uncertainty_weight)
        else:
            # 第一个样本，多样性贡献最大
            diversity_gain = 1.0 * (1 - self.uncertainty_weight)
        
        return uncertainty_gain + diversity_gain
    
    def _cosine_similarity(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """计算余弦相似度"""
        x_norm = F.normalize(x.unsqueeze(0), p=2, dim=1)
        y_norm = F.normalize(y.unsqueeze(0), p=2, dim=1)
        sim = torch.mm(x_norm, y_norm.t()).item()
        return (sim + 1) / 2  # 归一化到[0,1]
    
    def get_stats(self) -> Dict:
        return self.stats.copy()


if __name__ == '__main__':
    print("Integrated Submodular Selector")
    print("Combines uncertainty estimation and submodular optimization")
    print("Eliminates redundancy between Improvement 3 and 6")
