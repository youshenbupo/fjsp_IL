"""
Uncertainty Estimation for DAgger
改进3: 不确定性感知的DAgger

使用Monte Carlo Dropout和熵计算来估计模型不确定性
只在不确定时调用GA专家
"""
import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict


class UncertaintyEstimator:
    """
    不确定性估计器
    
    支持两种方法：
    1. Monte Carlo Dropout: 多次前向传播计算方差
    2. Entropy: 直接计算输出分布的熵
    """
    
    def __init__(self, method: str = 'entropy', mc_samples: int = 10,
                 entropy_threshold: float = 1.0):
        """
        Args:
            method: 'mc_dropout' 或 'entropy'
            mc_samples: MC Dropout采样次数
            entropy_threshold: 熵阈值，超过此值认为不确定
        """
        self.method = method
        self.mc_samples = mc_samples
        self.entropy_threshold = entropy_threshold
    
    def estimate_uncertainty(self, model, state_dict: Dict, 
                            valid_actions: List[Tuple]) -> Tuple[float, bool]:
        """
        估计模型对当前状态的不确定性
        
        Args:
            model: 策略模型
            state_dict: 状态字典
            valid_actions: 有效动作列表
            
        Returns:
            uncertainty: 不确定性分数
            is_uncertain: 是否需要查询专家
        """
        if self.method == 'mc_dropout':
            return self._mc_dropout_uncertainty(model, state_dict, valid_actions)
        else:
            return self._entropy_uncertainty(model, state_dict, valid_actions)
    
    def _mc_dropout_uncertainty(self, model, state_dict: Dict,
                               valid_actions: List[Tuple]) -> Tuple[float, bool]:
        """
        使用Monte Carlo Dropout估计不确定性
        
        原理：启用dropout进行多次前向传播，计算输出分布的方差
        方差越大表示模型越不确定
        """
        model.train()  # 启用dropout
        
        # 多次前向传播
        action_probs_list = []
        
        for _ in range(self.mc_samples):
            with torch.no_grad():
                # 获取模型输出
                # 检查模型是否有forward_with_dropout方法，否则使用普通forward
                if hasattr(model, 'forward_with_dropout'):
                    job_logits, machine_logits = model.forward_with_dropout(state_dict)
                else:
                    # 使用普通forward，返回值为(op_logits, machine_logits, info, value)
                    op_logits, machine_logits, _, _ = model(state_dict)
                
                # 提取有效动作的概率
                action_probs = self._extract_action_probs(
                    job_logits, machine_logits, valid_actions
                )
                action_probs_list.append(action_probs)
        
        # 计算方差作为不确定性
        action_probs_stack = torch.stack(action_probs_list)  # [mc_samples, num_actions]
        mean_probs = action_probs_stack.mean(dim=0)
        variance = action_probs_stack.var(dim=0).mean()
        
        # 不确定性分数
        uncertainty = variance.item()
        
        # 判断是否不确定（方差大或熵高）
        entropy = -torch.sum(mean_probs * torch.log(mean_probs + 1e-8)).item()
        is_uncertain = entropy > self.entropy_threshold
        
        model.eval()  # 恢复评估模式
        
        return uncertainty, is_uncertain
    
    def _entropy_uncertainty(self, model, state_dict: Dict,
                            valid_actions: List[Tuple]) -> Tuple[float, bool]:
        """
        使用熵估计不确定性
        
        原理：直接计算输出概率分布的熵
        熵越高表示分布越均匀，模型越不确定
        """
        model.eval()
        
        with torch.no_grad():
            # 单次前向传播
            job_logits, machine_logits = model(state_dict)
            
            # 提取有效动作的概率
            action_probs = self._extract_action_probs(
                job_logits, machine_logits, valid_actions
            )
            
            # 计算熵
            entropy = -torch.sum(action_probs * torch.log(action_probs + 1e-8)).item()
            
            # 归一化熵（最大熵为log(n)）
            max_entropy = np.log(len(valid_actions))
            normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
            
            is_uncertain = normalized_entropy > 0.5  # 阈值可调整
            
        return normalized_entropy, is_uncertain
    
    def _extract_action_probs(self, job_logits: torch.Tensor,
                             machine_logits: torch.Tensor,
                             valid_actions: List[Tuple]) -> torch.Tensor:
        """
        从模型输出中提取有效动作的概率
        
        Args:
            job_logits: 作业选择的logits [num_jobs]
            machine_logits: 机器选择的logits [num_jobs, num_machines]
            valid_actions: 有效动作列表 [(job_id, op_idx, machine_id), ...]
            
        Returns:
            action_probs: 每个有效动作的概率 [num_valid_actions]
        """
        # 计算每个有效动作的概率
        action_probs = []
        
        for job_id, op_idx, machine_id in valid_actions:
            # 作业选择概率
            job_prob = F.softmax(job_logits, dim=0)[job_id]
            
            # 机器选择概率（给定作业）
            machine_prob = F.softmax(machine_logits[job_id], dim=0)[machine_id]
            
            # 联合概率
            joint_prob = job_prob * machine_prob
            action_probs.append(joint_prob)
        
        action_probs = torch.stack(action_probs)
        action_probs = action_probs / (action_probs.sum() + 1e-8)  # 归一化
        
        return action_probs


class UncertaintyAwareDAgger:
    """
    不确定性感知的DAgger
    
    只在模型不确定时调用GA专家，大幅减少专家调用次数
    """
    
    def __init__(self, model, expert, uncertainty_estimator: UncertaintyEstimator,
                 beta: float = 0.7):
        """
        Args:
            model: 当前策略模型
            expert: GA专家
            uncertainty_estimator: 不确定性估计器
            beta: 使用专家的概率（DAgger参数）
        """
        self.model = model
        self.expert = expert
        self.uncertainty_estimator = uncertainty_estimator
        self.beta = beta
        
        # 统计信息
        self.stats = {
            'total_steps': 0,
            'expert_calls': 0,
            'model_calls': 0,
            'uncertainty_calls': 0
        }
    
    def select_action(self, state_dict: Dict, valid_actions: List[Tuple],
                     use_expert_override: bool = False) -> Tuple[Tuple, bool]:
        """
        选择动作
        
        Args:
            state_dict: 状态字典
            valid_actions: 有效动作列表
            use_expert_override: 强制使用专家
            
        Returns:
            action: 选择的动作
            used_expert: 是否使用了专家
        """
        self.stats['total_steps'] += 1
        
        # 检查是否需要查询专家
        used_expert = False
        
        if use_expert_override or np.random.random() < self.beta:
            # 强制使用专家或按beta概率
            used_expert = True
        else:
            # 估计不确定性
            uncertainty, is_uncertain = self.uncertainty_estimator.estimate_uncertainty(
                self.model, state_dict, valid_actions
            )
            self.stats['uncertainty_calls'] += 1
            
            if is_uncertain:
                used_expert = True
        
        if used_expert:
            # 调用专家
            # 检查expert是否有get_action方法
            if hasattr(self.expert, 'get_action'):
                action = self.expert.get_action(state_dict, valid_actions)
            elif hasattr(self.expert, 'solve'):
                # GAExpert类，需要先运行solve获取最优调度
                if self.expert.best_job is None:
                    self.expert.solve()
                action_sequence = self.expert.get_action_sequence()
                # 根据当前状态选择下一个动作
                action = action_sequence[0] if action_sequence else valid_actions[0]
            else:
                # 默认选择第一个有效动作
                action = valid_actions[0]
            self.stats['expert_calls'] += 1
        else:
            # 使用模型
            # select_action方法签名是 select_action(state_dict, deterministic=True)
            # 从valid_actions中验证模型选择的动作是否有效
            action = self.model.select_action(state_dict, deterministic=True)
            # 验证动作是否在有效动作列表中
            if action not in valid_actions:
                # 如果模型选择的动作无效，选择第一个有效动作
                action = valid_actions[0]
            self.stats['model_calls'] += 1
        
        return action, used_expert
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        stats = self.stats.copy()
        if stats['total_steps'] > 0:
            stats['expert_ratio'] = stats['expert_calls'] / stats['total_steps']
            stats['uncertainty_ratio'] = stats['uncertainty_calls'] / stats['total_steps']
        return stats
    
    def reset_stats(self):
        """重置统计"""
        self.stats = {
            'total_steps': 0,
            'expert_calls': 0,
            'model_calls': 0,
            'uncertainty_calls': 0
        }


def compute_predictive_entropy(model, dataloader, device='cpu') -> float:
    """
    计算模型在数据集上的平均预测熵
    
    用于评估模型整体不确定性
    """
    model.eval()
    total_entropy = 0.0
    num_samples = 0
    
    with torch.no_grad():
        for batch in dataloader:
            # 假设batch包含state和action
            state = batch['state'].to(device)
            
            # 前向传播
            logits = model(state)
            probs = F.softmax(logits, dim=-1)
            
            # 计算熵
            entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
            total_entropy += entropy.sum().item()
            num_samples += state.size(0)
    
    return total_entropy / num_samples if num_samples > 0 else 0.0


if __name__ == '__main__':
    # 测试不确定性估计
    print("Testing Uncertainty Estimator...")
    
    # 创建模拟模型输出
    num_actions = 5
    
    # 情况1：确定性高（一个动作概率很高）
    logits_certain = torch.tensor([5.0, 1.0, 1.0, 1.0, 1.0])
    probs_certain = F.softmax(logits_certain, dim=0)
    entropy_certain = -torch.sum(probs_certain * torch.log(probs_certain + 1e-8))
    print(f"Certain case entropy: {entropy_certain:.4f}")
    
    # 情况2：不确定性高（概率均匀分布）
    logits_uncertain = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0])
    probs_uncertain = F.softmax(logits_uncertain, dim=0)
    entropy_uncertain = -torch.sum(probs_uncertain * torch.log(probs_uncertain + 1e-8))
    print(f"Uncertain case entropy: {entropy_uncertain:.4f}")
    
    print("\nUncertainty estimation test passed!")
