"""
Neural Network for FJSP Policy with GNN-based State Encoding
使用GNN编码状态，替代原来的手工特征
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

from core.graph_builder import FJSPGraphBuilder, HeterogeneousGNN


class FJSPPolicyNetworkGNN(nn.Module):
    """
    GNN-based Policy Network for FJSP Scheduling
    
    架构：
    1. 图构建：将FJSP状态转换为异构图
    2. GNN编码：使用异构图神经网络编码图结构
    3. 策略头：基于GNN输出选择Job和Machine
    """
    
    def __init__(self, 
                 op_feature_dim=16,
                 machine_feature_dim=16,
                 gnn_hidden_dim=64,
                 gnn_output_dim=64,
                 gnn_layers=3,
                 max_jobs=50, 
                 max_machines=30):
        super().__init__()
        
        self.max_jobs = max_jobs
        self.max_machines = max_machines
        self.gnn_output_dim = gnn_output_dim
        
        # 图构建器
        self.graph_builder = FJSPGraphBuilder(max_jobs, max_machines)
        
        # GNN编码器
        self.gnn = HeterogeneousGNN(
            op_feature_dim=op_feature_dim,
            machine_feature_dim=machine_feature_dim,
            hidden_dim=gnn_hidden_dim,
            output_dim=gnn_output_dim,
            num_layers=gnn_layers
        )
        
        # 额外的状态编码（用于补充信息）
        self.state_encoder = nn.Sequential(
            nn.Linear(16, 32),  # 简单的全局统计特征
            nn.ReLU(),
            nn.Linear(32, 16)
        )
        
        # 合并后的特征维度
        combined_dim = gnn_output_dim + 16
        
        # Value Head
        self.value_head = nn.Sequential(
            nn.Linear(combined_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # Job Selection Head
        self.job_head = nn.Sequential(
            nn.Linear(combined_dim, 128),
            nn.ReLU(),
            nn.Linear(128, max_jobs)
        )
        
        # Machine Selection Head（条件于Job选择）
        self.machine_context = nn.Sequential(
            nn.Linear(combined_dim + max_jobs, 128),
            nn.ReLU()
        )
        
        self.machine_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, max_machines)
        )
    
    def forward(self, state_dict: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            state_dict: 包含状态信息的字典
                - 'env_state': 环境状态
                - 'parm_mk': FJSP参数
                - 'features': 原始特征（可选，用于兼容性）
        
        Returns:
            job_logits: [max_jobs] Job选择logits
            machine_logits: [max_machines] Machine选择logits
            value: [1] 状态价值估计
        """
        # 构建图
        graph_data = self.graph_builder.build_from_env(
            state_dict['env_state'],
            state_dict['parm_mk']
        )
        
        # GNN编码
        gnn_feature = self.gnn(graph_data)  # [gnn_output_dim]
        
        # 额外的全局特征
        global_stats = self._extract_global_stats(state_dict['env_state'])
        stats_feature = self.state_encoder(global_stats)  # [16]
        
        # 合并特征
        combined = torch.cat([gnn_feature, stats_feature], dim=0)  # [combined_dim]
        
        # Value
        value = self.value_head(combined)
        
        # Job选择
        job_logits = self.job_head(combined)
        
        # Machine选择（条件于Job）
        job_soft = F.softmax(job_logits, dim=-1)
        machine_input = torch.cat([combined, job_soft], dim=-1)
        machine_context = self.machine_context(machine_input)
        machine_logits = self.machine_head(machine_context)
        
        return job_logits, machine_logits, value
    
    def _extract_global_stats(self, env_state: dict) -> torch.Tensor:
        """提取简单的全局统计特征"""
        features = [
            env_state['scheduled_count'] / max(env_state['total_operations'], 1),
            env_state['current_time'] / 1000.0,
            len(env_state['eligible_ops']) / max(env_state['total_operations'], 1),
            env_state['job_num'] / self.max_jobs,
            env_state['machine_num'] / self.max_machines,
        ]
        
        # 机器负载统计
        workloads = env_state['machine_workload']
        features.append(np.mean(workloads) / max(max(workloads), 1))
        features.append(np.std(workloads) / max(max(workloads), 1))
        
        # 工件进度统计
        remaining = env_state['job_remaining_ops']
        features.append(np.mean(remaining) / max(max(remaining), 1))
        features.append(np.std(remaining) / max(max(remaining), 1))
        
        # 填充
        while len(features) < 16:
            features.append(0.0)
        
        return torch.FloatTensor(features[:16])
    
    def get_graph_embeddings(self, state_dict: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取图嵌入（用于分析）"""
        graph_data = self.graph_builder.build_from_env(
            state_dict['env_state'],
            state_dict['parm_mk']
        )
        return self.gnn.get_node_embeddings(graph_data)


# 兼容性：保留原始接口
def create_policy_gnn(device='cpu', max_jobs=50, max_machines=30, **kwargs):
    """Create GNN-based policy network"""
    model = FJSPPolicyNetworkGNN(
        max_jobs=max_jobs,
        max_machines=max_machines,
        **kwargs
    )
    return model.to(device)


def save_model(model, filepath, epoch=None, metrics=None):
    """Save model checkpoint"""
    import os
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_config': {
            'max_jobs': model.max_jobs,
            'max_machines': model.max_machines,
            'gnn_output_dim': model.gnn_output_dim,
        }
    }
    
    if epoch is not None:
        checkpoint['epoch'] = epoch
    if metrics is not None:
        checkpoint['metrics'] = metrics
    
    torch.save(checkpoint, filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath, device='cpu'):
    """Load model from checkpoint"""
    checkpoint = torch.load(filepath, map_location=device)
    config = checkpoint['model_config']
    
    model = FJSPPolicyNetworkGNN(
        max_jobs=config['max_jobs'],
        max_machines=config['max_machines'],
        gnn_output_dim=config.get('gnn_output_dim', 64)
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, checkpoint


# 导入numpy用于类型提示
import numpy as np
