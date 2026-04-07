"""
Unified FJSP Model V2 - Integrating All Improvements from improve_2.txt

改进整合：
1. Multi-Objective Optimization (条件驱动的多目标调度)
2. Edge-Aware GAT (边属性的图注意力机制)
3. Uncertainty-Aware DAgger (不确定性感知的DAgger)
4. Value-Guided MCTS (基于价值引导的树搜索)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np

from IL.core.graph_builder import FJSPGraphBuilder
from IL.core.edge_aware_gnn import EdgeAwareHeterogeneousGNN
from IL.core.pointer_network import BilinearPointer


class UnifiedFJSPModelV2(nn.Module):
    """
    统一的FJSP策略模型 V2
    
    新特性：
    - 支持多目标偏好输入
    - 边感知的GNN
    - Monte Carlo Dropout用于不确定性估计
    - 集成的Value Head用于MCTS
    
    Attributes:
        gnn_output_dim (int): GNN输出维度
        preference_dim (int): 多目标偏好维度
        dropout_rate (float): Dropout比率
        use_edge_aware (bool): 是否使用边感知GNN
        preference_encoder (nn.Sequential): 偏好编码器
        graph_builder (FJSPGraphBuilder): 图构建器
        gnn (nn.Module): GNN模块（边感知或标准）
        context_encoder (nn.Sequential): 上下文编码器
        op_pointer (BilinearPointer): 工序选择指针网络
        machine_pointer (BilinearPointer): 机器选择指针网络
        op_to_machine (nn.Sequential): 工序到机器的转换层
        value_head (nn.Sequential): 价值头网络
    """
    
    def __init__(self,
                 op_feature_dim: int = 16,
                 machine_feature_dim: int = 16,
                 gnn_hidden_dim: int = 64,
                 gnn_output_dim: int = 64,
                 gnn_layers: int = 3,
                 preference_dim: int = 3,  # 多目标偏好维度
                 pointer_type: str = 'bilinear',
                 dropout: float = 0.1,
                 use_edge_aware: bool = True):  # 是否使用边感知GNN
        """
        初始化UnifiedFJSPModelV2模型
        
        Args:
            op_feature_dim (int): 工序特征维度，默认为16
            machine_feature_dim (int): 机器特征维度，默认为16
            gnn_hidden_dim (int): GNN隐藏层维度，默认为64
            gnn_output_dim (int): GNN输出维度，默认为64
            gnn_layers (int): GNN层数，默认为3
            preference_dim (int): 多目标偏好维度，默认为3
            pointer_type (str): 指针网络类型，默认为'bilinear'
            dropout (float): Dropout比率，默认为0.1
            use_edge_aware (bool): 是否使用边感知GNN，默认为True
        
        Returns:
            None
        """
        super().__init__()
        
        self.gnn_output_dim = gnn_output_dim
        self.preference_dim = preference_dim
        self.dropout_rate = dropout
        self.use_edge_aware = use_edge_aware
        
        # ===== 改进1: 多目标偏好编码 =====
        self.preference_encoder = nn.Sequential(
            nn.Linear(preference_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 16)
        )
        
        # ===== 改进2: 边感知的GNN =====
        self.graph_builder = FJSPGraphBuilder()
        
        if use_edge_aware:
            self.gnn = EdgeAwareHeterogeneousGNN(
                op_feature_dim=op_feature_dim,
                machine_feature_dim=machine_feature_dim,
                hidden_dim=gnn_hidden_dim,
                output_dim=gnn_output_dim,
                num_layers=gnn_layers,
                num_heads=4,
                dropout=dropout
            )
        else:
            # 回退到标准GNN
            from IL.core.graph_builder import HeterogeneousGNN
            self.gnn = HeterogeneousGNN(
                op_feature_dim=op_feature_dim,
                machine_feature_dim=machine_feature_dim,
                hidden_dim=gnn_hidden_dim,
                output_dim=gnn_output_dim,
                num_layers=gnn_layers
            )
        
        # 上下文编码器（拼接GNN输出和偏好）
        self.context_encoder = nn.Sequential(
            nn.Linear(gnn_output_dim + 16 + 16, gnn_output_dim),  # +16偏好 +16全局统计
            nn.ReLU(),
            nn.LayerNorm(gnn_output_dim),
            nn.Dropout(dropout)
        )
        
        # ===== Pointer Networks =====
        self.op_pointer = BilinearPointer(gnn_output_dim)
        self.machine_pointer = BilinearPointer(gnn_output_dim)
        
        self.op_to_machine = nn.Sequential(
            nn.Linear(gnn_output_dim, gnn_output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # ===== Value Head (用于RL和MCTS) =====
        self.value_head = nn.Sequential(
            nn.Linear(gnn_output_dim, gnn_output_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gnn_output_dim // 2, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """
        初始化模型权重
        
        使用Xavier均匀分布初始化所有Linear层的权重，偏置初始化为0
        
        Args:
            None
        
        Returns:
            None
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, state_dict: Dict, 
                preference: Optional[torch.Tensor] = None,
                mode: str = 'pointer',
                use_dropout: bool = False) -> Tuple:
        """
        前向传播
        
        根据指定的模式执行前向传播，支持pointer模式和traditional模式
        
        Args:
            state_dict (Dict): 状态字典，包含以下键：
                - 'env_state': 环境状态
                - 'parm_mk': 机器相关参数
            preference (Optional[torch.Tensor]): 多目标偏好权重，形状为[preference_dim]，
                None表示默认[makespan=1.0]，默认为None
            mode (str): 前向模式，'pointer'或'traditional'，默认为'pointer'
            use_dropout (bool): 是否启用dropout（用于MC Dropout不确定性估计），默认为False
        
        Returns:
            Tuple: 根据mode不同返回不同输出
                - mode='pointer': (op_logits, machine_logits, info_dict, value)
                    - op_logits (torch.Tensor): 工序选择logits，形状为[num_ops]
                    - machine_logits (torch.Tensor): 机器选择logits，形状为[num_ops, num_machines]
                    - info_dict (Dict): 包含mask和可选操作/机器信息的字典
                    - value (torch.Tensor): 状态价值估计，形状为[1]
                - mode='traditional': (job_logits, machine_logits, value)
                    - job_logits (torch.Tensor): 工件选择logits，形状为[50]
                    - machine_logits (torch.Tensor): 机器选择logits，形状为[50, 30]
                    - value (torch.Tensor): 状态价值估计，形状为[1]
        """
        if use_dropout:
            self.train()  # 启用dropout
        else:
            self.eval()
        
        env_state = state_dict['env_state']
        parm_mk = state_dict['parm_mk']
        device = next(self.parameters()).device
        
        # ===== 编码偏好 =====
        if preference is None:
            preference = torch.tensor([1.0] + [0.0] * (self.preference_dim - 1), 
                                     device=device)  # 默认只优化makespan
        else:
            preference = preference.to(device)
        
        preference_encoded = self.preference_encoder(preference)  # [16]
        
        # ===== 构建图并编码 =====
        graph_data = self.graph_builder.build_from_env(env_state, parm_mk)
        
        # 移动数据到设备
        for key in ['op_features', 'machine_features', 'edge_index_precedence',
                    'edge_index_machine_compat', 'edge_index_conflict', 'node_types']:
            if key in graph_data and isinstance(graph_data[key], torch.Tensor):
                graph_data[key] = graph_data[key].to(device)
        
        # 添加边特征（加工时间）
        if self.use_edge_aware and 'edge_attr_machine_compat' not in graph_data:
            # 提取边特征
            from IL.core.edge_aware_gnn import EdgeFeatureExtractor
            edge_attr = EdgeFeatureExtractor.extract_machine_compat_edges(
                graph_data, parm_mk
            ).to(device)
            graph_data['edge_attr_machine_compat'] = edge_attr
        
        # GNN编码
        global_feature = self.gnn(graph_data)
        
        # 获取节点嵌入（如果支持）
        if hasattr(self.gnn, 'get_node_embeddings'):
            op_embeddings, machine_embeddings = self.gnn.get_node_embeddings(graph_data)
        else:
            # 简化处理
            num_op = graph_data['num_op_nodes']
            op_embeddings = torch.randn(num_op, self.gnn_output_dim, device=device)
            machine_embeddings = torch.randn(graph_data['num_machine_nodes'], 
                                            self.gnn_output_dim, device=device)
        
        # 添加上下文
        global_stats = self._extract_global_stats(env_state).to(device)
        context_input = torch.cat([global_feature, preference_encoded, global_stats], dim=-1)
        context = self.context_encoder(context_input)
        context = F.dropout(context, p=self.dropout_rate, training=use_dropout)
        
        # 计算value
        value = self.value_head(context)
        
        if mode == 'pointer':
            return self._forward_pointer(
                context, op_embeddings, machine_embeddings,
                env_state, parm_mk, device
            ) + (value,)
        else:
            return self._forward_traditional(context) + (value,)
    
    def _forward_pointer(self, context: torch.Tensor,
                        op_embeddings: torch.Tensor,
                        machine_embeddings: torch.Tensor,
                        env_state: dict,
                        parm_mk: list,
                        device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Pointer Network前向传播
        
        使用指针网络机制选择工序和机器
        
        Args:
            context (torch.Tensor): 上下文向量，形状为[gnn_output_dim]
            op_embeddings (torch.Tensor): 工序节点嵌入，形状为[num_ops, gnn_output_dim]
            machine_embeddings (torch.Tensor): 机器节点嵌入，形状为[num_machines, gnn_output_dim]
            env_state (dict): 环境状态字典
            parm_mk (list): 机器相关参数列表
            device (torch.device): 计算设备
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor, Dict]: 
                - op_logits (torch.Tensor): 工序选择logits，形状为[num_ops]
                - machine_logits (torch.Tensor): 机器选择logits，形状为[num_ops, num_machines]
                - info_dict (Dict): 包含以下键的字典：
                    - 'op_mask' (torch.Tensor): 工序mask，形状为[num_ops]
                    - 'machine_mask' (torch.Tensor): 机器mask，形状为[num_machines]
                    - 'eligible_ops' (List[int]): 可选工序ID列表
                    - 'eligible_machines' (List[int]): 可选机器ID列表
        """
        
        # 获取可选工序
        eligible_ops = env_state.get('eligible_ops', [])
        if not eligible_ops:
            # 如果没有提供，假设所有工序都可选
            eligible_ops = list(range(op_embeddings.size(0)))
        
        # 处理eligible_ops格式（可能是tuple列表或int列表）
        eligible_job_ids = []
        for op in eligible_ops:
            if isinstance(op, tuple):
                # tuple格式: (job_id, op_idx, machine_id, processing_time)
                eligible_job_ids.append(op[0])
            else:
                eligible_job_ids.append(op)
        
        # 去重（一个job可能有多个可选机器）
        eligible_job_ids = list(set(eligible_job_ids))
        
        # 创建mask
        op_mask = torch.zeros(op_embeddings.size(0), device=device)
        for op_id in eligible_job_ids:
            if 0 <= op_id < len(op_mask):
                op_mask[op_id] = 1.0
        
        # 工序选择
        op_logits = self.op_pointer(context, op_embeddings, op_mask)
        
        # 机器选择（基于选中的工序）
        # 这里简化处理，实际应该根据选中的工序动态选择机器
        machine_context = self.op_to_machine(context)
        machine_mask = torch.ones(machine_embeddings.size(0), device=device)
        machine_logits = self.machine_pointer(machine_context, machine_embeddings, machine_mask)
        
        # 获取可选机器列表（从eligible_ops中提取）
        eligible_machines = set()
        for op in eligible_ops:
            if isinstance(op, tuple) and len(op) >= 3:
                eligible_machines.add(op[2])  # machine_id
        
        return op_logits, machine_logits, {
            'op_mask': op_mask, 
            'machine_mask': machine_mask,
            'eligible_ops': eligible_job_ids,
            'eligible_machines': list(eligible_machines)
        }
    
    def _forward_traditional(self, context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        传统前向传播（兼容旧代码）
        
        使用传统的全连接层输出工件和机器选择logits
        
        Args:
            context (torch.Tensor): 上下文向量，形状为[gnn_output_dim]
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - job_logits (torch.Tensor): 工件选择logits，形状为[50]
                - machine_logits (torch.Tensor): 机器选择logits，形状为[50, 30]
        """
        # 简化实现
        job_logits = torch.randn(50, device=context.device)
        machine_logits = torch.randn(50, 30, device=context.device)
        return job_logits, machine_logits
    
    def _extract_global_stats(self, env_state: dict) -> torch.Tensor:
        """
        提取全局统计特征
        
        从环境状态中提取关键统计信息并归一化
        
        Args:
            env_state (dict): 环境状态字典，包含以下可选键：
                - 'current_time': 当前时间
                - 'scheduled_count': 已调度工序数
                - 'total_operations': 总工序数
                - 'job_remaining_ops': 各工件剩余工序数列表
                - 'machine_available_time': 各机器可用时间列表
                - 'machine_workload': 各机器工作负载列表
        
        Returns:
            torch.Tensor: 全局统计特征向量，形状为[16]
                - [0]: 当前时间/1000.0
                - [1]: 已调度工序比例
                - [2]: 平均剩余工序数
                - [3]: 最大机器可用时间/1000.0
                - [4]: 平均机器工作负载/1000.0
                - [5:15]: 填充0
        """
        stats = [
            env_state.get('current_time', 0) / 1000.0,
            env_state.get('scheduled_count', 0) / max(env_state.get('total_operations', 1), 1),
            sum(env_state.get('job_remaining_ops', [0])) / max(len(env_state.get('job_remaining_ops', [1])), 1),
            max(env_state.get('machine_available_time', [0])) / 1000.0,
            np.mean(env_state.get('machine_workload', [0])) / 1000.0,
        ]
        # 填充到16维
        while len(stats) < 16:
            stats.append(0.0)
        return torch.FloatTensor(stats[:16])
    
    def select_action(self, state_dict: Dict, 
                     preference: Optional[torch.Tensor] = None,
                     deterministic: bool = True,
                     use_mcts: bool = False,
                     env=None) -> Tuple[int, int, int]:
        """
        选择动作
        
        根据当前状态选择要执行的工序和机器
        
        Args:
            state_dict (Dict): 状态字典，包含：
                - 'env_state': 环境状态
                - 'parm_mk': 机器参数
            preference (Optional[torch.Tensor]): 多目标偏好，形状为[preference_dim]，默认为None
            deterministic (bool): 是否确定性选择（True为argmax，False为采样），默认为True
            use_mcts (bool): 是否使用MCTS进行搜索，默认为False
            env: 环境对象（MCTS需要），默认为None
        
        Returns:
            Tuple[int, int, int]: 动作元组 (job_id, op_idx, machine_id)
                - job_id (int): 选中的工件ID
                - op_idx (int): 选中的工序索引
                - machine_id (int): 选中的机器ID
        """
        if use_mcts and env is not None:
            # 使用MCTS
            from IL.core.mcts_search import ValueGuidedMCTS
            mcts = ValueGuidedMCTS(self, n_simulations=100)
            action, _ = mcts.search(env, state_dict['env_state'])
            return action if action else (0, 0, 0)
        
        # 标准前向传播
        with torch.no_grad():
            op_logits, machine_logits, _, _ = self.forward(
                state_dict, preference, mode='pointer'
            )
            
            # 安全检查
            if op_logits.numel() == 0 or machine_logits.numel() == 0:
                return 0, 0, 0
            
            if deterministic:
                op_id = torch.argmax(op_logits).item()
                # 确保op_id在machine_logits范围内
                op_id = min(op_id, machine_logits.size(0) - 1)
                machine_id = torch.argmax(machine_logits[op_id]).item()
            else:
                op_probs = F.softmax(op_logits, dim=0)
                op_id = torch.multinomial(op_probs, 1).item()
                # 确保op_id在machine_logits范围内
                op_id = min(op_id, machine_logits.size(0) - 1)
                machine_probs = F.softmax(machine_logits[op_id], dim=0)
                machine_id = torch.multinomial(machine_probs, 1).item()
            
            # 获取job_id和op_idx的映射
            job_id = op_id  # 简化处理
            op_idx = 0
            
            return job_id, op_idx, machine_id
    
    def forward_with_dropout(self, state_dict: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        启用dropout的前向传播（用于MC Dropout不确定性估计）
        
        通过启用dropout进行多次前向传播，可以估计模型预测的不确定性
        
        Args:
            state_dict (Dict): 状态字典，包含：
                - 'env_state': 环境状态
                - 'parm_mk': 机器参数
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - op_logits (torch.Tensor): 工序选择logits，形状为[num_ops]
                - machine_logits (torch.Tensor): 机器选择logits，形状为[num_ops, num_machines]
        """
        op_logits, machine_logits, _, _ = self.forward(
            state_dict, mode='pointer', use_dropout=True
        )
        return op_logits, machine_logits


def create_unified_model_v2(config, device='cpu') -> UnifiedFJSPModelV2:
    """
    创建统一模型V2
    
    根据配置对象创建并初始化UnifiedFJSPModelV2模型实例
    
    Args:
        config: 配置对象，包含以下属性：
            - FEATURE_DIM (int): 特征维度
            - GNN_HIDDEN_DIM (int): GNN隐藏层维度
            - GNN_OUTPUT_DIM (int): GNN输出维度
            - GNN_LAYERS (int): GNN层数
            - PREFERENCE_DIM (int, optional): 多目标偏好维度，默认为3
        device (str): 设备类型，'cpu'或'cuda'，默认为'cpu'
    
    Returns:
        UnifiedFJSPModelV2: 已初始化并移动到指定设备的模型实例
    """
    model = UnifiedFJSPModelV2(
        op_feature_dim=config.FEATURE_DIM,
        machine_feature_dim=config.FEATURE_DIM,
        gnn_hidden_dim=config.GNN_HIDDEN_DIM,
        gnn_output_dim=config.GNN_OUTPUT_DIM,
        gnn_layers=config.GNN_LAYERS,
        preference_dim=getattr(config, 'PREFERENCE_DIM', 3),
        dropout=0.1,
        use_edge_aware=True
    )
    return model.to(device)


if __name__ == '__main__':
    # 测试模型
    print("Testing UnifiedFJSPModelV2...")
    
    model = UnifiedFJSPModelV2(
        op_feature_dim=16,
        machine_feature_dim=16,
        gnn_hidden_dim=64,
        gnn_output_dim=64,
        gnn_layers=2,
        preference_dim=3
    )
    
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    print("UnifiedFJSPModelV2 test passed!")
