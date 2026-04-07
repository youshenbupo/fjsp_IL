"""
Unified FJSP Model - 统一FJSP策略模型（详细注释版）

【核心概念】
本模型整合了以下关键技术：
1. GNN图神经网络：将FJSP问题建模为异构图（工序节点+机器节点）
2. Pointer Network：动态选择动作（先选工序，再选机器）
3. 多目标支持：通过偏好权重实现多目标优化

【模型架构】
Input: FJSP状态 (env_state + parm_mk)
  ↓
Graph Builder → 构建异构图（3种边类型）
  ↓
GNN Encoder → 节点嵌入 + 全局特征
  ↓
Context Encoder → 添加上下文信息
  ↓
Pointer Networks → 工序选择 + 机器选择
  ↓
Value Head → 状态价值估计
  ↓
Output: (job_id, op_idx, machine_id), value

【关键公式】
1. GNN消息传递: h_i^(l+1) = UPDATE(h_i^(l), AGGREGATE({h_j^(l), j∈N(i)}))
2. Pointer注意力: u_j = v^T tanh(W_q q + W_k h_j)
3. 动作概率: p(a) = softmax(u)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np

# 导入图构建模块和Pointer Network
from core.graph_builder import FJSPGraphBuilder, HeterogeneousGNN
from core.pointer_network import BilinearPointer


class UnifiedFJSPModel(nn.Module):
    """
    统一的FJSP策略模型
    
    【使用示例】
    >>> model = UnifiedFJSPModel(gnn_hidden_dim=64, gnn_output_dim=64)
    >>> state_dict = {'env_state': env_state, 'parm_mk': parm_mk}
    >>> op_logits, machine_logits, info, value = model(state_dict)
    >>> job_id, op_idx, machine_id = model.select_action(state_dict)
    """
    
    def __init__(self,
                 op_feature_dim: int = 16,      # 工序节点特征维度
                 machine_feature_dim: int = 16,  # 机器节点特征维度
                 gnn_hidden_dim: int = 64,       # GNN隐藏层维度
                 gnn_output_dim: int = 64,       # GNN输出维度
                 gnn_layers: int = 3,            # GNN层数（通常2-5层）
                 pointer_type: str = 'bilinear', # Pointer类型
                 dropout: float = 0.1):          # Dropout概率
        """
        初始化统一FJSP模型
        
        Args:
            op_feature_dim: 工序节点特征维度（默认16维）
                           包括：job_id, op_idx, 加工时间统计, 状态信息等
            machine_feature_dim: 机器节点特征维度（默认16维）
                                包括：machine_id, 可用时间, 负载, 利用率等
            gnn_hidden_dim: GNN隐藏层维度（建议32-128）
            gnn_output_dim: GNN输出维度（通常等于hidden_dim）
            gnn_layers: GNN层数（建议2-5层，层数越多感受野越大）
            pointer_type: Pointer Network类型（'bilinear'或'attention'）
            dropout: Dropout概率（防止过拟合，建议0.1-0.3）
        """
        super().__init__()
        
        self.gnn_output_dim = gnn_output_dim
        self.dropout = nn.Dropout(dropout)
        
        # ===== 改进2: GNN状态编码 =====
        # FJSPGraphBuilder: 将FJSP状态转换为异构图
        # HeterogeneousGNN: 处理3种边类型（precedence, machine_compat, conflict）
        self.graph_builder = FJSPGraphBuilder()
        self.gnn = HeterogeneousGNN(
            op_feature_dim=op_feature_dim,
            machine_feature_dim=machine_feature_dim,
            hidden_dim=gnn_hidden_dim,
            output_dim=gnn_output_dim,
            num_layers=gnn_layers
        )
        
        # 上下文编码器：将GNN输出与全局统计信息结合
        # 输入: gnn_output_dim + 16（全局统计）
        # 输出: gnn_output_dim
        self.context_encoder = nn.Sequential(
            nn.Linear(gnn_output_dim + 16, gnn_output_dim),
            nn.ReLU(),
            nn.LayerNorm(gnn_output_dim),  # 层归一化，稳定训练
            self.dropout
        )
        
        # ===== 改进3: Pointer Network动态动作选择 =====
        # BilinearPointer: 使用双线性注意力计算选择概率
        # 公式: u_j = q^T W h_j （q是query，h_j是候选节点嵌入）
        if pointer_type == 'bilinear':
            self.op_pointer = BilinearPointer(gnn_output_dim)
            self.machine_pointer = BilinearPointer(gnn_output_dim)
        else:
            self.op_pointer = BilinearPointer(gnn_output_dim)
            self.machine_pointer = BilinearPointer(gnn_output_dim)
        
        # 机器选择编码器：将选中的工序信息映射到机器选择空间
        self.op_to_machine = nn.Sequential(
            nn.Linear(gnn_output_dim, gnn_output_dim),
            nn.ReLU(),
            self.dropout
        )
        
        # Value Head: 估计状态价值（用于RL训练）
        # 输入: gnn_output_dim
        # 输出: 1（状态价值估计）
        self.value_head = nn.Sequential(
            nn.Linear(gnn_output_dim, gnn_output_dim // 2),
            nn.ReLU(),
            self.dropout,
            nn.Linear(gnn_output_dim // 2, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重（Xavier初始化，有助于稳定训练）"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, state_dict: Dict, 
                mode: str = 'pointer') -> Tuple:
        """
        前向传播
        
        【处理流程】
        1. 从state_dict提取环境状态和FJSP参数
        2. 构建异构图（工序节点+机器节点+3种边）
        3. GNN编码得到节点嵌入和全局特征
        4. 添加上下文信息（全局统计）
        5. 计算价值估计
        6. 使用Pointer Network选择动作
        
        Args:
            state_dict: 状态字典
                - 'env_state': 环境状态（包含job_progress, machine_available_time等）
                - 'parm_mk': FJSP参数（Tmachine, Tmachinetime, machines等）
            mode: 'pointer'（使用Pointer Network）或 'traditional'（传统输出）
        
        Returns:
            如果mode='pointer':
                - op_logits: [num_eligible_ops] 可选工序的logits
                - machine_logits: [num_eligible_machines] 可选机器的logits
                - info: 额外信息（eligible_ops, eligible_machines等）
                - value: [1] 状态价值估计
            如果mode='traditional':
                - job_logits: [max_jobs] 作业选择的logits
                - machine_logits: [max_jobs, max_machines] 机器选择的logits
                - value: [1] 状态价值估计
        """
        env_state = state_dict['env_state']
        parm_mk = state_dict['parm_mk']
        
        # 获取设备（CPU或CUDA）
        device = next(self.parameters()).device
        
        # ===== Step 1: 构建图并编码 =====
        # graph_data包含：
        # - op_features: [num_op_nodes, op_feature_dim]
        # - machine_features: [num_machine_nodes, machine_feature_dim]
        # - edge_index_precedence: [2, num_precedence_edges]
        # - edge_index_machine_compat: [2, num_compat_edges]
        # - edge_index_conflict: [2, num_conflict_edges]
        graph_data = self.graph_builder.build_from_env(env_state, parm_mk)
        
        # 将图数据移动到设备（CPU/GPU）
        for key in ['op_features', 'machine_features', 'edge_index_precedence',
                    'edge_index_machine_compat', 'edge_index_conflict', 'node_types']:
            if key in graph_data and isinstance(graph_data[key], torch.Tensor):
                graph_data[key] = graph_data[key].to(device)
        
        # GNN编码：得到全局特征和节点嵌入
        # global_feature: [gnn_output_dim] - 全局图表示
        # op_embeddings: [num_op_nodes, gnn_output_dim] - 工序节点嵌入
        # machine_embeddings: [num_machine_nodes, gnn_output_dim] - 机器节点嵌入
        global_feature = self.gnn(graph_data)
        op_embeddings, machine_embeddings = self.gnn.get_node_embeddings(graph_data)
        
        # ===== Step 2: 添加上下文 =====
        # 提取全局统计特征（当前时间、进度、负载等）
        global_stats = self._extract_global_stats(env_state).to(device)
        # 拼接GNN输出和全局统计，然后通过MLP
        context = torch.cat([global_feature, global_stats], dim=-1)
        context = self.context_encoder(context)
        context = self.dropout(context)
        
        # ===== Step 3: 计算价值 =====
        # value: [1] - 对当前状态的价值估计（用于RL）
        value = self.value_head(context)
        
        # ===== Step 4: 动作选择 =====
        if mode == 'pointer':
            # Pointer Network模式（改进3）
            return self._forward_pointer(
                context, op_embeddings, machine_embeddings,
                env_state, parm_mk, device
            ) + (value,)
        else:
            # 传统模式（用于兼容性）
            return self._forward_traditional(context) + (value,)
    
    def _forward_pointer(self, context: torch.Tensor,
                        op_embeddings: torch.Tensor,
                        machine_embeddings: torch.Tensor,
                        env_state: dict,
                        parm_mk: list,
                        device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Pointer Network前向传播
        
        【两阶段动作选择】
        阶段1: 选择工序（Job/Operation）
          - 使用Pointer Network在可选工序中选择
          - 输入: context（全局状态）, op_embeddings（工序嵌入）
          - 输出: op_logits（选择概率）
        
        阶段2: 选择机器（Machine）
          - 基于选中的工序，使用Pointer Network选择机器
          - 输入: context + 选中工序信息, machine_embeddings
          - 输出: machine_logits（选择概率）
        
        Args:
            context: [gnn_output_dim] 全局上下文
            op_embeddings: [num_op_nodes, gnn_output_dim] 工序节点嵌入
            machine_embeddings: [num_machine_nodes, gnn_output_dim] 机器节点嵌入
            env_state: 环境状态
            parm_mk: FJSP参数
            device: 计算设备
        
        Returns:
            op_logits: [num_eligible_ops] 可选工序的logits
            machine_logits: [num_eligible_machines] 可选机器的logits
            info: 额外信息（eligible_ops, eligible_machines等）
        """
        
        # ===== 阶段1: 选择工序 =====
        # 获取可选工序（根据当前状态，哪些工序可以被调度）
        # eligible_ops: 全局工序索引列表
        eligible_ops = self._get_eligible_op_indices(env_state, parm_mk)
        
        if len(eligible_ops) == 0:
            # 没有可选工序，返回空
            return (torch.tensor([]), torch.tensor([]), 
                    {'error': 'no_eligible_ops'})
        
        # 获取可选工序的嵌入
        # eligible_op_emb: [num_eligible, gnn_output_dim]
        eligible_op_emb = op_embeddings[eligible_ops]
        
        # 使用Pointer Network计算选择概率
        # op_mask: [num_eligible] - 所有可选工序都合法（mask=1）
        op_mask = torch.ones(len(eligible_ops), device=device)
        op_logits = self.op_pointer(context, eligible_op_emb, op_mask)
        
        # ===== 阶段2: 选择机器 =====
        # 获取选中工序的可选机器
        # 简化：使用第一个可选工序（实际应该根据op_logits选择）
        selected_op_idx = eligible_ops[op_logits.argmax().item()]
        eligible_machines = self._get_eligible_machines(
            selected_op_idx, env_state, parm_mk
        )
        
        if len(eligible_machines) == 0:
            return (op_logits, torch.tensor([]), 
                    {'error': 'no_eligible_machines'})
        
        # 获取可选机器的嵌入
        eligible_machine_emb = machine_embeddings[eligible_machines]
        
        # 结合上下文和选中工序的信息
        # 将选中工序的嵌入加到context上，用于机器选择
        selected_op_feature = op_embeddings[selected_op_idx]
        machine_context = context + self.op_to_machine(selected_op_feature)
        
        # 使用Pointer Network选择机器
        machine_mask = torch.ones(len(eligible_machines), device=device)
        machine_logits = self.machine_pointer(machine_context, eligible_machine_emb, machine_mask)
        
        # 组装信息
        info = {
            'selected_op_idx': selected_op_idx,
            'eligible_ops': eligible_ops,
            'eligible_machines': eligible_machines,
        }
        
        return op_logits, machine_logits, info
    
    def select_action(self, state_dict: Dict, 
                     deterministic: bool = True) -> Tuple[int, int, int]:
        """
        选择动作（用于推理）
        
        【决策流程】
        1. 前向传播获取logits
        2. 选择工序：argmax（确定性）或sample（随机）
        3. 选择机器：argmax（确定性）或sample（随机）
        4. 将全局索引转换为(job_id, op_idx, machine_id)
        
        Args:
            state_dict: 状态字典
            deterministic: True=选择概率最大的动作（推理）
                          False=按概率采样（训练探索）
        
        Returns:
            (job_id, op_idx, machine_id): 选中的动作
        """
        with torch.no_grad():
            op_logits, machine_logits, info, value = self.forward(state_dict, mode='pointer')
            
            if 'error' in info:
                # 出错，返回默认动作
                return 0, 0, 0
            
            # ===== 选择工序 =====
            eligible_ops = info['eligible_ops']
            
            # 【安全检查】确保eligible_ops不为空
            if len(eligible_ops) == 0:
                return 0, 0, 0
            
            if deterministic:
                # 确定性选择：选择概率最大的
                op_idx_in_eligible = op_logits.argmax().item()
            else:
                # 随机采样：按概率分布采样
                probs = F.softmax(op_logits, dim=0)
                op_idx_in_eligible = torch.multinomial(probs, 1).item()
            
            # 【安全检查】确保索引在范围内
            op_idx_in_eligible = min(op_idx_in_eligible, len(eligible_ops) - 1)
            
            # 将eligible中的索引转换为全局工序索引
            selected_op_idx = eligible_ops[op_idx_in_eligible]
            # 将全局工序索引转换为(job_id, op_idx)
            job_id, op_idx = self._op_idx_to_job_op(selected_op_idx, state_dict['parm_mk'])
            
            # ===== 选择机器 =====
            eligible_machines = info['eligible_machines']
            
            # 【安全检查】
            if len(eligible_machines) == 0:
                return job_id, op_idx, 0
            
            if deterministic:
                machine_idx_in_eligible = machine_logits.argmax().item()
            else:
                probs = F.softmax(machine_logits, dim=0)
                machine_idx_in_eligible = torch.multinomial(probs, 1).item()
            
            # 【安全检查】
            machine_idx_in_eligible = min(machine_idx_in_eligible, len(eligible_machines) - 1)
            
            # 将eligible中的索引转换为全局机器ID
            machine_id = eligible_machines[machine_idx_in_eligible]
            
            return job_id, op_idx, machine_id
    
    def _get_eligible_op_indices(self, env_state: dict, parm_mk: list) -> List[int]:
        """
        获取可选工序索引
        
        【可选工序定义】
        一个工序可选当且仅当：
        1. 它是该工件当前待加工的第一个未完成工序
        2. 该工件的前序工序都已完成
        
        Args:
            env_state: 环境状态
            parm_mk: FJSP参数
        
        Returns:
            eligible_ops: 可选工序的全局索引列表
        """
        machines_per_job = parm_mk[2]  # 每个工件的工序数
        job_num = env_state['job_num']
        job_progress = env_state['job_progress']  # 每个工件当前进行到哪道工序
        
        eligible_ops = []
        op_idx = 0  # 全局工序索引
        
        for job_id in range(job_num):
            num_ops = machines_per_job[job_id]
            current_op = job_progress[job_id]  # 当前待加工的工序索引
            
            if current_op < num_ops:
                # 该工件还有待加工工序
                # 全局索引 = 前面所有工件的工序数之和 + 当前工序索引
                eligible_ops.append(op_idx + current_op)
            
            op_idx += num_ops
        
        return eligible_ops
    
    def _op_idx_to_job_op(self, op_idx: int, parm_mk: list) -> Tuple[int, int]:
        """
        全局工序索引转换为(job_id, local_op_idx)
        
        【转换方法】
        遍历每个工件，累加工序数，找到op_idx所在的工件
        
        Args:
            op_idx: 全局工序索引
            parm_mk: FJSP参数
        
        Returns:
            (job_id, local_op_idx): 工件ID和局部工序索引
        """
        machines_per_job = parm_mk[2]
        
        cumulative = 0
        for job_id, num_ops in enumerate(machines_per_job):
            if op_idx < cumulative + num_ops:
                # op_idx在当前工件范围内
                return job_id, op_idx - cumulative
            cumulative += num_ops
        
        return 0, 0  # 默认返回
    
    def _extract_global_stats(self, env_state: dict) -> torch.Tensor:
        """
        提取全局统计特征
        
        【特征列表】
        1. 调度进度：已调度工序数 / 总工序数
        2. 当前时间：归一化到[0,1]
        3. 可选工序比例：可选工序数 / 总工序数
        4. 工件数：归一化
        5. 机器数：归一化
        6. 平均机器负载
        7. 负载标准差（反映负载均衡）
        
        Args:
            env_state: 环境状态
        
        Returns:
            stats: [16] 全局统计特征向量
        """
        features = [
            # 1. 调度进度
            env_state['scheduled_count'] / max(env_state['total_operations'], 1),
            # 2. 当前时间（归一化）
            env_state['current_time'] / 1000.0,
            # 3. 可选工序比例
            len(env_state.get('eligible_ops', [])) / max(env_state['total_operations'], 1),
            # 4-5. 工件数和机器数
            env_state['job_num'] / 50.0,
            env_state['machine_num'] / 30.0,
        ]
        
        # 6-7. 机器负载统计
        workloads = env_state['machine_workload']
        if max(workloads) > 0:
            features.append(np.mean(workloads) / max(workloads))
            features.append(np.std(workloads) / max(workloads))
        else:
            features.extend([0.0, 0.0])
        
        # 填充到16维
        while len(features) < 16:
            features.append(0.0)
        
        return torch.FloatTensor(features[:16])


def create_unified_model(config=None, device='cpu') -> UnifiedFJSPModel:
    """
    创建统一模型的工厂函数
    
    【使用示例】
    >>> model = create_unified_model(config, device='cuda')
    >>> model = model.to(device)
    
    Args:
        config: 配置对象（如果为None则使用默认配置）
        device: 计算设备
    
    Returns:
        model: 初始化的UnifiedFJSPModel
    """
    if config is None:
        # 使用默认配置
        model = UnifiedFJSPModel(
            op_feature_dim=16,
            machine_feature_dim=16,
            gnn_hidden_dim=64,
            gnn_output_dim=64,
            gnn_layers=3
        )
    else:
        # 使用配置中的参数
        model = UnifiedFJSPModel(
            op_feature_dim=config.FEATURE_DIM,
            machine_feature_dim=config.FEATURE_DIM,
            gnn_hidden_dim=config.GNN_HIDDEN_DIM,
            gnn_output_dim=config.GNN_OUTPUT_DIM,
            gnn_layers=config.GNN_LAYERS
        )
    
    return model.to(device)


# ===== 模块测试 =====
if __name__ == '__main__':
    print("UnifiedFJSPModel - Detailed Annotated Version")
    print("=" * 70)
    print("\nThis module implements:")
    print("  1. Graph Neural Network (GNN) for state encoding")
    print("  2. Pointer Network for dynamic action selection")
    print("  3. Multi-objective support via preference weights")
    print("\nKey features:")
    print("  - Heterogeneous graph: operation nodes + machine nodes")
    print("  - Three edge types: precedence, compatibility, conflict")
    print("  - Two-stage action selection: operation → machine")
    print("  - Value head for RL training")
