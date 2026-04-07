"""
Unified FJSP Model - Integrating All Improvements
整合所有改进的统一模型架构

改进整合：
1. GA Expert Data (改进1) - 高质量训练数据
2. GNN State Encoding (改进2) - 图神经网络状态编码
3. Pointer Network (改进3) - 动态动作空间
4. DAgger + PPO (改进4) - 进阶训练范式
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np

from IL.core.graph_builder import FJSPGraphBuilder, HeterogeneousGNN
from IL.core.pointer_network import BilinearPointer


class UnifiedFJSPModel(nn.Module):
    """
    统一的FJSP策略模型
    
    架构：
    Input: FJSP State (env_state + parm_mk)
      ↓
    Graph Builder → Heterogeneous Graph
      ↓
    GNN Encoder → Node Embeddings + Global Feature
      ↓
    Pointer Networks → Dynamic Action Selection
      - Operation Pointer (select job/op)
      - Machine Pointer (select machine)
      ↓
    Output: (job_id, op_idx, machine_id), value
    
    Attributes:
        gnn_output_dim (int): GNN输出维度。
        dropout (nn.Dropout): Dropout层。
        graph_builder (FJSPGraphBuilder): 图构建器。
        gnn (HeterogeneousGNN): 异构图神经网络。
        context_encoder (nn.Sequential): 上下文编码器。
        op_pointer (BilinearPointer): 工序选择Pointer网络。
        machine_pointer (BilinearPointer): 机器选择Pointer网络。
        op_to_machine (nn.Sequential): 工序到机器的编码器。
        value_head (nn.Sequential): 价值头，用于RL训练。
        use_traditional_head (bool): 是否使用传统输出头。
        max_jobs (int): 最大工件数。
        max_machines (int): 最大机器数。
    """
    
    def __init__(self,
                 op_feature_dim: int = 16,
                 machine_feature_dim: int = 16,
                 gnn_hidden_dim: int = 64,
                 gnn_output_dim: int = 64,
                 gnn_layers: int = 3,
                 pointer_type: str = 'bilinear',
                 dropout: float = 0.1):
        """
        初始化UnifiedFJSPModel。
        
        Args:
            op_feature_dim (int): 工序节点特征维度。默认为16。
            machine_feature_dim (int): 机器节点特征维度。默认为16。
            gnn_hidden_dim (int): GNN隐藏层维度。默认为64。
            gnn_output_dim (int): GNN输出维度。默认为64。
            gnn_layers (int): GNN层数。默认为3。
            pointer_type (str): Pointer类型 ('bilinear' or 'attention')。默认为'bilinear'。
            dropout (float): Dropout概率。默认为0.1。
        """
        super().__init__()
        
        self.gnn_output_dim = gnn_output_dim
        self.dropout = nn.Dropout(dropout)
        
        # ===== 改进2: GNN状态编码 =====
        self.graph_builder = FJSPGraphBuilder()
        self.gnn = HeterogeneousGNN(
            op_feature_dim=op_feature_dim,
            machine_feature_dim=machine_feature_dim,
            hidden_dim=gnn_hidden_dim,
            output_dim=gnn_output_dim,
            num_layers=gnn_layers
        )
        
        # 上下文编码器
        self.context_encoder = nn.Sequential(
            nn.Linear(gnn_output_dim + 16, gnn_output_dim),
            nn.ReLU(),
            nn.LayerNorm(gnn_output_dim),
            self.dropout
        )
        
        # ===== 改进3: Pointer Network动态动作选择 =====
        if pointer_type == 'bilinear':
            self.op_pointer = BilinearPointer(gnn_output_dim)
            self.machine_pointer = BilinearPointer(gnn_output_dim)
        else:
            # 可以添加其他pointer类型
            self.op_pointer = BilinearPointer(gnn_output_dim)
            self.machine_pointer = BilinearPointer(gnn_output_dim)
        
        # 机器选择编码器
        self.op_to_machine = nn.Sequential(
            nn.Linear(gnn_output_dim, gnn_output_dim),
            nn.ReLU(),
            self.dropout
        )
        
        # Value Head (用于RL训练)
        self.value_head = nn.Sequential(
            nn.Linear(gnn_output_dim, gnn_output_dim // 2),
            nn.ReLU(),
            self.dropout,
            nn.Linear(gnn_output_dim // 2, 1)
        )
        
        # 可选：传统输出头（用于BC训练）
        self.use_traditional_head = False
        self.max_jobs = 50
        self.max_machines = 30
        
        self._init_weights()
    
    def _init_weights(self):
        """
        初始化网络权重。
        
        使用Xavier均匀分布初始化所有Linear层的权重，
        偏置项初始化为零。
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, state_dict: Dict, 
                mode: str = 'pointer') -> Tuple:
        """
        前向传播。
        
        Args:
            state_dict (Dict): 状态字典，包含：
                - 'env_state' (dict): 环境状态。
                - 'parm_mk' (list): FJSP参数。
            mode (str): 前向模式，可选'pointer'或'traditional'。默认为'pointer'。
        
        Returns:
            Tuple: 根据mode不同返回不同输出：
                - 'pointer'模式: (op_logits, machine_logits, info, value)
                - 'traditional'模式: (job_logits, machine_logits, value)
        """
        env_state = state_dict['env_state']
        parm_mk = state_dict['parm_mk']
        
        # 获取设备
        device = next(self.parameters()).device
        
        # ===== 构建图并编码 =====
        graph_data = self.graph_builder.build_from_env(env_state, parm_mk)
        
        # 移动数据到设备
        for key in ['op_features', 'machine_features', 'edge_index_precedence',
                    'edge_index_machine_compat', 'edge_index_conflict', 'node_types']:
            if key in graph_data and isinstance(graph_data[key], torch.Tensor):
                graph_data[key] = graph_data[key].to(device)
        
        # GNN编码
        global_feature = self.gnn(graph_data)
        op_embeddings, machine_embeddings = self.gnn.get_node_embeddings(graph_data)
        
        # 添加上下文
        global_stats = self._extract_global_stats(env_state).to(device)
        context = torch.cat([global_feature, global_stats], dim=-1)
        context = self.context_encoder(context)
        context = self.dropout(context)
        
        # 计算value
        value = self.value_head(context)
        
        if mode == 'pointer':
            # ===== Pointer Network模式（改进3）=====
            return self._forward_pointer(
                context, op_embeddings, machine_embeddings,
                env_state, parm_mk, device
            ) + (value,)
        else:
            # ===== 传统模式（用于兼容性）=====
            return self._forward_traditional(context) + (value,)
    
    def _forward_pointer(self, context: torch.Tensor,
                        op_embeddings: torch.Tensor,
                        machine_embeddings: torch.Tensor,
                        env_state: dict,
                        parm_mk: list,
                        device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Pointer Network前向传播。
        
        Args:
            context (torch.Tensor): 上下文特征，形状为 (gnn_output_dim,)。
            op_embeddings (torch.Tensor): 工序节点嵌入，形状为 (num_ops, gnn_output_dim)。
            machine_embeddings (torch.Tensor): 机器节点嵌入，形状为 (num_machines, gnn_output_dim)。
            env_state (dict): 环境状态。
            parm_mk (list): FJSP参数。
            device (torch.device): 计算设备。
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor, Dict]: 包含：
                - op_logits (torch.Tensor): 工序选择的logits，形状为 (num_eligible_ops,)。
                - machine_logits (torch.Tensor): 机器选择的logits，形状为 (num_eligible_machines,)。
                - info (Dict): 包含选中工序索引、可选工序列表、可选机器列表的字典。
        """
        
        # 获取可选工序
        eligible_ops = self._get_eligible_op_indices(env_state, parm_mk)
        
        if len(eligible_ops) == 0:
            return (torch.tensor([], device=device),
                   torch.tensor([], device=device),
                   {'error': 'no_eligible_ops', 'eligible_ops': [], 'eligible_machines': []})
        
        # 获取可选工序嵌入
        eligible_op_emb = op_embeddings[eligible_ops]
        
        # Pointer选择工序
        op_mask = torch.ones(len(eligible_ops), device=device)
        op_logits = self.op_pointer(context, eligible_op_emb, op_mask)
        
        # 安全地获取选中的工序
        if len(op_logits) == 0:
            return (torch.tensor([], device=device),
                   torch.tensor([], device=device),
                   {'error': 'empty_op_logits', 'eligible_ops': eligible_ops, 'eligible_machines': []})
        
        # 获取选中工序的可选机器
        selected_op_idx = eligible_ops[op_logits.argmax().item()]
        eligible_machines = self._get_eligible_machines(selected_op_idx, parm_mk)
        
        if len(eligible_machines) == 0:
            return (op_logits,
                   torch.tensor([], device=device),
                   {'error': 'no_eligible_machines', 
                    'eligible_ops': eligible_ops,
                    'eligible_machines': []})
        
        # 获取可选机器嵌入
        eligible_machine_emb = machine_embeddings[eligible_machines]
        
        # 结合上下文和选中工序
        selected_op_feature = op_embeddings[selected_op_idx]
        machine_context = context + self.op_to_machine(selected_op_feature)
        
        # Pointer选择机器
        machine_mask = torch.ones(len(eligible_machines), device=device)
        machine_logits = self.machine_pointer(machine_context, eligible_machine_emb, machine_mask)
        
        info = {
            'selected_op_idx': selected_op_idx,
            'eligible_ops': eligible_ops,
            'eligible_machines': eligible_machines,
        }
        
        return op_logits, machine_logits, info
    
    def _forward_traditional(self, context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        传统前向传播（固定维度输出）- 用于兼容性。
        
        Args:
            context (torch.Tensor): 上下文特征，形状为 (gnn_output_dim,)。
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 包含：
                - job_logits (torch.Tensor): 工件选择的logits，形状为 (max_jobs,)。
                - machine_logits (torch.Tensor): 机器选择的logits，形状为 (max_machines,)。
        """
        # 使用可学习的线性层而不是随机数
        if not hasattr(self, '_traditional_job_head'):
            self._traditional_job_head = nn.Linear(self.gnn_output_dim, self.max_jobs).to(context.device)
            self._traditional_machine_head = nn.Linear(self.gnn_output_dim, self.max_machines).to(context.device)
        
        job_logits = self._traditional_job_head(context)
        machine_logits = self._traditional_machine_head(context)
        return job_logits, machine_logits
    
    def select_action(self, state_dict: Dict, 
                     deterministic: bool = True) -> Tuple[int, int, int]:
        """
        选择动作（用于推理）。
        
        Args:
            state_dict (Dict): 状态字典，包含：
                - 'env_state' (dict): 环境状态。
                - 'parm_mk' (list): FJSP参数。
            deterministic (bool): 是否确定性选择（True=argmax, False=sample）。默认为True。
        
        Returns:
            Tuple[int, int, int]: 包含：
                - job_id (int): 选中的工件ID。
                - op_idx (int): 选中的工序索引。
                - machine_id (int): 选中的机器ID。
        """
        with torch.no_grad():
            op_logits, machine_logits, info, value = self.forward(state_dict, mode='pointer')
            
            if 'error' in info:
                return 0, 0, 0
            
            # 选择工序
            eligible_ops = info['eligible_ops']
            if len(eligible_ops) == 0:
                return 0, 0, 0
            
            if deterministic:
                op_idx_in_eligible = op_logits.argmax().item()
            else:
                probs = F.softmax(op_logits, dim=0)
                op_idx_in_eligible = torch.multinomial(probs, 1).item()
            
            # 安全检查：确保索引在范围内
            op_idx_in_eligible = min(op_idx_in_eligible, len(eligible_ops) - 1)
            
            selected_op_idx = eligible_ops[op_idx_in_eligible]
            job_id, op_idx = self._op_idx_to_job_op(selected_op_idx, state_dict['parm_mk'])
            
            # 选择机器
            eligible_machines = info['eligible_machines']
            if len(eligible_machines) == 0:
                return job_id, op_idx, 0
            
            if deterministic:
                machine_idx_in_eligible = machine_logits.argmax().item()
            else:
                probs = F.softmax(machine_logits, dim=0)
                machine_idx_in_eligible = torch.multinomial(probs, 1).item()
            
            # 安全检查：确保索引在范围内
            machine_idx_in_eligible = min(machine_idx_in_eligible, len(eligible_machines) - 1)
            
            machine_id = eligible_machines[machine_idx_in_eligible]
            
            return job_id, op_idx, machine_id
    
    def get_action_probabilities(self, state_dict: Dict) -> Dict:
        """
        获取动作概率分布（用于分析）。
        
        Args:
            state_dict (Dict): 状态字典，包含：
                - 'env_state' (dict): 环境状态。
                - 'parm_mk' (list): FJSP参数。
        
        Returns:
            Dict: 包含以下键的字典：
                - 'op_probs' (np.ndarray): 工序选择概率分布，形状为 (num_eligible_ops,)。
                - 'machine_probs' (np.ndarray): 机器选择概率分布，形状为 (num_eligible_machines,)，
                  如果没有可选机器则为None。
                - 'value' (float): 状态价值估计。
                - 'info' (Dict): 包含选中工序索引、可选工序列表、可选机器列表的字典。
        """
        with torch.no_grad():
            op_logits, machine_logits, info, value = self.forward(state_dict, mode='pointer')
            
            result = {
                'op_probs': F.softmax(op_logits, dim=0).cpu().numpy(),
                'machine_probs': F.softmax(machine_logits, dim=0).cpu().numpy() if len(machine_logits) > 0 else None,
                'value': value.item(),
                'info': info
            }
            
            return result
    
    def _get_eligible_op_indices(self, env_state: dict, parm_mk: list) -> List[int]:
        """
        获取可选工序索引列表。
        
        Args:
            env_state (dict): 环境状态，包含：
                - 'job_num' (int): 工件数量。
                - 'job_progress' (list): 各工件的当前进度。
            parm_mk (list): FJSP参数，其中parm_mk[2]为每个工件的工序数。
        
        Returns:
            List[int]: 可选工序的全局索引列表。
        """
        machines_per_job = parm_mk[2]
        job_num = env_state['job_num']
        job_progress = env_state['job_progress']
        
        eligible_ops = []
        op_idx = 0
        
        for job_id in range(job_num):
            num_ops = machines_per_job[job_id]
            current_op = job_progress[job_id]
            
            if current_op < num_ops:
                # 该工件还有待加工工序
                eligible_ops.append(op_idx + current_op)
            
            op_idx += num_ops
        
        return eligible_ops
    
    def _get_eligible_machines(self, op_idx: int, parm_mk: list) -> List[int]:
        """
        获取指定工序的可选机器列表。
        
        Args:
            op_idx (int): 全局工序索引。
            parm_mk (list): FJSP参数，包含：
                - parm_mk[0]: Tmachine矩阵。
                - parm_mk[2]: 每个工件的工序数。
                - parm_mk[4]: start矩阵。
                - parm_mk[5]: lenth矩阵。
        
        Returns:
            List[int]: 可选机器的ID列表。
        """
        Tmachine = parm_mk[0]
        start = parm_mk[4]
        lenth = parm_mk[5]
        machines_per_job = parm_mk[2]
        
        # 找到对应的job_id和local_op_idx
        job_id, local_op_idx = self._op_idx_to_job_op(op_idx, parm_mk)
        
        # 获取可选机器
        highs = start[job_id][local_op_idx]
        lows = highs - lenth[job_id][local_op_idx]
        
        machine_options = []
        for k in range(lows, highs):
            machine_id = int(Tmachine[job_id, k]) - 1
            machine_options.append(machine_id)
        
        return machine_options
    
    def _op_idx_to_job_op(self, op_idx: int, parm_mk: list) -> Tuple[int, int]:
        """
        将全局工序索引转换为(job_id, local_op_idx)。
        
        Args:
            op_idx (int): 全局工序索引。
            parm_mk (list): FJSP参数，其中parm_mk[2]为每个工件的工序数。
        
        Returns:
            Tuple[int, int]: 包含：
                - job_id (int): 工件ID。
                - local_op_idx (int): 工件内的局部工序索引。
        """
        machines_per_job = parm_mk[2]
        
        cumulative = 0
        for job_id, num_ops in enumerate(machines_per_job):
            if op_idx < cumulative + num_ops:
                return job_id, op_idx - cumulative
            cumulative += num_ops
        
        return 0, 0
    
    def _extract_global_stats(self, env_state: dict) -> torch.Tensor:
        """
        提取全局统计特征。
        
        Args:
            env_state (dict): 环境状态，包含：
                - 'scheduled_count' (int): 已调度工序数。
                - 'total_operations' (int): 总工序数。
                - 'current_time' (float): 当前时间。
                - 'eligible_ops' (list): 可选工序列表。
                - 'job_num' (int): 工件数量。
                - 'machine_num' (int): 机器数量。
                - 'machine_workload' (list): 机器负载列表。
                - 'job_remaining_ops' (list): 各工件剩余工序数列表。
        
        Returns:
            torch.Tensor: 全局统计特征向量，形状为 (16,)。
        """
        features = [
            env_state['scheduled_count'] / max(env_state['total_operations'], 1),
            env_state['current_time'] / 1000.0,
            len(env_state.get('eligible_ops', [])) / max(env_state['total_operations'], 1),
            env_state['job_num'] / 50.0,
            env_state['machine_num'] / 30.0,
        ]
        
        # 机器负载
        workloads = env_state['machine_workload']
        features.append(np.mean(workloads) / max(max(workloads), 1) if max(workloads) > 0 else 0)
        features.append(np.std(workloads) / max(max(workloads), 1) if max(workloads) > 0 else 0)
        
        # 工件进度
        remaining = env_state['job_remaining_ops']
        features.append(np.mean(remaining) / max(max(remaining), 1) if max(remaining) > 0 else 0)
        
        # 填充
        while len(features) < 16:
            features.append(0.0)
        
        return torch.FloatTensor(features[:16])
    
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
                - op_logits (torch.Tensor): 工序选择logits
                - machine_logits (torch.Tensor): 机器选择logits
        """
        # 启用dropout（通过train模式）
        self.train()
        
        # 调用forward获取输出
        op_logits, machine_logits, info, value = self.forward(state_dict, mode='pointer')
        
        # 恢复eval模式
        self.eval()
        
        return op_logits, machine_logits


def create_unified_model(device='cpu', **kwargs):
    """
    创建统一模型。
    
    Args:
        device (str): 模型所在的设备，可选'cpu'或'cuda'。默认为'cpu'。
        **kwargs: 传递给UnifiedFJSPModel的额外参数。
    
    Returns:
        UnifiedFJSPModel: 创建并移动到指定设备的模型实例。
    """
    model = UnifiedFJSPModel(**kwargs)
    return model.to(device)


def save_unified_model(model, filepath, epoch=None, metrics=None, optimizer_state=None):
    """
    保存统一模型。
    
    Args:
        model (UnifiedFJSPModel): 要保存的模型。
        filepath (str): 保存路径。
        epoch (int, optional): 当前训练轮次。默认为None。
        metrics (dict, optional): 训练指标字典。默认为None。
        optimizer_state (dict, optional): 优化器状态字典。默认为None。
    
    Returns:
        None
    """
    import os
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_config': {
            'gnn_output_dim': model.gnn_output_dim,
            'max_jobs': model.max_jobs,
            'max_machines': model.max_machines,
        }
    }
    
    if epoch is not None:
        checkpoint['epoch'] = epoch
    if metrics is not None:
        checkpoint['metrics'] = metrics
    if optimizer_state is not None:
        checkpoint['optimizer_state'] = optimizer_state
    
    torch.save(checkpoint, filepath)
    print(f"Model saved to {filepath}")


def load_unified_model(filepath, device='cpu', optimizer=None):
    """
    加载统一模型。
    
    Args:
        filepath (str): 模型文件路径。
        device (str): 加载模型的设备，可选'cpu'或'cuda'。默认为'cpu'。
        optimizer (torch.optim.Optimizer, optional): 优化器实例，用于加载优化器状态。默认为None。
    
    Returns:
        Tuple[UnifiedFJSPModel, dict]: 包含：
            - model (UnifiedFJSPModel): 加载的模型实例。
            - checkpoint (dict): 完整的检查点字典。
    """
    checkpoint = torch.load(filepath, map_location=device)
    config = checkpoint['model_config']
    
    model = UnifiedFJSPModel(
        gnn_output_dim=config.get('gnn_output_dim', 64)
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    if optimizer is not None and 'optimizer_state' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state'])
    
    return model, checkpoint
