"""
3-Stage Pointer Network - 三段式指针网络

针对重调度问题的升级版本：
Step 1: 选新工序 (op_pointer)
Step 2: 选机器 (machine_pointer)  
Step 3: 选插槽 (slot_pointer) - 核心创新
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, List, Optional


class BilinearPointer(nn.Module):
    """双线性注意力指针
    
    使用双线性注意力机制计算query与keys之间的相似度分数，
    用于指针网络中的选择操作。
    """
    
    def __init__(self, query_dim: int, key_dim: int, hidden_dim: int = 128):
        """初始化双线性注意力指针
        
        Args:
            query_dim (int): Query向量的维度
            key_dim (int): Key向量的维度
            hidden_dim (int, optional): 隐藏层维度，默认为128
        """
        super().__init__()
        self.query_proj = nn.Linear(query_dim, hidden_dim)
        self.key_proj = nn.Linear(key_dim, hidden_dim)
        self.bilinear = nn.Bilinear(hidden_dim, hidden_dim, 1)
        
    def forward(self, query: torch.Tensor, keys: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """前向传播计算注意力分数
        
        Args:
            query (torch.Tensor): Query向量，形状为[query_dim]或[batch, query_dim]
            keys (torch.Tensor): Key向量，形状为[num_keys, key_dim]或[batch, num_keys, key_dim]
            mask (torch.Tensor, optional): 掩码向量，形状为[num_keys]或[batch, num_keys]，
                其中1表示有效，0表示无效，默认为None
            
        Returns:
            torch.Tensor: 注意力logits，形状为[num_keys]或[batch, num_keys]
        """
        # 处理batch维度
        if query.dim() == 1:
            query = query.unsqueeze(0)
            keys = keys.unsqueeze(0)
            if mask is not None:
                mask = mask.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        # 投影
        query_proj = self.query_proj(query)  # [batch, hidden_dim]
        keys_proj = self.key_proj(keys)      # [batch, num_keys, hidden_dim]
        
        # 双线性注意力
        # query_proj: [batch, hidden_dim]
        # keys_proj: [batch, num_keys, hidden_dim]
        batch_size, num_keys, hidden_dim = keys_proj.shape
        
        # 扩展query以匹配keys
        query_expanded = query_proj.unsqueeze(1).expand(-1, num_keys, -1)
        # [batch, num_keys, hidden_dim]
        
        # 计算双线性得分
        logits = self.bilinear(
            query_expanded.reshape(-1, hidden_dim),
            keys_proj.reshape(-1, hidden_dim)
        ).reshape(batch_size, num_keys)
        
        # 应用mask
        if mask is not None:
            logits = logits.masked_fill(mask == 0, float('-inf'))
        
        if squeeze_output:
            logits = logits.squeeze(0)
        
        return logits


class ThreeStagePointer(nn.Module):
    """三段式指针网络
    
    针对重调度问题的三阶段决策网络：
    Stage 1: 选新工序 (在可执行的新工序中选择)
    Stage 2: 选机器 (在兼容机器中选择)
    Stage 3: 选插槽 (在机器上的插入位置选择)
    """
    
    def __init__(self, 
                 op_feature_dim: int = 20,      # 工序特征维度（扩展后）
                 machine_feature_dim: int = 16,  # 机器特征维度
                 hidden_dim: int = 128,
                 context_dim: int = 128):
        """初始化三段式指针网络
        
        Args:
            op_feature_dim (int, optional): 工序特征维度，默认为20
            machine_feature_dim (int, optional): 机器特征维度，默认为16
            hidden_dim (int, optional): 隐藏层维度，默认为128
            context_dim (int, optional): 上下文向量维度，默认为128
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.context_dim = context_dim
        
        # 特征编码器
        self.op_encoder = nn.Sequential(
            nn.Linear(op_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.machine_encoder = nn.Sequential(
            nn.Linear(machine_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Context编码器（全局信息）
        self.context_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, context_dim),
            nn.ReLU()
        )
        
        # Stage 1: 工序选择指针
        self.op_pointer = BilinearPointer(context_dim, hidden_dim, hidden_dim)
        
        # Stage 2: 机器选择指针
        # 基于选中工序更新context
        self.op_to_machine = nn.Sequential(
            nn.Linear(context_dim + hidden_dim, context_dim),
            nn.ReLU()
        )
        self.machine_pointer = BilinearPointer(context_dim, hidden_dim, hidden_dim)
        
        # Stage 3: 插槽选择指针【核心创新】
        # 基于前两步的context
        self.context_to_slot = nn.Sequential(
            nn.Linear(context_dim + hidden_dim, context_dim),
            nn.ReLU()
        )
        self.slot_pointer = BilinearPointer(context_dim, hidden_dim, hidden_dim)
        
    def forward(self, 
                graph_data: Dict,
                new_op_mask: torch.Tensor,
                machine_mask: torch.Tensor,
                slot_candidates: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """三段式前向传播
        
        Args:
            graph_data (Dict): 图数据字典，包含以下键：
                - op_features (torch.Tensor): 工序特征，形状为[num_ops, op_feature_dim]
                - machine_features (torch.Tensor): 机器特征，形状为[num_machines, machine_feature_dim]
            new_op_mask (torch.Tensor): 新工序掩码，形状为[num_ops]，
                其中1表示可执行的新工序，0表示旧工序或不可执行
            machine_mask (torch.Tensor): 机器掩码，形状为[num_machines]，
                其中1表示兼容，0表示不兼容
            slot_candidates (torch.Tensor): 插槽候选特征，形状为[num_slots, slot_feature_dim]，
                包括机器上所有旧工序节点 + 一个[START]虚拟节点
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: 包含三个元素的元组：
                - op_logits (torch.Tensor): 工序选择logits，形状为[num_ops]
                - machine_logits (torch.Tensor): 机器选择logits，形状为[num_machines]
                - slot_logits (torch.Tensor): 插槽选择logits，形状为[num_slots]
        """
        # 编码特征
        op_encoded = self.op_encoder(graph_data['op_features'])  # [num_ops, hidden_dim]
        machine_encoded = self.machine_encoder(graph_data['machine_features'])  # [num_machines, hidden_dim]
        
        # 计算全局context
        # 使用所有节点的平均作为全局表示
        op_global = op_encoded.mean(dim=0)  # [hidden_dim]
        machine_global = machine_encoded.mean(dim=0)  # [hidden_dim]
        global_context = torch.cat([op_global, machine_global], dim=0)  # [hidden_dim * 2]
        
        context = self.context_encoder(global_context)  # [context_dim]
        
        # Stage 1: 选新工序
        op_logits = self.op_pointer(context, op_encoded, new_op_mask)
        
        # 获取选中的工序特征（使用softmax加权，训练时使用gumbel-softmax或直接从分布采样）
        op_probs = F.softmax(op_logits, dim=0)
        selected_op_feature = torch.matmul(op_probs.unsqueeze(0), op_encoded).squeeze(0)  # [hidden_dim]
        
        # Stage 2: 选机器
        context_for_machine = self.op_to_machine(
            torch.cat([context, selected_op_feature], dim=0)
        )  # [context_dim]
        machine_logits = self.machine_pointer(context_for_machine, machine_encoded, machine_mask)
        
        # 获取选中的机器特征
        machine_probs = F.softmax(machine_logits, dim=0)
        selected_machine_feature = torch.matmul(machine_probs.unsqueeze(0), machine_encoded).squeeze(0)
        
        # Stage 3: 选插槽【核心创新】
        context_for_slot = self.context_to_slot(
            torch.cat([context_for_machine, selected_machine_feature], dim=0)
        )  # [context_dim]
        
        # 编码插槽候选
        slot_encoded = self.op_encoder(slot_candidates)  # 复用op_encoder或单独定义
        slot_logits = self.slot_pointer(context_for_slot, slot_encoded)
        
        return op_logits, machine_logits, slot_logits
    
    def select_actions(self,
                      graph_data: Dict,
                      new_op_mask: torch.Tensor,
                      machine_mask: torch.Tensor,
                      slot_candidates: torch.Tensor,
                      deterministic: bool = False) -> Tuple[int, int, int]:
        """选择动作（推理时使用）
        
        Args:
            graph_data (Dict): 图数据字典，包含以下键：
                - op_features (torch.Tensor): 工序特征
                - machine_features (torch.Tensor): 机器特征
            new_op_mask (torch.Tensor): 新工序掩码，形状为[num_ops]
            machine_mask (torch.Tensor): 机器掩码，形状为[num_machines]
            slot_candidates (torch.Tensor): 插槽候选特征，形状为[num_slots, slot_feature_dim]
            deterministic (bool, optional): 是否使用确定性选择（argmax），
                如果为False则使用采样，默认为False
            
        Returns:
            Tuple[int, int, int]: 包含三个元素的元组：
                - selected_op (int): 选中的新工序索引
                - selected_machine (int): 选中的机器索引
                - selected_slot (int): 选中的插槽索引（在slot_candidates中的位置）
        """
        with torch.no_grad():
            op_logits, machine_logits, slot_logits = self.forward(
                graph_data, new_op_mask, machine_mask, slot_candidates
            )
            
            if deterministic:
                selected_op = op_logits.argmax().item()
                selected_machine = machine_logits.argmax().item()
                selected_slot = slot_logits.argmax().item()
            else:
                selected_op = torch.multinomial(F.softmax(op_logits, dim=0), 1).item()
                selected_machine = torch.multinomial(F.softmax(machine_logits, dim=0), 1).item()
                selected_slot = torch.multinomial(F.softmax(slot_logits, dim=0), 1).item()
            
            return selected_op, selected_machine, selected_slot


class SlotFeatureExtractor:
    """插槽特征提取器
    
    为每台机器生成插槽候选特征，包括：
    - 机器上所有已调度的旧工序
    - 一个[START]虚拟节点（代表插在机器最前面）
    """
    
    def __init__(self, feature_dim: int = 20):
        """初始化插槽特征提取器
        
        Args:
            feature_dim (int, optional): 特征维度，默认为20
        """
        self.feature_dim = feature_dim
    
    def extract_slots(self, 
                     machine_id: int,
                     machine_schedule: List[Tuple[float, float, int, int]],
                     op_features: torch.Tensor,
                     op_node_info: List[Dict]) -> torch.Tensor:
        """提取插槽候选特征
        
        Args:
            machine_id (int): 机器ID
            machine_schedule (List[Tuple[float, float, int, int]]): 机器上的调度计划，
                每个元素为(start_time, end_time, job_id, op_idx)的元组
            op_features (torch.Tensor): 所有工序的特征，形状为[num_ops, feature_dim]
            op_node_info (List[Dict]): 工序节点信息列表，每个元素为包含job_id和op_idx的字典
            
        Returns:
            torch.Tensor: 插槽特征，形状为[num_slots, feature_dim]
        """
        slots = []
        
        # 1. [START]虚拟节点（插在机器最前面）
        start_slot = torch.zeros(self.feature_dim)
        start_slot[0] = -1.0  # 标记为START
        start_slot[1] = machine_id / 10.0  # 机器ID
        slots.append(start_slot)
        
        # 2. 机器上所有旧工序
        for start_time, end_time, job_id, op_idx in machine_schedule:
            # 找到对应的工序节点
            node_idx = self._find_op_node(op_node_info, job_id, op_idx)
            if node_idx is not None:
                slot_feature = op_features[node_idx].clone()
                # 可以添加额外的时间信息
                slots.append(slot_feature)
        
        return torch.stack(slots) if slots else torch.zeros((1, self.feature_dim))
    
    def _find_op_node(self, op_node_info: List[Dict], job_id: int, op_idx: int) -> Optional[int]:
        """找到工序节点的索引
        
        Args:
            op_node_info (List[Dict]): 工序节点信息列表，每个元素为包含job_id和op_idx的字典
            job_id (int): 作业ID
            op_idx (int): 工序索引
            
        Returns:
            Optional[int]: 工序节点的索引，如果未找到则返回None
        """
        for i, info in enumerate(op_node_info):
            if info['job_id'] == job_id and info['op_idx'] == op_idx:
                return i
        return None
