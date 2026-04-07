"""
3-Stage Pointer Network - 三段式指针网络

针对重调度问题的升级版本：
Step 1: 选新工序 (op_pointer)
Step 2: 选机器 (machine_pointer)  
Step 3: 选插槽 (slot_pointer) - 核心创新

输入输出格式说明：
- 所有张量默认在CPU上
- mask格式: 1=有效/可选, 0=无效/不可选
- 索引从0开始
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, List, Optional


class BilinearPointer(nn.Module):
    """双线性注意力指针"""
    
    def __init__(self, query_dim: int, key_dim: int, hidden_dim: int = 128):
        """
        初始化双线性指针
        
        Args:
            query_dim (int): 查询向量维度
                示例: 128
            key_dim (int): 键向量维度
                示例: 128
            hidden_dim (int): 内部隐藏维度
                示例: 128
                
        示例:
            >>> pointer = BilinearPointer(query_dim=128, key_dim=128, hidden_dim=128)
        """
        super().__init__()
        self.query_proj = nn.Linear(query_dim, hidden_dim)
        self.key_proj = nn.Linear(key_dim, hidden_dim)
        self.bilinear = nn.Bilinear(hidden_dim, hidden_dim, 1)
        
    def forward(self, query: torch.Tensor, keys: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        双线性注意力前向传播
        
        Args:
            query (torch.Tensor): 查询向量
                形状: [query_dim] 或 [batch, query_dim]
                示例1: torch.randn(128)  # 单样本
                示例2: torch.randn(32, 128)  # batch=32
                含义: 上下文向量，用于与所有keys计算注意力
                
            keys (torch.Tensor): 键向量集合
                形状: [num_keys, key_dim] 或 [batch, num_keys, key_dim]
                示例1: torch.randn(10, 128)  # 10个候选，每个128维
                示例2: torch.randn(32, 10, 128)  # batch=32, 10个候选
                含义: 候选集合的特征表示
                
            mask (torch.Tensor, optional): 掩码
                形状: [num_keys] 或 [batch, num_keys]
                示例1: torch.tensor([1, 1, 1, 0, 0, 1, 0, 1, 1, 0])  # 10个候选，部分有效
                示例2: torch.ones(32, 10)  # batch=32, 所有候选都有效
                含义: 1=该候选可选, 0=该候选不可选（会被mask为-inf）
                默认: None（所有候选都有效）
                
        Returns:
            logits (torch.Tensor): 注意力分数（未归一化）
                形状: [num_keys] 或 [batch, num_keys]
                示例1: torch.tensor([2.5, -1.2, 0.8, -inf, -inf, 3.1, -inf, 1.5, 0.2, -inf])
                示例2: torch.randn(32, 10)
                含义: 每个候选的分数，mask=0的位置为-inf，后续可用softmax得到概率
                
        完整示例:
            >>> pointer = BilinearPointer(query_dim=128, key_dim=128)
            >>> query = torch.randn(128)  # 上下文向量
            >>> keys = torch.randn(5, 128)  # 5个候选
            >>> mask = torch.tensor([1, 1, 0, 1, 1])  # 候选2不可选
            >>> logits = pointer(query, keys, mask)
            >>> print(logits.shape)  # torch.Size([5])
            >>> print(logits[2])  # -inf（被mask）
            >>> probs = F.softmax(logits, dim=0)  # 归一化为概率
            >>> print(probs)  # tensor([0.3, 0.2, 0.0, 0.3, 0.2])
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
    """
    三段式指针网络
    
    Stage 1: 选新工序 (在可执行的新工序中选择)
    Stage 2: 选机器 (在兼容机器中选择)
    Stage 3: 选插槽 (在机器上的插入位置选择)
    """
    
    def __init__(self, 
                 op_feature_dim: int = 20,      # 工序特征维度（扩展后）
                 machine_feature_dim: int = 16,  # 机器特征维度
                 hidden_dim: int = 128,
                 context_dim: int = 128):
        """
        初始化三段式指针网络
        
        Args:
            op_feature_dim (int): 工序输入特征维度
                示例: 20
            machine_feature_dim (int): 机器输入特征维度
                示例: 16
            hidden_dim (int): 隐藏层维度
                示例: 128
            context_dim (int): 上下文向量维度
                示例: 128
                
        示例:
            >>> model = ThreeStagePointer(
            ...     op_feature_dim=20,
            ...     machine_feature_dim=16,
            ...     hidden_dim=128,
            ...     context_dim=128
            ... )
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
        """
        三段式前向传播
        
        Args:
            graph_data (Dict): 图数据字典
                必须包含键:
                - 'op_features' (torch.Tensor): 工序节点特征
                    形状: [num_ops, op_feature_dim]
                    示例: torch.randn(20, 20)  # 20个工序，每个20维特征
                    含义: 每个工序的特征向量（如加工时间、就绪时间等）
                    
                - 'machine_features' (torch.Tensor): 机器节点特征
                    形状: [num_machines, machine_feature_dim]
                    示例: torch.randn(5, 16)  # 5台机器，每个16维特征
                    含义: 每台机器的特征向量（如负载、能力等）
                    
            new_op_mask (torch.Tensor): 新工序掩码
                形状: [num_ops]
                示例: torch.tensor([0, 0, 1, 0, 1, 1, 0, 0, 1, 0, ...])
                含义: 1=该工序是新到达且可执行的, 0=旧工序或不可执行
                注意: 只有mask=1的工序才会被考虑选择
                
            machine_mask (torch.Tensor): 机器掩码
                形状: [num_machines]
                示例: torch.tensor([1, 0, 1, 1, 0])  # 5台机器，机器1和4不兼容
                含义: 1=该机器兼容当前选中的工序, 0=不兼容
                注意: 只有mask=1的机器才会被考虑选择
                
            slot_candidates (torch.Tensor): 插槽候选特征
                形状: [num_slots, slot_feature_dim]
                示例: torch.randn(8, 20)  # 8个插槽候选，每个20维
                含义: 包括机器上所有旧工序节点 + 一个[START]虚拟节点
                格式: [START_node, old_op1, old_op2, ..., old_opN]
                
        Returns:
            三元组 (op_logits, machine_logits, slot_logits):
            
            op_logits (torch.Tensor): 工序选择分数
                形状: [num_ops]
                示例: torch.tensor([-inf, -inf, 2.5, -inf, 1.8, 3.2, -inf, ...])
                含义: 每个工序的未归一化分数，new_op_mask=0的位置为-inf
                后续: 可用F.softmax(op_logits, dim=0)得到选择概率
                
            machine_logits (torch.Tensor): 机器选择分数
                形状: [num_machines]
                示例: torch.tensor([2.1, -inf, 1.5, 2.8, -inf])
                含义: 每台机器的未归一化分数，machine_mask=0的位置为-inf
                后续: 可用F.softmax(machine_logits, dim=0)得到选择概率
                
            slot_logits (torch.Tensor): 插槽选择分数
                形状: [num_slots]
                示例: torch.tensor([1.2, 2.5, 0.8, 3.1, 1.9, ...])
                含义: 每个插槽位置的未归一化分数
                后续: 可用F.softmax(slot_logits, dim=0)得到选择概率
                
        完整示例:
            >>> model = ThreeStagePointer(op_feature_dim=20, machine_feature_dim=16)
            >>> graph_data = {
            ...     'op_features': torch.randn(10, 20),  # 10个工序
            ...     'machine_features': torch.randn(5, 16)  # 5台机器
            ... }
            >>> new_op_mask = torch.tensor([0, 0, 1, 0, 1, 1, 0, 0, 0, 0])  # 工序2,4,5是新工序
            >>> machine_mask = torch.tensor([1, 1, 0, 1, 1])  # 机器2不兼容
            >>> slot_candidates = torch.randn(6, 20)  # 6个插槽候选（START+5个旧工序）
            >>> op_logits, machine_logits, slot_logits = model(
            ...     graph_data, new_op_mask, machine_mask, slot_candidates
            ... )
            >>> print(op_logits.shape)  # torch.Size([10])
            >>> print(machine_logits.shape)  # torch.Size([5])
            >>> print(slot_logits.shape)  # torch.Size([6])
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
        """
        选择动作（推理时使用）
        
        Args:
            graph_data (Dict): 图数据字典（同forward方法）
                示例: {'op_features': torch.randn(10, 20), 'machine_features': torch.randn(5, 16)}
                
            new_op_mask (torch.Tensor): 新工序掩码（同forward方法）
                示例: torch.tensor([0, 0, 1, 0, 1, 1, 0, 0, 0, 0])
                
            machine_mask (torch.Tensor): 机器掩码（同forward方法）
                示例: torch.tensor([1, 1, 0, 1, 1])
                
            slot_candidates (torch.Tensor): 插槽候选特征（同forward方法）
                示例: torch.randn(6, 20)
                
            deterministic (bool): 是否确定性选择
                示例: True
                含义: True=直接选概率最大的, False=按概率采样
                默认: False
                
        Returns:
            三元组 (selected_op, selected_machine, selected_slot):
            
            selected_op (int): 选中的新工序索引
                示例: 4
                含义: 在num_ops个工序中，选中了第4个（从0开始）
                注意: 该索引对应new_op_mask=1的位置
                
            selected_machine (int): 选中的机器索引
                示例: 3
                含义: 在num_machines台机器中，选中了第3台
                注意: 该索引对应machine_mask=1的位置
                
            selected_slot (int): 选中的插槽索引
                示例: 2
                含义: 在slot_candidates中的位置，选中第2个插槽
                解释: 0=插在机器最前面(START), 1=插在第一个旧工序后, ...
                
        完整示例:
            >>> model = ThreeStagePointer(op_feature_dim=20, machine_feature_dim=16)
            >>> graph_data = {
            ...     'op_features': torch.randn(10, 20),
            ...     'machine_features': torch.randn(5, 16)
            ... }
            >>> new_op_mask = torch.tensor([0, 0, 1, 0, 1, 1, 0, 0, 0, 0])
            >>> machine_mask = torch.tensor([1, 1, 0, 1, 1])
            >>> slot_candidates = torch.randn(6, 20)
            >>> # 确定性选择
            >>> op, machine, slot = model.select_actions(
            ...     graph_data, new_op_mask, machine_mask, slot_candidates, deterministic=True
            ... )
            >>> print(f"选中工序{op}，机器{machine}，插槽位置{slot}")
            选中工序4，机器3，插槽位置2
            >>> # 含义: 选中第4个新工序，在第3台机器上，插在第二个旧工序后面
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
    """
    插槽特征提取器
    
    为每台机器生成插槽候选特征
    包括：
    - 机器上所有已调度的旧工序
    - 一个[START]虚拟节点（代表插在机器最前面）
    """
    
    def __init__(self, feature_dim: int = 20):
        """
        初始化插槽特征提取器
        
        Args:
            feature_dim (int): 特征维度
                示例: 20
                
        示例:
            >>> extractor = SlotFeatureExtractor(feature_dim=20)
        """
        self.feature_dim = feature_dim
    
    def extract_slots(self, 
                     machine_id: int,
                     machine_schedule: List[Tuple[float, float, int, int]],
                     op_features: torch.Tensor,
                     op_node_info: List[Dict]) -> torch.Tensor:
        """
        提取插槽候选特征
        
        Args:
            machine_id (int): 机器ID
                示例: 2
                含义: 第2台机器（从0开始）
                
            machine_schedule (List[Tuple[float, float, int, int]]): 机器上的调度
                格式: [(start_time, end_time, job_id, op_idx), ...]
                示例: [
                    (0.0, 5.0, 0, 0),   # 工件0的工序0，0-5时间
                    (5.0, 8.0, 1, 0),   # 工件1的工序0，5-8时间
                    (8.0, 15.0, 0, 1),  # 工件0的工序1，8-15时间
                ]
                含义: 机器上已调度的所有旧工序，按时间排序
                注意: 这些工序的时间区间不应重叠
                
            op_features (torch.Tensor): 所有工序的特征
                形状: [num_ops, feature_dim]
                示例: torch.randn(20, 20)  # 20个工序，每个20维
                含义: 全局工序特征矩阵
                
            op_node_info (List[Dict]): 工序节点信息列表
                格式: [{'job_id': int, 'op_idx': int}, ...]
                示例: [
                    {'job_id': 0, 'op_idx': 0},  # 节点0: 工件0工序0
                    {'job_id': 0, 'op_idx': 1},  # 节点1: 工件0工序1
                    {'job_id': 1, 'op_idx': 0},  # 节点2: 工件1工序0
                    ...
                ]
                含义: 将节点索引映射到(job_id, op_idx)的查找表
                
        Returns:
            slot_features (torch.Tensor): 插槽候选特征
                形状: [num_slots, feature_dim]
                示例: torch.randn(4, 20)  # 4个插槽（START+3个旧工序）
                格式: [START_feature, old_op1_feature, old_op2_feature, old_op3_feature]
                含义: 每个插槽位置的特征向量
                解释:
                    - 索引0: START节点，代表插在机器最前面
                    - 索引i (i>0): 第i个旧工序，代表插在该工序后面
                    
        完整示例:
            >>> extractor = SlotFeatureExtractor(feature_dim=20)
            >>> machine_schedule = [
            ...     (0.0, 5.0, 0, 0),   # 工件0工序0
            ...     (5.0, 8.0, 1, 0),   # 工件1工序0
            ... ]
            >>> op_features = torch.randn(10, 20)
            >>> op_node_info = [
            ...     {'job_id': 0, 'op_idx': 0},
            ...     {'job_id': 0, 'op_idx': 1},
            ...     {'job_id': 1, 'op_idx': 0},
            ...     ...
            ... ]
            >>> slots = extractor.extract_slots(2, machine_schedule, op_features, op_node_info)
            >>> print(slots.shape)  # torch.Size([3, 20])  # START + 2个旧工序
            >>> # slots[0] 是START节点特征
            >>> # slots[1] 对应工件0工序0的特征
            >>> # slots[2] 对应工件1工序0的特征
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
        """
        找到工序节点的索引
        
        Args:
            op_node_info (List[Dict]): 工序节点信息列表
                格式: [{'job_id': int, 'op_idx': int}, ...]
                示例: [{'job_id': 0, 'op_idx': 0}, {'job_id': 0, 'op_idx': 1}, ...]
                
            job_id (int): 工件ID
                示例: 1
                
            op_idx (int): 工序索引
                示例: 0
                
        Returns:
            node_idx (Optional[int]): 节点索引
                示例: 2
                含义: 在op_node_info列表中的位置
                返回None表示未找到
                
        示例:
            >>> op_node_info = [
            ...     {'job_id': 0, 'op_idx': 0},  # 节点0
            ...     {'job_id': 0, 'op_idx': 1},  # 节点1
            ...     {'job_id': 1, 'op_idx': 0},  # 节点2
            ... ]
            >>> idx = self._find_op_node(op_node_info, job_id=1, op_idx=0)
            >>> print(idx)  # 2
        """
        for i, info in enumerate(op_node_info):
            if info['job_id'] == job_id and info['op_idx'] == op_idx:
                return i
        return None
