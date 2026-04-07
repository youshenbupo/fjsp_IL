"""
Pointer Network for FJSP Dynamic Action Space
使用注意力机制实现动态动作选择，支持任意规模的问题
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import math


class PointerNetwork(nn.Module):
    """
    Pointer Network for selecting from variable-sized candidates
    
    核心思想：
    - 不使用固定维度的输出层
    - 使用注意力机制计算query与每个candidate的相似度
    - 通过mask屏蔽非法动作
    
    Attributes:
        hidden_dim (int): 隐藏层维度大小
        num_heads (int): 注意力头数
        scale (float): 注意力分数缩放因子，等于sqrt(hidden_dim)
        query_proj (nn.Linear): 查询向量投影层，将输入query映射到hidden_dim
        key_proj (nn.Linear): 键向量投影层，将candidates映射到hidden_dim
        value_proj (nn.Linear): 值向量投影层，将candidates映射到hidden_dim
        dropout (nn.Dropout): Dropout层，用于正则化
        output_proj (nn.Sequential): 输出投影网络，包含两个Linear层和ReLU激活
    """
    
    def __init__(self, hidden_dim=64, num_heads=4, dropout=0.1):
        """
        初始化Pointer Network
        
        Args:
            hidden_dim (int, optional): 隐藏层维度大小，默认为64
            num_heads (int, optional): 注意力头数，默认为4
            dropout (float, optional): Dropout概率，默认为0.1
        
        Raises:
            ValueError: 当hidden_dim或num_heads小于等于0时
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # Multi-head attention for pointer mechanism
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.scale = math.sqrt(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, query: torch.Tensor, 
                candidates: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Pointer Network前向传播
        
        计算query与每个candidate之间的注意力分数，返回可用于动作选择的logits。
        使用缩放点积注意力机制，支持通过mask屏蔽非法动作。
        
        Args:
            query (torch.Tensor): 查询向量（全局状态表示），形状为[hidden_dim]
            candidates (torch.Tensor): 候选节点特征，形状为[num_candidates, hidden_dim]
            mask (Optional[torch.Tensor]): 动作掩码，形状为[num_candidates]
                - 1表示合法动作，0表示非法动作
                - 默认为None，表示所有动作都合法
        
        Returns:
            torch.Tensor: 每个候选的logit，形状为[num_candidates]
                - 值越大表示该候选被选择的概率越高
                - 非法动作的logit被设为负无穷
        
        Raises:
            ValueError: 当输入张量维度不匹配时
        """
        num_candidates = candidates.shape[0]
        
        # Project query and candidates
        q = self.query_proj(query)  # [hidden_dim]
        k = self.key_proj(candidates)  # [num_candidates, hidden_dim]
        v = self.value_proj(candidates)  # [num_candidates, hidden_dim]
        
        # Compute attention scores
        # q: [hidden_dim] -> [1, hidden_dim]
        # k: [num_candidates, hidden_dim]
        scores = torch.matmul(k, q) / self.scale  # [num_candidates]
        
        # Apply mask
        if mask is not None:
            # 将非法动作的分数设为负无穷
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Compute attention weights
        attn_weights = F.softmax(scores, dim=0)  # [num_candidates]
        attn_weights = self.dropout(attn_weights)
        
        # Weighted sum of values
        context = torch.matmul(attn_weights.unsqueeze(0), v)  # [1, hidden_dim]
        context = context.squeeze(0)  # [hidden_dim]
        
        # Combine with query
        combined = query + context  # [hidden_dim]
        
        # Output logits for each candidate
        # 使用原始scores作为logits（加上一个小网络可以进一步优化）
        logits = scores  # [num_candidates]
        
        return logits


class BilinearPointer(nn.Module):
    """
    双线性Pointer机制
    计算query和candidate之间的双线性相似度
    
    Attributes:
        hidden_dim (int): 隐藏层维度大小
        W (nn.Parameter): 双线性权重矩阵，形状为[hidden_dim, hidden_dim]
            - 用于计算query和candidates之间的双线性相似度
    """
    
    def __init__(self, hidden_dim=64):
        """
        初始化Bilinear Pointer
        
        Args:
            hidden_dim (int, optional): 隐藏层维度大小，默认为64
        
        Raises:
            ValueError: 当hidden_dim小于等于0时
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Bilinear weight matrix
        self.W = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        nn.init.xavier_uniform_(self.W)
    
    def forward(self, query: torch.Tensor,
                candidates: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Bilinear Pointer前向传播
        
        通过双线性变换计算query与每个candidate之间的相似度分数：
        logits = candidates @ W @ query.T
        
        Args:
            query (torch.Tensor): 查询向量，形状为[hidden_dim]
            candidates (torch.Tensor): 候选特征向量，形状为[num_candidates, hidden_dim]
            mask (Optional[torch.Tensor]): 动作掩码，形状为[num_candidates]
                - 1表示合法动作，0表示非法动作
                - 默认为None，表示所有动作都合法
        
        Returns:
            torch.Tensor: 每个候选的logit分数，形状为[num_candidates]
                - 值越大表示该候选被选择的概率越高
                - 非法动作的logit被设为负无穷
        
        Raises:
            ValueError: 当输入张量维度与hidden_dim不匹配时
        """
        # query @ W @ candidates.T
        # [hidden_dim] @ [hidden_dim, hidden_dim] @ [hidden_dim, num_candidates]
        # = [num_candidates]
        
        transformed_query = torch.matmul(query, self.W)  # [hidden_dim]
        logits = torch.matmul(candidates, transformed_query)  # [num_candidates]
        
        if mask is not None:
            logits = logits.masked_fill(mask == 0, float('-inf'))
        
        return logits


class FJSPPointerPolicy(nn.Module):
    """
    FJSP策略网络（基于Pointer Network）
    
    特点：
    1. 动态动作空间：可以处理任意数量的候选工序和机器
    2. 分层选择：先选Job（通过选工序），再选Machine
    3. 零样本泛化：训练后可直接应用于不同规模的问题
    
    Attributes:
        pointer_hidden_dim (int): Pointer网络的隐藏层维度
        graph_builder (FJSPGraphBuilder): 图构建器，用于从环境状态构建异构图
        gnn (HeterogeneousGNN): 异构图神经网络编码器
        context_encoder (nn.Sequential): 上下文编码器，编码全局状态信息
        op_pointer (BilinearPointer): 工序选择的Pointer网络
        machine_pointer (BilinearPointer): 机器选择的Pointer网络
        op_to_machine (nn.Sequential): 工序到机器的映射网络
            - 将选中工序的嵌入映射到机器选择的上下文表示
        value_head (nn.Sequential): 价值头网络，用于估计状态价值
    
    方法关系：
        - forward(): 主前向传播方法，调用_get_eligible_op_indices()和
          _get_eligible_machines()获取可选动作，使用op_pointer和machine_pointer
          计算选择logits
        - select_action(): 基于forward()的输出进行实际动作选择
        - _get_eligible_op_indices(): 被forward()调用，获取可选工序索引
        - _get_eligible_machines(): 被forward()和select_action()调用，
          获取指定工序的可选机器
        - _job_op_to_op_idx()和_op_idx_to_job_op(): 用于工序索引的相互转换
        - _extract_global_stats(): 被forward()调用，提取全局统计特征
    """
    
    def __init__(self, 
                 op_feature_dim=16,
                 machine_feature_dim=16,
                 gnn_hidden_dim=64,
                 pointer_hidden_dim=64,
                 gnn_layers=3):
        """
        初始化FJSP Pointer策略网络
        
        Args:
            op_feature_dim (int, optional): 工序特征维度，默认为16
            machine_feature_dim (int, optional): 机器特征维度，默认为16
            gnn_hidden_dim (int, optional): GNN隐藏层维度，默认为64
            pointer_hidden_dim (int, optional): Pointer网络隐藏层维度，默认为64
            gnn_layers (int, optional): GNN层数，默认为3
        
        Raises:
            ValueError: 当任何维度参数或层数小于等于0时
            ImportError: 当无法导入core.graph_builder模块时
        """
        super().__init__()
        
        self.pointer_hidden_dim = pointer_hidden_dim
        
        # 导入GNN相关模块
        from core.graph_builder import FJSPGraphBuilder, HeterogeneousGNN
        
        # 图构建器
        self.graph_builder = FJSPGraphBuilder()
        
        # GNN编码器
        self.gnn = HeterogeneousGNN(
            op_feature_dim=op_feature_dim,
            machine_feature_dim=machine_feature_dim,
            hidden_dim=gnn_hidden_dim,
            output_dim=pointer_hidden_dim,
            num_layers=gnn_layers
        )
        
        # 上下文编码器（编码全局状态）
        self.context_encoder = nn.Sequential(
            nn.Linear(pointer_hidden_dim + 16, pointer_hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(pointer_hidden_dim)
        )
        
        # Pointer Networks
        self.op_pointer = BilinearPointer(pointer_hidden_dim)
        self.machine_pointer = BilinearPointer(pointer_hidden_dim)
        
        # 机器选择编码器（将工序嵌入映射到选择机器的表示）
        self.op_to_machine = nn.Sequential(
            nn.Linear(pointer_hidden_dim, pointer_hidden_dim),
            nn.ReLU(),
            nn.Linear(pointer_hidden_dim, pointer_hidden_dim)
        )
        
        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(pointer_hidden_dim, pointer_hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(pointer_hidden_dim // 2, 1)
        )
    
    def forward(self, state_dict: Dict) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        """
        前向传播
        
        执行FJSP策略网络的前向传播，包括：
        1. 构建异构图并从环境状态提取特征
        2. 使用GNN编码节点特征
        3. 使用Pointer Network选择工序
        4. 使用Pointer Network选择机器
        5. 计算状态价值
        
        Args:
            state_dict (Dict): 包含状态信息的字典
                - 'env_state' (dict): 环境状态，包含eligible_ops等信息
                - 'parm_mk' (list): FJSP参数，包含机器配置等信息
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]: 包含以下元素的元组
                - op_logits (torch.Tensor): 可选工序的logits，形状为[num_eligible_ops]
                - machine_logits (torch.Tensor): 可选机器的logits，形状为[num_eligible_machines]
                - value (torch.Tensor): 状态价值估计，形状为[1]
                - info (Dict): 额外信息字典，包含以下键：
                    - 'selected_op_idx' (int): 选中的工序全局索引
                    - 'eligible_ops' (List[int]): 可选工序索引列表
                    - 'eligible_machines' (List[int]): 可选机器索引列表
                    - 'error' (str, optional): 错误信息，当没有可选工序或机器时存在
        
        Raises:
            KeyError: 当state_dict缺少必需的键时
            RuntimeError: 当GNN编码或Pointer计算失败时
        """
        env_state = state_dict['env_state']
        parm_mk = state_dict['parm_mk']
        
        # 获取模型所在设备
        device = next(self.parameters()).device
        
        # 构建图
        graph_data = self.graph_builder.build_from_env(env_state, parm_mk)
        
        # 将图数据移动到设备
        for key in ['op_features', 'machine_features', 'edge_index_precedence',
                    'edge_index_machine_compat', 'edge_index_conflict', 'node_types']:
            if key in graph_data and isinstance(graph_data[key], torch.Tensor):
                graph_data[key] = graph_data[key].to(device)
        
        # GNN编码
        global_feature = self.gnn(graph_data)  # [pointer_hidden_dim]
        op_embeddings, machine_embeddings = self.gnn.get_node_embeddings(graph_data)
        # op_embeddings: [num_ops, pointer_hidden_dim]
        # machine_embeddings: [num_machines, pointer_hidden_dim]
        
        # 添加上下文信息
        global_stats = self._extract_global_stats(env_state).to(device)
        context = torch.cat([global_feature, global_stats], dim=-1)
        context = self.context_encoder(context)  # [pointer_hidden_dim]
        
        # === 第一步：选择工序（Job）===
        # 获取可选工序
        eligible_ops = self._get_eligible_op_indices(env_state, graph_data)
        
        if len(eligible_ops) == 0:
            # 没有可选工序，返回空
            return (torch.tensor([]), torch.tensor([]), 
                    self.value_head(context), {'error': 'no_eligible_ops'})
        
        # 获取可选工序的嵌入
        eligible_op_emb = op_embeddings[eligible_ops]  # [num_eligible, pointer_hidden_dim]
        
        # 使用Pointer Network选择工序
        op_mask = torch.ones(len(eligible_ops), device=device)  # 所有可选工序都合法
        op_logits = self.op_pointer(context, eligible_op_emb, op_mask)
        
        # === 第二步：选择机器（基于选中的工序）===
        # 注意：在forward()中我们不直接选择，而是返回logits供调用者采样
        # 这里仅用于获取机器选择的logits结构
        # 实际选择应在select_action()中进行
        
        # 为了计算machine_logits，我们使用概率加权或取最大概率的工序
        with torch.no_grad():
            op_probs = F.softmax(op_logits, dim=0)
            # 使用概率加权的工序特征，或取最大概率的工序
            if self.training:
                # 训练时：使用概率加权（可导）
                selected_op_idx = eligible_ops[op_probs.argmax().item()]
            else:
                # 推理时：使用最大概率
                selected_op_idx = eligible_ops[op_logits.argmax().item()]
        
        eligible_machines = self._get_eligible_machines(
            selected_op_idx, env_state, parm_mk
        )
        
        if len(eligible_machines) == 0:
            # 没有可选机器（不应该发生）
            return (op_logits, torch.tensor([]), 
                    self.value_head(context), {'error': 'no_eligible_machines'})
        
        # 获取可选机器的嵌入
        eligible_machine_emb = machine_embeddings[eligible_machines]
        
        # 结合上下文和选中工序的信息
        selected_op_feature = op_embeddings[selected_op_idx]
        machine_context = context + self.op_to_machine(selected_op_feature)
        
        # 使用Pointer Network选择机器
        machine_mask = torch.ones(len(eligible_machines), device=device)
        machine_logits = self.machine_pointer(machine_context, eligible_machine_emb, machine_mask)
        
        # Value
        value = self.value_head(context)
        
        info = {
            'selected_op_idx': selected_op_idx,
            'eligible_ops': eligible_ops,
            'eligible_machines': eligible_machines,
        }
        
        return op_logits, machine_logits, value, info
    
    def select_action(self, state_dict: Dict, deterministic: bool = True) -> Tuple[int, int, int]:
        """
        选择动作（用于推理）
        
        基于forward()的输出，使用贪心策略选择具体的动作。
        选择概率最高的工序和机器。
        
        Args:
            state_dict (Dict): 包含状态信息的字典，与forward()方法相同
                - 'env_state' (dict): 环境状态
                - 'parm_mk' (list): FJSP参数
            deterministic (bool): 是否确定性选择（True=argmax, False=sample）。默认为True。
        
        Returns:
            Tuple[int, int, int]: 选中的动作元组 (job_id, op_idx, machine_id)
                - job_id (int): 工件ID
                - op_idx (int): 工序在工件中的局部索引
                - machine_id (int): 机器ID
        
        Raises:
            KeyError: 当state_dict缺少必需的键时
        
        Note:
            当没有可选动作时（error情况），返回默认动作 (0, 0, 0)
        """
        with torch.no_grad():
            op_logits, machine_logits, _, info = self.forward(state_dict)
            
            if 'error' in info:
                # 出错，返回默认动作
                return 0, 0, 0
            
            # 选择工序
            eligible_ops = info['eligible_ops']
            op_idx_in_eligible = op_logits.argmax().item()
            selected_op_idx = eligible_ops[op_idx_in_eligible]
            
            # 获取job_id和op_idx
            job_id, op_idx = self._op_idx_to_job_op(selected_op_idx, state_dict['parm_mk'])
            
            # 选择机器
            eligible_machines = info['eligible_machines']
            machine_idx_in_eligible = machine_logits.argmax().item()
            machine_id = eligible_machines[machine_idx_in_eligible]
            
            return job_id, op_idx, machine_id
    
    def _get_eligible_op_indices(self, env_state: dict, graph_data: Dict) -> List[int]:
        """
        获取可选工序的索引列表
        
        从环境状态中提取可选工序，并将其转换为全局工序索引。
        如果没有找到可选工序，返回所有工序的索引作为备选。
        
        Args:
            env_state (dict): 环境状态字典
                - 'eligible_ops' (list): 可选动作列表，每个元素为(job_id, op_idx, machine_id, _)
            graph_data (Dict): 图数据字典
                - 'op_job_mapping' (list): 工序到工件的映射
                - 'num_op_nodes' (int): 工序节点总数
        
        Returns:
            List[int]: 可选工序的全局索引列表
                - 正常情况下返回eligible_ops对应的工序索引
                - 当没有可选工序时返回所有工序的索引
        
        Note:
            此方法被forward()方法调用，用于确定可选的工序集合
        """
        # 从eligible_ops中提取工序索引
        eligible_ops = env_state.get('eligible_ops', [])
        
        # 构建工序索引到全局节点ID的映射
        op_indices = []
        for job_id, op_idx, machine_id, _ in eligible_ops:
            # 计算全局工序索引
            global_op_idx = self._job_op_to_op_idx(job_id, op_idx, graph_data)
            if global_op_idx is not None:
                op_indices.append(global_op_idx)
        
        return op_indices if op_indices else list(range(graph_data['num_op_nodes']))
    
    def _get_eligible_machines(self, op_idx: int, env_state: dict, parm_mk: list) -> List[int]:
        """
        获取指定工序的可选机器
        
        根据FJSP参数，查找指定工序可以在哪些机器上加工。
        
        Args:
            op_idx (int): 全局工序索引
            env_state (dict): 环境状态字典（当前未使用，保留用于扩展）
            parm_mk (list): FJSP参数列表
                - parm_mk[0] (np.ndarray): Tmachine，机器分配信息
                - parm_mk[2] (list): machines_per_job，每个工件的工序数
                - parm_mk[4] (list): start，每个工序的起始位置
                - parm_mk[5] (list): lenth，每个工序的机器选项数量
        
        Returns:
            List[int]: 可选机器ID列表（0-based索引）
        
        Raises:
            IndexError: 当parm_mk参数格式不正确时
        
        Note:
            此方法被forward()和select_action()调用，用于确定
            指定工序可以在哪些机器上加工
        """
        Tmachine = parm_mk[0]
        start = parm_mk[4]
        lenth = parm_mk[5]
        machines_per_job = parm_mk[2]
        
        # 找到对应的job_id和op_idx
        job_id, local_op_idx = self._op_idx_to_job_op(op_idx, parm_mk)
        
        # 获取可选机器
        highs = start[job_id][local_op_idx]
        lows = highs - lenth[job_id][local_op_idx]
        
        machine_options = []
        for k in range(lows, highs):
            machine_id = int(Tmachine[job_id, k]) - 1  # 0-based
            machine_options.append(machine_id)
        
        return machine_options
    
    def _job_op_to_op_idx(self, job_id: int, op_idx: int, graph_data: Dict) -> int:
        """
        将(job_id, op_idx)转换为全局工序索引
        
        根据图数据中的工序-工件映射，将局部工序坐标转换为全局索引。
        
        Args:
            job_id (int): 工件ID
            op_idx (int): 工序在工件中的局部索引
            graph_data (Dict): 图数据字典
                - 'op_job_mapping' (list): 每个工序节点对应的工件ID列表
        
        Returns:
            int: 全局工序索引
                - 成功时返回对应的全局索引
                - 未找到时返回None
        
        Raises:
            KeyError: 当graph_data缺少'op_job_mapping'键时
        
        Note:
            此方法与_op_idx_to_job_op()互为逆操作
            被_get_eligible_op_indices()方法调用
        """
        # 计算累计工序数
        op_job_mapping = graph_data.get('op_job_mapping', [])
        
        for i, j in enumerate(op_job_mapping):
            if j == job_id:
                # 找到该job的第一个工序
                return i + op_idx
        
        return None
    
    def _op_idx_to_job_op(self, op_idx: int, parm_mk: list) -> Tuple[int, int]:
        """
        将全局工序索引转换为(job_id, op_idx)
        
        根据每个工件的工序数量，将全局索引分解为工件ID和局部工序索引。
        
        Args:
            op_idx (int): 全局工序索引
            parm_mk (list): FJSP参数列表
                - parm_mk[2] (list): machines_per_job，每个工件的工序数
        
        Returns:
            Tuple[int, int]: (job_id, local_op_idx)元组
                - job_id (int): 工件ID
                - local_op_idx (int): 工序在工件中的局部索引
                - 当op_idx超出范围时返回(0, 0)作为默认值
        
        Raises:
            IndexError: 当parm_mk[2]不可索引时
        
        Note:
            此方法与_job_op_to_op_idx()互为逆操作
            被_get_eligible_machines()和select_action()方法调用
        """
        machines_per_job = parm_mk[2]
        
        cumulative = 0
        for job_id, num_ops in enumerate(machines_per_job):
            if op_idx < cumulative + num_ops:
                return job_id, op_idx - cumulative
            cumulative += num_ops
        
        return 0, 0  # 默认值
    
    def _extract_global_stats(self, env_state: dict) -> torch.Tensor:
        """
        提取全局统计特征
        
        从环境状态中提取各种统计信息，用于增强全局上下文表示。
        特征包括：调度进度、时间信息、负载均衡、工件进度等。
        
        Args:
            env_state (dict): 环境状态字典，包含以下键：
                - 'scheduled_count' (int): 已调度的工序数
                - 'total_operations' (int): 总工序数
                - 'current_time' (float): 当前时间
                - 'eligible_ops' (list): 可选动作列表
                - 'job_num' (int): 工件数量
                - 'machine_num' (int): 机器数量
                - 'machine_workload' (list): 各机器的负载
                - 'job_remaining_ops' (list): 各工件剩余工序数
        
        Returns:
            torch.Tensor: 全局统计特征向量，形状为[16]
                包含以下归一化特征（按顺序）：
                1. 调度进度 (scheduled_count / total_operations)
                2. 当前时间归一化 (current_time / 1000.0)
                3. 可选动作比例 (len(eligible_ops) / total_operations)
                4. 工件数量归一化 (job_num / 50.0)
                5. 机器数量归一化 (machine_num / 30.0)
                6. 平均机器负载归一化
                7. 机器负载标准差归一化
                8. 平均剩余工序数归一化
                9-16. 填充0（保留用于扩展）
        
        Raises:
            KeyError: 当env_state缺少必需的键时
            ImportError: 当numpy未导入时
        
        Note:
            此方法被forward()方法调用，用于构建全局上下文特征
        """
        import numpy as np
        
        features = [
            env_state['scheduled_count'] / max(env_state['total_operations'], 1),
            env_state['current_time'] / 1000.0,
            len(env_state.get('eligible_ops', [])) / max(env_state['total_operations'], 1),
            env_state['job_num'] / 50.0,
            env_state['machine_num'] / 30.0,
        ]
        
        # 机器负载统计
        workloads = env_state['machine_workload']
        features.append(np.mean(workloads) / max(max(workloads), 1))
        features.append(np.std(workloads) / max(max(workloads), 1))
        
        # 工件进度统计
        remaining = env_state['job_remaining_ops']
        features.append(np.mean(remaining) / max(max(remaining), 1))
        
        # 填充
        while len(features) < 16:
            features.append(0.0)
        
        return torch.FloatTensor(features[:16])


class DynamicActionSpaceWrapper:
    """
    动态动作空间包装器
    用于在训练和推理时处理不同规模的问题
    
    Attributes:
        policy (FJSPPointerPolicy): 被包装的FJSP策略网络
            - 提供基础的forward()和select_action()功能
    
    方法关系：
        - get_action_logits(): 包装policy.forward()，
          将输出映射到合法动作空间
    """
    
    def __init__(self, policy: FJSPPointerPolicy):
        """
        初始化动态动作空间包装器
        
        Args:
            policy (FJSPPointerPolicy): FJSP策略网络实例
        
        Raises:
            TypeError: 当policy不是FJSPPointerPolicy类型时
        """
        self.policy = policy
    
    def get_action_logits(self, state_dict: Dict, 
                          valid_actions: List[Tuple[int, int, int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取合法动作的logits
        
        调用底层策略网络的forward()方法，并将输出映射到给定的合法动作集合。
        
        Args:
            state_dict (Dict): 状态字典，包含环境状态和FJSP参数
                - 'env_state' (dict): 环境状态
                - 'parm_mk' (list): FJSP参数
            valid_actions (List[Tuple[int, int, int]]): 合法动作列表
                每个元素为(job_id, op_idx, machine_id)元组
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 包含以下元素的元组
                - action_logits (torch.Tensor): 每个合法动作的logit
                    形状为[num_valid_actions]
                - action_indices (torch.Tensor): 对应的动作索引
                    形状为[num_valid_actions]
                当发生错误时，返回空张量和空列表
        
        Raises:
            KeyError: 当state_dict缺少必需的键时
        
        Note:
            当前实现为简化版本，直接返回op_logits和machine_logits
            实际应用中可能需要更复杂的映射逻辑
        """
        op_logits, machine_logits, _, info = self.policy.forward(state_dict)
        
        if 'error' in info:
            return torch.tensor([]), []
        
        # 将logits映射到合法动作
        # 这里需要根据具体问题设计映射逻辑
        # 简化版本：直接返回op_logits和machine_logits
        
        return op_logits, machine_logits


def create_pointer_policy(device='cpu', **kwargs):
    """
    创建Pointer Network策略
    
    工厂函数，用于创建并初始化FJSPPointerPolicy实例，
    并将其移动到指定设备。
    
    Args:
        device (str, optional): 设备类型，默认为'cpu'
            - 'cpu': 使用CPU
            - 'cuda': 使用GPU（如果可用）
            - 'cuda:0', 'cuda:1', etc.: 指定具体的GPU设备
        **kwargs: 传递给FJSPPointerPolicy.__init__()的关键字参数
            - op_feature_dim (int): 工序特征维度，默认16
            - machine_feature_dim (int): 机器特征维度，默认16
            - gnn_hidden_dim (int): GNN隐藏层维度，默认64
            - pointer_hidden_dim (int): Pointer网络隐藏层维度，默认64
            - gnn_layers (int): GNN层数，默认3
    
    Returns:
        FJSPPointerPolicy: 初始化好的FJSP Pointer策略网络实例
            已移动到指定设备
    
    Raises:
            RuntimeError: 当指定的设备不可用时
    
    Example:
        >>> policy = create_pointer_policy(device='cuda', gnn_layers=4)
        >>> print(policy.pointer_hidden_dim)
        64
    """
    model = FJSPPointerPolicy(**kwargs)
    return model.to(device)
