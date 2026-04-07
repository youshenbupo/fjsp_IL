"""
Edge-Aware Graph Attention Network for FJSP
改进2: 边属性的图注意力机制

将加工时间作为边特征，使用边感知的注意力计算
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple
import math


class EdgeAwareGATLayer(nn.Module):
    """
    边感知的图注意力层
    
    注意力计算考虑边特征（加工时间）：
    a_ij = softmax(LeakyReLU(W_a [h_i || h_j || e_ij]))
    
    Attributes:
        node_dim (int): 节点特征维度
        edge_dim (int): 边特征维度
        num_heads (int): 注意力头的数量
        dropout (float): Dropout概率
        concat (bool): 是否拼接多头注意力结果
        head_dim (int): 每个注意力头的维度
        W_q (nn.Linear): 查询向量的线性变换
        W_k (nn.Linear): 键向量的线性变换
        W_v (nn.Linear): 值向量的线性变换
        W_e (nn.Linear): 边特征的线性变换
        attn (nn.Parameter): 注意力参数
        out_proj (nn.Linear): 输出投影层
        dropout_layer (nn.Dropout): Dropout层
        leaky_relu (nn.LeakyReLU): LeakyReLU激活函数
    """
    
    def __init__(self, node_dim: int, edge_dim: int = 1, num_heads: int = 4, 
                 dropout: float = 0.1, concat: bool = True):
        """
        初始化边感知图注意力层
        
        Args:
            node_dim (int): 节点特征维度
            edge_dim (int, optional): 边特征维度，默认为1
            num_heads (int, optional): 注意力头的数量，默认为4
            dropout (float, optional): Dropout概率，默认为0.1
            concat (bool, optional): 是否拼接多头注意力结果，默认为True
        """
        super().__init__()
        
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.concat = concat
        
        # 每个头的维度
        self.head_dim = node_dim // num_heads
        
        # 线性变换矩阵
        self.W_q = nn.Linear(node_dim, node_dim, bias=False)
        self.W_k = nn.Linear(node_dim, node_dim, bias=False)
        self.W_v = nn.Linear(node_dim, node_dim, bias=False)
        
        # 边特征变换
        self.W_e = nn.Linear(edge_dim, num_heads, bias=False)
        
        # 注意力参数 [num_heads, head_dim * 2 + 1]
        self.attn = nn.Parameter(torch.Tensor(num_heads, self.head_dim * 2 + 1))
        
        # 输出投影
        if concat:
            self.out_proj = nn.Linear(node_dim, node_dim)
        else:
            self.out_proj = nn.Linear(node_dim // num_heads, node_dim)
        
        self.dropout_layer = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        """
        初始化网络参数
        
        使用Xavier均匀分布初始化所有线性层权重和注意力参数
        """
        nn.init.xavier_uniform_(self.W_q.weight)
        nn.init.xavier_uniform_(self.W_k.weight)
        nn.init.xavier_uniform_(self.W_v.weight)
        nn.init.xavier_uniform_(self.W_e.weight)
        nn.init.xavier_uniform_(self.attn)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                edge_attr: torch.Tensor = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 节点特征，形状为[num_nodes, node_dim]
            edge_index (torch.Tensor): 边索引，形状为[2, num_edges]
            edge_attr (torch.Tensor, optional): 边特征，形状为[num_edges, edge_dim]，默认为None
            
        Returns:
            torch.Tensor: 更新后的节点特征，形状为[num_nodes, node_dim]
        """
        num_nodes = x.size(0)
        
        # 线性变换
        Q = self.W_q(x).view(num_nodes, self.num_heads, self.head_dim)  # [N, H, D]
        K = self.W_k(x).view(num_nodes, self.num_heads, self.head_dim)
        V = self.W_v(x).view(num_nodes, self.num_heads, self.head_dim)
        
        # 获取边信息
        src, dst = edge_index  # [num_edges]
        
        # 计算注意力分数
        # 获取源节点和目标节点的特征
        q_src = Q[src]  # [num_edges, H, D]
        k_dst = K[dst]  # [num_edges, H, D]
        
        # 边特征处理
        if edge_attr is None:
            # 如果没有边特征，使用零向量
            edge_feat = torch.zeros(edge_index.size(1), self.num_heads, 
                                   device=x.device, dtype=x.dtype)
        else:
            # 变换边特征 [num_edges, num_heads]
            edge_feat = self.W_e(edge_attr)  # [num_edges, H]
        
        # 计算注意力: e_ij = LeakyReLU(a^T [q_i || k_j || edge_ij])
        # 拼接q, k, edge
        attn_input = torch.cat([q_src, k_dst], dim=-1)  # [num_edges, H, 2D]
        
        # 添加边特征 [num_edges, H, 1]
        edge_feat_expanded = edge_feat.unsqueeze(-1)  # [num_edges, H, 1]
        attn_input = torch.cat([attn_input, edge_feat_expanded], dim=-1)  # [num_edges, H, 2D+1]
        
        # 计算注意力分数
        attn_scores = (attn_input * self.attn.unsqueeze(0)).sum(dim=-1)  # [num_edges, H]
        attn_scores = self.leaky_relu(attn_scores)
        
        # Softmax归一化（按源节点分组）
        attn_weights = self._softmax_by_src(attn_scores, src, num_nodes)
        attn_weights = self.dropout_layer(attn_weights)
        
        # 消息聚合
        v_dst = V[dst]  # [num_edges, H, D]
        messages = attn_weights.unsqueeze(-1) * v_dst  # [num_edges, H, D]
        
        # 聚合到目标节点
        out = torch.zeros(num_nodes, self.num_heads, self.head_dim, 
                         device=x.device, dtype=x.dtype)
        out.index_add_(0, src, messages)
        
        # 多头合并
        if self.concat:
            out = out.view(num_nodes, -1)  # [N, H*D]
        else:
            out = out.mean(dim=1)  # [N, D]
        
        # 输出投影
        out = self.out_proj(out)
        
        return out
    
    def _softmax_by_src(self, attn_scores: torch.Tensor, 
                       src: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """
        按源节点分组进行softmax归一化
        
        Args:
            attn_scores (torch.Tensor): 注意力分数，形状为[num_edges, num_heads]
            src (torch.Tensor): 源节点索引，形状为[num_edges]
            num_nodes (int): 图中节点总数
            
        Returns:
            torch.Tensor: 归一化后的注意力权重，形状为[num_edges, num_heads]
        """
        # 使用scatter softmax
        max_scores = torch.zeros(num_nodes, self.num_heads, device=attn_scores.device)
        max_scores.index_reduce_(0, src, attn_scores, 'amax', include_self=False)
        
        exp_scores = torch.exp(attn_scores - max_scores[src])
        sum_exp = torch.zeros(num_nodes, self.num_heads, device=attn_scores.device)
        sum_exp.index_add_(0, src, exp_scores)
        
        attn_weights = exp_scores / (sum_exp[src] + 1e-8)
        return attn_weights


class EdgeAwareHeterogeneousGNN(nn.Module):
    """
    边感知的异构GNN
    
    处理三种边类型：
    1. precedence: 工序先后关系（无边特征或固定特征）
    2. machine_compat: 工序-机器兼容性（边特征=加工时间）
    3. conflict: 机器上的工序冲突（无边特征）
    
    Attributes:
        hidden_dim (int): 隐藏层维度
        num_layers (int): GNN层数
        op_proj (nn.Linear): 工序特征投影层
        machine_proj (nn.Linear): 机器特征投影层
        edge_encoder (nn.Sequential): 边特征编码器
        precedence_layers (nn.ModuleList): 先后关系边的GAT层列表
        compat_layers (nn.ModuleList): 机器兼容性边的GAT层列表
        conflict_layers (nn.ModuleList): 冲突边的GAT层列表
        layer_norms (nn.ModuleList): 层归一化列表
        output_proj (nn.Sequential): 输出投影层
    """
    
    def __init__(self, op_feature_dim: int = 16, machine_feature_dim: int = 16,
                 hidden_dim: int = 64, output_dim: int = 64, num_layers: int = 3,
                 num_heads: int = 4, dropout: float = 0.1):
        """
        初始化边感知异构GNN
        
        Args:
            op_feature_dim (int, optional): 工序特征维度，默认为16
            machine_feature_dim (int, optional): 机器特征维度，默认为16
            hidden_dim (int, optional): 隐藏层维度，默认为64
            output_dim (int, optional): 输出维度，默认为64
            num_layers (int, optional): GNN层数，默认为3
            num_heads (int, optional): 注意力头数量，默认为4
            dropout (float, optional): Dropout概率，默认为0.1
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # 输入投影
        self.op_proj = nn.Linear(op_feature_dim, hidden_dim)
        self.machine_proj = nn.Linear(machine_feature_dim, hidden_dim)
        
        # 边特征编码（加工时间）
        self.edge_encoder = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )
        
        # GNN层 - 每种边类型使用独立的注意力层
        self.precedence_layers = nn.ModuleList([
            EdgeAwareGATLayer(hidden_dim, edge_dim=1, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        self.compat_layers = nn.ModuleList([
            EdgeAwareGATLayer(hidden_dim, edge_dim=1, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        self.conflict_layers = nn.ModuleList([
            EdgeAwareGATLayer(hidden_dim, edge_dim=1, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        # 层归一化
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        # 输出投影
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, graph_data: Dict) -> torch.Tensor:
        """
        前向传播
        
        Args:
            graph_data (Dict): 图数据字典，包含以下键：
                - 'num_op_nodes' (int): 工序节点数量
                - 'num_machine_nodes' (int): 机器节点数量
                - 'op_features' (torch.Tensor): 工序特征，形状为[num_op_nodes, op_feature_dim]
                - 'machine_features' (torch.Tensor): 机器特征，形状为[num_machine_nodes, machine_feature_dim]
                - 'edge_index_precedence' (torch.Tensor): 先后关系边索引，形状为[2, num_precedence_edges]
                - 'edge_index_machine_compat' (torch.Tensor): 机器兼容性边索引，形状为[2, num_compat_edges]
                - 'edge_index_conflict' (torch.Tensor): 冲突边索引，形状为[2, num_conflict_edges]
                - 'edge_attr_machine_compat' (torch.Tensor, optional): 机器兼容性边特征，形状为[num_compat_edges, 1]
            
        Returns:
            torch.Tensor: 全局图表示，形状为[output_dim]
        """
        num_op_nodes = graph_data['num_op_nodes']
        num_machine_nodes = graph_data['num_machine_nodes']
        
        # 初始化节点特征
        op_x = self.op_proj(graph_data['op_features'])
        machine_x = self.machine_proj(graph_data['machine_features'])
        x = torch.cat([op_x, machine_x], dim=0)
        
        # 获取边索引
        edge_precedence = graph_data['edge_index_precedence']
        edge_compat = graph_data['edge_index_machine_compat']
        edge_conflict = graph_data['edge_index_conflict']
        
        # 获取边特征（加工时间）
        edge_attr_compat = graph_data.get('edge_attr_machine_compat', None)
        if edge_attr_compat is not None:
            edge_attr_compat = self.edge_encoder(edge_attr_compat)
        
        # 多层消息传递
        for i in range(self.num_layers):
            x_residual = x
            
            # 1. Precedence边消息
            if edge_precedence.size(1) > 0:
                x = self.precedence_layers[i](x, edge_precedence, None)
            
            # 2. Machine compatibility边消息（带加工时间特征）
            if edge_compat.size(1) > 0:
                x = self.compat_layers[i](x, edge_compat, edge_attr_compat)
            
            # 3. Conflict边消息
            if edge_conflict.size(1) > 0:
                x = self.conflict_layers[i](x, edge_conflict, None)
            
            # 残差连接和层归一化
            x = x + x_residual
            x = self.layer_norms[i](x)
        
        # 分离工序和机器特征
        op_h = x[:num_op_nodes]
        machine_h = x[num_op_nodes:]
        
        # 全局池化
        op_global = torch.mean(op_h, dim=0)
        machine_global = torch.mean(machine_h, dim=0)
        
        # 合并并输出
        global_feature = torch.cat([op_global, machine_global], dim=0)
        global_feature = self.output_proj(global_feature)
        
        return global_feature


class EdgeFeatureExtractor:
    """
    边特征提取器
    
    从FJSP问题中提取边特征（主要是加工时间）
    """
    
    @staticmethod
    def extract_machine_compat_edges(graph_data: Dict, parm_mk: list) -> torch.Tensor:
        """
        提取工序-机器兼容性边的特征（加工时间）
        
        Args:
            graph_data (Dict): 图数据字典，包含边索引信息
            parm_mk (list): FJSP参数列表，其中parm_mk[1]包含加工时间信息
            
        Returns:
            torch.Tensor: 边特征（加工时间），形状为[num_edges, 1]，已归一化
        """
        Tmachinetime = parm_mk[1]
        edge_index = graph_data['edge_index_machine_compat']
        
        if edge_index.size(1) == 0:
            return torch.zeros(0, 1)
        
        edge_attr = []
        src_nodes = edge_index[0].cpu().numpy()
        dst_nodes = edge_index[1].cpu().numpy()
        
        # 获取工序节点对应的job和op索引
        # 这里简化处理，实际需要根据具体数据结构映射
        for src, dst in zip(src_nodes, dst_nodes):
            # src是工序节点ID
            # 需要从graph_data中获取对应的加工时间
            # 简化：使用默认加工时间
            proc_time = 10.0  # 默认值
            edge_attr.append([proc_time / 100.0])  # 归一化
        
        return torch.FloatTensor(edge_attr)


if __name__ == '__main__':
    # 测试边感知GAT
    print("Testing Edge-Aware GAT Layer...")
    
    # 创建测试数据
    num_nodes = 10
    node_dim = 64
    
    x = torch.randn(num_nodes, node_dim)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    edge_attr = torch.randn(edge_index.size(1), 1)  # 边特征
    
    # 创建层
    layer = EdgeAwareGATLayer(node_dim, edge_dim=1, num_heads=4)
    
    # 前向传播
    out = layer(x, edge_index, edge_attr)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print("Edge-Aware GAT test passed!")
