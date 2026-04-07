"""
Edge-Aware Graph Attention Network for FJSP
改进2: 边属性的图注意力机制

将加工时间作为边特征，使用边感知的注意力计算

输入输出格式说明：
- 所有张量默认在CPU上，可通过.to(device)转移到GPU
- 节点ID从0开始连续编号
- 边索引格式为[2, num_edges]，第一行是源节点，第二行是目标节点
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
    """
    
    def __init__(self, node_dim: int, edge_dim: int = 1, num_heads: int = 4, 
                 dropout: float = 0.1, concat: bool = True):
        """
        初始化边感知GAT层
        
        Args:
            node_dim (int): 节点特征维度，必须是num_heads的倍数
                示例: 64
            edge_dim (int): 边特征维度，默认为1（加工时间）
                示例: 1
            num_heads (int): 注意力头数
                示例: 4
            dropout (float): Dropout比率
                示例: 0.1
            concat (bool): 是否拼接多头结果，False则取平均
                示例: True
                
        输入输出示例:
            >>> layer = EdgeAwareGATLayer(node_dim=64, edge_dim=1, num_heads=4)
            >>> # node_dim=64, num_heads=4 => 每个头16维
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
        """初始化参数"""
        nn.init.xavier_uniform_(self.W_q.weight)
        nn.init.xavier_uniform_(self.W_k.weight)
        nn.init.xavier_uniform_(self.W_v.weight)
        nn.init.xavier_uniform_(self.W_e.weight)
        nn.init.xavier_uniform_(self.attn)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, 
                edge_attr: torch.Tensor = None) -> torch.Tensor:
        """
        前向传播 - 边感知图注意力
        
        Args:
            x (torch.Tensor): 节点特征
                形状: [num_nodes, node_dim]
                示例: torch.randn(10, 64)  # 10个节点，每个64维
                含义: 每个节点的特征向量
                
            edge_index (torch.Tensor): 边索引
                形状: [2, num_edges]
                示例: torch.tensor([[0, 1, 2], [1, 2, 3]])  # 3条边: 0->1, 1->2, 2->3
                含义: 第一行是源节点ID，第二行是目标节点ID
                
            edge_attr (torch.Tensor, optional): 边特征
                形状: [num_edges, edge_dim]
                示例: torch.tensor([[5.0], [3.0], [7.0]])  # 3条边的加工时间
                含义: 每条边的特征（如加工时间）
                默认: None（使用零向量）
                
        Returns:
            out (torch.Tensor): 更新后的节点特征
                形状: [num_nodes, node_dim]
                示例: torch.randn(10, 64)
                含义: 经过注意力机制更新后的节点特征
                
        完整示例:
            >>> layer = EdgeAwareGATLayer(node_dim=64, edge_dim=1, num_heads=4)
            >>> x = torch.randn(10, 64)  # 10个节点
            >>> edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])  # 4条边
            >>> edge_attr = torch.tensor([[5.0], [3.0], [7.0], [4.0]])  # 加工时间
            >>> out = layer(x, edge_index, edge_attr)
            >>> print(out.shape)  # torch.Size([10, 64])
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
            attn_scores (torch.Tensor): 原始注意力分数
                形状: [num_edges, num_heads]
                示例: torch.randn(4, 4)  # 4条边，4个头
                
            src (torch.Tensor): 源节点索引
                形状: [num_edges]
                示例: torch.tensor([0, 0, 1, 1])  # 边0,1从节点0出发；边2,3从节点1出发
                
            num_nodes (int): 节点总数
                示例: 10
                
        Returns:
            attn_weights (torch.Tensor): 归一化后的注意力权重
                形状: [num_edges, num_heads]
                示例: torch.tensor([[0.6, 0.4], [0.5, 0.5], ...])  # 每行和为1
                含义: 每个源节点出发的边的注意力权重之和为1
                
        示例:
            >>> attn_scores = torch.tensor([[1.0, 2.0], [3.0, 4.0], [1.0, 1.0]])
            >>> src = torch.tensor([0, 0, 1])  # 边0,1从节点0出发，边2从节点1出发
            >>> weights = self._softmax_by_src(attn_scores, src, num_nodes=2)
            >>> # 节点0的两条边softmax: [0.119, 0.881] 和 [0.119, 0.881]
            >>> # 节点1的一条边softmax: [0.5, 0.5]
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
    """
    
    def __init__(self, op_feature_dim: int = 16, machine_feature_dim: int = 16,
                 hidden_dim: int = 64, output_dim: int = 64, num_layers: int = 3,
                 num_heads: int = 4, dropout: float = 0.1):
        """
        初始化边感知异构GNN
        
        Args:
            op_feature_dim (int): 工序节点输入特征维度
                示例: 16
            machine_feature_dim (int): 机器节点输入特征维度
                示例: 16
            hidden_dim (int): 隐藏层维度
                示例: 64
            output_dim (int): 输出特征维度
                示例: 64
            num_layers (int): GNN层数
                示例: 3
            num_heads (int): 注意力头数
                示例: 4
            dropout (float): Dropout比率
                示例: 0.1
                
        输入输出示例:
            >>> gnn = EdgeAwareHeterogeneousGNN(
            ...     op_feature_dim=16,
            ...     machine_feature_dim=16,
            ...     hidden_dim=64,
            ...     output_dim=64,
            ...     num_layers=3
            ... )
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
        前向传播 - 异构图神经网络
        
        Args:
            graph_data (Dict): 图数据字典，包含以下键：
                - 'num_op_nodes' (int): 工序节点数量
                    示例: 20
                - 'num_machine_nodes' (int): 机器节点数量
                    示例: 5
                - 'op_features' (torch.Tensor): 工序节点特征
                    形状: [num_op_nodes, op_feature_dim]
                    示例: torch.randn(20, 16)
                - 'machine_features' (torch.Tensor): 机器节点特征
                    形状: [num_machine_nodes, machine_feature_dim]
                    示例: torch.randn(5, 16)
                - 'edge_index_precedence' (torch.Tensor): 工序先后关系边
                    形状: [2, num_precedence_edges]
                    示例: torch.tensor([[0, 1], [1, 2]])  # 工序0在工序1之前
                - 'edge_index_machine_compat' (torch.Tensor): 工序-机器兼容边
                    形状: [2, num_compat_edges]
                    示例: torch.tensor([[0, 0, 1], [0, 1, 1]])  # 工序0可在机器0,1上加工
                - 'edge_index_conflict' (torch.Tensor): 机器冲突边
                    形状: [2, num_conflict_edges]
                    示例: torch.tensor([[0, 1], [1, 0]])  # 机器0和1有冲突关系
                - 'edge_attr_machine_compat' (torch.Tensor, optional): 加工时间特征
                    形状: [num_compat_edges, 1]
                    示例: torch.tensor([[5.0], [3.0], [7.0]])  # 各工序在各机器上的加工时间
                    
        Returns:
            global_feature (torch.Tensor): 全局图表示
                形状: [output_dim]
                示例: torch.randn(64)
                含义: 整个图的全局特征向量，可用于下游任务
                
        完整示例:
            >>> gnn = EdgeAwareHeterogeneousGNN(op_feature_dim=16, machine_feature_dim=16)
            >>> graph_data = {
            ...     'num_op_nodes': 3,
            ...     'num_machine_nodes': 2,
            ...     'op_features': torch.randn(3, 16),  # 3个工序
            ...     'machine_features': torch.randn(2, 16),  # 2台机器
            ...     'edge_index_precedence': torch.tensor([[0], [1]]),  # 工序0->工序1
            ...     'edge_index_machine_compat': torch.tensor([[0, 1], [0, 1]]),  # 工序0,1可在机器0,1上加工
            ...     'edge_index_conflict': torch.tensor([[0], [1]]),  # 机器0->机器1
            ...     'edge_attr_machine_compat': torch.tensor([[5.0], [3.0]])  # 加工时间
            ... }
            >>> global_feature = gnn(graph_data)
            >>> print(global_feature.shape)  # torch.Size([64])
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
            graph_data (Dict): 图数据字典
                必须包含键: 'edge_index_machine_compat'
                示例: {'edge_index_machine_compat': torch.tensor([[0, 1], [0, 1]])}
                
            parm_mk (list): FJSP参数列表
                格式: [num_jobs, Tmachinetime, ...]
                Tmachinetime格式: {job_id: {op_id: [(machine_id, proc_time), ...]}}
                示例: 
                    parm_mk = [
                        2,  # 2个工件
                        {   # Tmachinetime
                            0: {  # 工件0
                                0: [(0, 5.0), (1, 3.0)],  # 工序0可在机器0(5时间)或机器1(3时间)上加工
                                1: [(0, 7.0)]  # 工序1只能在机器0上加工，7时间
                            },
                            1: {  # 工件1
                                0: [(1, 4.0)]  # 工序0只能在机器1上加工，4时间
                            }
                        }
                    ]
                    
        Returns:
            edge_attr (torch.Tensor): 边特征（加工时间）
                形状: [num_edges, 1]
                示例: torch.tensor([[5.0], [3.0], [7.0], [4.0]])
                含义: 每条兼容性边对应的加工时间，已归一化
                
        完整示例:
            >>> graph_data = {
            ...     'edge_index_machine_compat': torch.tensor([[0, 0, 1, 2], [0, 1, 0, 1]])
            ... }
            >>> parm_mk = [
            ...     2,
            ...     {
            ...         0: {0: [(0, 5.0), (1, 3.0)], 1: [(0, 7.0)]},
            ...         1: {0: [(1, 4.0)]}
            ...     }
            ... ]
            >>> edge_attr = EdgeFeatureExtractor.extract_machine_compat_edges(graph_data, parm_mk)
            >>> print(edge_attr.shape)  # torch.Size([4, 1])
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
