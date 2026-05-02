"""
FJSP Graph Builder - Construct Disjunctive Graph for FJSP
将FJSP问题建模为异构图（Heterogeneous Graph）
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class OperationNode:
    """工序节点
    
    表示FJSP问题中的一个工序（操作），包含所属工件、工序索引、
    可选加工机器及其对应的加工时间等信息。
    
    Attributes:
        job_id: 所属工件ID，范围 [0, num_jobs-1]
        op_idx: 工序在工件中的索引，表示该工序是工件的第几道工序
        node_id: 全局节点ID，在整个图中的唯一标识
        machine_options: 可选机器列表，包含可以加工该工序的所有机器ID
        processing_times: 对应加工时间列表，与machine_options一一对应
    """
    job_id: int           # 所属工件ID
    op_idx: int           # 工序在工件中的索引
    node_id: int          # 全局节点ID
    machine_options: List[int]      # 可选机器列表
    processing_times: List[float]   # 对应加工时间
    
    
@dataclass  
class MachineNode:
    """机器节点
    
    表示FJSP问题中的一台机器资源。
    
    Attributes:
        machine_id: 机器ID，范围 [0, num_machines-1]
        node_id: 全局节点ID，在整个图中的唯一标识
    """
    machine_id: int       # 机器ID
    node_id: int          # 全局节点ID


class FJSPGraphBuilder:
    """
    FJSP析取图构建器
    
    将柔性作业车间调度问题（FJSP）建模为异构图（Heterogeneous Graph），
    包含工序节点和机器节点两种节点类型，以及多种边类型表示不同关系。
    
    节点类型：
    - 工序节点（Operation）：需要调度的基本单元，对应待加工的工序
    - 机器节点（Machine）：资源的提供者，对应加工机器
    
    边类型：
    - precedence：同一工件内工序的先后顺序（合取边，Conjunctive Edge）
    - machine_compat：工序与机器的兼容性（工序可以在哪些机器上加工）
    - conflict：同一机器上不同工序的竞争关系（析取边，Disjunctive Edge）
    
    Attributes:
        max_jobs: 最大工件数量，用于特征归一化
        max_machines: 最大机器数量，用于特征归一化
    """
    
    def __init__(self, max_jobs: int = 50, max_machines: int = 30):
        """初始化FJSP图构建器
        
        Args:
            max_jobs: 最大工件数量，用于特征归一化，默认50
            max_machines: 最大机器数量，用于特征归一化，默认30
        """
        self.max_jobs = max_jobs
        self.max_machines = max_machines
        
    def build_from_env(self, env_state: dict, parm_mk: list) -> Dict:
        """从环境状态构建图结构
        
        根据FJSP环境状态和参数构建异构图，包含工序节点、机器节点
        以及它们之间的各种边关系。
        
        Args:
            env_state: 环境状态字典，包含以下键：
                - job_num: 工件数量，int
                - machine_num: 机器数量，int
                - job_progress: 各工件当前进度列表，List[int]，形状 [job_num]
                - job_remaining_ops: 各工件剩余工序数列表，List[int]，形状 [job_num]
                - job_ready_time: 各工件就绪时间列表，List[float]，形状 [job_num]
                - scheduled_count: 已调度工序数，int
                - total_operations: 总工序数，int
                - current_time: 当前时间，float
                - machine_available_time: 机器可用时间列表，List[float]，形状 [machine_num]
                - machine_workload: 机器工作量列表，List[float]，形状 [machine_num]
                - eligible_ops: 可选工序列表（可选），List
            parm_mk: FJSP参数列表，包含以下元素：
                - parm_mk[0] (Tmachine): 机器分配矩阵，numpy数组，形状 [job_num, max_ops]
                - parm_mk[1] (Tmachinetime): 加工时间矩阵，numpy数组，形状 [job_num, max_ops]
                - parm_mk[2] (machines): 每道工序的机器数量列表，List[int]
                - parm_mk[4] (start): 每道工序的起始索引矩阵，List[List[int]]
                - parm_mk[5] (lenth): 每道工序的机器选项数量矩阵，List[List[int]]
        
        Returns:
            graph_data: 图数据字典，包含以下键：
                - num_op_nodes: 工序节点数量，int
                - num_machine_nodes: 机器节点数量，int
                - total_nodes: 总节点数量，int
                - op_features: 工序节点特征张量，torch.FloatTensor，形状 [num_op_nodes, 16]
                - machine_features: 机器节点特征张量，torch.FloatTensor，形状 [num_machine_nodes, 16]
                - node_types: 节点类型标记张量，torch.LongTensor，形状 [total_nodes]，
                  0表示工序节点，1表示机器节点
                - edge_index_precedence: 优先边索引，torch.LongTensor，形状 [2, num_precedence_edges]
                - edge_index_machine_compat: 机器兼容性边索引，torch.LongTensor，形状 [2, num_compat_edges]
                - edge_index_conflict: 冲突边索引，torch.LongTensor，形状 [2, num_conflict_edges]
                - op_job_mapping: 工序到工件的映射，torch.LongTensor，形状 [num_op_nodes]
                - eligible_ops: 可选工序列表，List
        """
        Tmachine = parm_mk[0]
        Tmachinetime = parm_mk[1]
        machines_per_job = parm_mk[2]
        start = parm_mk[4]
        lenth = parm_mk[5]
        
        job_num = env_state['job_num']
        machine_num = env_state['machine_num']
        
        # 构建工序节点
        op_nodes = []
        op_features = []
        op_job_mapping = []  # 记录每个工序所属的job
        
        node_id = 0
        for job_id in range(job_num):
            num_ops = machines_per_job[job_id]
            for op_idx in range(num_ops):
                # 获取该工序的可选机器和加工时间
                highs = start[job_id][op_idx]
                lows = highs - lenth[job_id][op_idx]
                
                machine_options = []
                processing_times = []
                for k in range(lows, highs):
                    machine_options.append(int(Tmachine[job_id, k]) - 1)  # 0-based
                    processing_times.append(Tmachinetime[job_id, k])
                
                op_node = OperationNode(
                    job_id=job_id,
                    op_idx=op_idx,
                    node_id=node_id,
                    machine_options=machine_options,
                    processing_times=processing_times
                )
                op_nodes.append(op_node)
                op_job_mapping.append(job_id)
                
                # 构建工序节点特征
                features = self._build_op_features(
                    op_node, env_state, job_id, op_idx
                )
                op_features.append(features)
                node_id += 1
        
        num_op_nodes = node_id
        
        # 构建机器节点
        machine_nodes = []
        machine_features = []
        for machine_id in range(machine_num):
            machine_node = MachineNode(
                machine_id=machine_id,
                node_id=node_id
            )
            machine_nodes.append(machine_node)
            
            # 构建机器节点特征
            features = self._build_machine_features(machine_id, env_state)
            machine_features.append(features)
            node_id += 1
        
        total_nodes = node_id
        
        # 构建边
        edges = self._build_edges(
            op_nodes, machine_nodes, 
            machines_per_job, job_num
        )
        
        # 转换为张量
        graph_data = {
            'num_op_nodes': num_op_nodes,
            'num_machine_nodes': len(machine_nodes),
            'total_nodes': total_nodes,
            
            # 节点特征 [total_nodes, feature_dim]
            'op_features': torch.FloatTensor(op_features),
            'machine_features': torch.FloatTensor(machine_features),
            
            # 节点类型标记（用于异构图）
            'node_types': torch.LongTensor(
                [0] * num_op_nodes + [1] * len(machine_nodes)
            ),
            
            # 边索引 [2, num_edges]
            'edge_index_precedence': torch.LongTensor(edges['precedence']),
            'edge_index_machine_compat': torch.LongTensor(edges['machine_compat']),
            'edge_index_conflict': torch.LongTensor(edges['conflict']),
            
            # 用于快速查找的映射
            'op_job_mapping': torch.LongTensor(op_job_mapping),
            'eligible_ops': env_state.get('eligible_ops', []),
        }
        
        return graph_data
    
    def _build_op_features(self, op_node: OperationNode, 
                          env_state: dict, job_id: int, op_idx: int) -> List[float]:
        """构建工序节点特征（增强版，包含瓶颈感知特征）
        
        根据工序节点信息和环境状态构建16维特征向量，包含基本信息、
        加工时间统计、当前状态信息、全局进度信息和瓶颈感知特征。
        
        Args:
            op_node: 工序节点对象，包含工序的基本信息
            env_state: 环境状态字典，包含调度相关的实时信息
            job_id: 工件ID，范围 [0, job_num-1]
            op_idx: 工序在工件中的索引，表示该工序是工件的第几道工序
        
        Returns:
            features: 工序节点特征列表，List[float]，长度固定为16，包含：
                - [0]: 归一化工件ID (job_id / max_jobs)
                - [1]: 归一化工序索引 (op_idx / 10.0)
                - [2]: 归一化平均加工时间
                - [3]: 归一化最短加工时间
                - [4]: 归一化最长加工时间
                - [5]: 归一化可选机器数量
                - [6]: 是否就绪标志 (1.0表示就绪，0.0表示未就绪)
                - [7]: 归一化剩余工序数
                - [8]: 归一化工件就绪时间
                - [9]: 归一化全局调度进度
                - [10]: 归一化当前时间
                - [11]: 加工时间灵活性 (min_proc / max_proc)
                - [12]: 预估关键路径标志 (基于剩余加工时间)
                - [13-15]: 填充值0.0
        """
        features = []
        
        # 1. 基本信息
        features.append(op_node.job_id / self.max_jobs)  # 归一化job ID
        features.append(op_node.op_idx / 10.0)  # 工序索引（假设最多10道工序）
        
        # 2. 加工时间统计
        proc_times = op_node.processing_times
        features.append(np.mean(proc_times) / 100.0)  # 平均加工时间
        features.append(np.min(proc_times) / 100.0)   # 最短加工时间
        features.append(np.max(proc_times) / 100.0)   # 最长加工时间
        features.append(len(proc_times) / self.max_machines)  # 可选机器数量
        
        # 3. 当前状态信息
        job_progress = env_state['job_progress'][job_id]
        job_remaining = env_state['job_remaining_ops'][job_id]
        job_ready = env_state['job_ready_time'][job_id]
        
        features.append(1.0 if op_idx == job_progress else 0.0)  # 是否就绪
        features.append(job_remaining / max(max(env_state['job_remaining_ops']), 1))
        features.append(job_ready / max(max(env_state['job_ready_time']), 1))
        
        # 4. 全局进度
        features.append(env_state['scheduled_count'] / max(env_state['total_operations'], 1))
        features.append(env_state['current_time'] / 1000.0)
        
        # 5. 瓶颈感知特征
        # [11] 加工时间灵活性：最短/最长，值越小表示灵活性越低（越瓶颈）
        if len(proc_times) > 0 and max(proc_times) > 0:
            flexibility = min(proc_times) / max(proc_times)
        else:
            flexibility = 1.0
        features.append(flexibility)
        
        # [12] 预估关键路径标志
        # 简单启发式：如果该工件的剩余总加工时间在所有工件中排前30%，认为是关键路径
        all_remaining_times = []
        for j_id in range(env_state['job_num']):
            rem_ops = env_state['job_remaining_ops'][j_id]
            # 粗略估计剩余加工时间（使用平均加工时间）
            est_time = rem_ops * 50.0  # 假设平均加工时间约50
            all_remaining_times.append(est_time)
        
        if len(all_remaining_times) > 0:
            threshold = np.percentile(all_remaining_times, 70)
            current_job_est = env_state['job_remaining_ops'][job_id] * 50.0
            is_critical = 1.0 if current_job_est >= threshold else 0.0
        else:
            is_critical = 0.0
        features.append(is_critical)
        
        # 填充到固定维度（16维）
        while len(features) < 16:
            features.append(0.0)
        
        return features[:16]
    
    def _build_machine_features(self, machine_id: int, 
                                env_state: dict) -> List[float]:
        """构建机器节点特征（增强版，包含排队等待时间特征）
        
        根据机器ID和环境状态构建16维特征向量，包含基本信息、
        机器状态、利用率、相对负载和排队等待时间信息。
        
        Args:
            machine_id: 机器ID，范围 [0, machine_num-1]
            env_state: 环境状态字典，包含机器相关的实时信息，需要包含：
                - machine_available_time: 机器可用时间列表，List[float]
                - machine_workload: 机器工作量列表，List[float]
        
        Returns:
            features: 机器节点特征列表，List[float]，长度固定为16，包含：
                - [0]: 归一化机器ID (machine_id / max_machines)
                - [1]: 归一化机器可用时间
                - [2]: 归一化机器工作量
                - [3]: 机器利用率 (workload / max(avail_time, 1))
                - [4]: 相对负载 (与平均负载的偏差)
                - [5]: 排队等待时间比率 (vs全局平均)
                - [6]: 负载率比率 (vs全局平均)
                - [7-15]: 填充值0.0
        """
        features = []
        
        # 1. 基本信息
        features.append(machine_id / self.max_machines)  # 归一化机器ID
        
        # 2. 机器状态
        avail_time = env_state['machine_available_time'][machine_id]
        workload = env_state['machine_workload'][machine_id]
        
        max_avail = max(max(env_state['machine_available_time']), 1)
        max_workload = max(max(env_state['machine_workload']), 1)
        
        features.append(avail_time / max_avail)
        features.append(workload / max_workload)
        
        # 3. 利用率
        utilization = workload / max(avail_time, 1)
        features.append(utilization)
        
        # 4. 相对负载（与其他机器比较）
        avg_workload = np.mean(env_state['machine_workload'])
        features.append((workload - avg_workload) / max(avg_workload, 1))
        
        # 5. 瓶颈感知特征
        # [5] 排队等待时间比率：当前机器的可用时间 vs 全局平均可用时间
        # 可用时间越大，表示排队越长（越瓶颈）
        all_avail_times = env_state['machine_available_time']
        avg_avail = np.mean(all_avail_times)
        if avg_avail > 0:
            queue_ratio = avail_time / avg_avail
        else:
            queue_ratio = 1.0
        features.append(queue_ratio)
        
        # [6] 负载率比率：当前机器利用率 vs 全局平均利用率
        all_utilizations = []
        for m_id in range(env_state['machine_num']):
            w = env_state['machine_workload'][m_id]
            a = env_state['machine_available_time'][m_id]
            all_utilizations.append(w / max(a, 1))
        avg_util = np.mean(all_utilizations) if len(all_utilizations) > 0 else 1.0
        if avg_util > 0:
            load_ratio = utilization / avg_util
        else:
            load_ratio = 1.0
        features.append(load_ratio)
        
        # 填充到固定维度（16维）
        while len(features) < 16:
            features.append(0.0)
        
        return features[:16]
    
    def _build_edges(self, op_nodes: List[OperationNode],
                    machine_nodes: List[MachineNode],
                    machines_per_job: List[int],
                    job_num: int) -> Dict:
        """构建图边
        
        构建FJSP异构图中三种类型的边：优先边（precedence）、
        机器兼容性边（machine_compat）和冲突边（conflict）。
        
        Args:
            op_nodes: 工序节点列表，List[OperationNode]，包含所有工序节点
            machine_nodes: 机器节点列表，List[MachineNode]，包含所有机器节点
            machines_per_job: 每道工序的机器数量列表，List[int]，形状 [job_num]
            job_num: 工件数量，int
        
        Returns:
            edges: 边字典，包含以下键：
                - precedence: 优先边索引，List[List[int]] 或 [[], []]，
                  表示同一工件内工序的先后顺序，形状 [2, num_precedence_edges]
                - machine_compat: 机器兼容性边索引，List[List[int]] 或 [[], []]，
                  表示工序与机器的兼容关系，形状 [2, num_compat_edges]
                - conflict: 冲突边索引，List[List[int]] 或 [[], []]，
                  表示同一机器上工序的竞争关系（双向），形状 [2, num_conflict_edges]
                  
            注意：如果没有某类边，返回 [[], []] 表示空边集
        """
        edges = {
            'precedence': [],      # 工序先后关系 [2, num_edges]
            'machine_compat': [],  # 工序-机器兼容性 [2, num_edges]
            'conflict': []         # 机器上的工序冲突 [2, num_edges]
        }
        
        # 1. 合取边：同一工件内工序的先后顺序
        op_idx_offset = 0
        for job_id in range(job_num):
            num_ops = machines_per_job[job_id]
            for i in range(num_ops - 1):
                src = op_idx_offset + i
                dst = op_idx_offset + i + 1
                edges['precedence'].append([src, dst])
            op_idx_offset += num_ops
        
        # 2. 机器兼容性边：工序 -> 机器
        num_op_nodes = len(op_nodes)
        for op in op_nodes:
            for machine_id in op.machine_options:
                machine_node_id = num_op_nodes + machine_id
                edges['machine_compat'].append([op.node_id, machine_node_id])
        
        # 3. 冲突边：同一机器上的工序之间
        # 按机器分组工序
        machine_to_ops = {}
        for op in op_nodes:
            for machine_id in op.machine_options:
                if machine_id not in machine_to_ops:
                    machine_to_ops[machine_id] = []
                machine_to_ops[machine_id].append(op.node_id)
        
        # 为每台机器上的工序添加冲突边（完全连接）
        for machine_id, ops in machine_to_ops.items():
            for i in range(len(ops)):
                for j in range(i + 1, len(ops)):
                    edges['conflict'].append([ops[i], ops[j]])
                    edges['conflict'].append([ops[j], ops[i]])  # 双向
        
        # 如果没有边，添加空张量
        if not edges['precedence']:
            edges['precedence'] = [[], []]
        else:
            edges['precedence'] = list(zip(*edges['precedence']))
        
        if not edges['machine_compat']:
            edges['machine_compat'] = [[], []]
        else:
            edges['machine_compat'] = list(zip(*edges['machine_compat']))
        
        if not edges['conflict']:
            edges['conflict'] = [[], []]
        else:
            edges['conflict'] = list(zip(*edges['conflict']))
        
        return edges


class HeterogeneousGNN(nn.Module):
    """
    异构图神经网络编码器
    
    分别处理工序节点和机器节点，通过不同类型的边进行消息传递，
    学习FJSP问题的图表示。
    
    网络结构：
    1. 输入投影层：将工序和机器特征投影到隐藏维度
    2. 多层GNN：通过HeterogeneousGNNLayer进行消息传递
    3. 输出层：将全局池化后的特征投影到输出维度
    
    Attributes:
        hidden_dim: 隐藏层维度，int
        num_layers: GNN层数，int
        op_proj: 工序特征投影层，nn.Linear
        machine_proj: 机器特征投影层，nn.Linear
        convs: GNN层列表，nn.ModuleList
        output_proj: 输出投影层，nn.Sequential
    """
    
    def __init__(self, op_feature_dim: int = 16, machine_feature_dim: int = 16,
                 hidden_dim: int = 64, output_dim: int = 64, num_layers: int = 3,
                 residual_type: int = 0):
        """初始化异构图神经网络
        
        Args:
            op_feature_dim: 工序特征维度，默认16
            machine_feature_dim: 机器特征维度，默认16
            hidden_dim: 隐藏层维度，默认64
            output_dim: 输出维度，默认64
            num_layers: GNN层数，默认3
            residual_type: 残差类型，0=普通残差，1=注意力残差
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.residual_type = int(residual_type)
        
        # 输入投影层
        self.op_proj = nn.Linear(op_feature_dim, hidden_dim)
        self.machine_proj = nn.Linear(machine_feature_dim, hidden_dim)
        
        # GNN层
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(HeterogeneousGNNLayer(hidden_dim, residual_type=self.residual_type))
        
        # 输出层
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, graph_data: Dict) -> torch.Tensor:
        """前向传播
        
        对输入的异构图进行编码，输出全局图表示向量。
        
        Args:
            graph_data: 图数据字典，需要包含以下键：
                - num_op_nodes: 工序节点数量，int
                - num_machine_nodes: 机器节点数量，int
                - op_features: 工序节点特征，torch.FloatTensor，形状 [num_op_nodes, op_feature_dim]
                - machine_features: 机器节点特征，torch.FloatTensor，形状 [num_machine_nodes, machine_feature_dim]
                - edge_index_precedence: 优先边索引，torch.LongTensor，形状 [2, num_edges]
                - edge_index_machine_compat: 机器兼容性边索引，torch.LongTensor，形状 [2, num_edges]
                - edge_index_conflict: 冲突边索引，torch.LongTensor，形状 [2, num_edges]
        
        Returns:
            global_feature: 全局图表示张量，torch.Tensor，形状 [output_dim]，
            包含整个图的全局信息，可用于后续决策
        """
        num_op_nodes = graph_data['num_op_nodes']
        num_machine_nodes = graph_data['num_machine_nodes']
        
        # 初始化节点特征
        op_x = self.op_proj(graph_data['op_features'])  # [num_op_nodes, hidden_dim]
        machine_x = self.machine_proj(graph_data['machine_features'])  # [num_machine_nodes, hidden_dim]
        
        # 合并节点特征
        x = torch.cat([op_x, machine_x], dim=0)  # [total_nodes, hidden_dim]
        
        # 多层消息传递
        for conv in self.convs:
            x = conv(x, graph_data)
        
        # 分离工序和机器特征
        op_h = x[:num_op_nodes]  # [num_op_nodes, hidden_dim]
        machine_h = x[num_op_nodes:]  # [num_machine_nodes, hidden_dim]
        
        # 全局池化
        op_global = torch.mean(op_h, dim=0)  # [hidden_dim]
        machine_global = torch.mean(machine_h, dim=0)  # [hidden_dim]
        
        # 合并全局特征
        global_feature = torch.cat([op_global, machine_global], dim=0)  # [hidden_dim * 2]
        global_feature = self.output_proj(global_feature)  # [output_dim]
        
        return global_feature
    
    def get_node_embeddings(self, graph_data: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取工序和机器节点的嵌入
        
        对图进行编码，返回所有节点的嵌入向量，可用于节点级别的预测任务。
        
        Args:
            graph_data: 图数据字典，需要包含以下键：
                - num_op_nodes: 工序节点数量，int
                - op_features: 工序节点特征，torch.FloatTensor，形状 [num_op_nodes, op_feature_dim]
                - machine_features: 机器节点特征，torch.FloatTensor，形状 [num_machine_nodes, machine_feature_dim]
                - edge_index_precedence: 优先边索引，torch.LongTensor
                - edge_index_machine_compat: 机器兼容性边索引，torch.LongTensor
                - edge_index_conflict: 冲突边索引，torch.LongTensor
        
        Returns:
            Tuple包含两个张量：
                - op_embeddings: 工序节点嵌入，torch.Tensor，形状 [num_op_nodes, hidden_dim]
                - machine_embeddings: 机器节点嵌入，torch.Tensor，形状 [num_machine_nodes, hidden_dim]
        """
        num_op_nodes = graph_data['num_op_nodes']
        
        op_x = self.op_proj(graph_data['op_features'])
        machine_x = self.machine_proj(graph_data['machine_features'])
        x = torch.cat([op_x, machine_x], dim=0)
        
        for conv in self.convs:
            x = conv(x, graph_data)
        
        return x[:num_op_nodes], x[num_op_nodes:]


class HeterogeneousGNNLayer(nn.Module):
    """异构图神经网络层
    
    处理多种类型边的消息传递层，包括：
    - 自环消息（self_msg）：节点自身特征
    - 优先边消息（precedence_msg）：工序先后顺序关系
    - 机器兼容性消息（machine_compat_msg）：工序-机器兼容关系
    - 冲突边消息（conflict_msg）：机器上工序竞争关系
    
    通过聚合多种类型的消息更新节点表示。
    
    Attributes:
        hidden_dim: 隐藏层维度，int
        precedence_msg: 优先边消息变换层，nn.Linear
        machine_compat_msg: 机器兼容性消息变换层，nn.Linear
        conflict_msg: 冲突边消息变换层，nn.Linear
        self_msg: 自环消息变换层，nn.Linear
        aggr: 消息聚合层，nn.Sequential
    """
    
    def __init__(self, hidden_dim: int, residual_type: int = 0):
        """初始化异构图神经网络层
        
        Args:
            hidden_dim: 隐藏层维度，决定特征维度大小
            residual_type: 残差类型，0=普通残差，1=注意力残差
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.residual_type = int(residual_type)
        
        # 不同类型边的消息变换
        self.precedence_msg = nn.Linear(hidden_dim, hidden_dim)
        self.machine_compat_msg = nn.Linear(hidden_dim, hidden_dim)
        self.conflict_msg = nn.Linear(hidden_dim, hidden_dim)
        
        # 自环消息
        self.self_msg = nn.Linear(hidden_dim, hidden_dim)
        
        # 消息聚合
        self.aggr = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )
        # residual_type=1: 使用门控注意力融合 x 与 aggr(x)
        # 输入包含 x、out、x*out、|x-out|，输出为逐维门控系数
        self.attn_residual = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor, graph_data: Dict) -> torch.Tensor:
        """消息传递层
        
        执行一轮消息传递，聚合来自不同类型边的消息更新节点特征。
        
        Args:
            x: 节点特征张量，torch.Tensor，形状 [total_nodes, hidden_dim]
            graph_data: 图数据字典，需要包含以下键：
                - num_op_nodes: 工序节点数量，int
                - edge_index_precedence: 优先边索引，torch.LongTensor，形状 [2, num_edges]
                - edge_index_machine_compat: 机器兼容性边索引，torch.LongTensor，形状 [2, num_edges]
                - edge_index_conflict: 冲突边索引，torch.LongTensor，形状 [2, num_edges]
        
        Returns:
            out: 更新后的节点特征张量，torch.Tensor，形状 [total_nodes, hidden_dim]
        """
        num_op_nodes = graph_data['num_op_nodes']
        
        # 1. 自环消息
        self_msg = self.self_msg(x)
        
        # 2. 合取边消息（工序先后）
        precedence_msg = self._propagate(
            x, graph_data['edge_index_precedence'], 
            self.precedence_msg, num_op_nodes
        )
        
        # 3. 机器兼容性消息
        compat_msg = self._propagate(
            x, graph_data['edge_index_machine_compat'],
            self.machine_compat_msg, num_op_nodes
        )
        
        # 4. 冲突边消息
        conflict_msg = self._propagate(
            x, graph_data['edge_index_conflict'],
            self.conflict_msg, num_op_nodes
        )
        
        # 聚合所有消息
        combined = torch.cat([self_msg, precedence_msg, compat_msg, conflict_msg], dim=-1)
        out = self.aggr(combined)

        if self.residual_type == 1:
            gate_input = torch.cat([x, out, x * out, torch.abs(x - out)], dim=-1)
            gate = self.attn_residual(gate_input)
            out = gate * out + (1.0 - gate) * x
        else:
            out = x + out

        return out
    
    def _propagate(self, x: torch.Tensor, edge_index: torch.Tensor,
                   msg_fn: nn.Module, num_op_nodes: int) -> torch.Tensor:
        """消息传播
        
        在图上执行消息传播，从源节点向目标节点传递消息并聚合。
        使用scatter_add进行消息聚合，并按入度归一化。
        
        Args:
            x: 节点特征张量，torch.Tensor，形状 [total_nodes, hidden_dim]
            edge_index: 边索引张量，torch.LongTensor，形状 [2, num_edges]，
                       其中edge_index[0]为源节点，edge_index[1]为目标节点
            msg_fn: 消息变换函数，nn.Module，用于变换源节点特征
            num_op_nodes: 工序节点数量，int
        
        Returns:
            out: 聚合后的消息张量，torch.Tensor，形状 [total_nodes, hidden_dim]，
                 如果边集为空或索引无效，返回零张量
        """
        # 检查是否有边（处理空图的情况）
        if edge_index.numel() == 0 or edge_index.shape[1] == 0:
            # 没有边，返回零向量
            return torch.zeros_like(x)
        
        # 确保edge_index是2xN的形状
        if edge_index.dim() != 2 or edge_index.shape[0] != 2:
            return torch.zeros_like(x)
        
        # 源节点特征
        src = edge_index[0]
        dst = edge_index[1]
        
        # 检查索引是否有效
        if src.max() >= x.shape[0] or dst.max() >= x.shape[0]:
            return torch.zeros_like(x)
        
        # 计算消息
        src_features = x[src]
        messages = msg_fn(src_features)
        
        # 聚合到目标节点（使用scatter_add）
        out = torch.zeros_like(x)
        out.index_add_(0, dst, messages)
        
        # 归一化（按入度）
        degree = torch.bincount(dst, minlength=x.shape[0]).float().unsqueeze(1)
        degree = torch.clamp(degree, min=1)  # 避免除零
        out = out / degree
        
        return out
