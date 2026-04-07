"""
Rescheduling Graph Builder - 重调度图构建器

针对紧急插单重调度问题的图构建器
增加异质节点特征支持
"""
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from core.graph_builder import FJSPGraphBuilder, OperationNode, MachineNode


@dataclass
class ReschedulingOperationNode(OperationNode):
    """重调度工序节点（扩展基类）"""
    is_scheduled: bool = False      # 是否已调度（旧工序）
    is_new_job: bool = False        # 是否新工件
    scheduled_start_time: float = -1.0  # 计划开始时间（旧工序）
    scheduled_end_time: float = -1.0    # 计划结束时间（旧工序）


class ReschedulingGraphBuilder(FJSPGraphBuilder):
    """
    重调度图构建器
    
    在基础FJSPGraphBuilder上增加：
    - 旧工序的调度状态标记
    - 新工件的标记
    - 计划时间信息
    """
    
    def __init__(self, max_jobs=50, max_machines=30):
        super().__init__(max_jobs, max_machines)
        
    def build_rescheduling_graph(self, 
                                 env_state: dict, 
                                 parm_mk: list,
                                 old_schedule: Dict[int, List[Tuple[int, float, float]]] = None,
                                 new_job_ids: List[int] = None) -> Dict:
        """
        构建重调度图
        
        Args:
            env_state: 环境状态
            parm_mk: FJSP参数
            old_schedule: 旧调度方案 {job_id: [(machine_id, start_time, end_time), ...]}
            new_job_ids: 新工件ID列表
            
        Returns:
            graph_data: 包含重调度特征的字典
        """
        # 先调用父类构建基础图
        graph_data = self.build_from_env(env_state, parm_mk)
        
        # 添加重调度特征
        op_features_extended = []
        num_op_nodes = graph_data['num_op_nodes']
        
        for i in range(num_op_nodes):
            # 获取基础特征
            base_features = graph_data['op_features'][i].tolist()
            
            # 获取job_id
            job_id = graph_data['op_job_mapping'][i].item()
            
            # 确定工序在job中的索引
            op_idx = self._get_op_idx_in_job(i, job_id, graph_data['op_job_mapping'])
            
            # 构建重调度特征
            rescheduling_features = self._build_rescheduling_features(
                job_id, op_idx, old_schedule, new_job_ids
            )
            
            # 合并特征
            extended_features = base_features + rescheduling_features
            op_features_extended.append(extended_features)
        
        # 更新graph_data
        graph_data['op_features'] = torch.FloatTensor(op_features_extended)
        graph_data['feature_dim'] = len(op_features_extended[0])
        
        return graph_data
    
    def _get_op_idx_in_job(self, node_idx: int, job_id: int, 
                          op_job_mapping: torch.Tensor) -> int:
        """获取工序在工件中的索引"""
        count = 0
        for i in range(node_idx):
            if op_job_mapping[i].item() == job_id:
                count += 1
        return count
    
    def _build_rescheduling_features(self, job_id: int, op_idx: int,
                                     old_schedule: Dict, 
                                     new_job_ids: List[int]) -> List[float]:
        """
        构建重调度特征（3维）
        
        1. is_scheduled: 是否已调度（旧工序）
        2. is_new_job: 是否新工件
        3. scheduled_start_time: 计划开始时间（旧工序）/ -1（新工序）
        4. scheduled_end_time: 计划结束时间（旧工序）/ -1（新工序）
        """
        features = []
        
        # 1. 是否已调度
        is_scheduled = 0.0
        scheduled_start = -1.0
        scheduled_end = -1.0
        
        if old_schedule and job_id in old_schedule:
            job_schedule = old_schedule[job_id]
            if op_idx < len(job_schedule):
                is_scheduled = 1.0
                machine_id, scheduled_start, scheduled_end = job_schedule[op_idx]
        
        features.append(is_scheduled)
        
        # 2. 是否新工件
        is_new_job = 1.0 if (new_job_ids and job_id in new_job_ids) else 0.0
        features.append(is_new_job)
        
        # 3. 计划开始时间（归一化）
        if scheduled_start >= 0:
            features.append(scheduled_start / 1000.0)
        else:
            features.append(-1.0)
        
        # 4. 计划结束时间（归一化）
        if scheduled_end >= 0:
            features.append(scheduled_end / 1000.0)
        else:
            features.append(-1.0)
        
        return features


def build_rescheduling_graph_from_snapshot(snapshot: Dict, 
                                           new_job: 'NewJob',
                                           parm_mk: list = None) -> Dict:
    """
    从动态仿真快照构建重调度图
    
    Args:
        snapshot: 环境快照（来自dynamic_collect）
        new_job: 新工件
        parm_mk: FJSP参数（可选，如果为None则构建简化图）
        
    Returns:
        graph_data: 图数据
    """
    builder = ReschedulingGraphBuilder()
    
    # 从snapshot提取旧调度信息
    old_schedule = {}
    machine_schedules = snapshot['machine_schedules']
    
    for machine_id, schedule in enumerate(machine_schedules):
        for start_time, end_time, job_id, op_idx in schedule:
            if job_id not in old_schedule:
                old_schedule[job_id] = []
            # 确保列表足够长
            while len(old_schedule[job_id]) <= op_idx:
                old_schedule[job_id].append(None)
            old_schedule[job_id][op_idx] = (machine_id, start_time, end_time)
    
    # 构建环境状态
    max_job_id = max(old_schedule.keys()) if old_schedule else 0
    env_state = {
        'job_num': max(max_job_id + 1, new_job.job_id + 1),
        'machine_num': snapshot['n_machines'],
        'job_progress': [0] * (max_job_id + 2),
        'job_remaining_ops': [0] * (max_job_id + 1) + [new_job.n_operations],
        'job_ready_time': [0.0] * (max_job_id + 1) + [new_job.arrival_time],
        'scheduled_count': sum(len(s) for s in old_schedule.values()) if old_schedule else 0,
        'total_operations': sum(len(s) for s in old_schedule.values()) + new_job.n_operations if old_schedule else new_job.n_operations,
        'current_time': snapshot['current_time'],
        'eligible_ops': [],
    }
    
    # 新工件ID
    new_job_ids = [new_job.job_id]
    
    # 如果有parm_mk，使用完整构建方法
    if parm_mk is not None:
        graph_data = builder.build_rescheduling_graph(
            env_state, parm_mk, old_schedule, new_job_ids
        )
    else:
        # 简化版本：直接构建特征
        graph_data = _build_simplified_graph(
            env_state, old_schedule, new_job_ids, new_job
        )
    
    return graph_data


def _build_simplified_graph(env_state: Dict, 
                            old_schedule: Dict,
                            new_job_ids: List[int],
                            new_job: 'NewJob') -> Dict:
    """构建简化的重调度图（不需要完整的parm_mk）"""
    import torch
    
    # 构建工序特征
    op_features = []
    op_job_mapping = []
    
    # 旧工序 - old_schedule格式: {job_id: [(machine_id, start, end), ...]}
    for job_id in sorted(old_schedule.keys()):
        schedule = old_schedule[job_id]
        for op_idx, op_info in enumerate(schedule):
            if op_info is not None and len(op_info) >= 3:
                machine_id, start_time, end_time = op_info[0], op_info[1], op_info[2]
                # 特征: [job_id, op_idx, is_scheduled, is_new, start_time, end_time, proc_time]
                feature = [
                    job_id / 100.0,
                    op_idx / 10.0,
                    1.0,  # is_scheduled
                    0.0,  # is_new
                    start_time / 1000.0,
                    end_time / 1000.0,
                    (end_time - start_time) / 100.0,
                ]
                op_features.append(feature)
                op_job_mapping.append(job_id)
    
    # 新工序
    for op_idx in range(new_job.n_operations):
        proc_time_avg = 10.0  # 默认值
        if op_idx < len(new_job.processing_times):
            proc_times = new_job.processing_times[op_idx]
            if proc_times:
                proc_time_avg = sum(pt for _, pt in proc_times) / len(proc_times)
        
        feature = [
            new_job.job_id / 100.0,
            op_idx / 10.0,
            0.0,  # is_scheduled
            1.0,  # is_new
            -1.0,  # start_time
            -1.0,  # end_time
            proc_time_avg / 100.0,
        ]
        op_features.append(feature)
        op_job_mapping.append(new_job.job_id)
    
    # 机器特征 - 需要从machine_schedules计算负载
    # 首先收集每个机器的负载
    machine_loads = {i: 0.0 for i in range(env_state['machine_num'])}
    machine_op_counts = {i: 0 for i in range(env_state['machine_num'])}
    
    for job_id in old_schedule:
        for op_info in old_schedule[job_id]:
            if op_info is not None and len(op_info) >= 3:
                machine_id, start_time, end_time = op_info[0], op_info[1], op_info[2]
                if machine_id in machine_loads:
                    machine_loads[machine_id] += (end_time - start_time)
                    machine_op_counts[machine_id] += 1
    
    machine_features = []
    for machine_id in range(env_state['machine_num']):
        feature = [
            machine_id / env_state['machine_num'],
            machine_loads.get(machine_id, 0.0) / 1000.0,
            0.0,  # next_available
            machine_op_counts.get(machine_id, 0) / 100.0,
        ]
        machine_features.append(feature)
    
    num_op_nodes = len(op_features)
    num_machine_nodes = len(machine_features)
    
    return {
        'num_op_nodes': num_op_nodes,
        'num_machine_nodes': num_machine_nodes,
        'total_nodes': num_op_nodes + num_machine_nodes,
        'op_features': torch.FloatTensor(op_features),
        'machine_features': torch.FloatTensor(machine_features),
        'op_job_mapping': torch.LongTensor(op_job_mapping),
        'feature_dim': len(op_features[0]) if op_features else 7,
        'node_types': torch.LongTensor([0] * num_op_nodes + [1] * num_machine_nodes),
    }
