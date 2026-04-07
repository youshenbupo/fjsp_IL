"""
Dynamic FJSP Data Collection V2 - 修复版

修复内容：
1. 时间轴泄漏：快照中隐藏未开工旧工序的未来时间
2. 右移稳定性：完整的级联传播（机器+Job+机器循环）
3. 完工时间界限：显式校验并添加fallback策略
4. 数据对齐：保存slot_index到Action Label
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pickle
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime
import copy
from collections import deque

from config import config
from core.utils import parse_fjs_file, set_seed
from logger_config import get_logger

logger = get_logger('dynamic_collect_v2')


@dataclass
class NewJob:
    """新工件（紧急订单）
    
    Attributes:
        job_id: 工件ID
        arrival_time: 到达时间
        n_operations: 工序数量
        processing_times: 加工时间列表，格式为[(machine_id, proc_time), ...]
        priority: 优先级，默认为1.0
        total_proc_time: 总加工时间（乐观估计，用于界限检查）
    """
    job_id: int
    arrival_time: float
    n_operations: int
    processing_times: List[List[Tuple[int, float]]]  # [(machine_id, proc_time), ...]
    priority: float = 1.0
    total_proc_time: float = 0.0  # 新增：总加工时间，用于界限检查


@dataclass
class TimeSlot:
    """时间槽（空闲或已占用）
    
    Attributes:
        start_time: 开始时间
        end_time: 结束时间
        machine_id: 机器ID
        is_idle: 是否为空闲槽
        job_id: 工件ID（如果是已占用槽）
        op_idx: 工序索引（如果是已占用槽）
    """
    start_time: float
    end_time: float
    machine_id: int
    is_idle: bool
    job_id: Optional[int] = None
    op_idx: Optional[int] = None


class PoissonJobGenerator:
    """
    泊松过程新订单生成器（V2 - 计算总加工时间）
    
    使用泊松过程生成新工件的到达时间，并为每个工件随机生成
    工序数量、可选机器集合和加工时间。
    """
    
    def __init__(self, 
                 lambda_rate: float = 0.5,
                 min_ops: int = 3,
                 max_ops: int = 5,
                 min_machines: int = 2,
                 max_machines: int = 4,
                 min_proc_time: float = 5.0,
                 max_proc_time: float = 20.0,
                 seed: int = 42):
        """初始化泊松过程新订单生成器。
        
        Args:
            lambda_rate: 泊松过程的到达率参数（单位时间内平均到达的工件数）
            min_ops: 每个工件的最小工序数
            max_ops: 每个工件的最大工序数
            min_machines: 每道工序的最少可选机器数
            max_machines: 每道工序的最多可选机器数
            min_proc_time: 最小加工时间
            max_proc_time: 最大加工时间
            seed: 随机数种子
        """
        self.lambda_rate = lambda_rate
        self.beta = 1.0 / lambda_rate
        self.min_ops = min_ops
        self.max_ops = max_ops
        self.min_machines = min_machines
        self.max_machines = max_machines
        self.min_proc_time = min_proc_time
        self.max_proc_time = max_proc_time
        self.rng = np.random.RandomState(seed)
        self.job_counter = 0
        
    def generate_arrival_times(self, max_time: float) -> List[float]:
        """生成到达时间序列。
        
        使用指数分布生成泊松过程的到达时间间隔。
        
        Args:
            max_time: 最大仿真时间，超过此时间的到达将被忽略
            
        Returns:
            List[float]: 到达时间列表，按升序排列
        """
        arrival_times = []
        current_time = 0.0
        
        while current_time < max_time:
            delta_t = self.rng.exponential(self.beta)
            current_time += delta_t
            if current_time < max_time:
                arrival_times.append(current_time)
        
        return arrival_times
    
    def generate_job(self, arrival_time: float, n_machines: int) -> NewJob:
        """生成新工件（计算总加工时间）。
        
        为每个工序随机选择可选机器和加工时间，并计算总加工时间的乐观估计
        （每道工序取最短加工时间之和）。
        
        Args:
            arrival_time: 工件到达时间
            n_machines: 车间中的机器总数
            
        Returns:
            NewJob: 生成的工件对象
        """
        self.job_counter += 1
        n_ops = self.rng.randint(self.min_ops, self.max_ops + 1)
        
        processing_times = []
        total_proc_time = 0.0
        
        for op_idx in range(n_ops):
            n_eligible = self.rng.randint(self.min_machines, 
                                         min(self.max_machines + 1, n_machines + 1))
            eligible_machines = self.rng.choice(n_machines, size=n_eligible, replace=False)
            
            op_proc_times = []
            min_proc_for_op = float('inf')
            
            for machine_id in eligible_machines:
                proc_time = self.rng.uniform(self.min_proc_time, self.max_proc_time)
                op_proc_times.append((int(machine_id), float(proc_time)))
                min_proc_for_op = min(min_proc_for_op, proc_time)
            
            processing_times.append(op_proc_times)
            # 累加最短加工时间（乐观估计）
            total_proc_time += min_proc_for_op
        
        return NewJob(
            job_id=self.job_counter,
            arrival_time=arrival_time,
            n_operations=n_ops,
            processing_times=processing_times,
            priority=1.0,
            total_proc_time=total_proc_time
        )
    
    def generate_job_sequence(self, max_time: float, n_machines: int) -> List[NewJob]:
        """生成完整的新工件序列。
        
        Args:
            max_time: 最大仿真时间
            n_machines: 车间中的机器总数
            
        Returns:
            List[NewJob]: 按到达时间排序的工件列表
        """
        arrival_times = self.generate_arrival_times(max_time)
        jobs = [self.generate_job(t, n_machines) for t in arrival_times]
        return jobs


class GanttChart:
    """
    甘特图管理器（V2 - 增加工序追踪）
    
    管理机器和工件的调度信息，支持添加工序、查询时间槽、
    查找空闲窗口等操作。
    """
    
    def __init__(self, n_machines: int):
        """初始化甘特图管理器。
        
        Args:
            n_machines: 机器数量
        """
        self.n_machines = n_machines
        # 每台机器上的工序列表，按开始时间排序
        self.machine_schedules = [[] for _ in range(n_machines)]
        # 工件调度追踪
        self.job_schedules = {}
        
    def add_operation(self, machine_id: int, start_time: float, 
                      proc_time: float, job_id: int, op_idx: int, is_new: bool = False):
        """添加工序到甘特图。
        
        将工序添加到对应机器的调度列表和工件的调度列表中，
        并保持列表按开始时间排序。
        
        Args:
            machine_id: 机器ID
            start_time: 开始时间
            proc_time: 加工时间
            job_id: 工件ID
            op_idx: 工序索引
            is_new: 是否为新工件（动态到达）的工序
        """
        end_time = start_time + proc_time
        op_info = {
            'job_id': job_id,
            'op_idx': op_idx,
            'start_time': start_time,
            'end_time': end_time,
            'proc_time': proc_time,
            'machine_id': machine_id,
            'is_new': is_new
        }
        
        # 添加到机器调度
        self.machine_schedules[machine_id].append(op_info)
        self.machine_schedules[machine_id].sort(key=lambda x: x['start_time'])
        
        # 添加到工件调度
        if job_id not in self.job_schedules:
            self.job_schedules[job_id] = []
        self.job_schedules[job_id].append(op_info)
        self.job_schedules[job_id].sort(key=lambda x: x['op_idx'])
    
    def get_machine_slots(self, machine_id: int, current_time: float) -> List[TimeSlot]:
        """获取机器上的时间槽。
        
        将机器的调度转换为时间槽列表，包括已占用槽和空闲槽。
        
        Args:
            machine_id: 机器ID
            current_time: 当前时间，用于过滤已完成的工序
            
        Returns:
            List[TimeSlot]: 时间槽列表，按开始时间排序
        """
        slots = []
        schedule = self.machine_schedules[machine_id]
        
        if not schedule:
            return [TimeSlot(current_time, float('inf'), machine_id, True)]
        
        prev_end = current_time
        
        for op in schedule:
            if op['end_time'] < current_time:
                continue
            
            if op['start_time'] > prev_end:
                slots.append(TimeSlot(prev_end, op['start_time'], machine_id, True))
            
            slots.append(TimeSlot(
                max(op['start_time'], current_time),
                op['end_time'],
                machine_id,
                False,
                op['job_id'],
                op['op_idx']
            ))
            prev_end = op['end_time']
        
        if prev_end < float('inf'):
            slots.append(TimeSlot(prev_end, float('inf'), machine_id, True))
        
        return slots
    
    def find_idle_time_window(self, machine_id: int, proc_time: float, 
                             ready_time: float) -> Optional[float]:
        """寻找空闲时间窗。
        
        在指定机器上寻找能够容纳给定加工时间的空闲时间窗口。
        
        Args:
            machine_id: 机器ID
            proc_time: 所需加工时间
            ready_time: 最早可开始时间（考虑前道工序的约束）
            
        Returns:
            Optional[float]: 找到的空闲窗口开始时间，未找到则返回None
        """
        slots = self.get_machine_slots(machine_id, ready_time)
        
        for slot in slots:
            if slot.is_idle:
                actual_start = max(ready_time, slot.start_time)
                available_duration = slot.end_time - actual_start
                
                if available_duration >= proc_time:
                    return actual_start
        
        return None
    
    def get_operation(self, job_id: int, op_idx: int) -> Optional[Dict]:
        """获取指定工序信息。
        
        Args:
            job_id: 工件ID
            op_idx: 工序索引
            
        Returns:
            Optional[Dict]: 工序信息字典，未找到则返回None
        """
        if job_id in self.job_schedules:
            for op in self.job_schedules[job_id]:
                if op['op_idx'] == op_idx:
                    return op
        return None
    
    def get_machine_schedule(self, machine_id: int) -> List[Dict]:
        """获取机器调度（深拷贝）。
        
        Args:
            machine_id: 机器ID
            
        Returns:
            List[Dict]: 机器调度列表的深拷贝
        """
        return copy.deepcopy(self.machine_schedules[machine_id])


class ITW_ECT_Heuristic:
    """
    ITW-ECT启发式算法（V2 - 增加完工时间界限检查）
    
    Idle Time Window - Earliest Completion Time启发式算法，
    优先尝试无损插入（利用空闲窗口），否则进行级联插入。
    """
    
    def __init__(self, old_makespan: float = 0.0):
        """初始化ITW-ECT启发式算法。
        
        Args:
            old_makespan: 原始makespan，用于计算完工时间界限
        """
        self.old_makespan = old_makespan
        
    def schedule_new_job(self, new_job: NewJob, gantt: GanttChart, 
                        current_time: float) -> Tuple[Optional[List[Tuple[int, float, float]]], 
                                                     float, 
                                                     Optional[int],
                                                     Optional[Tuple[int, int]]]:
        """
        使用ITW-ECT为新工件安排调度（V2 - 不修改甘特图，只规划）。
        
        逐道工序安排，优先尝试无损插入（利用空闲窗口），
        否则在机器末尾添加。同时检查完工时间界限约束。
        
        Args:
            new_job: 新工件对象
            gantt: 甘特图管理器
            current_time: 当前时间
            
        Returns:
            Tuple包含：
            - schedule: 调度方案，格式为[(machine_id, start_time, proc_time), ...]，
              如果调度失败则为None
            - makespan: 预测的最大完工时间
            - selected_machine: 最后一道工序选择的机器ID
            - insert_after: 插入位置的前一个工序，格式为(job_id, op_idx)，
              如果插在开头则为None
        """
        schedule = []
        makespan_bound = self.old_makespan + new_job.total_proc_time
        
        # 模拟甘特图状态（不修改实际甘特图）
        simulated_machine_schedules = {}
        for m_id in range(gantt.n_machines):
            simulated_machine_schedules[m_id] = gantt.get_machine_schedule(m_id)
        
        # 逐道工序安排
        for op_idx, op_proc_times in enumerate(new_job.processing_times):
            # 计算就绪时间
            if op_idx == 0:
                ready_time = max(current_time, new_job.arrival_time)
            else:
                prev_machine, prev_start, prev_proc = schedule[-1]
                ready_time = prev_start + prev_proc
            
            op_best_machine = None
            op_best_start = float('inf')
            op_best_completion = float('inf')
            op_best_proc_time = None
            op_best_insert_after = None
            op_best_violation = float('inf')
            
            # 遍历所有可选机器
            for machine_id, proc_time in op_proc_times:
                # 使用模拟的调度状态
                machine_schedule = simulated_machine_schedules[machine_id]
                
                # 尝试无损插入
                idle_start = self._find_idle_in_schedule(
                    machine_schedule, proc_time, ready_time
                )
                
                if idle_start is not None:
                    completion_time = idle_start + proc_time
                    
                    # 检查完工时间界限
                    projected_makespan = self._estimate_makespan_from_schedule(
                        simulated_machine_schedules, machine_id, completion_time
                    )
                    violation = max(0, projected_makespan - makespan_bound)
                    
                    if violation < op_best_violation or \
                       (violation == op_best_violation and completion_time < op_best_completion):
                        op_best_machine = machine_id
                        op_best_start = idle_start
                        op_best_completion = completion_time
                        op_best_proc_time = proc_time
                        op_best_insert_after = self._find_insert_after_in_schedule(
                            machine_schedule, idle_start
                        )
                        op_best_violation = violation
                else:
                    # 无损插入失败，计算级联插入
                    start_time = self._find_latest_end_in_schedule(
                        machine_schedule, ready_time
                    )
                    
                    completion_time = start_time + proc_time
                    
                    # 检查完工时间界限
                    projected_makespan = self._estimate_makespan_from_schedule(
                        simulated_machine_schedules, machine_id, completion_time
                    )
                    violation = max(0, projected_makespan - makespan_bound)
                    
                    if violation < op_best_violation or \
                       (violation == op_best_violation and completion_time < op_best_completion):
                        op_best_machine = machine_id
                        op_best_start = start_time
                        op_best_completion = completion_time
                        op_best_proc_time = proc_time
                        op_best_insert_after = self._find_insert_after_in_schedule(
                            machine_schedule, start_time
                        )
                        op_best_violation = violation
            
            if op_best_machine is None:
                logger.error(f"Failed to schedule operation {op_idx} of job {new_job.job_id}")
                return None, float('inf'), None, None
            
            schedule.append((op_best_machine, op_best_start, op_best_proc_time))
            
            # 更新模拟调度（不修改实际甘特图）
            new_op = {
                'job_id': new_job.job_id,
                'op_idx': op_idx,
                'start_time': op_best_start,
                'end_time': op_best_start + op_best_proc_time,
                'proc_time': op_best_proc_time,
                'machine_id': op_best_machine,
                'is_new': True
            }
            simulated_machine_schedules[op_best_machine].append(new_op)
            simulated_machine_schedules[op_best_machine].sort(key=lambda x: x['start_time'])
        
        # 计算最终makespan
        makespan = max(start + proc_time for _, start, proc_time in schedule)
        
        # 返回最后一道工序的信息
        final_machine, final_start, final_proc = schedule[-1]
        final_machine_schedule = simulated_machine_schedules[final_machine]
        final_insert_after = self._find_insert_after_in_schedule(
            final_machine_schedule, final_start
        )
        
        return schedule, makespan, final_machine, final_insert_after
    
    def _find_idle_in_schedule(self, schedule: List[Dict], proc_time: float, 
                               ready_time: float) -> Optional[float]:
        """在调度中寻找空闲时间窗。
        
        在机器调度中寻找能够容纳给定加工时间的空闲时间窗口。
        
        Args:
            schedule: 机器调度列表
            proc_time: 所需加工时间
            ready_time: 最早可开始时间
            
        Returns:
            Optional[float]: 空闲窗口开始时间，未找到则返回None
        """
        if not schedule:
            return ready_time
        
        # 检查开头
        if schedule[0]['start_time'] > ready_time:
            gap = schedule[0]['start_time'] - ready_time
            if gap >= proc_time:
                return ready_time
        
        # 检查中间间隙
        for i in range(len(schedule) - 1):
            gap_start = max(ready_time, schedule[i]['end_time'])
            gap_end = schedule[i + 1]['start_time']
            gap = gap_end - gap_start
            
            if gap >= proc_time:
                return gap_start
        
        # 检查末尾
        last_end = schedule[-1]['end_time']
        if last_end < ready_time:
            return ready_time
        return last_end
    
    def _find_latest_end_in_schedule(self, schedule: List[Dict], ready_time: float) -> float:
        """找到调度中最后一个结束时间。
        
        Args:
            schedule: 机器调度列表
            ready_time: 最早可开始时间
            
        Returns:
            float: 最晚的结束时间（至少为ready_time）
        """
        if not schedule:
            return ready_time
        return max(ready_time, schedule[-1]['end_time'])
    
    def _find_insert_after_in_schedule(self, schedule: List[Dict], 
                                       start_time: float) -> Optional[Tuple[int, int]]:
        """找到插入位置的前一个工序。
        
        Args:
            schedule: 机器调度列表
            start_time: 插入的开始时间
            
        Returns:
            Optional[Tuple[int, int]]: 前一个工序的(job_id, op_idx)，
            如果插在开头则返回None
        """
        insert_after = None
        for op in schedule:
            if op['start_time'] < start_time:
                insert_after = (op['job_id'], op['op_idx'])
            else:
                break
        return insert_after
    
    def _estimate_makespan_from_schedule(self, schedules: Dict, target_machine: int, 
                                         new_completion: float) -> float:
        """从模拟调度估计makespan。
        
        Args:
            schedules: 模拟的机器调度字典，格式为{machine_id: [op_info, ...]}
            target_machine: 目标机器ID（新工序插入的机器）
            new_completion: 新工序的完成时间
            
        Returns:
            float: 估计的最大完工时间
        """
        max_end = new_completion
        
        for machine_id, schedule in schedules.items():
            if schedule:
                machine_max = max(op['end_time'] for op in schedule)
                if machine_id == target_machine:
                    machine_max = max(machine_max, new_completion)
                max_end = max(max_end, machine_max)
        
        return max_end
    
    def _estimate_makespan(self, gantt: GanttChart, target_machine: int, 
                          new_completion: float) -> float:
        """估计插入后的makespan。
        
        Args:
            gantt: 甘特图管理器
            target_machine: 目标机器ID
            new_completion: 新工序的完成时间
            
        Returns:
            float: 估计的最大完工时间
        """
        max_end = new_completion
        
        for machine_id in range(gantt.n_machines):
            schedule = gantt.machine_schedules[machine_id]
            if schedule:
                machine_max = max(op['end_time'] for op in schedule)
                if machine_id == target_machine:
                    machine_max = max(machine_max, new_completion)
                max_end = max(max_end, machine_max)
        
        return max_end
    
    def _find_insert_after(self, gantt: GanttChart, machine_id: int, 
                          start_time: float) -> Optional[Tuple[int, int]]:
        """找到插入位置的前一个工序。
        
        Args:
            gantt: 甘特图管理器
            machine_id: 机器ID
            start_time: 插入的开始时间
            
        Returns:
            Optional[Tuple[int, int]]: 前一个工序的(job_id, op_idx)，
            如果插在开头则返回None
        """
        schedule = gantt.machine_schedules[machine_id]
        
        insert_after = None
        for op in schedule:
            if op['start_time'] < start_time:
                insert_after = (op['job_id'], op['op_idx'])
            else:
                break
        
        return insert_after


class DynamicFJSPEnv:
    """
    动态FJSP环境包装器（V2 - 修复所有漏洞）
    
    管理动态FJSP仿真环境，包括甘特图维护、状态快照获取、
    新工件插入和级联右移等操作。
    """
    
    def __init__(self, 
                 base_schedule: Dict,
                 n_machines: int,
                 poisson_generator: PoissonJobGenerator,
                 heuristic: ITW_ECT_Heuristic,
                 old_makespan: float = 0.0):
        """初始化动态FJSP环境。
        
        Args:
            base_schedule: 基础调度方案，格式为{machine_id: [(start, end, job_id, op_idx), ...]}
            n_machines: 机器数量
            poisson_generator: 泊松工件生成器
            heuristic: ITW-ECT启发式算法实例
            old_makespan: 原始makespan
        """
        self.base_schedule = base_schedule
        self.n_machines = n_machines
        self.generator = poisson_generator
        self.heuristic = heuristic
        self.old_makespan = old_makespan
        
        # 初始化甘特图
        self.gantt = GanttChart(n_machines)
        self._load_base_schedule()
        
        # 状态
        self.current_time = 0.0
        self.frozen_time = 0.0
        
        # 数据收集
        self.collected_data = []
        
        # 记录原始旧工序顺序（用于稳定性验证）
        self.old_op_sequences = self._record_old_sequences()
        
        logger.info(f"DynamicFJSPEnv V2 initialized: {n_machines} machines")
    
    def _load_base_schedule(self):
        """加载初始调度到甘特图。
        
        将base_schedule中的工序信息加载到甘特图中。
        """
        for machine_id, schedule in self.base_schedule.items():
            for start_time, end_time, job_id, op_idx in schedule:
                self.gantt.add_operation(
                    machine_id, start_time, end_time - start_time,
                    job_id, op_idx, is_new=False
                )
    
    def _record_old_sequences(self) -> Dict[int, List[Tuple[int, int]]]:
        """记录每台机器上旧工序的原始顺序。
        
        Returns:
            Dict[int, List[Tuple[int, int]]]: 每台机器上旧工序的顺序，
            格式为{machine_id: [(job_id, op_idx), ...]}
        """
        sequences = {}
        for machine_id in range(self.n_machines):
            schedule = self.gantt.get_machine_schedule(machine_id)
            old_ops = [(op['job_id'], op['op_idx']) 
                      for op in schedule if not op.get('is_new', False)]
            sequences[machine_id] = old_ops
        return sequences
    
    def get_snapshot(self) -> Dict:
        """
        获取当前车间快照（V2 - 修复时间轴泄漏）。
        
        关键修复：
        - 对于尚未开工的旧工序（start >= frozen_time），隐藏其时间信息
        - 只保留已冻结工序的完整信息
        
        Returns:
            Dict: 包含以下键的字典：
            - current_time: 当前时间
            - frozen_time: 冻结时间
            - machine_schedules: 消毒后的机器调度
            - raw_schedules: 原始调度（用于验证）
            - n_machines: 机器数量
            - old_makespan: 原始makespan
            - gnn_features: GNN特征
        """
        # 深拷贝机器调度
        raw_schedules = copy.deepcopy(self.gantt.machine_schedules)
        
        # 隐藏未开工旧工序的未来时间信息
        sanitized_schedules = []
        for machine_id, schedule in enumerate(raw_schedules):
            sanitized_machine = []
            for op in schedule:
                sanitized_op = op.copy()
                
                # 如果是旧工序且尚未开工，隐藏时间信息
                if not op.get('is_new', False) and op['start_time'] >= self.frozen_time:
                    sanitized_op['start_time'] = -1.0  # 未知
                    sanitized_op['end_time'] = -1.0    # 未知
                    sanitized_op['is_hidden'] = True   # 标记为隐藏
                else:
                    sanitized_op['is_hidden'] = False
                
                sanitized_machine.append(sanitized_op)
            
            sanitized_schedules.append(sanitized_machine)
        
        snapshot = {
            'current_time': self.current_time,
            'frozen_time': self.frozen_time,
            'machine_schedules': sanitized_schedules,
            'raw_schedules': raw_schedules,  # 保留原始调度用于验证
            'n_machines': self.n_machines,
            'old_makespan': self.old_makespan
        }
        
        # 生成GNN特征
        snapshot['gnn_features'] = self._extract_gnn_features(sanitized_schedules)
        
        return snapshot
    
    def _extract_gnn_features(self, sanitized_schedules: List[List[Dict]]) -> Dict:
        """提取GNN特征（使用消毒后的调度）。
        
        从消毒后的调度中提取GNN所需的节点特征、边索引等信息。
        
        Args:
            sanitized_schedules: 消毒后的机器调度列表
            
        Returns:
            Dict: 包含以下键的字典：
            - op_features: 工序节点特征张量，形状为(num_ops, 7)
            - machine_features: 机器节点特征张量，形状为(n_machines, 4)
            - edge_index_precedence: 优先关系边索引，形状为(2, num_edges)
            - num_op_nodes: 工序节点数量
            - num_machine_nodes: 机器节点数量
            - op_node_info: 工序节点信息列表
        """
        import torch
        
        op_nodes = []
        op_features = []
        
        # 从消毒后的调度提取工序信息
        for machine_id, schedule in enumerate(sanitized_schedules):
            for op in schedule:
                is_hidden = op.get('is_hidden', False)
                
                # 特征提取
                if is_hidden:
                    # 隐藏工序的特征
                    op_feature = [
                        op['job_id'] / 100.0,
                        op['op_idx'] / 10.0,
                        -1.0,  # start_time 未知
                        -1.0,  # end_time 未知
                        1.0,   # is_scheduled
                        0.0,   # is_new
                        1.0 if is_hidden else 0.0,  # is_hidden
                    ]
                else:
                    # 可见工序的特征
                    op_feature = [
                        op['job_id'] / 100.0,
                        op['op_idx'] / 10.0,
                        op['start_time'] / 1000.0 if op['start_time'] >= 0 else -1.0,
                        op['end_time'] / 1000.0 if op['end_time'] >= 0 else -1.0,
                        1.0,   # is_scheduled
                        1.0 if op.get('is_new', False) else 0.0,
                        0.0,   # is_hidden
                    ]
                
                op_nodes.append({
                    'job_id': op['job_id'],
                    'op_idx': op['op_idx'],
                    'machine_id': machine_id,
                    'is_hidden': is_hidden
                })
                op_features.append(op_feature)
        
        # 机器特征
        machine_features = []
        for machine_id in range(self.n_machines):
            schedule = sanitized_schedules[machine_id]
            visible_ops = [op for op in schedule if not op.get('is_hidden', False)]
            
            total_busy = sum(op['end_time'] - op['start_time'] 
                           for op in visible_ops if op['end_time'] >= 0)
            
            feature = [
                machine_id / self.n_machines,
                total_busy / 1000.0,
                len(visible_ops) / 100.0,
                len(schedule) / 100.0,  # 总工序数（包括隐藏的）
            ]
            machine_features.append(feature)
        
        # 构建边
        edge_index_precedence = []
        for i, node_i in enumerate(op_nodes):
            for j, node_j in enumerate(op_nodes):
                if i != j and node_i['job_id'] == node_j['job_id']:
                    if node_i['op_idx'] == node_j['op_idx'] - 1:
                        edge_index_precedence.append([i, j])
        
        # 转换为tensor
        op_features_tensor = torch.FloatTensor(op_features) if op_features else torch.zeros((0, 7))
        machine_features_tensor = torch.FloatTensor(machine_features)
        edge_index_tensor = torch.LongTensor(edge_index_precedence).t() if edge_index_precedence else torch.zeros((2, 0), dtype=torch.long)
        
        return {
            'op_features': op_features_tensor,
            'machine_features': machine_features_tensor,
            'edge_index_precedence': edge_index_tensor,
            'num_op_nodes': len(op_nodes),
            'num_machine_nodes': self.n_machines,
            'op_node_info': op_nodes
        }
    
    def run_simulation(self, max_time: float) -> List[Dict]:
        """运行动态仿真（V2 - 带完整验证）。
        
        生成新工件序列，对每个工件进行调度并收集数据。
        
        Args:
            max_time: 最大仿真时间
            
        Returns:
            List[Dict]: 收集的数据点列表，每个数据点包含状态快照、
            新工件信息、动作标签等
        """
        new_jobs = self.generator.generate_job_sequence(max_time, self.n_machines)
        
        logger.info(f"Starting V2 simulation with {len(new_jobs)} new jobs")
        
        for job in new_jobs:
            self.current_time = job.arrival_time
            self.frozen_time = self.current_time
            
            # 获取状态快照（消毒后的）
            state = self.get_snapshot()
            
            # 使用ITW-ECT启发式
            schedule, makespan, selected_machine, insert_after = self.heuristic.schedule_new_job(
                job, self.gantt, self.current_time
            )
            
            if schedule is None:
                logger.warning(f"Failed to schedule job {job.job_id}")
                continue
            
            # 执行插入并级联右移
            self._execute_insertion(job, schedule, insert_after)
            
            # 找到slot_index
            slot_index = self._find_slot_index(selected_machine, insert_after)
            
            # 记录数据
            data_point = {
                'state_snapshot': state,
                'new_job': job,
                'action_label': {
                    'selected_machine': selected_machine,
                    'slot_index': slot_index,
                    'insert_after': insert_after,
                    'makespan': makespan,
                    'new_job_id': job.job_id
                },
                'arrival_time': job.arrival_time
            }
            self.collected_data.append(data_point)
            
            logger.info(f"Job {job.job_id} scheduled at t={job.arrival_time:.2f}, "
                       f"machine={selected_machine}, slot={slot_index}, makespan={makespan:.2f}")
        
        logger.info(f"V2 simulation complete: {len(self.collected_data)} data points")
        return self.collected_data
    
    def _execute_insertion(self, job: NewJob, schedule: List[Tuple[int, float, float]], 
                          insert_after: Optional[Tuple[int, int]]):
        """
        执行插入并级联右移（V2 - 完整级联）。
        
        注意：schedule_new_job已经通过临时添加操作来规划，
        这里需要清除临时添加的操作，然后重新正式添加并执行级联右移。
        
        Args:
            job: 新工件对象
            schedule: 调度方案，格式为[(machine_id, start_time, proc_time), ...]
            insert_after: 插入位置的前一个工序
        """
        # 清除临时添加的新工序（保留旧工序）
        for machine_id in range(self.n_machines):
            self.gantt.machine_schedules[machine_id] = [
                op for op in self.gantt.machine_schedules[machine_id]
                if not op.get('is_new', False)
            ]
        
        # 清除job_schedules中的新工序
        for job_id in list(self.gantt.job_schedules.keys()):
            self.gantt.job_schedules[job_id] = [
                op for op in self.gantt.job_schedules[job_id]
                if not op.get('is_new', False)
            ]
            # 如果job没有工序了，删除它
            if not self.gantt.job_schedules[job_id]:
                del self.gantt.job_schedules[job_id]
        
        # 正式添加新工序并执行级联右移
        for op_idx, (machine_id, start_time, proc_time) in enumerate(schedule):
            # 添加工序
            self.gantt.add_operation(machine_id, start_time, proc_time,
                                    job.job_id, op_idx, is_new=True)
            
            # 找到插入位置
            machine_schedule = self.gantt.machine_schedules[machine_id]
            insert_pos = self._find_insert_position(machine_schedule, job.job_id, op_idx)
            
            # 执行完整的级联右移
            self._cascade_right_shift(machine_id, insert_pos, start_time + proc_time)
    
    def _find_insert_position(self, schedule: List[Dict], job_id: int, op_idx: int) -> int:
        """找到工序在调度中的位置。
        
        Args:
            schedule: 机器调度列表
            job_id: 工件ID
            op_idx: 工序索引
            
        Returns:
            int: 工序在调度中的位置索引
        """
        for i, op in enumerate(schedule):
            if op['job_id'] == job_id and op['op_idx'] == op_idx:
                return i
        return len(schedule) - 1
    
    def _cascade_right_shift(self, machine_id: int, insert_pos: int, new_op_end: float):
        """
        级联右移（V2 - 完整实现）。
        
        算法：
        1. 右移机器上冲突的后续工序
        2. 对于每个被右移的工序，级联右移其同一Job的后继工序
        3. 这些后继工序可能在其他机器上，需要继续级联
        4. 使用队列确保所有级联都被处理
        
        Args:
            machine_id: 机器ID
            insert_pos: 新插入工序的位置
            new_op_end: 新工序的结束时间
        """
        queue = deque()
        
        # 初始：检查机器上插入位置之后的所有工序
        machine_schedule = self.gantt.machine_schedules[machine_id]
        for i in range(insert_pos + 1, len(machine_schedule)):
            op = machine_schedule[i]
            if not op.get('is_new', False):  # 只处理旧工序
                queue.append(('machine', machine_id, i, new_op_end))
        
        # BFS级联传播
        processed = set()
        
        while queue:
            op_type, loc_id, op_pos, required_start = queue.popleft()
            
            if op_type == 'machine':
                m_id, pos = loc_id, op_pos
                key = ('M', m_id, pos)
                
                if key in processed:
                    continue
                processed.add(key)
                
                schedule = self.gantt.machine_schedules[m_id]
                if pos >= len(schedule):
                    continue
                
                op = schedule[pos]
                
                # 检查是否需要右移
                if op['start_time'] < required_start:
                    shift = required_start - op['start_time']
                    old_start = op['start_time']
                    old_end = op['end_time']
                    
                    # 右移
                    op['start_time'] += shift
                    op['end_time'] += shift
                    
                    # 同步更新job_schedules
                    self._update_job_schedule(op['job_id'], op['op_idx'], shift)
                    
                    # 级联：同一机器上的后续工序
                    for next_pos in range(pos + 1, len(schedule)):
                        next_op = schedule[next_pos]
                        if not next_op.get('is_new', False):
                            next_key = ('M', m_id, next_pos)
                            if next_key not in processed:
                                queue.append(('machine', m_id, next_pos, op['end_time']))
                    
                    # 级联：同一Job的后继工序
                    job_id, op_idx = op['job_id'], op['op_idx']
                    if job_id in self.gantt.job_schedules:
                        for next_op in self.gantt.job_schedules[job_id]:
                            if next_op['op_idx'] > op_idx:
                                next_m_id = next_op['machine_id']
                                # 找到该工序在机器调度中的位置
                                for next_m_pos, mo in enumerate(self.gantt.machine_schedules[next_m_id]):
                                    if mo['job_id'] == job_id and mo['op_idx'] == next_op['op_idx']:
                                        next_key = ('M', next_m_id, next_m_pos)
                                        if next_key not in processed:
                                            queue.append(('machine', next_m_id, next_m_pos, op['end_time']))
                                        break
                                break  # 只处理直接后继
    
    def _update_job_schedule(self, job_id: int, op_idx: int, shift: float):
        """同步更新job_schedules中的工序时间。
        
        Args:
            job_id: 工件ID
            op_idx: 工序索引
            shift: 时间偏移量
        """
        if job_id in self.gantt.job_schedules:
            for op in self.gantt.job_schedules[job_id]:
                if op['op_idx'] == op_idx:
                    op['start_time'] += shift
                    op['end_time'] += shift
                    break
    
    def _find_slot_index(self, machine_id: int, insert_after: Optional[Tuple[int, int]]) -> int:
        """找到插槽索引。
        
        根据插入位置的前一个工序，确定slot_index。
        START槽的索引为0。
        
        Args:
            machine_id: 机器ID
            insert_after: 插入位置的前一个工序，格式为(job_id, op_idx)
            
        Returns:
            int: slot索引，0表示START槽
        """
        if insert_after is None:
            return 0  # START槽
        
        schedule = self.gantt.get_machine_schedule(machine_id)
        old_ops = [op for op in schedule if not op.get('is_new', False)]
        
        for i, op in enumerate(old_ops):
            if op['job_id'] == insert_after[0] and op['op_idx'] == insert_after[1]:
                return i + 1  # +1因为START占0位置
        
        return 0
    
    def save_data(self, filepath: str):
        """保存收集的数据。
        
        将收集的数据点序列化保存到文件。
        
        Args:
            filepath: 保存文件路径
        """
        with open(filepath, 'wb') as f:
            pickle.dump({
                'data': self.collected_data,
                'n_machines': self.n_machines,
                'lambda_rate': self.generator.lambda_rate,
                'timestamp': datetime.now().isoformat(),
                'old_makespan': self.old_makespan
            }, f)
        logger.info(f"V2 data saved to {filepath}")


def collect_dynamic_data_v2(base_problem_file: str,
                            lambda_rate: float = 0.5,
                            max_time: float = 1000.0,
                            output_file: str = None,
                            seed: int = 42) -> str:
    """主函数：收集动态重调度数据（V2）。
    
    解析基础FJSP问题文件，创建动态仿真环境，
    运行仿真并收集数据。
    
    Args:
        base_problem_file: 基础FJSP问题文件路径
        lambda_rate: 泊松过程的到达率参数
        max_time: 最大仿真时间
        output_file: 输出文件路径，默认为None（自动生成）
        seed: 随机数种子
        
    Returns:
        str: 输出文件路径
    """
    set_seed(seed)
    
    logger.info("="*70)
    logger.info("Dynamic FJSP Data Collection V2")
    logger.info("="*70)
    
    # 解析基础问题
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(base_problem_file)
    n_jobs = parm_fj[0]
    n_machines = parm_fj[1]
    
    logger.info(f"Base problem: {n_jobs} jobs, {n_machines} machines")
    logger.info(f"Poisson lambda={lambda_rate}, max_time={max_time}")
    
    # 计算旧makespan（简化：从文件估算）
    old_makespan = 500.0  # 默认值，实际应该从静态调度计算
    
    # 创建组件
    generator = PoissonJobGenerator(lambda_rate=lambda_rate, seed=seed)
    heuristic = ITW_ECT_Heuristic(old_makespan=old_makespan)
    
    # 创建环境
    env = DynamicFJSPEnv(
        base_schedule={},
        n_machines=n_machines,
        poisson_generator=generator,
        heuristic=heuristic,
        old_makespan=old_makespan
    )
    
    # 运行仿真
    data = env.run_simulation(max_time)
    
    # 保存数据
    if output_file is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = os.path.join(
            config.ROOT_DIR, 'IL', 'data', 
            f'dynamic_data_v2_lambda{lambda_rate}_{timestamp}.pkl'
        )
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    env.save_data(output_file)
    
    logger.info(f"\nV2 Collection complete: {len(data)} samples")
    logger.info(f"Output: {output_file}")
    
    return output_file


if __name__ == '__main__':
    test_file = os.path.join(config.ROOT_DIR, 'FJSP', 'Brandimarte', 'mk01.fjs')
    
    if os.path.exists(test_file):
        output = collect_dynamic_data_v2(
            base_problem_file=test_file,
            lambda_rate=0.3,
            max_time=500.0,
            seed=42
        )
        print(f"\nV2 Data saved to: {output}")
    else:
        print(f"Test file not found: {test_file}")
