"""
Dynamic FJSP Data Collection - 动态FJSP数据收集

基于ITW-ECT启发式规则生成预训练数据
- 紧急新订单按泊松过程到达
- 使用空闲时间窗插入启发式
- 支持级联右移策略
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

from config import config
from core.utils import parse_fjs_file, set_seed
from core.environment import FJSPEnv
from core.feature_extractor import StateFeatureExtractor
from logger_config import get_logger

logger = get_logger('dynamic_collect')


@dataclass
class NewJob:
    """新工件（紧急订单）"""
    job_id: int
    arrival_time: float
    n_operations: int
    processing_times: List[List[Tuple[int, float]]]  # [(machine_id, proc_time), ...]
    priority: float = 1.0


@dataclass
class TimeSlot:
    """时间槽（空闲或已占用）"""
    start_time: float
    end_time: float
    machine_id: int
    is_idle: bool
    job_id: Optional[int] = None
    op_idx: Optional[int] = None


class PoissonJobGenerator:
    """
    泊松过程新订单生成器
    
    特性：
    - 到达间隔服从指数分布
    - 可配置工件特征分布
    """
    
    def __init__(self, 
                 lambda_rate: float = 0.5,  # 单位时间平均到达率
                 min_ops: int = 3,
                 max_ops: int = 5,
                 min_machines: int = 2,
                 max_machines: int = 4,
                 min_proc_time: float = 5.0,
                 max_proc_time: float = 20.0,
                 seed: int = 42):
        """
        初始化生成器
        
        Args:
            lambda_rate: 泊松到达率 λ
            min_ops/max_ops: 每个工件的工序数范围
            min_machines/max_machines: 每道工序可选机器数范围
            min_proc_time/max_proc_time: 加工时间范围
        """
        self.lambda_rate = lambda_rate
        self.beta = 1.0 / lambda_rate  # 指数分布尺度参数
        
        self.min_ops = min_ops
        self.max_ops = max_ops
        self.min_machines = min_machines
        self.max_machines = max_machines
        self.min_proc_time = min_proc_time
        self.max_proc_time = max_proc_time
        
        self.rng = np.random.RandomState(seed)
        self.job_counter = 0
        
        logger.info(f"PoissonJobGenerator initialized: lambda={lambda_rate}, beta={self.beta:.2f}")
    
    def generate_arrival_times(self, max_time: float) -> List[float]:
        """
        生成一系列到达时间
        
        Args:
            max_time: 最大仿真时间
            
        Returns:
            到达时间列表
        """
        arrival_times = []
        current_time = 0.0
        
        while current_time < max_time:
            # 指数分布采样到达间隔
            delta_t = self.rng.exponential(self.beta)
            current_time += delta_t
            
            if current_time < max_time:
                arrival_times.append(current_time)
        
        logger.info(f"Generated {len(arrival_times)} arrival times in [0, {max_time}]")
        return arrival_times
    
    def generate_job(self, arrival_time: float, n_machines: int) -> NewJob:
        """
        生成一个新工件
        
        Args:
            arrival_time: 到达时间
            n_machines: 车间机器总数
            
        Returns:
            NewJob对象
        """
        self.job_counter += 1
        
        # 随机工序数
        n_ops = self.rng.randint(self.min_ops, self.max_ops + 1)
        
        # 为每道工序生成可选机器和加工时间
        processing_times = []
        for op_idx in range(n_ops):
            # 随机选择可选机器数量
            n_eligible = self.rng.randint(self.min_machines, 
                                         min(self.max_machines + 1, n_machines + 1))
            
            # 随机选择机器
            eligible_machines = self.rng.choice(n_machines, size=n_eligible, replace=False)
            
            # 为每台机器生成加工时间
            op_proc_times = []
            for machine_id in eligible_machines:
                proc_time = self.rng.uniform(self.min_proc_time, self.max_proc_time)
                op_proc_times.append((int(machine_id), float(proc_time)))
            
            processing_times.append(op_proc_times)
        
        job = NewJob(
            job_id=self.job_counter,
            arrival_time=arrival_time,
            n_operations=n_ops,
            processing_times=processing_times,
            priority=1.0
        )
        
        return job
    
    def generate_job_sequence(self, max_time: float, n_machines: int) -> List[NewJob]:
        """
        生成完整的新工件序列
        
        Args:
            max_time: 最大仿真时间
            n_machines: 车间机器总数
            
        Returns:
            NewJob列表
        """
        arrival_times = self.generate_arrival_times(max_time)
        jobs = [self.generate_job(t, n_machines) for t in arrival_times]
        return jobs


class GanttChart:
    """
    甘特图管理器
    
    维护每台机器上的工序调度
    """
    
    def __init__(self, n_machines: int):
        self.n_machines = n_machines
        # 每台机器上的工序列表 [(start, end, job_id, op_idx), ...]
        self.machine_schedules = [[] for _ in range(n_machines)]
        
    def add_operation(self, machine_id: int, start_time: float, 
                      proc_time: float, job_id: int, op_idx: int):
        """添加工序到甘特图"""
        end_time = start_time + proc_time
        self.machine_schedules[machine_id].append(
            (start_time, end_time, job_id, op_idx)
        )
        # 保持按开始时间排序
        self.machine_schedules[machine_id].sort(key=lambda x: x[0])
    
    def get_machine_slots(self, machine_id: int, current_time: float) -> List[TimeSlot]:
        """
        获取机器上的时间槽（包括空闲和已占用）
        
        Args:
            machine_id: 机器ID
            current_time: 当前时间（只考虑>=current_time的槽）
            
        Returns:
            TimeSlot列表
        """
        slots = []
        schedule = self.machine_schedules[machine_id]
        
        if not schedule:
            # 机器完全空闲
            return [TimeSlot(current_time, float('inf'), machine_id, True)]
        
        # 找到第一个>=current_time的工序
        prev_end = current_time
        
        for start, end, job_id, op_idx in schedule:
            if end < current_time:
                continue  # 跳过已完成的工序
            
            # 如果有空闲间隙
            if start > prev_end:
                slots.append(TimeSlot(prev_end, start, machine_id, True))
            
            # 已占用的槽
            slots.append(TimeSlot(max(start, current_time), end, machine_id, False, 
                                 job_id, op_idx))
            prev_end = end
        
        # 最后一个工序后的空闲时间
        if prev_end < float('inf'):
            slots.append(TimeSlot(prev_end, float('inf'), machine_id, True))
        
        return slots
    
    def find_idle_time_window(self, machine_id: int, proc_time: float, 
                             ready_time: float) -> Optional[float]:
        """
        在机器上寻找可以容纳加工时间的空闲时间窗
        
        Args:
            machine_id: 机器ID
            proc_time: 所需加工时间
            ready_time: 工件就绪时间
            
        Returns:
            可开始时间，如果没有则返回None
        """
        slots = self.get_machine_slots(machine_id, ready_time)
        
        for slot in slots:
            if slot.is_idle:
                # 计算实际可开始时间
                actual_start = max(ready_time, slot.start_time)
                available_duration = slot.end_time - actual_start
                
                if available_duration >= proc_time:
                    return actual_start
        
        return None
    
    def cascade_shift(self, machine_id: int, shift_start: float, 
                     shift_amount: float, frozen_time: float):
        """
        级联右移机器上的工序
        
        Args:
            machine_id: 机器ID
            shift_start: 开始右移的时间点
            shift_amount: 右移量
            frozen_time: 冻结时间（此时间前的工序不动）
        """
        new_schedule = []
        
        for start, end, job_id, op_idx in self.machine_schedules[machine_id]:
            # 只移动未冻结且>=shift_start的工序
            if start >= shift_start and start >= frozen_time:
                new_start = start + shift_amount
                new_end = end + shift_amount
                new_schedule.append((new_start, new_end, job_id, op_idx))
            else:
                new_schedule.append((start, end, job_id, op_idx))
        
        self.machine_schedules[machine_id] = new_schedule


class ITW_ECT_Heuristic:
    """
    ITW-ECT启发式算法
    
    ITW: Idle Time Window - 空闲时间窗
    ECT: Earliest Completion Time - 最早完工时间
    
    策略：
    1. 首先尝试无损插入（利用空闲时间窗）
    2. 如果无损插入失败，选择最早完工的插入位置（可能需要级联右移）
    """
    
    def __init__(self):
        logger.info("ITW_ECT_Heuristic initialized")
    
    def schedule_new_job(self, new_job: NewJob, gantt: GanttChart, 
                        current_time: float) -> Tuple[List[Tuple[int, float, float]], float]:
        """
        使用ITW-ECT为新工件安排调度
        
        Args:
            new_job: 新工件
            gantt: 当前甘特图
            current_time: 当前时间
            
        Returns:
            (调度方案, makespan)
            调度方案: [(machine_id, start_time, proc_time), ...] 每道工序
        """
        schedule = []
        
        # 逐道工序安排
        for op_idx, op_proc_times in enumerate(new_job.processing_times):
            best_machine = None
            best_start = float('inf')
            best_completion = float('inf')
            best_proc_time = None
            
            # 计算这道工序的就绪时间（依赖于前道工序的完工时间）
            if op_idx == 0:
                ready_time = max(current_time, new_job.arrival_time)
            else:
                # 前道工序的完工时间
                prev_machine, prev_start, prev_proc = schedule[-1]
                ready_time = prev_start + prev_proc
            
            # 遍历所有可选机器
            for machine_id, proc_time in op_proc_times:
                # 尝试无损插入（空闲时间窗）
                idle_start = gantt.find_idle_time_window(machine_id, proc_time, ready_time)
                
                if idle_start is not None:
                    # 找到空闲时间窗，无损插入
                    completion_time = idle_start + proc_time
                    if completion_time < best_completion:
                        best_machine = machine_id
                        best_start = idle_start
                        best_completion = completion_time
                        best_proc_time = proc_time
                else:
                    # 无损插入失败，计算级联右移后的开始时间
                    slots = gantt.get_machine_slots(machine_id, ready_time)
                    
                    # 找到最后一个槽的结束时间
                    if slots:
                        last_slot = slots[-1]
                        if last_slot.is_idle:
                            # 最后一个槽是空闲的，可以接在后面
                            start_time = max(ready_time, last_slot.start_time)
                        else:
                            # 最后一个槽是占用的，需要等待
                            start_time = last_slot.end_time
                    else:
                        start_time = ready_time
                    
                    completion_time = start_time + proc_time
                    if completion_time < best_completion:
                        best_machine = machine_id
                        best_start = start_time
                        best_completion = completion_time
                        best_proc_time = proc_time
            
            if best_machine is None:
                logger.error(f"Failed to schedule operation {op_idx} of job {new_job.job_id}")
                return None, float('inf')
            
            schedule.append((best_machine, best_start, best_proc_time))
            
            # 更新甘特图
            gantt.add_operation(best_machine, best_start, best_proc_time,
                              new_job.job_id, op_idx)
        
        # 计算makespan
        makespan = max(start + proc_time for _, start, proc_time in schedule)
        
        return schedule, makespan


class DynamicFJSPEnv:
    """
    动态FJSP环境包装器
    
    维护时间轴，触发重调度事件，收集训练数据
    """
    
    def __init__(self, 
                 base_schedule: Dict,
                 n_machines: int,
                 poisson_generator: PoissonJobGenerator,
                 heuristic: ITW_ECT_Heuristic):
        """
        初始化动态环境
        
        Args:
            base_schedule: 初始静态调度
            n_machines: 机器数量
            poisson_generator: 泊松订单生成器
            heuristic: ITW-ECT启发式
        """
        self.base_schedule = base_schedule
        self.n_machines = n_machines
        self.generator = poisson_generator
        self.heuristic = heuristic
        
        # 初始化甘特图
        self.gantt = GanttChart(n_machines)
        self._load_base_schedule()
        
        # 状态
        self.current_time = 0.0
        self.frozen_time = 0.0  # 冻结时间（此时间前的工序不可更改）
        
        # 数据收集
        self.collected_data = []
        
        logger.info(f"DynamicFJSPEnv initialized: {n_machines} machines")
    
    def _load_base_schedule(self):
        """加载初始调度到甘特图"""
        # 这里简化处理，实际应该从base_schedule解析
        # 假设base_schedule包含每个工序的(machine_id, start_time, proc_time)
        pass
    
    def get_snapshot(self) -> Dict:
        """
        获取当前车间快照（包含GNN特征）
        
        Returns:
            状态字典，包含：
            - 基本时间信息
            - 机器调度状态
            - GNN图特征（节点、边、特征）
        """
        # 基本快照
        snapshot = {
            'current_time': self.current_time,
            'frozen_time': self.frozen_time,
            'machine_schedules': copy.deepcopy(self.gantt.machine_schedules),
            'n_machines': self.n_machines
        }
        
        # 生成GNN特征
        snapshot['gnn_features'] = self._extract_gnn_features()
        
        return snapshot
    
    def _extract_gnn_features(self) -> Dict:
        """
        提取GNN所需的图特征
        
        Returns:
            包含节点特征、边索引、边特征的字典
        """
        import torch
        
        # 收集所有工序节点
        op_nodes = []
        op_features = []
        machine_features = []
        
        # 从甘特图提取工序信息
        for machine_id, schedule in enumerate(self.gantt.machine_schedules):
            for start_time, end_time, job_id, op_idx in schedule:
                # 判断工序是否已冻结
                is_frozen = start_time < self.frozen_time
                
                # 工序节点特征
                op_feature = [
                    job_id / 100.0,  # 归一化job ID
                    op_idx / 10.0,   # 工序索引
                    start_time / 1000.0,  # 开始时间
                    end_time / 1000.0,    # 结束时间
                    1.0 if is_frozen else 0.0,  # 是否冻结
                    machine_id / self.n_machines,  # 机器ID
                ]
                
                op_nodes.append({
                    'job_id': job_id,
                    'op_idx': op_idx,
                    'machine_id': machine_id,
                    'start_time': start_time,
                    'end_time': end_time,
                    'is_frozen': is_frozen
                })
                op_features.append(op_feature)
        
        # 机器节点特征
        for machine_id in range(self.n_machines):
            schedule = self.gantt.machine_schedules[machine_id]
            
            # 计算机器负载
            total_busy_time = sum(end - start for start, end, _, _ in schedule 
                                 if end > self.current_time)
            next_available = self.current_time
            for start, end, _, _ in schedule:
                if end > self.current_time:
                    next_available = max(next_available, end)
                    break
            
            machine_feature = [
                machine_id / self.n_machines,
                total_busy_time / 1000.0,
                next_available / 1000.0,
                len(schedule) / 100.0,
            ]
            machine_features.append(machine_feature)
        
        # 构建边（简化：同job的工序之间有先后关系）
        edge_index_precedence = []
        for i, node_i in enumerate(op_nodes):
            for j, node_j in enumerate(op_nodes):
                if i != j:
                    # 同job的前后工序
                    if (node_i['job_id'] == node_j['job_id'] and 
                        node_i['op_idx'] == node_j['op_idx'] - 1):
                        edge_index_precedence.append([i, j])
        
        # 转换为tensor
        if op_features:
            op_features_tensor = torch.FloatTensor(op_features)
        else:
            op_features_tensor = torch.zeros((0, 6))
        
        if machine_features:
            machine_features_tensor = torch.FloatTensor(machine_features)
        else:
            machine_features_tensor = torch.zeros((self.n_machines, 4))
        
        if edge_index_precedence:
            edge_index_tensor = torch.LongTensor(edge_index_precedence).t()
        else:
            edge_index_tensor = torch.zeros((2, 0), dtype=torch.long)
        
        return {
            'op_features': op_features_tensor,
            'machine_features': machine_features_tensor,
            'edge_index_precedence': edge_index_tensor,
            'num_op_nodes': len(op_nodes),
            'num_machine_nodes': self.n_machines,
            'op_node_info': op_nodes
        }
    
    def run_simulation(self, max_time: float) -> List[Dict]:
        """
        运行动态仿真
        
        Args:
            max_time: 最大仿真时间
            
        Returns:
            收集的数据列表
        """
        # 生成新工件序列
        new_jobs = self.generator.generate_job_sequence(max_time, self.n_machines)
        
        logger.info(f"Starting simulation with {len(new_jobs)} new jobs")
        
        for job in new_jobs:
            # 推进时间到下一个到达事件
            self.current_time = job.arrival_time
            
            # 更新冻结时间（假设已开工的工序冻结）
            self.frozen_time = self.current_time
            
            # 获取状态快照
            state = self.get_snapshot()
            
            # 使用ITW-ECT启发式安排新工件
            schedule, makespan = self.heuristic.schedule_new_job(
                job, self.gantt, self.current_time
            )
            
            if schedule is None:
                logger.warning(f"Failed to schedule job {job.job_id}")
                continue
            
            # 提取动作标签
            # 简化：记录第一道工序的安排作为动作
            first_op_machine, first_op_start, first_op_proc = schedule[0]
            
            # 找到对应的slot（简化处理）
            action_label = {
                'selected_machine': first_op_machine,
                'selected_start_time': first_op_start,
                'new_job_id': job.job_id,
                'makespan': makespan
            }
            
            # 记录数据
            data_point = {
                'state_snapshot': state,
                'new_job': job,
                'action_label': action_label,
                'arrival_time': job.arrival_time
            }
            self.collected_data.append(data_point)
            
            logger.info(f"Job {job.job_id} scheduled at t={job.arrival_time:.2f}, "
                       f"makespan={makespan:.2f}")
        
        logger.info(f"Simulation complete: {len(self.collected_data)} data points collected")
        return self.collected_data
    
    def save_data(self, filepath: str):
        """保存收集的数据"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'data': self.collected_data,
                'n_machines': self.n_machines,
                'lambda_rate': self.generator.lambda_rate,
                'timestamp': datetime.now().isoformat()
            }, f)
        logger.info(f"Data saved to {filepath}")


def collect_dynamic_data(base_problem_file: str,
                        lambda_rate: float = 0.5,
                        max_time: float = 1000.0,
                        output_file: str = None,
                        seed: int = 42) -> str:
    """
    主函数：收集动态重调度数据
    
    Args:
        base_problem_file: 基础FJSP问题文件
        lambda_rate: 泊松到达率
        max_time: 最大仿真时间
        output_file: 输出文件路径
        seed: 随机种子
        
    Returns:
        输出文件路径
    """
    set_seed(seed)
    
    logger.info("="*70)
    logger.info("Dynamic FJSP Data Collection")
    logger.info("="*70)
    
    # 解析基础问题
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(base_problem_file)
    n_jobs = parm_fj[0]
    n_machines = parm_fj[1]
    
    logger.info(f"Base problem: {n_jobs} jobs, {n_machines} machines")
    logger.info(f"Poisson λ={lambda_rate}, max_time={max_time}")
    
    # 创建组件
    generator = PoissonJobGenerator(
        lambda_rate=lambda_rate,
        seed=seed
    )
    
    heuristic = ITW_ECT_Heuristic()
    
    # 创建环境（简化：不使用初始调度）
    env = DynamicFJSPEnv(
        base_schedule={},
        n_machines=n_machines,
        poisson_generator=generator,
        heuristic=heuristic
    )
    
    # 运行仿真
    data = env.run_simulation(max_time)
    
    # 保存数据
    if output_file is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = os.path.join(
            config.ROOT_DIR, 'IL', 'data', 
            f'dynamic_data_lambda{lambda_rate}_{timestamp}.pkl'
        )
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    env.save_data(output_file)
    
    logger.info(f"\nCollection complete: {len(data)} samples")
    logger.info(f"Output: {output_file}")
    
    return output_file


if __name__ == '__main__':
    # 测试
    test_file = os.path.join(config.ROOT_DIR, 'FJSP', 'Brandimarte', 'mk01.fjs')
    
    if os.path.exists(test_file):
        output = collect_dynamic_data(
            base_problem_file=test_file,
            lambda_rate=0.3,
            max_time=500.0,
            seed=42
        )
        print(f"\nData saved to: {output}")
    else:
        print(f"Test file not found: {test_file}")
