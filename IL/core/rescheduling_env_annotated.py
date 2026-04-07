"""
Rescheduling Environment - 插队与右移模拟器

实现紧急插单重调度的核心逻辑：
1. 插入新工序
2. 右移冲突的旧工序
3. 级联传播
4. 奖励计算

输入输出格式说明：
- 时间单位：统一的时间单位（如分钟）
- ID从0开始
- is_new标记: True=新插入的工序, False=旧工序
"""
import numpy as np
import copy
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from core.environment import FJSPEnv
from logger_config import get_logger

logger = get_logger('rescheduling_env')


@dataclass
class InsertionAction:
    """
    插入动作数据类
    
    描述一个新工序的插入位置和方式
    
    Attributes:
        new_op_job_id (int): 新工序所属的工件ID
            示例: 5
            含义: 第5个工件（从0开始）
            
        new_op_idx (int): 新工序在工件中的索引
            示例: 0
            含义: 该工件的第0道工序（第一个工序）
            
        machine_id (int): 目标机器ID
            示例: 2
            含义: 在第2台机器上加工
            
        insert_after_old_op (Optional[Tuple[int, int]]): 插在哪个旧工序之后
            格式: (job_id, op_idx) 或 None
            示例: (3, 1) 表示插在工件3的工序1之后
            示例: None 表示插在机器最前面
            含义: 确定插入位置，None表示插在开头
            
    完整示例:
        >>> action = InsertionAction(
        ...     new_op_job_id=5,      # 工件5
        ...     new_op_idx=0,         # 第一个工序
        ...     machine_id=2,         # 机器2
        ...     insert_after_old_op=(3, 1)  # 插在工件3工序1之后
        ... )
        >>> # 含义: 将工件5的第一个工序插入到机器2上，位置在工件3工序1之后
    """
    new_op_job_id: int
    new_op_idx: int
    machine_id: int
    insert_after_old_op: Optional[Tuple[int, int]]  # (job_id, op_idx) 或 None表示插在开头


@dataclass 
class ReschedulingState:
    """
    重调度状态数据类
    
    记录当前调度的完整状态
    
    Attributes:
        machine_schedules (Dict[int, List[Dict]]): 机器调度表
            格式: {machine_id: [op_info, ...], ...}
            示例: {
                0: [  # 机器0上的工序列表
                    {'job_id': 0, 'op_idx': 0, 'start_time': 0.0, 'end_time': 5.0, 
                     'proc_time': 5.0, 'is_new': False},
                    {'job_id': 1, 'op_idx': 0, 'start_time': 5.0, 'end_time': 10.0,
                     'proc_time': 5.0, 'is_new': True},
                ],
                1: [...]  # 机器1
            }
            含义: 每台机器上按时间排序的工序列表
            
        job_schedules (Dict[int, List[Dict]]): 工件调度表
            格式: {job_id: [op_info, ...], ...}
            示例: {
                0: [  # 工件0的所有工序
                    {'machine_id': 0, 'start_time': 0.0, 'end_time': 5.0, 
                     'proc_time': 5.0, 'op_idx': 0, 'is_new': False},
                    {'machine_id': 1, 'start_time': 10.0, 'end_time': 15.0,
                     'proc_time': 5.0, 'op_idx': 1, 'is_new': False},
                ],
                1: [...]  # 工件1
            }
            含义: 每个工件的所有工序（按op_idx排序）
            
        current_makespan (float): 当前makespan
            示例: 45.0
            含义: 当前所有工序的最大完工时间
            
        old_makespan (float): 原始makespan（插入新工件前）
            示例: 40.0
            含义: 基准makespan，用于计算改善
            
        total_shift (float): 旧工序总偏移量
            示例: 15.0
            含义: 所有旧工序被右移的总时间（稳定性指标）
            
    完整示例:
        >>> state = ReschedulingState(
        ...     machine_schedules={
        ...         0: [{'job_id': 0, 'op_idx': 0, 'start_time': 0.0, 'end_time': 5.0,
        ...              'proc_time': 5.0, 'is_new': False}]
        ...     },
        ...     job_schedules={
        ...         0: [{'machine_id': 0, 'start_time': 0.0, 'end_time': 5.0,
        ...              'proc_time': 5.0, 'op_idx': 0, 'is_new': False}]
        ...     },
        ...     current_makespan=5.0,
        ...     old_makespan=5.0,
        ...     total_shift=0.0
        ... )
    """
    machine_schedules: Dict[int, List[Dict]]  # {machine_id: [{job_id, op_idx, start, end, proc_time}, ...]}
    job_schedules: Dict[int, List[Dict]]      # {job_id: [{machine_id, start, end, proc_time}, ...]}
    current_makespan: float
    old_makespan: float                       # 原始makespan
    total_shift: float                        # 旧工序总偏移量


class ReschedulingEnv:
    """
    重调度环境
    
    在已知旧调度的基础上，插入新工件并处理冲突
    """
    
    def __init__(self, 
                 old_schedule: Dict,
                 n_machines: int,
                 old_makespan: float,
                 alpha_shift: float = 1.0,    # 稳定性惩罚系数
                 beta_bound: float = 1000.0):  # 越界惩罚
        """
        初始化重调度环境
        
        Args:
            old_schedule (Dict): 旧调度方案
                格式: {machine_id: [(start, end, job_id, op_idx), ...], ...}
                示例: {
                    0: [(0.0, 5.0, 0, 0), (5.0, 10.0, 1, 0)],  # 机器0: 工件0工序0, 工件1工序0
                    1: [(0.0, 8.0, 2, 0), (8.0, 15.0, 0, 1)],   # 机器1: 工件2工序0, 工件0工序1
                }
                含义: 每台机器上按时间排序的旧工序列表
                
            n_machines (int): 机器数量
                示例: 5
                
            old_makespan (float): 原始makespan
                示例: 40.0
                含义: 旧调度的最大完工时间
                
            alpha_shift (float): 稳定性惩罚系数
                示例: 1.0
                含义: 每单位时间偏移的惩罚权重
                默认: 1.0
                
            beta_bound (float): 越界惩罚
                示例: 1000.0
                含义: 当makespan超过界限时的惩罚值
                默认: 1000.0
                
        完整示例:
            >>> old_schedule = {
            ...     0: [(0.0, 5.0, 0, 0), (5.0, 10.0, 1, 0)],
            ...     1: [(0.0, 8.0, 2, 0)]
            ... }
            >>> env = ReschedulingEnv(
            ...     old_schedule=old_schedule,
            ...     n_machines=3,
            ...     old_makespan=10.0,
            ...     alpha_shift=1.0,
            ...     beta_bound=1000.0
            ... )
        """
        self.n_machines = n_machines
        self.old_makespan = old_makespan
        self.alpha_shift = alpha_shift
        self.beta_bound = beta_bound
        
        # 初始化状态
        self.state = self._init_state(old_schedule)
        
        # 记录原始旧工序时间（用于计算偏移）
        self.old_op_times = self._record_old_op_times(old_schedule)
        
        logger.info(f"ReschedulingEnv initialized: {n_machines} machines, "
                   f"old_makespan={old_makespan:.2f}")
    
    def _init_state(self, old_schedule: Dict) -> ReschedulingState:
        """
        初始化状态
        
        Args:
            old_schedule (Dict): 旧调度方案（同__init__）
                示例: {0: [(0.0, 5.0, 0, 0), ...], ...}
                
        Returns:
            state (ReschedulingState): 初始化的状态对象
                包含machine_schedules, job_schedules, current_makespan等
                
        示例:
            >>> state = self._init_state({0: [(0.0, 5.0, 0, 0)]})
            >>> print(state.current_makespan)  # 5.0
        """
        machine_schedules = {}
        job_schedules = {}
        
        for machine_id, schedule in old_schedule.items():
            machine_schedules[machine_id] = []
            for start, end, job_id, op_idx in schedule:
                op_info = {
                    'job_id': job_id,
                    'op_idx': op_idx,
                    'start_time': start,
                    'end_time': end,
                    'proc_time': end - start,
                    'is_new': False
                }
                machine_schedules[machine_id].append(op_info)
                
                # 同时记录到job_schedules
                if job_id not in job_schedules:
                    job_schedules[job_id] = []
                job_schedules[job_id].append({
                    'machine_id': machine_id,
                    'start_time': start,
                    'end_time': end,
                    'proc_time': end - start,
                    'op_idx': op_idx,
                    'is_new': False
                })
        
        # 计算当前makespan
        current_makespan = 0.0
        for schedule in machine_schedules.values():
            if schedule:
                current_makespan = max(current_makespan, 
                                      max(op['end_time'] for op in schedule))
        
        return ReschedulingState(
            machine_schedules=machine_schedules,
            job_schedules=job_schedules,
            current_makespan=current_makespan,
            old_makespan=current_makespan,
            total_shift=0.0
        )
    
    def _record_old_op_times(self, old_schedule: Dict) -> Dict:
        """
        记录原始旧工序时间
        
        Args:
            old_schedule (Dict): 旧调度方案（同__init__）
                示例: {0: [(0.0, 5.0, 0, 0), ...], ...}
                
        Returns:
            old_times (Dict): 原始工序时间记录
                格式: {(job_id, op_idx): {'original_start': float, 'original_end': float, 'machine_id': int}, ...}
                示例: {
                    (0, 0): {'original_start': 0.0, 'original_end': 5.0, 'machine_id': 0},
                    (1, 0): {'original_start': 5.0, 'original_end': 10.0, 'machine_id': 0},
                }
                含义: 记录每个旧工序的原始时间和所在机器，用于计算偏移
                
        示例:
            >>> old_times = self._record_old_op_times({0: [(0.0, 5.0, 0, 0)]})
            >>> print(old_times[(0, 0)])  # {'original_start': 0.0, 'original_end': 5.0, 'machine_id': 0}
        """
        old_times = {}
        for machine_id, schedule in old_schedule.items():
            for start, end, job_id, op_idx in schedule:
                key = (job_id, op_idx)
                old_times[key] = {
                    'original_start': start,
                    'original_end': end,
                    'machine_id': machine_id
                }
        return old_times
    
    def step_insert(self, 
                   new_op_job_id: int,
                   new_op_idx: int,
                   machine_id: int,
                   insert_after: Optional[Tuple[int, int]],
                   proc_time: float,
                   ready_time: float) -> Tuple[float, bool, Dict]:
        """
        执行插入动作
        
        Args:
            new_op_job_id (int): 新工序的工件ID
                示例: 5
                含义: 第5个工件
                
            new_op_idx (int): 新工序在工件中的索引
                示例: 0
                含义: 该工件的第0道工序
                
            machine_id (int): 目标机器ID
                示例: 2
                含义: 在第2台机器上加工
                
            insert_after (Optional[Tuple[int, int]]): 插在哪个旧工序之后
                格式: (job_id, op_idx) 或 None
                示例: (3, 1) 插在工件3工序1之后
                示例: None 插在机器最前面
                含义: 确定插入位置
                
            proc_time (float): 加工时间
                示例: 5.0
                含义: 该工序需要5个时间单位
                
            ready_time (float): 工件就绪时间
                示例: 10.0
                含义: 工件最早可以开始的时间（考虑前序工序）
                
        Returns:
            三元组 (reward, done, info):
            
            reward (float): 奖励值
                示例: -15.5
                含义: 综合makespan改善、稳定性、越界的奖励
                解释: 负值表示惩罚，越大越好
                
            done (bool): 是否完成
                示例: True
                含义: 该步骤是否结束（每次插入一个工序）
                
            info (Dict): 额外信息
                格式: {
                    'new_makespan': float,      # 新的makespan
                    'makespan_bound': float,    # makespan界限
                    'shift_amount': float,      # 本次偏移量
                    'inserted_at': float,       # 插入时间
                    'violated_bound': bool      # 是否越界
                }
                示例: {
                    'new_makespan': 45.0,
                    'makespan_bound': 50.0,
                    'shift_amount': 5.0,
                    'inserted_at': 15.0,
                    'violated_bound': False
                }
                
        完整示例:
            >>> env = ReschedulingEnv(old_schedule, n_machines=3, old_makespan=40.0)
            >>> reward, done, info = env.step_insert(
            ...     new_op_job_id=5,
            ...     new_op_idx=0,
            ...     machine_id=2,
            ...     insert_after=(3, 1),
            ...     proc_time=5.0,
            ...     ready_time=10.0
            ... )
            >>> print(f"Reward: {reward}, Done: {done}")
            >>> print(f"New makespan: {info['new_makespan']}")
        """
        # 1. 计算插入位置
        insert_start_time = self._compute_insert_start_time(
            machine_id, insert_after, ready_time
        )
        
        # 2. 插入新工序
        new_op = {
            'job_id': new_op_job_id,
            'op_idx': new_op_idx,
            'start_time': insert_start_time,
            'end_time': insert_start_time + proc_time,
            'proc_time': proc_time,
            'is_new': True
        }
        
        # 添加到机器调度
        if machine_id not in self.state.machine_schedules:
            self.state.machine_schedules[machine_id] = []
        
        # 找到插入位置
        insert_pos = self._find_insert_position(machine_id, insert_after)
        self.state.machine_schedules[machine_id].insert(insert_pos, new_op)
        
        # 添加到工件调度
        if new_op_job_id not in self.state.job_schedules:
            self.state.job_schedules[new_op_job_id] = []
        self.state.job_schedules[new_op_job_id].append({
            'machine_id': machine_id,
            'start_time': insert_start_time,
            'end_time': insert_start_time + proc_time,
            'proc_time': proc_time,
            'op_idx': new_op_idx,
            'is_new': True
        })
        
        # 3. 右移冲突的旧工序
        shift_amount = self._right_shift_conflicting_ops(
            machine_id, insert_pos, new_op['end_time']
        )
        
        # 4. 级联传播
        self._cascade_propagate(machine_id, insert_pos)
        
        # 5. 更新makespan
        old_current_makespan = self.state.current_makespan
        self._update_makespan()
        new_makespan = self.state.current_makespan
        
        # 6. 计算奖励
        reward = self._compute_reward(new_makespan, old_current_makespan, shift_amount)
        
        # 7. 检查约束
        max_new_proc_time = proc_time  # 简化：假设只有一个新工件
        makespan_bound = self.old_makespan + max_new_proc_time
        
        info = {
            'new_makespan': new_makespan,
            'makespan_bound': makespan_bound,
            'shift_amount': shift_amount,
            'inserted_at': insert_start_time,
            'violated_bound': new_makespan > makespan_bound
        }
        
        done = True  # 每次插入一个工序
        
        return reward, done, info
    
    def _compute_insert_start_time(self, 
                                   machine_id: int, 
                                   insert_after: Optional[Tuple[int, int]],
                                   ready_time: float) -> float:
        """
        计算插入开始时间
        
        Args:
            machine_id (int): 机器ID
                示例: 2
                
            insert_after (Optional[Tuple[int, int]]): 插在哪个工序之后
                示例: (3, 1) 或 None
                
            ready_time (float): 工件就绪时间
                示例: 10.0
                
        Returns:
            start_time (float): 计算得到的开始时间
                示例: 15.0
                含义: max(就绪时间, 前序工序结束时间)
                
        示例:
            >>> start = self._compute_insert_start_time(2, (3, 1), 10.0)
            >>> # 如果工件3工序1在机器2上15.0结束，则返回15.0
            >>> # 如果工件3工序1在机器2上8.0结束，则返回10.0（就绪时间）
        """
        if insert_after is None:
            # 插在开头
            return ready_time
        
        # 找到前一个工序的结束时间
        after_job_id, after_op_idx = insert_after
        schedule = self.state.machine_schedules.get(machine_id, [])
        
        for op in schedule:
            if op['job_id'] == after_job_id and op['op_idx'] == after_op_idx:
                return max(ready_time, op['end_time'])
        
        # 如果没找到，插在开头
        return ready_time
    
    def _find_insert_position(self, 
                             machine_id: int, 
                             insert_after: Optional[Tuple[int, int]]) -> int:
        """
        找到插入位置（在machine_schedules列表中的索引）
        
        Args:
            machine_id (int): 机器ID
                示例: 2
                
            insert_after (Optional[Tuple[int, int]]): 插在哪个工序之后
                示例: (3, 1) 或 None
                
        Returns:
            position (int): 插入位置索引
                示例: 3
                含义: 在machine_schedules[machine_id]列表中的位置
                
        示例:
            >>> # machine_schedules[2] = [op0, op1, op2, op3]
            >>> # insert_after=(op1的job_id, op1的op_idx)
            >>> pos = self._find_insert_position(2, (1, 0))
            >>> print(pos)  # 2（插在op1之后，即op2的位置）
        """
        if insert_after is None:
            return 0
        
        after_job_id, after_op_idx = insert_after
        schedule = self.state.machine_schedules.get(machine_id, [])
        
        for i, op in enumerate(schedule):
            if op['job_id'] == after_job_id and op['op_idx'] == after_op_idx:
                return i + 1
        
        return len(schedule)
    
    def _right_shift_conflicting_ops(self,
                                    machine_id: int,
                                    insert_pos: int,
                                    new_op_end: float) -> float:
        """
        右移与新工序冲突的旧工序
        
        Args:
            machine_id (int): 机器ID
                示例: 2
                
            insert_pos (int): 新工序插入位置
                示例: 3
                
            new_op_end (float): 新工序结束时间
                示例: 20.0
                
        Returns:
            total_shift (float): 总偏移量
                示例: 15.0
                含义: 本次插入导致的所有旧工序右移时间总和
                
        示例:
            >>> # 机器2: [op0(0-5), op1(5-10), op2(10-15), op3(15-20)]
            >>> # 新工序插在位置2，结束时间12.0
            >>> shift = self._right_shift_conflicting_ops(2, 2, 12.0)
            >>> # op2从10-15移到12-17（右移2）
            >>> # op3从15-20移到17-22（右移2）
            >>> print(shift)  # 4.0
        """
        schedule = self.state.machine_schedules[machine_id]
        total_shift = 0.0
        
        # 检查插入位置之后的所有工序
        for i in range(insert_pos + 1, len(schedule)):
            op = schedule[i]
            
            # 如果与新工序重叠
            if op['start_time'] < new_op_end:
                # 计算需要右移的量
                shift = new_op_end - op['start_time']
                
                # 右移
                op['start_time'] += shift
                op['end_time'] += shift
                
                total_shift += shift
                
                # 更新new_op_end以检查级联冲突
                new_op_end = op['end_time']
                
                # 如果是旧工序，记录偏移
                if not op.get('is_new', False):
                    key = (op['job_id'], op['op_idx'])
                    if key in self.old_op_times:
                        self.state.total_shift += shift
        
        return total_shift
    
    def _cascade_propagate(self, machine_id: int, insert_pos: int):
        """
        级联传播：右移同一工件的后继工序
        
        当旧工序被右移时，需要检查该工件的其他工序是否需要同步右移
        
        Args:
            machine_id (int): 机器ID
                示例: 2
                
            insert_pos (int): 插入位置
                示例: 3
                
        示例:
            >>> # 工件0: 工序0在机器2(10-15)，工序1在机器3(15-20)
            >>> # 插入导致工序0右移到12-17
            >>> # 级联传播会将工序1右移到17-22
            >>> self._cascade_propagate(2, 3)
        """
        schedule = self.state.machine_schedules[machine_id]
        
        # 对于每个被右移的旧工序
        for i in range(insert_pos + 1, len(schedule)):
            op = schedule[i]
            if not op.get('is_new', False):
                job_id = op['job_id']
                op_idx = op['op_idx']
                new_end_time = op['end_time']
                
                # 找到该工件的其他工序并检查是否需要右移
                self._cascade_job_ops(job_id, op_idx, new_end_time)
    
    def _cascade_job_ops(self, job_id: int, after_op_idx: int, new_ready_time: float):
        """
        级联工件的其他工序
        
        Args:
            job_id (int): 工件ID
                示例: 0
                
            after_op_idx (int): 前序工序索引
                示例: 0
                
            new_ready_time (float): 新的就绪时间
                示例: 17.0
                
        示例:
            >>> # 工件0: 工序0(10-15), 工序1(15-20), 工序2(20-25)
            >>> # 工序0右移到12-17
            >>> self._cascade_job_ops(0, 0, 17.0)
            >>> # 工序1从15-20移到17-22
            >>> # 工序2从20-25移到22-27
        """
        if job_id not in self.state.job_schedules:
            return
        
        job_ops = self.state.job_schedules[job_id]
        
        # 找到后继工序
        for op in job_ops:
            if op['op_idx'] > after_op_idx:
                # 如果后继工序的开始时间早于新的就绪时间
                if op['start_time'] < new_ready_time:
                    shift = new_ready_time - op['start_time']
                    
                    # 右移
                    op['start_time'] += shift
                    op['end_time'] += shift
                    
                    # 同步更新machine_schedules
                    self._update_machine_schedule(op['machine_id'], job_id, op['op_idx'], shift)
                    
                    # 如果不是新工序，记录偏移
                    if not op.get('is_new', False):
                        self.state.total_shift += shift
                    
                    # 继续级联
                    self._cascade_job_ops(job_id, op['op_idx'], op['end_time'])
    
    def _update_machine_schedule(self, machine_id: int, job_id: int, op_idx: int, shift: float):
        """
        更新machine_schedules中的工序时间
        
        Args:
            machine_id (int): 机器ID
                示例: 3
                
            job_id (int): 工件ID
                示例: 0
                
            op_idx (int): 工序索引
                示例: 1
                
            shift (float): 偏移量
                示例: 2.0
                
        示例:
            >>> # 将工件0工序1在机器3上的时间右移2个单位
            >>> self._update_machine_schedule(3, 0, 1, 2.0)
        """
        if machine_id not in self.state.machine_schedules:
            return
        
        for op in self.state.machine_schedules[machine_id]:
            if op['job_id'] == job_id and op['op_idx'] == op_idx:
                op['start_time'] += shift
                op['end_time'] += shift
                break
    
    def _update_makespan(self):
        """
        更新makespan
        
        计算当前所有工序的最大结束时间
        
        示例:
            >>> # machine_schedules: {0: [end=20, end=30], 1: [end=25]}
            >>> self._update_makespan()
            >>> print(self.state.current_makespan)  # 30.0
        """
        max_end = 0.0
        for schedule in self.state.machine_schedules.values():
            for op in schedule:
                max_end = max(max_end, op['end_time'])
        self.state.current_makespan = max_end
    
    def _compute_reward(self, 
                       new_makespan: float, 
                       old_makespan: float,
                       shift_amount: float) -> float:
        """
        计算奖励
        
        R = R_makespan + R_shift + R_bound
        
        R_makespan: makespan改善奖励
        R_shift: 稳定性惩罚
        R_bound: 越界惩罚
        
        Args:
            new_makespan (float): 新的makespan
                示例: 45.0
                
            old_makespan (float): 旧的makespan
                示例: 40.0
                
            shift_amount (float): 本次偏移量
                示例: 5.0
                
        Returns:
            reward (float): 总奖励
                示例: -20.0
                含义: 综合各项的奖励值，越大越好
                计算: -(45-40) - 1.0*5 - 0 = -5 - 5 = -10
                
        示例:
            >>> reward = self._compute_reward(45.0, 40.0, 5.0)
            >>> # r_makespan = -(45-40) = -5
            >>> # r_shift = -1.0 * 5 = -5
            >>> # r_bound = 0（未越界）
            >>> print(reward)  # -10.0
        """
        # 1. Makespan奖励（负的makespan，越小越好）
        r_makespan = -(new_makespan - self.old_makespan)
        
        # 2. 稳定性惩罚
        r_shift = -self.alpha_shift * self.state.total_shift
        
        # 3. 越界惩罚
        max_new_proc_time = 50.0  # 简化假设
        makespan_bound = self.old_makespan + max_new_proc_time
        
        if new_makespan > makespan_bound:
            r_bound = -self.beta_bound
        else:
            r_bound = 0.0
        
        total_reward = r_makespan + r_shift + r_bound
        
        return total_reward
    
    def get_state(self) -> ReschedulingState:
        """
        获取当前状态
        
        Returns:
            state (ReschedulingState): 当前状态的深拷贝
                包含machine_schedules, job_schedules, current_makespan等
                
        示例:
            >>> current_state = env.get_state()
            >>> print(current_state.current_makespan)
        """
        return copy.deepcopy(self.state)
    
    def get_machine_schedule(self, machine_id: int) -> List[Dict]:
        """
        获取机器的调度
        
        Args:
            machine_id (int): 机器ID
                示例: 2
                
        Returns:
            schedule (List[Dict]): 机器上的工序列表
                示例: [
                    {'job_id': 0, 'op_idx': 0, 'start_time': 0.0, 'end_time': 5.0, ...},
                    {'job_id': 1, 'op_idx': 0, 'start_time': 5.0, 'end_time': 10.0, ...},
                ]
                
        示例:
            >>> schedule = env.get_machine_schedule(2)
            >>> for op in schedule:
            ...     print(f"工件{op['job_id']}工序{op['op_idx']}: {op['start_time']}-{op['end_time']}")
        """
        return copy.deepcopy(self.state.machine_schedules.get(machine_id, []))
