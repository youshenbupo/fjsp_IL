"""
Rescheduling Environment - 插队与右移模拟器

实现紧急插单重调度的核心逻辑：
1. 插入新工序
2. 右移冲突的旧工序
3. 级联传播
4. 奖励计算
"""
import numpy as np
import copy
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from IL.core.environment import FJSPEnv
try:
    from logger_config import get_logger
except ImportError:
    import logging
    get_logger = lambda name: logging.getLogger(name)

logger = get_logger('rescheduling_env')


@dataclass
class InsertionAction:
    """插入动作
    
    表示一个新工序插入到机器调度中的位置和方式。
    
    Attributes:
        new_op_job_id (int): 新工序所属的工件ID。
        new_op_idx (int): 新工序在工件中的索引位置。
        machine_id (int): 目标机器ID，新工序将被插入到该机器上。
        insert_after_old_op (Optional[Tuple[int, int]]): 指定新工序插入在哪个旧工序之后。
            格式为 (job_id, op_idx) 的元组。若为 None，表示插在机器调度的开头。
    """
    new_op_job_id: int
    new_op_idx: int
    machine_id: int
    insert_after_old_op: Optional[Tuple[int, int]]  # (job_id, op_idx) 或 None表示插在开头


@dataclass 
class ReschedulingState:
    """重调度状态
    
    记录重调度过程中的完整状态信息，包括机器调度、工件调度、
    当前makespan、原始makespan以及旧工序的总偏移量。
    
    Attributes:
        machine_schedules (Dict[int, List[Dict]]): 机器调度方案。
            格式为 {machine_id: [{job_id, op_idx, start, end, proc_time, is_new}, ...]}。
        job_schedules (Dict[int, List[Dict]]): 工件调度方案。
            格式为 {job_id: [{machine_id, start, end, proc_time, op_idx, is_new}, ...]}。
        current_makespan (float): 当前调度方案的makespan（最大完成时间）。
        old_makespan (float): 原始调度方案的makespan，用于计算改善程度。
        total_shift (float): 旧工序的总偏移量，用于稳定性评估。
    """
    machine_schedules: Dict[int, List[Dict]]  # {machine_id: [{job_id, op_idx, start, end, proc_time}, ...]}
    job_schedules: Dict[int, List[Dict]]      # {job_id: [{machine_id, start, end, proc_time}, ...]}
    current_makespan: float
    old_makespan: float                       # 原始makespan
    total_shift: float                        # 旧工序总偏移量


class ReschedulingEnv:
    """重调度环境
    
    在已知旧调度的基础上，插入新工件并处理冲突。实现紧急插单重调度的核心逻辑，
    包括新工序插入、冲突旧工序右移、级联传播以及奖励计算。
    
    Attributes:
        n_machines (int): 机器数量。
        old_makespan (float): 原始调度方案的makespan。
        alpha_shift (float): 稳定性惩罚系数，用于控制工序偏移的惩罚强度。
        beta_bound (float): 越界惩罚系数，当makespan超出界限时的惩罚值。
        state (ReschedulingState): 当前重调度状态。
        old_op_times (Dict): 记录原始旧工序的时间信息，用于计算偏移。
    """
    
    def __init__(self, 
                 old_schedule: Dict,
                 n_machines: int,
                 old_makespan: float,
                 alpha_shift: float = 1.0,    # 稳定性惩罚系数
                 beta_bound: float = 1000.0):  # 越界惩罚
        """初始化重调度环境
        
        根据给定的旧调度方案初始化重调度环境，构建初始状态并记录
        原始旧工序的时间信息。
        
        Args:
            old_schedule (Dict): 旧调度方案。
                格式为 {machine_id: [(start, end, job_id, op_idx), ...]}。
            n_machines (int): 机器数量。
            old_makespan (float): 原始makespan。
            alpha_shift (float, optional): 稳定性惩罚系数。默认为 1.0。
            beta_bound (float, optional): 越界惩罚系数。默认为 1000.0。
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
        """初始化状态
        
        根据旧调度方案构建初始的重调度状态，包括机器调度、工件调度
        以及计算当前makespan。
        
        Args:
            old_schedule (Dict): 旧调度方案。
                格式为 {machine_id: [(start, end, job_id, op_idx), ...]}。
        
        Returns:
            ReschedulingState: 初始化后的重调度状态对象。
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
        """记录原始旧工序时间
        
        记录旧调度中所有工序的原始开始时间、结束时间和机器ID，
        用于后续计算工序偏移量。
        
        Args:
            old_schedule (Dict): 旧调度方案。
                格式为 {machine_id: [(start, end, job_id, op_idx), ...]}。
        
        Returns:
            Dict: 旧工序时间记录。
                格式为 {(job_id, op_idx): {'original_start': float, 'original_end': float, 'machine_id': int}, ...}。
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
        """执行插入动作
        
        将新工序插入到指定机器的调度中，处理与旧工序的冲突（右移），
        进行级联传播，并计算奖励值。
        
        Args:
            new_op_job_id (int): 新工序的工件ID。
            new_op_idx (int): 新工序在工件中的索引。
            machine_id (int): 目标机器ID。
            insert_after (Optional[Tuple[int, int]]): 插在哪个旧工序之后。
                格式为 (job_id, op_idx)，None表示插在开头。
            proc_time (float): 新工序的加工时间。
            ready_time (float): 工件的就绪时间（最早可开始时间）。
        
        Returns:
            Tuple[float, bool, Dict]: 包含以下元素的元组：
                - reward (float): 执行插入动作后获得的奖励值。
                - done (bool): 是否完成（每次插入一个工序即完成）。
                - info (Dict): 额外信息，包含：
                    - 'new_makespan' (float): 新的makespan。
                    - 'makespan_bound' (float): makespan界限。
                    - 'shift_amount' (float): 总偏移量。
                    - 'inserted_at' (float): 插入位置的开始时间。
                    - 'violated_bound' (bool): 是否超出界限。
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
        """计算插入开始时间
        
        根据插入位置和工件就绪时间，计算新工序的最早可开始时间。
        
        Args:
            machine_id (int): 目标机器ID。
            insert_after (Optional[Tuple[int, int]]): 插在哪个旧工序之后。
                格式为 (job_id, op_idx)，None表示插在开头。
            ready_time (float): 工件的就绪时间。
        
        Returns:
            float: 新工序的插入开始时间。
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
        """找到插入位置
        
        在机器调度列表中找到新工序应该插入的位置索引。
        
        Args:
            machine_id (int): 目标机器ID。
            insert_after (Optional[Tuple[int, int]]): 插在哪个旧工序之后。
                格式为 (job_id, op_idx)，None表示插在开头。
        
        Returns:
            int: 插入位置的索引（0表示插在开头）。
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
        """右移与新工序冲突的旧工序
        
        当新工序插入后，检查并右移所有与新工序时间重叠的旧工序，
        确保调度方案的可行性。
        
        Args:
            machine_id (int): 目标机器ID。
            insert_pos (int): 新工序在机器调度中的插入位置索引。
            new_op_end (float): 新工序的结束时间。
        
        Returns:
            float: 本次右移操作的总偏移量。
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
        """级联传播
        
        右移同一工件的后继工序。当旧工序被右移时，需要检查该工件的
        其他工序是否需要同步右移，以保持工件内工序的先后顺序约束。
        
        Args:
            machine_id (int): 目标机器ID。
            insert_pos (int): 新工序在机器调度中的插入位置索引。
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
        """级联工件的其他工序
        
        递归地右移指定工件的所有后继工序，确保工件内工序的先后顺序约束。
        
        Args:
            job_id (int): 工件ID。
            after_op_idx (int): 作为前驱的工序索引，需要右移该工序之后的所有工序。
            new_ready_time (float): 新的就绪时间（前驱工序的新结束时间）。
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
        """更新machine_schedules中的工序时间
        
        在级联传播过程中，同步更新machine_schedules中对应工序的时间信息。
        
        Args:
            machine_id (int): 机器ID。
            job_id (int): 工件ID。
            op_idx (int): 工序索引。
            shift (float): 时间偏移量。
        """
        if machine_id not in self.state.machine_schedules:
            return
        
        for op in self.state.machine_schedules[machine_id]:
            if op['job_id'] == job_id and op['op_idx'] == op_idx:
                op['start_time'] += shift
                op['end_time'] += shift
                break
    
    def _update_makespan(self):
        """更新makespan
        
        根据当前所有机器的调度方案，重新计算并更新makespan（最大完成时间）。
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
        """计算奖励
        
        根据makespan改善、稳定性惩罚和越界惩罚计算总奖励值。
        
        奖励公式：R = R_makespan + R_shift + R_bound
        
        - R_makespan: makespan改善奖励（负的makespan增量，越小越好）
        - R_shift: 稳定性惩罚（负的旧工序总偏移量）
        - R_bound: 越界惩罚（当makespan超出界限时的固定惩罚）
        
        Args:
            new_makespan (float): 新的makespan。
            old_makespan (float): 旧的makespan。
            shift_amount (float): 本次插入操作导致的工序偏移量。
        
        Returns:
            float: 计算得到的总奖励值。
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
        """获取当前状态
        
        返回当前重调度状态的深拷贝，避免外部修改影响内部状态。
        
        Returns:
            ReschedulingState: 当前重调度状态的深拷贝。
        """
        return copy.deepcopy(self.state)
    
    def get_machine_schedule(self, machine_id: int) -> List[Dict]:
        """获取机器的调度
        
        获取指定机器的调度方案列表的深拷贝。
        
        Args:
            machine_id (int): 机器ID。
        
        Returns:
            List[Dict]: 指定机器的调度方案列表的深拷贝。
                每个元素为一个字典，包含工序的详细信息：
                - 'job_id' (int): 工件ID
                - 'op_idx' (int): 工序索引
                - 'start_time' (float): 开始时间
                - 'end_time' (float): 结束时间
                - 'proc_time' (float): 加工时间
                - 'is_new' (bool): 是否为新工序
        """
        return copy.deepcopy(self.state.machine_schedules.get(machine_id, []))
