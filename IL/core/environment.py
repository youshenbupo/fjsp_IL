"""
FJSP Environment for Imitation Learning
"""
import numpy as np
import copy
from typing import Dict, List, Tuple, Optional


class FJSPEnv:
    """FJSP (Flexible Job Shop Scheduling Problem) Environment for Imitation Learning.
    
    This environment simulates a flexible job shop scheduling problem where jobs
    have multiple operations that can be processed on different machines with
    varying processing times.
    """
    
    def __init__(self, parm_mk, parm_fj, batch_sizes=None, priority=None):
        """Initialize the FJSP environment.
        
        Args:
            parm_mk: Tuple containing machine-related parameters (Tmachine, Tmachinetime, 
                     machines, work, start, lenth).
                - Tmachine (np.ndarray): Machine assignment matrix, shape (job_num, max_ops).
                - Tmachinetime (np.ndarray): Processing time matrix, shape (job_num, max_ops).
                - machines (List[int]): Number of operations for each job.
                - work (List): Work-related data.
                - start (List[List[int]]): Start indices for each job's operations.
                - lenth (List[List[int]]): Number of eligible machines for each operation.
            parm_fj: Tuple containing job and machine counts (job_num, machine_num).
                - job_num (int): Total number of jobs.
                - machine_num (int): Total number of machines.
            batch_sizes (Optional[List[int]]): Batch size for each job. Defaults to 1 for all jobs.
            priority (Optional[List[int]]): Priority for each job. Defaults to 0 for all jobs.
        """
        self.Tmachine = parm_mk[0]
        self.Tmachinetime = parm_mk[1]
        self.machines = parm_mk[2]
        self.work = parm_mk[3]
        self.start = parm_mk[4]
        self.lenth = parm_mk[5]
        
        self.job_num = parm_fj[0]
        self.machine_num = parm_fj[1]
        
        self.batch_sizes = batch_sizes if batch_sizes else [1] * self.job_num
        self.priority = priority if priority else [0] * self.job_num
        
        self.total_operations = sum(self.machines)
        self.rember = [sum(self.machines[:i]) for i in range(len(self.machines))]
        
        self.reset()
    
    def reset(self):
        """Reset the environment to initial state.
        
        Resets all scheduling-related variables including time trackers,
        machine states, job progress, and scheduled operations.
        
        Returns:
            Dict: The initial state of the environment containing:
                - current_time (float): Current simulation time.
                - current_makespan (float): Current makespan (max completion time).
                - scheduled_count (int): Number of scheduled operations.
                - total_operations (int): Total number of operations to schedule.
                - eligible_ops (List[Tuple]): List of eligible operations.
                - machine_available_time (List[float]): Available time for each machine.
                - machine_workload (List[float]): Workload for each machine.
                - machine_utilization (List[float]): Utilization rate for each machine.
                - job_progress (List[int]): Current operation index for each job.
                - job_remaining_ops (List[int]): Remaining operations for each job.
                - job_ready_time (List[float]): Ready time for each job.
                - job_num (int): Total number of jobs.
                - machine_num (int): Total number of machines.
        """
        self.current_time = 0.0
        self.current_makespan = 0.0
        
        self.machine_available_time = [0.0] * self.machine_num
        self.machine_workload = [0.0] * self.machine_num
        self.machine_utilization = [0.0] * self.machine_num
        
        self.job_progress = [0] * self.job_num
        self.job_remaining_ops = self.machines.copy()
        self.job_ready_time = [0.0] * self.job_num
        self.job_completion_times = [0.0] * self.job_num
        
        self.scheduled_count = 0
        self.eligible_ops = []
        
        self.job_sequence = []
        self.machine_selection = []
        self.processing_times = []
        
        self._update_eligible_operations()
        return self.get_state()
    
    def _update_eligible_operations(self):
        """Update the list of eligible operations.
        
        An operation is eligible if:
        1. The job has not completed all its operations.
        2. The job is ready (current time >= job ready time).
        3. The operation is the next unprocessed operation in the job.
        
        Eligible operations are stored in self.eligible_ops as tuples of
        (job_id, op_idx, machine_id, proc_time).
        """
        self.eligible_ops = []
        
        for job_id in range(self.job_num):
            op_idx = self.job_progress[job_id]
            
            if op_idx < self.machines[job_id]:
                if self.job_ready_time[job_id] <= self.current_time:
                    highs = self.start[job_id][op_idx]
                    lows = highs - self.lenth[job_id][op_idx]
                    
                    for k in range(lows, highs):
                        machine_id = int(self.Tmachine[job_id, k]) - 1
                        proc_time = self.Tmachinetime[job_id, k] * self.batch_sizes[job_id]
                        self.eligible_ops.append((job_id, op_idx, machine_id, proc_time))
    
    def get_state(self) -> Dict:
        """Get the current state of the environment.
        
        Returns:
            Dict: The current state containing:
                - current_time (float): Current simulation time.
                - current_makespan (float): Current makespan (max completion time).
                - scheduled_count (int): Number of scheduled operations.
                - total_operations (int): Total number of operations to schedule.
                - eligible_ops (List[Tuple]): List of eligible operations (job_id, op_idx, machine_id, proc_time).
                - machine_available_time (List[float]): Available time for each machine, shape (machine_num,).
                - machine_workload (List[float]): Workload for each machine, shape (machine_num,).
                - machine_utilization (List[float]): Utilization rate for each machine, shape (machine_num,).
                - job_progress (List[int]): Current operation index for each job, shape (job_num,).
                - job_remaining_ops (List[int]): Remaining operations for each job, shape (job_num,).
                - job_ready_time (List[float]): Ready time for each job, shape (job_num,).
                - job_num (int): Total number of jobs.
                - machine_num (int): Total number of machines.
        """
        return {
            'current_time': self.current_time,
            'current_makespan': self.current_makespan,
            'scheduled_count': self.scheduled_count,
            'total_operations': self.total_operations,
            'eligible_ops': self.eligible_ops.copy(),
            'machine_available_time': self.machine_available_time.copy(),
            'machine_workload': self.machine_workload.copy(),
            'machine_utilization': self.machine_utilization.copy(),
            'job_progress': self.job_progress.copy(),
            'job_remaining_ops': self.job_remaining_ops.copy(),
            'job_ready_time': self.job_ready_time.copy(),
            'job_num': self.job_num,
            'machine_num': self.machine_num
        }
    
    def step(self, action: Tuple[int, int, int]) -> Tuple[Dict, float, bool, dict]:
        """Execute a scheduling action.
        
        Schedules the specified operation on the specified machine and updates
        the environment state accordingly.
        
        Args:
            action (Tuple[int, int, int]): A tuple containing:
                - job_id (int): The ID of the job to schedule.
                - op_idx (int): The operation index within the job.
                - machine_id (int): The ID of the machine to process the operation.
        
        Returns:
            Tuple[Dict, float, bool, dict]: A tuple containing:
                - state (Dict): The new state of the environment.
                - reward (float): The reward for this action (negative processing time / 1000).
                - done (bool): Whether all operations have been scheduled.
                - info (dict): Additional information containing:
                    - makespan (float): Current makespan.
                    - scheduled (int): Number of scheduled operations.
        """
        job_id, op_idx, machine_id = action
        
        proc_time = 0
        highs = self.start[job_id][op_idx]
        lows = highs - self.lenth[job_id][op_idx]
        for k in range(lows, highs):
            if int(self.Tmachine[job_id, k]) - 1 == machine_id:
                proc_time = self.Tmachinetime[job_id, k] * self.batch_sizes[job_id]
                break
        
        job_ready = self.job_ready_time[job_id]
        machine_ready = self.machine_available_time[machine_id]
        start_time = max(job_ready, machine_ready)
        finish_time = start_time + proc_time
        
        self.machine_available_time[machine_id] = finish_time
        self.machine_workload[machine_id] += proc_time
        self.job_progress[job_id] += 1
        self.job_remaining_ops[job_id] -= 1
        self.job_ready_time[job_id] = finish_time
        self.job_completion_times[job_id] = finish_time
        
        self.job_sequence.append(job_id)
        self.machine_selection.append(machine_id + 1)
        self.processing_times.append(proc_time)
        
        self.scheduled_count += 1
        self.current_makespan = max(self.current_makespan, finish_time)
        
        self._update_eligible_operations()
        
        if len(self.eligible_ops) == 0 and self.scheduled_count < self.total_operations:
            next_ready = min([t for t in self.job_ready_time if t > self.current_time])
            self.current_time = next_ready
            self._update_eligible_operations()
        
        reward = -proc_time / 1000.0
        done = self.scheduled_count >= self.total_operations
        
        info = {
            'makespan': self.current_makespan,
            'scheduled': self.scheduled_count
        }
        
        return self.get_state(), reward, done, info
    
    def get_valid_actions(self) -> List[Tuple[int, int, int]]:
        """Get the list of valid actions from current eligible operations.
        
        Returns:
            List[Tuple[int, int, int]]: A list of valid actions, where each action is a tuple of:
                - job_id (int): The ID of the job.
                - op_idx (int): The operation index within the job.
                - machine_id (int): The ID of the machine.
        """
        return [(job_id, op_idx, machine_id) for job_id, op_idx, machine_id, _ in self.eligible_ops]
    
    def clone(self):
        """Create a deep copy of the environment.
        
        Returns:
            FJSPEnv: A deep copy of the current environment instance with all
                     state variables duplicated.
        """
        return copy.deepcopy(self)
