"""
State Feature Extractor

This module provides functionality to extract features from the environment state
for scheduling problems. The features include global scheduling statistics,
machine states, job states, and eligible operation information.
"""
import numpy as np


class StateFeatureExtractor:
    """Extract features from environment state for scheduling decision making.
    
    This class extracts a fixed-dimensional feature vector from the environment
    state dictionary. The features are organized into four categories:
    global features, machine features, job features, and eligible operation features.
    
    Attributes:
        max_jobs (int): Maximum number of jobs expected in the environment.
        max_machines (int): Maximum number of machines expected in the environment.
        feature_dim (int): Dimension of the output feature vector (default: 64).
    """
    
    def __init__(self, max_jobs=50, max_machines=30):
        """Initialize the StateFeatureExtractor.
        
        Args:
            max_jobs (int, optional): Maximum number of jobs. Defaults to 50.
            max_machines (int, optional): Maximum number of machines. Defaults to 30.
        """
        self.max_jobs = max_jobs
        self.max_machines = max_machines
        self.feature_dim = 64
    
    def extract(self, state: dict) -> np.ndarray:
        """Extract features from state dictionary.
        
        Extracts a fixed-dimensional feature vector from the environment state.
        The feature vector is composed of global features, machine features,
        job features, and eligible operation features. If the total number of
        features is less than feature_dim, it is padded with zeros.
        
        Args:
            state (dict): Environment state dictionary containing:
                - scheduled_count (int): Number of scheduled operations.
                - total_operations (int): Total number of operations.
                - current_time (float): Current simulation time.
                - current_makespan (float): Current makespan.
                - eligible_ops (list): List of eligible operations.
                - job_num (int): Number of jobs.
                - machine_num (int): Number of machines.
                - machine_utilization (list): Machine utilization rates.
                - machine_workload (list): Machine workloads.
                - job_remaining_ops (list): Remaining operations per job.
                - job_ready_time (list): Ready times for each job.
                - job_progress (list): Progress of each job.
                - machine_available_time (list): Available times for each machine.
        
        Returns:
            np.ndarray: Feature vector of shape (feature_dim,) with dtype float32.
        """
        features = []
        
        features.extend(self._global_features(state))
        features.extend(self._machine_features(state))
        features.extend(self._job_features(state))
        features.extend(self._eligible_features(state))
        
        while len(features) < self.feature_dim:
            features.append(0.0)
        
        return np.array(features[:self.feature_dim], dtype=np.float32)
    
    def _global_features(self, state) -> list:
        """Extract global scheduling features (enhanced with critical path estimate).
        
        Computes global statistics about the scheduling state including
        progress, makespan information, job and machine counts, critical path
        estimate, and various aggregated statistics.
        
        Args:
            state (dict): Environment state dictionary with the same structure
                as described in extract().
        
        Returns:
            list: List of 16 global feature values (float).
        """
        progress = state['scheduled_count'] / max(state['total_operations'], 1)
        
        # 估算关键路径长度：所有工件中剩余加工时间最长的
        # 使用剩余工序数 * 平均加工时间作为粗略估计
        est_critical_path = 0
        if len(state['job_remaining_ops']) > 0:
            for j_id in range(state['job_num']):
                rem_ops = state['job_remaining_ops'][j_id]
                ready_time = state['job_ready_time'][j_id]
                # 粗略估计：剩余工序数 * 50（假设平均加工时间）
                est_completion = ready_time + rem_ops * 50.0
                est_critical_path = max(est_critical_path, est_completion)
        
        total_est_work = sum(state['job_remaining_ops']) * 50.0 if len(state['job_remaining_ops']) > 0 else 1
        
        return [
            progress,
            state['current_time'] / max(state['current_makespan'], 1),
            state['current_makespan'] / 1000.0,
            len(state['eligible_ops']) / max(state['total_operations'], 1),
            state['job_num'] / self.max_jobs,
            state['machine_num'] / self.max_machines,
            np.mean(state['machine_utilization']),
            np.std(state['machine_utilization']) if len(state['machine_utilization']) > 0 else 0,
            max(state['machine_workload']) / max(sum(state['machine_workload']), 1),
            min(state['machine_workload']) / max(max(state['machine_workload']), 1),
            np.mean(state['job_remaining_ops']) / max(max(state['job_remaining_ops']), 1),
            np.std(state['job_remaining_ops']) if len(state['job_remaining_ops']) > 0 else 0,
            np.mean(state['job_ready_time']) / max(max(state['job_ready_time']), 1),
            np.std(state['job_ready_time']) if len(state['job_ready_time']) > 0 else 0,
            # [14] 预估关键路径长度 / 总预估工作量
            est_critical_path / max(total_est_work, 1),
            # [15] 当前makespan与预估关键路径的比值
            state['current_makespan'] / max(est_critical_path, 1),
        ]
    
    def _machine_features(self, state) -> list:
        """Extract machine state features (enhanced with bottleneck awareness).
        
        Computes statistical features related to machine states including
        available times, workloads, percentiles, top values, and queue waiting
        time variance (bottleneck indicator).
        
        Args:
            state (dict): Environment state dictionary containing:
                - machine_available_time (list): Available times for each machine.
                - machine_workload (list): Workload for each machine.
        
        Returns:
            list: List of 24 machine feature values (float). Returns zeros if
                no machines are available.
        """
        if len(state['machine_available_time']) == 0:
            return [0.0] * 24
        
        avail_times = np.array(state['machine_available_time'])
        workloads = np.array(state['machine_workload'])
        
        max_avail = max(avail_times.max(), 1)
        max_workload = max(workloads.max(), 1)
        
        # 计算利用率列表（用于瓶颈检测）
        utilizations = []
        for i in range(len(avail_times)):
            util = workloads[i] / max(avail_times[i], 1)
            utilizations.append(util)
        utilizations = np.array(utilizations)
        
        features = [
            avail_times.mean() / max_avail,
            avail_times.std() / max_avail,
            avail_times.min() / max_avail,
            avail_times.max() / max_avail,
            workloads.mean() / max_workload,
            workloads.std() / max_workload,
            workloads.min() / max_workload,
            workloads.max() / max_workload,
            np.percentile(avail_times, 25) / max_avail,
            np.percentile(avail_times, 75) / max_avail,
            np.percentile(workloads, 25) / max_workload,
            np.percentile(workloads, 75) / max_workload,
            (avail_times.max() - avail_times.min()) / max_avail,
            (workloads.max() - workloads.min()) / max_workload,
            np.median(avail_times) / max_avail,
            np.median(workloads) / max_workload,
            *list(np.sort(avail_times)[-5:] / max_avail)[:5],
            *list(np.sort(workloads)[-5:] / max_workload)[:5],
        ]
        
        # 替换最后两个特征（原来是top2 avail_times）为瓶颈指标
        # [22] 利用率方差（瓶颈指标：方差越大，瓶颈越明显）
        if len(utilizations) > 0:
            features[22] = utilizations.std()
        else:
            features[22] = 0.0
        
        # [23] 最大利用率（瓶颈指标：最大利用率越高，瓶颈越严重）
        if len(utilizations) > 0:
            features[23] = utilizations.max()
        else:
            features[23] = 0.0
        
        return features
    
    def _job_features(self, state) -> list:
        """Extract job state features.
        
        Computes statistical features related to job states including
        remaining operations, ready times, progress, and completion statistics.
        
        Args:
            state (dict): Environment state dictionary containing:
                - job_remaining_ops (list): Remaining operations per job.
                - job_ready_time (list): Ready times for each job.
                - job_progress (list): Progress of each job.
        
        Returns:
            list: List of 16 job feature values (float). Returns zeros if
                no jobs have remaining operations.
        """
        if len(state['job_remaining_ops']) == 0:
            return [0.0] * 16
        
        remaining = np.array(state['job_remaining_ops'])
        ready_times = np.array(state['job_ready_time'])
        progress = np.array(state['job_progress'])
        
        max_remaining = max(remaining.max(), 1)
        max_ready = max(ready_times.max(), 1)
        max_progress = max(progress.max(), 1)
        
        return [
            remaining.mean() / max_remaining,
            remaining.std() / max_remaining,
            remaining.min() / max_remaining,
            remaining.max() / max_remaining,
            ready_times.mean() / max_ready,
            ready_times.std() / max_ready,
            ready_times.min() / max_ready,
            ready_times.max() / max_ready,
            progress.mean() / max_progress,
            progress.std() / max_progress,
            progress.min() / max_progress,
            progress.max() / max_progress,
            np.percentile(remaining, 25) / max_remaining,
            np.percentile(remaining, 75) / max_remaining,
            (remaining.max() - remaining.min()) / max_remaining,
            len([r for r in remaining if r == 0]) / len(remaining),
        ]
    
    def _eligible_features(self, state) -> list:
        """Extract eligible operation features.
        
        Computes features related to currently eligible operations including
        counts per job and machine, and processing time statistics.
        
        Args:
            state (dict): Environment state dictionary containing:
                - eligible_ops (list): List of eligible operations, where each
                  operation is a tuple (job_id, op_id, machine_id, proc_time).
                - total_operations (int): Total number of operations.
                - job_num (int): Number of jobs.
                - machine_num (int): Number of machines.
        
        Returns:
            list: List of 8 eligible operation feature values (float). Returns
                zeros if no eligible operations exist.
        """
        if len(state['eligible_ops']) == 0:
            return [0.0] * 8
        
        ops = state['eligible_ops']
        
        job_counts = {}
        machine_counts = {}
        proc_times = []
        
        for job_id, _, machine_id, proc_time in ops:
            job_counts[job_id] = job_counts.get(job_id, 0) + 1
            machine_counts[machine_id] = machine_counts.get(machine_id, 0) + 1
            proc_times.append(proc_time)
        
        proc_times = np.array(proc_times)
        max_proc = max(proc_times.max(), 1)
        
        return [
            len(ops) / max(state['total_operations'], 1),
            len(job_counts) / max(state['job_num'], 1),
            len(machine_counts) / max(state['machine_num'], 1),
            proc_times.mean() / max_proc,
            proc_times.std() / max_proc,
            proc_times.min() / max_proc,
            proc_times.max() / max_proc,
            max(job_counts.values()) / max(len(ops), 1),
        ]
