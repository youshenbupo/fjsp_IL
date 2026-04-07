"""
夜间压力测试 - 5组极端场景
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from typing import List, Tuple, Dict
import copy

from data.dynamic_collect_v2 import (
    PoissonJobGenerator, GanttChart, ITW_ECT_Heuristic, 
    DynamicFJSPEnv, NewJob
)
from core.rescheduling_env import ReschedulingEnv
from logger_config import get_logger

logger = get_logger('nightly_stress_test')


class ReschedulingValidator:
    """重调度验证器 - 检查所有约束"""
    
    def __init__(self, old_makespan: float, old_op_sequences: Dict):
        self.old_makespan = old_makespan
        self.old_op_sequences = old_op_sequences
        self.errors = []
    
    def validate_all(self, gantt, new_job, context: str = "") -> bool:
        """验证所有约束"""
        self.errors = []
        
        # 1. 无物理碰撞
        if not self._validate_no_collision(gantt):
            self.errors.append(f"[{context}] 物理碰撞检测失败")
        
        # 2. 工艺约束
        if not self._validate_process_constraint(gantt):
            self.errors.append(f"[{context}] 工艺约束违反")
        
        # 3. 稳定性
        if not self._validate_stability(gantt):
            self.errors.append(f"[{context}] 稳定性违反")
        
        # 4. Makespan界限
        if not self._validate_makespan_bound(gantt, new_job):
            self.errors.append(f"[{context}] Makespan界限违反")
        
        return len(self.errors) == 0
    
    def _validate_no_collision(self, gantt) -> bool:
        """Assert 1: 同一机器无时间重叠"""
        for machine_id in range(gantt.n_machines):
            schedule = gantt.get_machine_schedule(machine_id)
            sorted_ops = sorted(schedule, key=lambda x: x['start_time'])
            
            for i in range(len(sorted_ops) - 1):
                op1, op2 = sorted_ops[i], sorted_ops[i + 1]
                if op1['end_time'] > op2['start_time']:
                    return False
        return True
    
    def _validate_process_constraint(self, gantt) -> bool:
        """Assert 2: 工序先后顺序"""
        for job_id, job_ops in gantt.job_schedules.items():
            sorted_ops = sorted(job_ops, key=lambda x: x['op_idx'])
            for i in range(len(sorted_ops) - 1):
                op1, op2 = sorted_ops[i], sorted_ops[i + 1]
                if op2['start_time'] < op1['end_time']:
                    return False
        return True
    
    def _validate_stability(self, gantt) -> bool:
        """Assert 3: 旧工序相对顺序不变"""
        for machine_id in range(gantt.n_machines):
            schedule = gantt.get_machine_schedule(machine_id)
            current_old_ops = [(op['job_id'], op['op_idx']) 
                              for op in schedule if not op.get('is_new', False)]
            
            original_sequence = self.old_op_sequences.get(machine_id, [])
            
            # 检查相对顺序
            for i, op1 in enumerate(current_old_ops):
                for j, op2 in enumerate(current_old_ops):
                    if i < j:
                        try:
                            idx1 = original_sequence.index(op1)
                            idx2 = original_sequence.index(op2)
                            if idx1 > idx2:
                                return False
                        except ValueError:
                            continue
        return True
    
    def _validate_makespan_bound(self, gantt, new_job) -> bool:
        """Assert 4: Makespan界限"""
        current_makespan = max(
            op['end_time'] 
            for machine in gantt.machine_schedules 
            for op in machine
        )
        makespan_bound = self.old_makespan + new_job.total_proc_time
        return current_makespan <= makespan_bound + 1e-6


class StressTestSuite:
    """压力测试套件"""
    
    def __init__(self):
        self.results = []
    
    def run_all_tests(self):
        """运行所有压力测试"""
        logger.info("=" * 60)
        logger.info("开始夜间压力测试")
        logger.info("=" * 60)
        
        # 测试1: 超密集到达
        self.test_1_ultra_dense_arrival()
        
        # 测试2: 极长工序工件
        self.test_2_extremely_long_job()
        
        # 测试3: 机器瓶颈
        self.test_3_machine_bottleneck()
        
        # 测试4: 连续紧急插单
        self.test_4_continuous_emergency()
        
        # 测试5: 极端时间分布
        self.test_5_extreme_time_distribution()
        
        # 汇总结果
        self.summarize_results()
    
    def _create_base_schedule(self, n_machines: int, n_jobs: int) -> Tuple[Dict, float]:
        """创建基础调度"""
        base_schedule = {}
        current_time = 0.0
        
        for m in range(n_machines):
            base_schedule[m] = []
            for j in range(n_jobs):
                start = j * 10.0 + m * 5.0
                end = start + 5.0
                base_schedule[m].append((start, end, j, 0))
            current_time = max(current_time, max(end for _, end, _, _ in base_schedule[m]))
        
        return base_schedule, current_time
    
    def test_1_ultra_dense_arrival(self):
        """测试1: 超密集到达 (λ=5.0)"""
        logger.info("\n[测试1] 超密集到达 λ=5.0")
        
        n_machines = 5
        base_schedule, old_makespan = self._create_base_schedule(n_machines, 10)
        
        # 极端泊松到达率
        generator = PoissonJobGenerator(
            lambda_rate=5.0,  # 极高到达率
            min_ops=2,
            max_ops=3,
            min_machines=2,
            max_machines=4,
            seed=42
        )
        
        # 在50时间单位内生成
        jobs = generator.generate_job_sequence(max_time=50.0, n_machines=n_machines)
        
        logger.info(f"  生成了 {len(jobs)} 个新工件（期望约250个）")
        
        # 验证
        if len(jobs) > 200:
            logger.info("  ✅ 极端密度测试通过")
            self.results.append(("测试1: 超密集到达", "PASS", f"生成{len(jobs)}个工件"))
        else:
            logger.warning("  ⚠️ 生成工件数不足预期")
            self.results.append(("测试1: 超密集到达", "WARNING", f"仅生成{len(jobs)}个工件"))
    
    def test_2_extremely_long_job(self):
        """测试2: 极长工序工件 (20道工序)"""
        logger.info("\n[测试2] 极长工序工件")
        
        n_machines = 5
        base_schedule, old_makespan = self._create_base_schedule(n_machines, 5)
        
        # 创建一个超长的工件
        long_job = NewJob(
            job_id=100,
            arrival_time=10.0,
            n_operations=20,  # 极多工序
            processing_times=[[(i % n_machines, 10.0)] for i in range(20)],
            priority=1.0,
            total_proc_time=200.0
        )
        
        # 使用ITW-ECT调度
        gantt = GanttChart(n_machines)
        for m_id, schedule in base_schedule.items():
            for start, end, job_id, op_idx in schedule:
                gantt.add_operation(m_id, start, end - start, job_id, op_idx, is_new=False)
        
        heuristic = ITW_ECT_Heuristic(old_makespan=old_makespan)
        result = heuristic.schedule_new_job(long_job, gantt, current_time=10.0)
        
        if result[0] is not None:
            schedule, makespan, machine, insert_after = result
            logger.info(f"  调度成功: {len(schedule)} 道工序, makespan={makespan:.1f}")
            
            # 验证makespan界限
            bound = old_makespan + long_job.total_proc_time
            if makespan <= bound:
                logger.info(f"  ✅ Makespan界限满足: {makespan:.1f} <= {bound:.1f}")
                self.results.append(("测试2: 极长工序", "PASS", f"makespan={makespan:.1f}"))
            else:
                logger.error(f"  ❌ Makespan界限违反: {makespan:.1f} > {bound:.1f}")
                self.results.append(("测试2: 极长工序", "FAIL", f"界限违反"))
        else:
            logger.error("  ❌ 调度失败")
            self.results.append(("测试2: 极长工序", "FAIL", "调度失败"))
    
    def test_3_machine_bottleneck(self):
        """测试3: 机器瓶颈 (只有2台机器)"""
        logger.info("\n[测试3] 机器瓶颈环境")
        
        n_machines = 2  # 极少机器
        base_schedule, old_makespan = self._create_base_schedule(n_machines, 5)
        
        generator = PoissonJobGenerator(
            lambda_rate=1.0,
            min_ops=2,
            max_ops=4,
            min_machines=1,  # 每道工序只有1-2台机器可选
            max_machines=2,
            seed=42
        )
        
        jobs = generator.generate_job_sequence(max_time=30.0, n_machines=n_machines)
        logger.info(f"  在{n_machines}台机器上生成{len(jobs)}个工件")
        
        # 验证所有工序都有可行的机器选择
        all_valid = True
        for job in jobs:
            for op_proc_times in job.processing_times:
                if len(op_proc_times) == 0:
                    all_valid = False
                    break
        
        if all_valid:
            logger.info("  ✅ 所有工序都有可行机器")
            self.results.append(("测试3: 机器瓶颈", "PASS", f"{len(jobs)}个工件"))
        else:
            logger.error("  ❌ 存在无机器可选的工序")
            self.results.append(("测试3: 机器瓶颈", "FAIL", "机器选择无效"))
    
    def test_4_continuous_emergency(self):
        """测试4: 连续紧急插单"""
        logger.info("\n[测试4] 连续紧急插单")
        
        n_machines = 4
        base_schedule, old_makespan = self._create_base_schedule(n_machines, 3)
        
        # 创建环境
        gantt = GanttChart(n_machines)
        for m_id, schedule in base_schedule.items():
            for start, end, job_id, op_idx in schedule:
                gantt.add_operation(m_id, start, end - start, job_id, op_idx, is_new=False)
        
        # 记录原始顺序
        old_op_sequences = {}
        for m_id in range(n_machines):
            schedule = gantt.get_machine_schedule(m_id)
            old_op_sequences[m_id] = [(op['job_id'], op['op_idx']) 
                                      for op in schedule if not op.get('is_new')]
        
        validator = ReschedulingValidator(old_makespan, old_op_sequences)
        
        # 连续插入5个紧急工件
        all_passed = True
        for i in range(5):
            job = NewJob(
                job_id=10 + i,
                arrival_time=5.0 + i * 3.0,
                n_operations=2,
                processing_times=[[(0, 5.0), (1, 5.0)], [(2, 5.0), (3, 5.0)]],
                priority=2.0,
                total_proc_time=10.0
            )
            
            heuristic = ITW_ECT_Heuristic(old_makespan=old_makespan)
            result = heuristic.schedule_new_job(job, gantt, current_time=job.arrival_time)
            
            if result[0] is not None:
                schedule, makespan, machine, insert_after = result
                # 实际执行插入
                for op_idx, (machine_id, start_time, proc_time) in enumerate(schedule):
                    gantt.add_operation(machine_id, start_time, proc_time, 
                                       job.job_id, op_idx, is_new=True)
                
                # 验证
                if not validator.validate_all(gantt, job, f"Job{job.job_id}"):
                    logger.error(f"  ❌ Job {job.job_id} 验证失败: {validator.errors}")
                    all_passed = False
                else:
                    logger.info(f"  ✅ Job {job.job_id} 插入成功")
            else:
                logger.error(f"  ❌ Job {job.job_id} 调度失败")
                all_passed = False
        
        if all_passed:
            logger.info("  ✅ 连续插单测试通过")
            self.results.append(("测试4: 连续插单", "PASS", "5个工件全部成功"))
        else:
            logger.error("  ❌ 部分插单失败")
            self.results.append(("测试4: 连续插单", "FAIL", "部分失败"))
    
    def test_5_extreme_time_distribution(self):
        """测试5: 极端时间分布"""
        logger.info("\n[测试5] 极端时间分布")
        
        n_machines = 5
        base_schedule, old_makespan = self._create_base_schedule(n_machines, 5)
        
        # 创建加工时间差异极大的工件
        extreme_job = NewJob(
            job_id=200,
            arrival_time=10.0,
            n_operations=3,
            processing_times=[
                [(0, 1.0), (1, 100.0)],   # 1-100倍差异
                [(2, 50.0), (3, 50.0)],   # 相同
                [(4, 0.5), (0, 99.5)]     # 0.5-99.5差异
            ],
            priority=1.0,
            total_proc_time=1.0 + 50.0 + 0.5  # 最短路径
        )
        
        gantt = GanttChart(n_machines)
        for m_id, schedule in base_schedule.items():
            for start, end, job_id, op_idx in schedule:
                gantt.add_operation(m_id, start, end - start, job_id, op_idx, is_new=False)
        
        heuristic = ITW_ECT_Heuristic(old_makespan=old_makespan)
        result = heuristic.schedule_new_job(extreme_job, gantt, current_time=10.0)
        
        if result[0] is not None:
            schedule, makespan, machine, insert_after = result
            logger.info(f"  调度成功: makespan={makespan:.1f}")
            
            # 验证是否选择了合理的机器（应该选加工时间短的）
            reasonable = True
            for op_idx, (machine_id, start_time, proc_time) in enumerate(schedule):
                available_times = [pt for m, pt in extreme_job.processing_times[op_idx]]
                if proc_time > min(available_times) * 2:  # 如果选了明显更长的
                    reasonable = False
                    logger.warning(f"    工序{op_idx}选择了较长的加工时间: {proc_time}")
            
            if reasonable:
                logger.info("  ✅ 机器选择合理")
                self.results.append(("测试5: 极端时间", "PASS", "机器选择合理"))
            else:
                logger.warning("  ⚠️ 部分机器选择不够优化")
                self.results.append(("测试5: 极端时间", "WARNING", "机器选择可优化"))
        else:
            logger.error("  ❌ 调度失败")
            self.results.append(("测试5: 极端时间", "FAIL", "调度失败"))
    
    def summarize_results(self):
        """汇总测试结果"""
        logger.info("\n" + "=" * 60)
        logger.info("压力测试结果汇总")
        logger.info("=" * 60)
        
        pass_count = sum(1 for _, status, _ in self.results if status == "PASS")
        warning_count = sum(1 for _, status, _ in self.results if status == "WARNING")
        fail_count = sum(1 for _, status, _ in self.results if status == "FAIL")
        
        for test_name, status, info in self.results:
            status_icon = "✅" if status == "PASS" else ("⚠️" if status == "WARNING" else "❌")
            logger.info(f"{status_icon} {test_name}: {status} - {info}")
        
        logger.info("-" * 60)
        logger.info(f"总计: {pass_count} 通过, {warning_count} 警告, {fail_count} 失败")
        
        return pass_count, warning_count, fail_count


if __name__ == '__main__':
    suite = StressTestSuite()
    suite.run_all_tests()
