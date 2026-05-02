"""
FJSP Schedule Constraint Verification
验证调度结果是否满足FJSP实例的约束条件

用法:
    python -m IL.verify_schedule <fjs_file> <schedule_json_file>
    
示例:
    python -m IL.verify_schedule FJSP/Brandimarte/mk01.fjs IL/visualizations/eval/schedules/mk01_schedule.json
"""
import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Set

sys.path.insert(0, Path(__file__).parent.as_posix())
from core.utils import parse_fjs_file


class ScheduleVerifier:
    """FJSP调度约束验证器"""
    
    def __init__(self, parm_mk, parm_fj, batch_sizes=None):
        """
        初始化验证器
        
        Args:
            parm_mk: parse_fjs_file返回的机床参数
            parm_fj: parse_fjs_file返回的工件/机器数量
            batch_sizes: 批次大小列表
        """
        self.Tmachine = parm_mk[0]
        self.Tmachinetime = parm_mk[1]
        self.machines = parm_mk[2]  # 每个工件的工序数
        self.work = parm_mk[3]
        self.start = parm_mk[4]
        self.lenth = parm_mk[5]
        
        self.job_num = parm_fj[0]
        self.machine_num = parm_fj[1]
        self.batch_sizes = batch_sizes if batch_sizes else [1] * self.job_num
        
        self.errors = []
        self.warnings = []
    
    def verify(self, schedule: Dict) -> Dict:
        """
        验证调度结果
        
        Args:
            schedule: 调度JSON字典，包含schedule列表或其他格式
        
        Returns:
            验证结果字典
        """
        self.errors = []
        self.warnings = []
        
        # 提取调度序列
        if 'schedule' in schedule:
            ops = schedule['schedule']
        elif 'job_sequence' in schedule and 'machine_selection' in schedule:
            ops = self._reconstruct_from_legacy(schedule)
        else:
            self.errors.append("无法识别调度格式，需要'schedule'或'job_sequence'+'machine_selection'")
            return self._result(False)
        
        # 1. 检查工序数量
        if len(ops) != self.total_operations:
            self.errors.append(
                f"工序数量错误: 调度有{len(ops)}道工序，实例要求{self.total_operations}道"
            )
        
        # 2. 检查每道工序的约束
        job_op_count = [0] * self.job_num
        scheduled_ops = set()  # (job_id, op_idx) 集合
        machine_ops = [[] for _ in range(self.machine_num)]  # 每台机器上的操作列表
        
        for i, op in enumerate(ops):
            job_id = op.get('job_id', op.get('job', 0))
            op_idx = op.get('op_idx', op.get('op', 0))
            machine_id = op.get('machine_id', op.get('machine', 0))
            proc_time = op.get('proc_time', op.get('time', 0))
            
            # 2.1 检查工件ID合法性
            if job_id < 0 or job_id >= self.job_num:
                self.errors.append(f"第{i+1}步: 工件ID {job_id} 超出范围 [0, {self.job_num-1}]")
                continue
            
            # 2.2 检查工序索引合法性
            if op_idx < 0 or op_idx >= self.machines[job_id]:
                self.errors.append(
                    f"第{i+1}步: 工件{job_id}的工序索引{op_idx}超出范围 [0, {self.machines[job_id]-1}]"
                )
                continue
            
            # 2.3 检查机器ID合法性
            if machine_id < 0 or machine_id >= self.machine_num:
                self.errors.append(f"第{i+1}步: 机器ID {machine_id} 超出范围 [0, {self.machine_num-1}]")
                continue
            
            # 2.4 检查工序是否重复调度
            op_key = (job_id, op_idx)
            if op_key in scheduled_ops:
                self.errors.append(f"第{i+1}步: 工序({job_id}, {op_idx})被重复调度")
                continue
            scheduled_ops.add(op_key)
            
            # 2.5 检查机器兼容性（关键约束）
            valid_machines = self._get_valid_machines(job_id, op_idx)
            if machine_id not in valid_machines:
                self.errors.append(
                    f"第{i+1}步: 工序({job_id}, {op_idx})不能在机器{machine_id}上加工，"
                    f"合法机器: {sorted(valid_machines)}"
                )
                continue
            
            # 2.6 检查加工时间是否正确
            expected_time = self._get_processing_time(job_id, op_idx, machine_id)
            if abs(proc_time - expected_time) > 0.01:
                self.warnings.append(
                    f"第{i+1}步: 加工时间不匹配，调度={proc_time}, 实例要求={expected_time}"
                )
            
            # 2.7 检查工序顺序（同一工件内必须按顺序）
            if op_idx != job_op_count[job_id]:
                self.errors.append(
                    f"第{i+1}步: 工件{job_id}的工序顺序错误，"
                    f"当前调度第{op_idx}道，但应先调度第{job_op_count[job_id]}道"
                )
            job_op_count[job_id] += 1
            
            # 记录机器操作
            machine_ops[machine_id].append({
                'job_id': job_id,
                'op_idx': op_idx,
                'step': i,
                'proc_time': proc_time
            })
        
        # 3. 检查每台机器上的操作是否有时间冲突
        self._check_machine_conflicts(machine_ops, ops)
        
        # 4. 检查是否所有工序都被调度
        for job_id in range(self.job_num):
            expected_ops = self.machines[job_id]
            actual_ops = job_op_count[job_id]
            if actual_ops != expected_ops:
                self.errors.append(
                    f"工件{job_id}: 只调度了{actual_ops}/{expected_ops}道工序"
                )
        
        # 5. 验证makespan（如果提供了时间信息）
        if 'makespan' in schedule:
            self._verify_makespan(ops, schedule['makespan'])
        
        is_valid = len(self.errors) == 0
        return self._result(is_valid)
    
    def _get_valid_machines(self, job_id: int, op_idx: int) -> Set[int]:
        """获取工序的合法机器集合"""
        valid = set()
        highs = self.start[job_id][op_idx]
        lows = highs - self.lenth[job_id][op_idx]
        for k in range(lows, highs):
            machine_id = int(self.Tmachine[job_id, k]) - 1
            valid.add(machine_id)
        return valid
    
    def _get_processing_time(self, job_id: int, op_idx: int, machine_id: int) -> float:
        """获取指定机器上的加工时间"""
        highs = self.start[job_id][op_idx]
        lows = highs - self.lenth[job_id][op_idx]
        for k in range(lows, highs):
            if int(self.Tmachine[job_id, k]) - 1 == machine_id:
                return float(self.Tmachinetime[job_id, k]) * self.batch_sizes[job_id]
        return 0.0
    
    def _check_machine_conflicts(self, machine_ops: List[List], ops: List[Dict]):
        """检查同一机器上的操作时间冲突"""
        for machine_id, ops_on_machine in enumerate(machine_ops):
            if len(ops_on_machine) < 2:
                continue
            
            # 按调度顺序检查
            for i in range(len(ops_on_machine) - 1):
                op1 = ops_on_machine[i]
                op2 = ops_on_machine[i + 1]
                
                # 注意：这里只是检查调度顺序，实际时间冲突需要完整的开始/结束时间
                # 如果schedule中有start/finish信息，可以更精确检查
                if 'start' in ops[op1['step']] and 'start' in ops[op2['step']]:
                    start1 = ops[op1['step']]['start']
                    finish1 = ops[op1['step']].get('finish', start1 + op1['proc_time'])
                    start2 = ops[op2['step']]['start']
                    
                    if start2 < finish1 - 0.001:
                        self.errors.append(
                            f"机器{machine_id}上的时间冲突: "
                            f"操作({op1['job_id']},{op1['op_idx']})在[{start1:.1f}, {finish1:.1f}]，"
                            f"操作({op2['job_id']},{op2['op_idx']})在{start2:.1f}开始"
                        )
    
    def _verify_makespan(self, ops: List[Dict], reported_makespan: float):
        """验证报告的makespan是否正确"""
        # 重新计算makespan
        machine_times = [0.0] * self.machine_num
        job_times = [0.0] * self.job_num
        
        for op in ops:
            job_id = op.get('job_id', op.get('job', 0))
            machine_id = op.get('machine_id', op.get('machine', 0))
            proc_time = op.get('proc_time', op.get('time', 0))
            
            start_time = max(job_times[job_id], machine_times[machine_id])
            finish_time = start_time + proc_time
            
            job_times[job_id] = finish_time
            machine_times[machine_id] = finish_time
        
        actual_makespan = max(max(job_times), max(machine_times))
        
        if abs(actual_makespan - reported_makespan) > 0.5:
            self.errors.append(
                f"Makespan不匹配: 报告值={reported_makespan}, 实际计算值={actual_makespan:.1f}"
            )
    
    def _reconstruct_from_legacy(self, schedule: Dict) -> List[Dict]:
        """从旧格式(job_sequence + machine_selection)重建操作列表"""
        ops = []
        for i, (job_id, machine_id, proc_time) in enumerate(
            zip(schedule['job_sequence'], schedule['machine_selection'], schedule.get('processing_times', []))
        ):
            # machine_id在legacy格式中是1-based
            machine_id = machine_id - 1 if machine_id > 0 else machine_id
            ops.append({
                'job_id': job_id,
                'machine_id': machine_id,
                'proc_time': proc_time
            })
        return ops
    
    def _result(self, is_valid: bool) -> Dict:
        """生成验证结果"""
        return {
            'valid': is_valid,
            'total_errors': len(self.errors),
            'total_warnings': len(self.warnings),
            'errors': self.errors,
            'warnings': self.warnings
        }
    
    @property
    def total_operations(self) -> int:
        return sum(self.machines)


def print_verification_result(result: Dict, instance_name: str = ""):
    """打印验证结果"""
    print("="*70)
    if instance_name:
        print(f"Schedule Verification: {instance_name}")
    else:
        print("Schedule Verification Result")
    print("="*70)
    
    if result['valid']:
        print("[OK] 调度结果 VALID - 所有约束均满足")
    else:
        print("[FAIL] 调度结果 INVALID - 存在约束违反")
    
    print(f"\n错误数: {result['total_errors']}")
    print(f"警告数: {result['total_warnings']}")
    
    if result['errors']:
        print("\n--- 错误详情 ---")
        for i, err in enumerate(result['errors'], 1):
            print(f"  {i}. {err}")
    
    if result['warnings']:
        print("\n--- 警告详情 ---")
        for i, warn in enumerate(result['warnings'], 1):
            print(f"  {i}. {warn}")
    
    print("="*70)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='FJSP Schedule Constraint Verification')
    parser.add_argument('fjs_file', help='Path to FJSP instance file (.fjs)')
    parser.add_argument('schedule_file', help='Path to schedule JSON file')
    parser.add_argument('--verbose', '-v', action='store_true', help='Print detailed info')
    
    args = parser.parse_args()
    
    # 检查文件存在
    if not os.path.exists(args.fjs_file):
        print(f"Error: FJS file not found: {args.fjs_file}")
        sys.exit(1)
    
    if not os.path.exists(args.schedule_file):
        print(f"Error: Schedule file not found: {args.schedule_file}")
        sys.exit(1)
    
    # 加载FJSP实例
    try:
        parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(args.fjs_file)
    except Exception as e:
        print(f"Error parsing FJS file: {e}")
        sys.exit(1)
    
    # 加载调度结果
    try:
        with open(args.schedule_file, 'r', encoding='utf-8') as f:
            schedule = json.load(f)
    except Exception as e:
        print(f"Error loading schedule file: {e}")
        sys.exit(1)
    
    # 验证
    verifier = ScheduleVerifier(parm_mk, parm_fj, batch_sizes)
    result = verifier.verify(schedule)
    
    # 打印结果
    instance_name = os.path.basename(args.fjs_file)
    print_verification_result(result, instance_name)
    
    # 退出码
    sys.exit(0 if result['valid'] else 1)


if __name__ == '__main__':
    main()
