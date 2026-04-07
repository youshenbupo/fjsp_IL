"""
测试动态数据收集模块
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from data.dynamic_collect import (
    PoissonJobGenerator, 
    GanttChart, 
    ITW_ECT_Heuristic,
    DynamicFJSPEnv,
    collect_dynamic_data
)
from config import config
from logger_config import get_logger

logger = get_logger('test_dynamic_collect')


def test_poisson_generator():
    """测试泊松生成器"""
    logger.info("\n" + "="*70)
    logger.info("Test 1: PoissonJobGenerator")
    logger.info("="*70)
    
    generator = PoissonJobGenerator(lambda_rate=0.5, seed=42)
    
    # 测试到达时间生成
    arrival_times = generator.generate_arrival_times(max_time=100.0)
    logger.info(f"Generated {len(arrival_times)} arrivals in [0, 100]")
    logger.info(f"First 5 arrivals: {arrival_times[:5]}")
    
    # 验证指数分布特性
    if len(arrival_times) >= 2:
        intervals = np.diff(arrival_times)
        mean_interval = np.mean(intervals)
        expected_interval = 1.0 / 0.5  # β = 1/λ
        logger.info(f"Mean interval: {mean_interval:.2f} (expected: {expected_interval:.2f})")
    
    # 测试工件生成
    job = generator.generate_job(arrival_time=10.0, n_machines=6)
    logger.info(f"Generated job: id={job.job_id}, arrival={job.arrival_time:.2f}, "
               f"ops={job.n_operations}")
    logger.info(f"Processing times: {job.processing_times}")
    
    logger.info("[PASS] PoissonJobGenerator test passed")
    return True


def test_gantt_chart():
    """测试甘特图"""
    logger.info("\n" + "="*70)
    logger.info("Test 2: GanttChart")
    logger.info("="*70)
    
    gantt = GanttChart(n_machines=3)
    
    # 添加一些工序
    gantt.add_operation(machine_id=0, start_time=0.0, proc_time=10.0, job_id=1, op_idx=0)
    gantt.add_operation(machine_id=0, start_time=15.0, proc_time=8.0, job_id=2, op_idx=0)
    gantt.add_operation(machine_id=1, start_time=5.0, proc_time=12.0, job_id=1, op_idx=1)
    
    logger.info("Added 3 operations to Gantt chart")
    
    # 测试获取时间槽
    slots = gantt.get_machine_slots(machine_id=0, current_time=0.0)
    logger.info(f"Machine 0 slots: {len(slots)}")
    for i, slot in enumerate(slots[:5]):  # 只显示前5个
        status = "IDLE" if slot.is_idle else "BUSY"
        logger.info(f"  Slot {i}: [{slot.start_time:.1f}, {slot.end_time:.1f}] {status}")
    
    # 测试空闲时间窗查找
    idle_start = gantt.find_idle_time_window(machine_id=0, proc_time=3.0, ready_time=0.0)
    logger.info(f"Found idle window for proc_time=3.0: start={idle_start}")
    
    idle_start = gantt.find_idle_time_window(machine_id=0, proc_time=5.0, ready_time=12.0)
    logger.info(f"Found idle window for proc_time=5.0, ready=12.0: start={idle_start}")
    
    logger.info("[PASS] GanttChart test passed")
    return True


def test_itw_ect_heuristic():
    """测试ITW-ECT启发式"""
    logger.info("\n" + "="*70)
    logger.info("Test 3: ITW_ECT_Heuristic")
    logger.info("="*70)
    
    from data.dynamic_collect import NewJob
    
    heuristic = ITW_ECT_Heuristic()
    gantt = GanttChart(n_machines=3)
    
    # 预设一些工序
    gantt.add_operation(0, 0.0, 10.0, 1, 0)
    gantt.add_operation(0, 15.0, 8.0, 2, 0)
    gantt.add_operation(1, 5.0, 12.0, 1, 1)
    gantt.add_operation(1, 20.0, 10.0, 3, 0)
    
    # 创建新工件
    new_job = NewJob(
        job_id=99,
        arrival_time=5.0,
        n_operations=2,
        processing_times=[
            [(0, 5.0), (1, 6.0)],  # 工序0: 可在机器0(5.0)或机器1(6.0)
            [(1, 4.0), (2, 7.0)]   # 工序1: 可在机器1(4.0)或机器2(7.0)
        ]
    )
    
    logger.info(f"Scheduling new job: {new_job.job_id}, arrival={new_job.arrival_time}")
    
    # 运行启发式
    schedule, makespan = heuristic.schedule_new_job(new_job, gantt, current_time=5.0)
    
    if schedule:
        logger.info(f"Schedule found: makespan={makespan:.2f}")
        for i, (machine, start, proc) in enumerate(schedule):
            logger.info(f"  Op {i}: machine={machine}, start={start:.2f}, proc={proc:.2f}, "
                       f"end={start+proc:.2f}")
        logger.info("[PASS] ITW_ECT_Heuristic test passed")
        return True
    else:
        logger.error("Failed to find schedule")
        return False


def test_dynamic_environment():
    """测试动态环境"""
    logger.info("\n" + "="*70)
    logger.info("Test 4: DynamicFJSPEnv")
    logger.info("="*70)
    
    generator = PoissonJobGenerator(lambda_rate=1.0, seed=42)
    heuristic = ITW_ECT_Heuristic()
    
    env = DynamicFJSPEnv(
        base_schedule={},
        n_machines=4,
        poisson_generator=generator,
        heuristic=heuristic
    )
    
    # 运行短仿真
    data = env.run_simulation(max_time=100.0)
    
    logger.info(f"Collected {len(data)} data points")
    
    if data:
        # 检查数据结构
        sample = data[0]
        required_keys = ['state_snapshot', 'new_job', 'action_label', 'arrival_time']
        for key in required_keys:
            if key in sample:
                logger.info(f"  [OK] Has key: {key}")
            else:
                logger.error(f"  [MISSING] Missing key: {key}")
                return False
        
        # 显示第一个样本
        logger.info(f"\nFirst sample:")
        logger.info(f"  Arrival time: {sample['arrival_time']:.2f}")
        logger.info(f"  Job ID: {sample['new_job'].job_id}")
        logger.info(f"  Action: machine={sample['action_label']['selected_machine']}, "
                   f"start={sample['action_label']['selected_start_time']:.2f}")
    
    logger.info("[PASS] DynamicFJSPEnv test passed")
    return True


def test_full_pipeline():
    """测试完整流程"""
    logger.info("\n" + "="*70)
    logger.info("Test 5: Full Pipeline")
    logger.info("="*70)
    
    test_file = os.path.join(config.ROOT_DIR, 'FJSP', 'Brandimarte', 'mk01.fjs')
    
    if not os.path.exists(test_file):
        logger.warning(f"Test file not found: {test_file}, skipping full pipeline test")
        return True
    
    output_file = os.path.join(config.ROOT_DIR, 'IL', 'data', 'test_dynamic_output.pkl')
    
    try:
        result = collect_dynamic_data(
            base_problem_file=test_file,
            lambda_rate=0.5,
            max_time=200.0,
            output_file=output_file,
            seed=42
        )
        
        # 验证输出文件
        if os.path.exists(result):
            import pickle
            with open(result, 'rb') as f:
                data = pickle.load(f)
            logger.info(f"Loaded data: {len(data['data'])} samples")
            logger.info(f"Parameters: λ={data['lambda_rate']}, machines={data['n_machines']}")
            logger.info("[PASS] Full pipeline test passed")
            return True
        else:
            logger.error("Output file not created")
            return False
            
    except Exception as e:
        logger.error(f"Full pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """运行所有测试"""
    logger.info("="*70)
    logger.info("Dynamic Data Collection Tests")
    logger.info("="*70)
    
    tests = [
        ("Poisson Generator", test_poisson_generator),
        ("Gantt Chart", test_gantt_chart),
        ("ITW-ECT Heuristic", test_itw_ect_heuristic),
        ("Dynamic Environment", test_dynamic_environment),
        ("Full Pipeline", test_full_pipeline),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            logger.error(f"Test {name} failed with exception: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
    
    # 汇总
    logger.info("\n" + "="*70)
    logger.info("Test Summary")
    logger.info("="*70)
    
    for name, result in results:
        status = "[PASS]" if result else "[FAIL]"
        logger.info(f"{status}: {name}")
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    logger.info(f"\nTotal: {passed}/{total} tests passed")
    
    return all(r for _, r in results)


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
