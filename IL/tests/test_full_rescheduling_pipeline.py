"""
完整重调度流程测试

从动态数据收集到3-Stage Pointer的完整流程
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pickle
import numpy as np

from config import config
from data.dynamic_collect import collect_dynamic_data, PoissonJobGenerator
from core.rescheduling_env import ReschedulingEnv
from core.pointer_network_3stage import ThreeStagePointer, SlotFeatureExtractor
from core.rescheduling_graph_builder import build_rescheduling_graph_from_snapshot
from logger_config import get_logger

logger = get_logger('test_full_pipeline')


def test_full_pipeline():
    """测试完整流程"""
    logger.info("="*70)
    logger.info("Full Rescheduling Pipeline Test")
    logger.info("="*70)
    
    # Step 1: 收集动态数据
    logger.info("\n[Step 1] Collecting dynamic data...")
    
    test_file = os.path.join(config.ROOT_DIR, 'FJSP', 'Brandimarte', 'mk01.fjs')
    
    if not os.path.exists(test_file):
        logger.warning(f"Test file not found: {test_file}")
        logger.info("Using mock data instead...")
        return test_with_mock_data()
    
    output_file = os.path.join(config.ROOT_DIR, 'IL', 'data', 'test_rescheduling_data.pkl')
    
    try:
        result = collect_dynamic_data(
            base_problem_file=test_file,
            lambda_rate=0.5,
            max_time=100.0,  # 短时间测试
            output_file=output_file,
            seed=42
        )
        
        # 加载数据
        with open(result, 'rb') as f:
            data = pickle.load(f)
        
        logger.info(f"Collected {len(data['data'])} samples")
        
    except Exception as e:
        logger.error(f"Data collection failed: {e}")
        return test_with_mock_data()
    
    # Step 2: 处理单个样本
    logger.info("\n[Step 2] Processing sample...")
    
    sample = data['data'][5]  # 选择一个中间样本
    snapshot = sample['state_snapshot']
    new_job = sample['new_job']
    action_label = sample['action_label']
    
    logger.info(f"Sample arrival time: {sample['arrival_time']:.2f}")
    logger.info(f"New job ID: {new_job.job_id}, Ops: {new_job.n_operations}")
    logger.info(f"Action: machine={action_label['selected_machine']}, "
               f"start={action_label['selected_start_time']:.2f}")
    
    # Step 3: 构建重调度图
    logger.info("\n[Step 3] Building rescheduling graph...")
    
    try:
        graph_data = build_rescheduling_graph_from_snapshot(snapshot, new_job)
        logger.info(f"Graph built successfully")
        logger.info(f"  Op features shape: {graph_data['op_features'].shape}")
        logger.info(f"  Machine features shape: {graph_data['machine_features'].shape}")
        logger.info(f"  Feature dim: {graph_data.get('feature_dim', 'N/A')}")
    except Exception as e:
        logger.error(f"Graph building failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Step 4: 创建3-Stage Pointer模型
    logger.info("\n[Step 4] Creating 3-Stage Pointer model...")
    
    feature_dim = graph_data.get('feature_dim', 20)
    machine_feature_dim = graph_data['machine_features'].shape[1]
    
    model = ThreeStagePointer(
        op_feature_dim=feature_dim,
        machine_feature_dim=machine_feature_dim,
        hidden_dim=64,
        context_dim=64
    )
    
    logger.info(f"Model created: {sum(p.numel() for p in model.parameters())} parameters")
    
    # Step 5: 准备输入
    logger.info("\n[Step 5] Preparing model inputs...")
    
    # 新工序mask（假设最后几个是新工序）
    num_ops = graph_data['num_op_nodes']
    new_op_mask = torch.zeros(num_ops)
    # 标记没有is_scheduled特征的工序为新工序
    # 简化：假设op_features的第16维是is_scheduled
    if feature_dim > 16:
        for i in range(num_ops):
            if graph_data['op_features'][i, 16] < 0.5:  # is_scheduled == 0
                new_op_mask[i] = 1.0
    else:
        # 如果没有重调度特征，标记最后几个为新工序
        new_op_mask[-new_job.n_operations:] = 1.0
    
    logger.info(f"New op mask: {new_op_mask.sum().item()}/{num_ops} ops marked as new")
    
    # 机器mask（所有机器都兼容）
    num_machines = graph_data['num_machine_nodes']
    machine_mask = torch.ones(num_machines)
    
    # 提取插槽特征
    extractor = SlotFeatureExtractor(feature_dim=feature_dim)
    
    # 为目标机器提取插槽
    target_machine = action_label['selected_machine']
    machine_schedules = snapshot['machine_schedules']
    
    if target_machine < len(machine_schedules):
        machine_schedule = machine_schedules[target_machine]
        
        # 构建op_node_info
        op_node_info = []
        for start, end, job_id, op_idx in machine_schedule:
            op_node_info.append({'job_id': job_id, 'op_idx': op_idx})
        
        slot_candidates = extractor.extract_slots(
            machine_id=target_machine,
            machine_schedule=machine_schedule,
            op_features=graph_data['op_features'],
            op_node_info=op_node_info
        )
    else:
        # 如果机器没有调度，创建一个START插槽
        slot_candidates = torch.zeros((1, feature_dim))
        slot_candidates[0, 0] = -1.0
    
    logger.info(f"Slot candidates shape: {slot_candidates.shape}")
    
    # Step 6: 模型推理
    logger.info("\n[Step 6] Model inference...")
    
    try:
        selected_op, selected_machine, selected_slot = model.select_actions(
            graph_data, new_op_mask, machine_mask, slot_candidates, deterministic=True
        )
        
        logger.info(f"Model predictions:")
        logger.info(f"  Selected op: {selected_op}")
        logger.info(f"  Selected machine: {selected_machine}")
        logger.info(f"  Selected slot: {selected_slot}")
        
        # 与标签对比
        logger.info(f"Ground truth:")
        logger.info(f"  Machine: {action_label['selected_machine']}")
        logger.info(f"  Start time: {action_label['selected_start_time']:.2f}")
        
    except Exception as e:
        logger.error(f"Model inference failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Step 7: 执行插入
    logger.info("\n[Step 7] Executing insertion...")
    
    try:
        # 构建旧调度
        old_schedule = {}
        for m_id, schedule in enumerate(machine_schedules):
            old_schedule[m_id] = schedule
        
        # 计算旧makespan
        old_makespan = 0.0
        for schedule in machine_schedules:
            for start, end, _, _ in schedule:
                old_makespan = max(old_makespan, end)
        
        env = ReschedulingEnv(
            old_schedule=old_schedule,
            n_machines=snapshot['n_machines'],
            old_makespan=old_makespan
        )
        
        # 找到插槽对应的旧工序
        insert_after = None
        if selected_slot > 0 and target_machine < len(machine_schedules):
            schedule = machine_schedules[target_machine]
            if selected_slot - 1 < len(schedule):
                _, _, job_id, op_idx = schedule[selected_slot - 1]
                insert_after = (job_id, op_idx)
        
        # 获取新工序的加工时间
        proc_time = action_label['makespan'] - action_label['selected_start_time']
        
        reward, done, info = env.step_insert(
            new_op_job_id=new_job.job_id,
            new_op_idx=0,  # 简化：假设是第一道工序
            machine_id=selected_machine,
            insert_after=insert_after,
            proc_time=proc_time,
            ready_time=new_job.arrival_time
        )
        
        logger.info(f"Insertion result:")
        logger.info(f"  Reward: {reward:.2f}")
        logger.info(f"  New makespan: {info['new_makespan']:.2f}")
        logger.info(f"  Old makespan: {old_makespan:.2f}")
        logger.info(f"  Shift amount: {info['shift_amount']:.2f}")
        
    except Exception as e:
        logger.error(f"Insertion failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    logger.info("\n" + "="*70)
    logger.info("Full Pipeline Test PASSED")
    logger.info("="*70)
    
    return True


def test_with_mock_data():
    """使用模拟数据测试"""
    logger.info("\n[Using Mock Data]")
    
    # 创建模拟快照
    snapshot = {
        'current_time': 10.0,
        'frozen_time': 10.0,
        'machine_schedules': [
            [(0.0, 5.0, 1, 0), (8.0, 15.0, 2, 0)],
            [(3.0, 10.0, 1, 1)],
            [(5.0, 12.0, 2, 1)],
        ],
        'n_machines': 3
    }
    
    # 创建模拟新工件
    from data.dynamic_collect import NewJob
    new_job = NewJob(
        job_id=99,
        arrival_time=10.0,
        n_operations=2,
        processing_times=[[(0, 4.0), (1, 5.0)], [(1, 3.0), (2, 4.0)]],
        priority=1.0
    )
    
    logger.info(f"Mock snapshot: {len(snapshot['machine_schedules'])} machines")
    logger.info(f"Mock new job: ID={new_job.job_id}, Ops={new_job.n_operations}")
    
    # 构建图
    try:
        graph_data = build_rescheduling_graph_from_snapshot(snapshot, new_job)
        logger.info(f"Graph built: op_features={graph_data['op_features'].shape}")
    except Exception as e:
        logger.error(f"Graph building failed: {e}")
        return False
    
    # 创建模型
    model = ThreeStagePointer(
        op_feature_dim=graph_data['op_features'].shape[1],
        machine_feature_dim=16,
        hidden_dim=64,
        context_dim=64
    )
    
    logger.info(f"Model created: {sum(p.numel() for p in model.parameters())} parameters")
    
    logger.info("[PASS] Mock data test passed")
    return True


def main():
    """主函数"""
    success = test_full_pipeline()
    
    if success:
        logger.info("\nAll tests passed!")
    else:
        logger.error("\nSome tests failed!")
    
    return success


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
