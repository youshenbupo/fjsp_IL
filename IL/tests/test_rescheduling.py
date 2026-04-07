"""
测试重调度模块
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np

from core.rescheduling_env import ReschedulingEnv, ReschedulingState
from core.pointer_network_3stage import ThreeStagePointer, SlotFeatureExtractor
from logger_config import get_logger

logger = get_logger('test_rescheduling')


def test_rescheduling_env():
    """测试重调度环境"""
    logger.info("\n" + "="*70)
    logger.info("Test 1: ReschedulingEnv")
    logger.info("="*70)
    
    # 创建旧调度
    old_schedule = {
        0: [
            (0.0, 10.0, 1, 0),   # job 1, op 0
            (15.0, 25.0, 2, 0),  # job 2, op 0
        ],
        1: [
            (5.0, 15.0, 1, 1),   # job 1, op 1
        ],
        2: [
            (10.0, 20.0, 2, 1),  # job 2, op 1
        ]
    }
    
    old_makespan = 25.0
    
    env = ReschedulingEnv(
        old_schedule=old_schedule,
        n_machines=3,
        old_makespan=old_makespan,
        alpha_shift=1.0,
        beta_bound=1000.0
    )
    
    logger.info(f"Environment initialized")
    logger.info(f"Old makespan: {env.old_makespan}")
    
    # 测试插入新工序（不冲突）
    logger.info("\nInserting new op (no conflict)...")
    reward, done, info = env.step_insert(
        new_op_job_id=99,
        new_op_idx=0,
        machine_id=0,
        insert_after=None,  # 插在开头
        proc_time=5.0,
        ready_time=0.0
    )
    
    logger.info(f"Reward: {reward:.2f}")
    logger.info(f"New makespan: {info['new_makespan']:.2f}")
    logger.info(f"Shift amount: {info['shift_amount']:.2f}")
    logger.info(f"Violated bound: {info['violated_bound']}")
    
    # 验证插入结果
    machine_0_schedule = env.get_machine_schedule(0)
    logger.info(f"Machine 0 schedule after insertion:")
    for op in machine_0_schedule:
        logger.info(f"  Job {op['job_id']} Op {op['op_idx']}: "
                   f"[{op['start_time']:.1f}, {op['end_time']:.1f}] "
                   f"({'NEW' if op.get('is_new') else 'OLD'})")
    
    # 测试冲突插入
    env2 = ReschedulingEnv(
        old_schedule=old_schedule,
        n_machines=3,
        old_makespan=old_makespan,
        alpha_shift=1.0,
        beta_bound=1000.0
    )
    
    logger.info("\nInserting new op (with conflict)...")
    reward2, done2, info2 = env2.step_insert(
        new_op_job_id=99,
        new_op_idx=0,
        machine_id=0,
        insert_after=(1, 0),  # 插在job 1 op 0之后（会与job 2 op 0冲突）
        proc_time=10.0,
        ready_time=10.0
    )
    
    logger.info(f"Reward: {reward2:.2f}")
    logger.info(f"New makespan: {info2['new_makespan']:.2f}")
    logger.info(f"Shift amount: {info2['shift_amount']:.2f}")
    
    machine_0_schedule2 = env2.get_machine_schedule(0)
    logger.info(f"Machine 0 schedule after insertion:")
    for op in machine_0_schedule2:
        logger.info(f"  Job {op['job_id']} Op {op['op_idx']}: "
                   f"[{op['start_time']:.1f}, {op['end_time']:.1f}] "
                   f"({'NEW' if op.get('is_new') else 'OLD'})")
    
    logger.info("[PASS] ReschedulingEnv test passed")
    return True


def test_3stage_pointer():
    """测试3-Stage Pointer Network"""
    logger.info("\n" + "="*70)
    logger.info("Test 2: ThreeStagePointer")
    logger.info("="*70)
    
    # 创建模型
    model = ThreeStagePointer(
        op_feature_dim=20,
        machine_feature_dim=16,
        hidden_dim=64,
        context_dim=64
    )
    
    logger.info(f"Model created: {sum(p.numel() for p in model.parameters())} parameters")
    
    # 创建模拟图数据
    num_ops = 10
    num_machines = 3
    num_slots = 5
    
    graph_data = {
        'op_features': torch.randn(num_ops, 20),
        'machine_features': torch.randn(num_machines, 16),
    }
    
    # 创建masks
    new_op_mask = torch.zeros(num_ops)
    new_op_mask[7:10] = 1.0  # 最后3个是新工序
    
    machine_mask = torch.ones(num_machines)
    
    slot_candidates = torch.randn(num_slots, 20)
    
    # 前向传播
    logger.info("\nForward pass...")
    op_logits, machine_logits, slot_logits = model(
        graph_data, new_op_mask, machine_mask, slot_candidates
    )
    
    logger.info(f"Op logits shape: {op_logits.shape}")
    logger.info(f"Machine logits shape: {machine_logits.shape}")
    logger.info(f"Slot logits shape: {slot_logits.shape}")
    
    # 选择动作
    logger.info("\nSelecting actions...")
    selected_op, selected_machine, selected_slot = model.select_actions(
        graph_data, new_op_mask, machine_mask, slot_candidates, deterministic=True
    )
    
    logger.info(f"Selected op: {selected_op}")
    logger.info(f"Selected machine: {selected_machine}")
    logger.info(f"Selected slot: {selected_slot}")
    
    # 验证选择的新工序在mask范围内
    assert new_op_mask[selected_op] == 1.0, "Selected op should be in new_op_mask"
    
    logger.info("[PASS] ThreeStagePointer test passed")
    return True


def test_slot_feature_extractor():
    """测试插槽特征提取器"""
    logger.info("\n" + "="*70)
    logger.info("Test 3: SlotFeatureExtractor")
    logger.info("="*70)
    
    extractor = SlotFeatureExtractor(feature_dim=20)
    
    # 模拟机器调度
    machine_schedule = [
        (10.0, 20.0, 1, 0),  # job 1, op 0
        (25.0, 35.0, 2, 0),  # job 2, op 0
    ]
    
    # 模拟工序特征
    op_features = torch.randn(5, 20)
    
    op_node_info = [
        {'job_id': 0, 'op_idx': 0},
        {'job_id': 1, 'op_idx': 0},
        {'job_id': 1, 'op_idx': 1},
        {'job_id': 2, 'op_idx': 0},
        {'job_id': 2, 'op_idx': 1},
    ]
    
    logger.info("Extracting slot features...")
    slot_features = extractor.extract_slots(
        machine_id=0,
        machine_schedule=machine_schedule,
        op_features=op_features,
        op_node_info=op_node_info
    )
    
    logger.info(f"Slot features shape: {slot_features.shape}")
    logger.info(f"Expected: [3, 20] (START + 2 ops)")
    
    assert slot_features.shape[0] == 3, "Should have 3 slots (START + 2 ops)"
    assert slot_features.shape[1] == 20, "Feature dim should be 20"
    
    logger.info("[PASS] SlotFeatureExtractor test passed")
    return True


def test_integration():
    """测试集成"""
    logger.info("\n" + "="*70)
    logger.info("Test 4: Integration Test")
    logger.info("="*70)
    
    # 创建旧调度
    old_schedule = {
        0: [(0.0, 10.0, 1, 0), (15.0, 25.0, 2, 0)],
        1: [(5.0, 15.0, 1, 1)],
        2: [(10.0, 20.0, 2, 1)]
    }
    
    # 创建环境
    env = ReschedulingEnv(
        old_schedule=old_schedule,
        n_machines=3,
        old_makespan=25.0
    )
    
    # 创建模型
    model = ThreeStagePointer(
        op_feature_dim=20,
        machine_feature_dim=16,
        hidden_dim=64,
        context_dim=64
    )
    
    # 创建模拟图数据
    graph_data = {
        'op_features': torch.randn(10, 20),
        'machine_features': torch.randn(3, 16),
    }
    
    new_op_mask = torch.zeros(10)
    new_op_mask[8:10] = 1.0
    
    machine_mask = torch.ones(3)
    
    # 提取插槽特征
    extractor = SlotFeatureExtractor(feature_dim=20)
    
    # 获取机器0的插槽
    machine_0_schedule = [(s, e, j, o) for s, e, j, o in old_schedule[0]]
    op_node_info = [{'job_id': j, 'op_idx': o} for _, _, j, o in machine_0_schedule]
    
    slot_candidates = extractor.extract_slots(
        machine_id=0,
        machine_schedule=machine_0_schedule,
        op_features=graph_data['op_features'],
        op_node_info=op_node_info
    )
    
    logger.info(f"Slot candidates shape: {slot_candidates.shape}")
    
    # 模型选择动作
    selected_op, selected_machine, selected_slot = model.select_actions(
        graph_data, new_op_mask, machine_mask, slot_candidates, deterministic=True
    )
    
    logger.info(f"Model selected: op={selected_op}, machine={selected_machine}, slot={selected_slot}")
    
    # 执行插入
    if selected_machine == 0:
        # 找到插槽对应的旧工序
        insert_after = None if selected_slot == 0 else (1, 0)
        
        reward, done, info = env.step_insert(
            new_op_job_id=99,
            new_op_idx=0,
            machine_id=selected_machine,
            insert_after=insert_after,
            proc_time=8.0,
            ready_time=0.0
        )
        
        logger.info(f"Insertion reward: {reward:.2f}")
        logger.info(f"New makespan: {info['new_makespan']:.2f}")
    
    logger.info("[PASS] Integration test passed")
    return True


def main():
    """运行所有测试"""
    logger.info("="*70)
    logger.info("Rescheduling Module Tests")
    logger.info("="*70)
    
    tests = [
        ("ReschedulingEnv", test_rescheduling_env),
        ("ThreeStagePointer", test_3stage_pointer),
        ("SlotFeatureExtractor", test_slot_feature_extractor),
        ("Integration", test_integration),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            logger.error(f"Test {name} failed: {e}")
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
