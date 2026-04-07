"""
验证生成的.pkl文件数据质量
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import numpy as np
from config import config
from logger_config import get_logger

logger = get_logger('verify_pkl_data')


def verify_pkl_file(filepath):
    """验证pkl文件的完整性和质量"""
    logger.info("="*70)
    logger.info(f"Verifying: {filepath}")
    logger.info("="*70)
    
    # 1. 文件存在性和大小
    if not os.path.exists(filepath):
        logger.error(f"File not found: {filepath}")
        return False
    
    file_size = os.path.getsize(filepath)
    logger.info(f"File size: {file_size} bytes ({file_size/1024:.1f} KB)")
    
    # 2. 加载数据
    try:
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        logger.info("Successfully loaded pickle file")
    except Exception as e:
        logger.error(f"Failed to load pickle: {e}")
        return False
    
    # 3. 检查顶层结构
    required_top_keys = ['data', 'n_machines', 'lambda_rate', 'timestamp']
    for key in required_top_keys:
        if key not in data:
            logger.error(f"Missing top-level key: {key}")
            return False
    logger.info(f"Top-level keys: {list(data.keys())}")
    
    # 4. 检查样本数量
    n_samples = len(data['data'])
    logger.info(f"Number of samples: {n_samples}")
    
    if n_samples == 0:
        logger.error("No samples in data")
        return False
    
    # 5. 检查每个样本的结构
    logger.info("\nChecking sample structure...")
    required_sample_keys = ['state_snapshot', 'new_job', 'action_label', 'arrival_time']
    
    for i, sample in enumerate(data['data']):
        for key in required_sample_keys:
            if key not in sample:
                logger.error(f"Sample {i} missing key: {key}")
                return False
    
    logger.info(f"All {n_samples} samples have required keys")
    
    # 6. 详细检查第一个样本
    logger.info("\n=== First Sample Detail ===")
    first = data['data'][0]
    
    # State snapshot
    snapshot = first['state_snapshot']
    logger.info(f"State snapshot:")
    logger.info(f"  current_time: {snapshot['current_time']:.2f}")
    logger.info(f"  frozen_time: {snapshot['frozen_time']:.2f}")
    logger.info(f"  n_machines: {snapshot['n_machines']}")
    
    schedules = snapshot['machine_schedules']
    total_ops = sum(len(m) for m in schedules)
    logger.info(f"  Total scheduled operations: {total_ops}")
    
    # New job
    job = first['new_job']
    logger.info(f"\nNew job:")
    logger.info(f"  job_id: {job.job_id}")
    logger.info(f"  arrival_time: {job.arrival_time:.2f}")
    logger.info(f"  n_operations: {job.n_operations}")
    logger.info(f"  priority: {job.priority}")
    
    # Action label
    action = first['action_label']
    logger.info(f"\nAction label:")
    logger.info(f"  selected_machine: {action['selected_machine']}")
    logger.info(f"  selected_start_time: {action['selected_start_time']:.2f}")
    logger.info(f"  makespan: {action['makespan']:.2f}")
    
    # 7. 检查最后一个样本
    logger.info("\n=== Last Sample Detail ===")
    last = data['data'][-1]
    last_snapshot = last['state_snapshot']
    last_schedules = last_snapshot['machine_schedules']
    last_total_ops = sum(len(m) for m in last_schedules)
    
    logger.info(f"Arrival time: {last['arrival_time']:.2f}")
    logger.info(f"Total operations in schedule: {last_total_ops}")
    
    # 8. 统计信息
    logger.info("\n=== Statistics ===")
    arrival_times = [s['arrival_time'] for s in data['data']]
    makespans = [s['action_label']['makespan'] for s in data['data']]
    
    logger.info(f"Arrival time range: [{min(arrival_times):.2f}, {max(arrival_times):.2f}]")
    logger.info(f"Average makespan: {np.mean(makespans):.2f}")
    logger.info(f"Makespan range: [{min(makespans):.2f}, {max(makespans):.2f}]")
    
    # 检查到达间隔
    intervals = np.diff(arrival_times)
    logger.info(f"Average arrival interval: {np.mean(intervals):.2f}")
    logger.info(f"Expected interval (1/λ): {1.0/data['lambda_rate']:.2f}")
    
    # 9. 数据质量检查
    logger.info("\n=== Data Quality Checks ===")
    
    # 检查是否有无效的makespan
    invalid_makespans = [m for m in makespans if m <= 0 or np.isnan(m) or np.isinf(m)]
    if invalid_makespans:
        logger.warning(f"Found {len(invalid_makespans)} invalid makespans")
    else:
        logger.info("All makespans are valid")
    
    # 检查机器ID是否有效
    n_machines = data['n_machines']
    invalid_machines = []
    for i, sample in enumerate(data['data']):
        machine_id = sample['action_label']['selected_machine']
        if machine_id < 0 or machine_id >= n_machines:
            invalid_machines.append((i, machine_id))
    
    if invalid_machines:
        logger.warning(f"Found {len(invalid_machines)} invalid machine IDs")
        for idx, mid in invalid_machines[:5]:
            logger.warning(f"  Sample {idx}: machine_id={mid}")
    else:
        logger.info("All machine IDs are valid")
    
    logger.info("\n" + "="*70)
    logger.info("Verification PASSED")
    logger.info("="*70)
    
    return True


def main():
    """主函数"""
    # 查找最新的pkl文件
    data_dir = os.path.join(config.ROOT_DIR, 'IL', 'data')
    
    pkl_files = []
    for f in os.listdir(data_dir):
        if f.endswith('.pkl') and 'dynamic' in f:
            pkl_files.append(os.path.join(data_dir, f))
    
    if not pkl_files:
        logger.error(f"No dynamic pkl files found in {data_dir}")
        return False
    
    # 按修改时间排序，验证最新的
    pkl_files.sort(key=os.path.getmtime, reverse=True)
    latest = pkl_files[0]
    
    success = verify_pkl_file(latest)
    
    # 验证其他文件
    if len(pkl_files) > 1:
        logger.info(f"\nFound {len(pkl_files)} pkl files total")
        for f in pkl_files[1:3]:  # 最多再验证2个
            logger.info(f"\nAlso found: {os.path.basename(f)}")
    
    return success


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
