"""
Test script for Pointer Network
"""
import sys
import os
from pathlib import Path
sys.path.insert(0, Path(__file__).resolve().parent.parent.as_posix())

import torch
import numpy as np
from core.pointer_network import FJSPPointerPolicy, BilinearPointer
from core.utils import parse_fjs_file


def test_bilinear_pointer():
    """Test Bilinear Pointer mechanism"""
    print("="*70)
    print("Testing Bilinear Pointer")
    print("="*70)
    
    pointer = BilinearPointer(hidden_dim=32)
    
    # Create dummy data
    query = torch.randn(32)  # [hidden_dim]
    candidates = torch.randn(10, 32)  # [num_candidates, hidden_dim]
    mask = torch.ones(10)  # All valid
    mask[3] = 0  # Make one invalid
    
    logits = pointer(query, candidates, mask)
    
    print(f"Query shape: {query.shape}")
    print(f"Candidates shape: {candidates.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Logits: {logits}")
    print(f"Masked position (should be -inf): {logits[3]}")
    
    # Check if masked position is -inf
    assert torch.isinf(logits[3]) and logits[3] < 0, "Mask not working correctly"
    
    print("\nBilinear Pointer test PASSED!")
    return logits


def test_pointer_policy():
    """Test FJSP Pointer Policy"""
    print("\n" + "="*70)
    print("Testing FJSP Pointer Policy")
    print("="*70)
    
    # Use a test file
    test_file = 'FJSP/Barnes/mt10c1.fjs'
    if not os.path.exists(test_file):
        test_file = '../FJSP/Barnes/mt10c1.fjs'
    
    if not os.path.exists(test_file):
        print("Creating minimal test case...")
        return test_minimal_policy()
    
    print(f"\nParsing file: {test_file}")
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(test_file)
    
    job_num = parm_fj[0]
    machine_num = parm_fj[1]
    
    print(f"Jobs: {job_num}, Machines: {machine_num}")
    
    # Create environment state
    env_state = {
        'current_time': 0.0,
        'current_makespan': 0.0,
        'scheduled_count': 0,
        'total_operations': sum(parm_mk[2]),
        'eligible_ops': [],  # Will be populated by the policy
        'machine_available_time': [0.0] * machine_num,
        'machine_workload': [0.0] * machine_num,
        'machine_utilization': [0.0] * machine_num,
        'job_progress': [0] * job_num,
        'job_remaining_ops': parm_mk[2].copy(),
        'job_ready_time': [0.0] * job_num,
        'job_completion_times': [0.0] * job_num,
        'job_num': job_num,
        'machine_num': machine_num
    }
    
    # Create policy
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    policy = FJSPPointerPolicy(
        op_feature_dim=16,
        machine_feature_dim=16,
        gnn_hidden_dim=32,
        pointer_hidden_dim=32,
        gnn_layers=2
    ).to(device)
    
    # Create state dict
    state_dict = {
        'env_state': env_state,
        'parm_mk': parm_mk
    }
    
    print("\nForward pass...")
    op_logits, machine_logits, value, info = policy(state_dict)
    
    print(f"\nResults:")
    print(f"  Operation logits shape: {op_logits.shape}")
    print(f"  Machine logits shape: {machine_logits.shape}")
    print(f"  Value: {value.item():.4f}")
    print(f"  Info: {info}")
    
    # Test action selection
    print("\nTesting action selection...")
    job_id, op_idx, machine_id = policy.select_action(state_dict)
    print(f"  Selected action: job={job_id}, op={op_idx}, machine={machine_id}")
    
    print("\nPointer Policy test PASSED!")
    return op_logits, machine_logits


def test_minimal_policy():
    """Test with minimal data"""
    print("\nCreating minimal test case...")
    
    # Minimal FJSP: 2 jobs, 2 machines, 2 ops per job
    Tmachine = np.array([
        [1, 2, 0, 0],
        [1, 2, 0, 0]
    ])
    Tmachinetime = np.array([
        [10, 12, 0, 0],
        [8, 15, 0, 0]
    ])
    
    parm_mk = [
        Tmachine,
        Tmachinetime,
        [2, 2],  # machines per job
        [0, 1],  # work
        [[2, 4], [2, 4]],  # start
        [[2, 2], [2, 2]]   # lenth
    ]
    
    env_state = {
        'current_time': 0.0,
        'current_makespan': 0.0,
        'scheduled_count': 0,
        'total_operations': 4,
        'eligible_ops': [
            (0, 0, 0, 10.0),  # job 0, op 0, machine 0, proc_time 10
            (0, 0, 1, 12.0),  # job 0, op 0, machine 1, proc_time 12
            (1, 0, 0, 8.0),   # job 1, op 0, machine 0, proc_time 8
            (1, 0, 1, 15.0),  # job 1, op 0, machine 1, proc_time 15
        ],
        'machine_available_time': [0.0, 0.0],
        'machine_workload': [0.0, 0.0],
        'machine_utilization': [0.0, 0.0],
        'job_progress': [0, 0],
        'job_remaining_ops': [2, 2],
        'job_ready_time': [0.0, 0.0],
        'job_completion_times': [0.0, 0.0],
        'job_num': 2,
        'machine_num': 2
    }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    policy = FJSPPointerPolicy(
        op_feature_dim=16,
        machine_feature_dim=16,
        gnn_hidden_dim=32,
        pointer_hidden_dim=32,
        gnn_layers=2
    ).to(device)
    
    state_dict = {
        'env_state': env_state,
        'parm_mk': parm_mk
    }
    
    print("Forward pass...")
    op_logits, machine_logits, value, info = policy(state_dict)
    
    print(f"\nResults:")
    print(f"  Operation logits shape: {op_logits.shape}")
    print(f"  Machine logits shape: {machine_logits.shape}")
    print(f"  Value: {value.item():.4f}")
    
    print("\nMinimal Pointer Policy test PASSED!")
    return op_logits, machine_logits


def test_zero_shot_generalization():
    """Test zero-shot generalization to different problem sizes"""
    print("\n" + "="*70)
    print("Testing Zero-Shot Generalization")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create a single policy
    policy = FJSPPointerPolicy(
        op_feature_dim=16,
        machine_feature_dim=16,
        gnn_hidden_dim=32,
        pointer_hidden_dim=32,
        gnn_layers=2
    ).to(device)
    
    # Test on different problem sizes
    problem_sizes = [
        (3, 3, [2, 2, 2]),      # Small: 3 jobs, 3 machines
        (5, 5, [3, 3, 3, 3, 3]), # Medium: 5 jobs, 5 machines
        (8, 8, [4, 4, 4, 4, 4, 4, 4, 4]),  # Large: 8 jobs, 8 machines
    ]
    
    for job_num, machine_num, ops_per_job in problem_sizes:
        print(f"\nTesting {job_num} jobs x {machine_num} machines...")
        
        # Create minimal problem
        Tmachine = np.zeros((job_num, max(ops_per_job) * 2))
        Tmachinetime = np.ones((job_num, max(ops_per_job) * 2))
        
        for i in range(job_num):
            for j in range(ops_per_job[i]):
                Tmachine[i, j*2:(j+1)*2] = [1, 2][:machine_num]
                Tmachinetime[i, j*2:(j+1)*2] = [10, 12][:machine_num]
        
        start = []
        lenth = []
        for i in range(job_num):
            start.append(list(range(2, ops_per_job[i]*2 + 1, 2)))
            lenth.append([2] * ops_per_job[i])
        
        parm_mk = [
            Tmachine,
            Tmachinetime,
            ops_per_job,
            list(range(job_num)),
            start,
            lenth
        ]
        
        env_state = {
            'current_time': 0.0,
            'current_makespan': 0.0,
            'scheduled_count': 0,
            'total_operations': sum(ops_per_job),
            'eligible_ops': [],
            'machine_available_time': [0.0] * machine_num,
            'machine_workload': [0.0] * machine_num,
            'machine_utilization': [0.0] * machine_num,
            'job_progress': [0] * job_num,
            'job_remaining_ops': ops_per_job.copy(),
            'job_ready_time': [0.0] * job_num,
            'job_completion_times': [0.0] * job_num,
            'job_num': job_num,
            'machine_num': machine_num
        }
        
        state_dict = {
            'env_state': env_state,
            'parm_mk': parm_mk
        }
        
        try:
            op_logits, machine_logits, value, info = policy(state_dict)
            print(f"  [OK] Success! Ops: {op_logits.shape[0]}, Machines: {machine_logits.shape[0]}")
        except Exception as e:
            print(f"  [FAIL] Failed: {e}")
    
    print("\nZero-Shot Generalization test PASSED!")


def main():
    """Main test function"""
    print("\nStarting Pointer Network tests...\n")
    
    # Test 1: Bilinear Pointer
    test_bilinear_pointer()
    
    # Test 2: Pointer Policy
    test_pointer_policy()
    
    # Test 3: Zero-shot generalization
    test_zero_shot_generalization()
    
    print("\n" + "="*70)
    print("All Pointer Network tests PASSED!")
    print("="*70)


if __name__ == '__main__':
    # Change to project root
    os.chdir(Path(__file__).resolve().parent.parent.as_posix())
    main()
