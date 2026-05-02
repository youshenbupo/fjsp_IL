"""
Test script for FJSP Graph Builder and GNN
"""
import sys
import os
from pathlib import Path
sys.path.insert(0, Path(__file__).resolve().parent.parent.as_posix())

import torch
import numpy as np
from core.graph_builder import FJSPGraphBuilder, HeterogeneousGNN
from core.utils import parse_fjs_file

def test_graph_builder():
    """Test graph builder with a sample FJSP instance"""
    print("="*70)
    print("Testing FJSP Graph Builder")
    print("="*70)
    
    # Use a test file
    test_file = 'FJSP/Barnes/mt10c1.fjs'
    if not os.path.exists(test_file):
        print(f"Test file not found: {test_file}")
        # Try alternative path
        test_file = '../FJSP/Barnes/mt10c1.fjs'
        if not os.path.exists(test_file):
            print("Creating minimal test case...")
            return test_minimal()
    
    print(f"\nParsing file: {test_file}")
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(test_file)
    
    job_num = parm_fj[0]
    machine_num = parm_fj[1]
    
    print(f"Jobs: {job_num}, Machines: {machine_num}")
    print(f"Operations per job: {parm_mk[2]}")
    
    # Create a mock environment state
    env_state = {
        'current_time': 0.0,
        'current_makespan': 0.0,
        'scheduled_count': 0,
        'total_operations': sum(parm_mk[2]),
        'eligible_ops': [],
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
    
    # Build graph
    print("\nBuilding graph...")
    builder = FJSPGraphBuilder(max_jobs=50, max_machines=30)
    graph_data = builder.build_from_env(env_state, parm_mk)
    
    print(f"\nGraph Statistics:")
    print(f"  Operation nodes: {graph_data['num_op_nodes']}")
    print(f"  Machine nodes: {graph_data['num_machine_nodes']}")
    print(f"  Total nodes: {graph_data['total_nodes']}")
    
    print(f"\nEdges:")
    print(f"  Precedence edges: {graph_data['edge_index_precedence'].shape[1]}")
    print(f"  Machine compat edges: {graph_data['edge_index_machine_compat'].shape[1]}")
    print(f"  Conflict edges: {graph_data['edge_index_conflict'].shape[1]}")
    
    print(f"\nNode Features:")
    print(f"  Op features shape: {graph_data['op_features'].shape}")
    print(f"  Machine features shape: {graph_data['machine_features'].shape}")
    
    return graph_data


def test_minimal():
    """Test with minimal data"""
    print("\nCreating minimal test case...")
    
    # Minimal FJSP: 2 jobs, 2 machines, 2 ops per job
    Tmachine = np.array([
        [1, 2, 0, 0],  # Job 0: op0 can use machine 1 or 2
        [1, 2, 0, 0]   # Job 1: op0 can use machine 1 or 2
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
        'eligible_ops': [],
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
    
    builder = FJSPGraphBuilder(max_jobs=10, max_machines=5)
    graph_data = builder.build_from_env(env_state, parm_mk)
    
    print(f"\nMinimal Graph Statistics:")
    print(f"  Operation nodes: {graph_data['num_op_nodes']}")
    print(f"  Machine nodes: {graph_data['num_machine_nodes']}")
    print(f"  Precedence edges: {graph_data['edge_index_precedence'].shape[1]}")
    print(f"  Machine compat edges: {graph_data['edge_index_machine_compat'].shape[1]}")
    
    return graph_data


def test_gnn(graph_data):
    """Test GNN forward pass"""
    print("\n" + "="*70)
    print("Testing GNN Encoder")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    gnn = HeterogeneousGNN(
        op_feature_dim=16,
        machine_feature_dim=16,
        hidden_dim=32,
        output_dim=32,
        num_layers=2
    ).to(device)
    
    # Move data to device
    for key in ['op_features', 'machine_features', 'edge_index_precedence',
                'edge_index_machine_compat', 'edge_index_conflict']:
        graph_data[key] = graph_data[key].to(device)
    
    print("\nForward pass...")
    output = gnn(graph_data)
    
    print(f"Output shape: {output.shape}")
    print(f"Output sample: {output[:5]}")
    
    # Test node embeddings
    op_emb, machine_emb = gnn.get_node_embeddings(graph_data)
    print(f"\nNode Embeddings:")
    print(f"  Operation embeddings: {op_emb.shape}")
    print(f"  Machine embeddings: {machine_emb.shape}")
    
    print("\nGNN test PASSED!")
    return output


def main():
    """Main test function"""
    print("\nStarting Graph and GNN tests...\n")
    
    # Test graph builder
    graph_data = test_graph_builder()
    
    # Test GNN
    output = test_gnn(graph_data)
    
    print("\n" + "="*70)
    print("All tests PASSED!")
    print("="*70)


if __name__ == '__main__':
    # Change to project root
    os.chdir(Path(__file__).resolve().parent.parent.as_posix())
    main()
