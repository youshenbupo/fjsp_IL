"""
Test script for GA-based data collection
"""
import sys
import os

# Add paths
sys.path.insert(0, '..')
sys.path.insert(0, '../../GA')

from collect import collect_from_file
import os

# Test with a small file first
test_file = '../../FJSP/Barnes/mt10c1.fjs'

if os.path.exists(test_file):
    print(f'Testing with {test_file}')
    try:
        data, results = collect_from_file(test_file, num_episodes=1, ga_iterations=3, ga_pop_size=6)
        print(f'\n=== Test Results ===')
        print(f'Collected {len(data)} samples')
        print(f'GA makespan: {results[0]["ga_makespan"]}')
        print(f'Replay makespan: {results[0]["replay_makespan"]}')
        print(f'Number of operations: {results[0]["num_operations"]}')
        print(f'\nFirst 3 samples:')
        for i, (features, action) in enumerate(data[:3]):
            print(f'  Sample {i}: features shape={features.shape}, action={action}')
        
        # Save test data
        import pickle
        with open('test_expert_data.pkl', 'wb') as f:
            pickle.dump(data, f)
        print(f'\nData saved to test_expert_data.pkl')
        print('\nTest PASSED!')
    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()
else:
    print(f'File not found: {test_file}')
    # List available files
    print('\nLooking for .fjs files...')
    for root, dirs, files in os.walk('../../FJSP'):
        for f in files:
            if f.endswith('.fjs'):
                print(os.path.join(root, f))
