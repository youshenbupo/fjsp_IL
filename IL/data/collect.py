"""
Expert Data Collection using GA as Expert
Collects (state, action) pairs from GA-optimal schedules
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..', 'GA'))

import numpy as np
import json
from datetime import datetime
from typing import List, Tuple, Dict, Optional

from config import config
from core.environment import FJSPEnv
from core.feature_extractor import StateFeatureExtractor
from core.utils import parse_fjs_file, save_pickle

# Import GA functions
import new_Multer


class GAExpert:
    """GA-based expert that generates optimal schedules.
    
    This class uses Genetic Algorithm (GA) to solve Flexible Job Shop Scheduling
    Problems (FJSP) and generate optimal or near-optimal schedules. It provides
    methods to run GA optimization and convert the solution to action sequences.
    """
    
    def __init__(self, parm_mk: List, parm_fj: List, batch_sizes: Optional[List[int]] = None,
                 priority: Optional[List[int]] = None, iterations: int = 50, 
                 pop_size: int = 50, crossover_prob: float = 0.9, 
                 mutation_prob: float = 0.4, subpopulations: int = 3, 
                 exchange_iterations: int = 2):
        """Initialize GA Expert.
        
        Args:
            parm_mk (List): Machine and processing time parameters containing:
                - parm_mk[0]: Tmachine, available machines for each operation
                - parm_mk[1]: Tmachinetime, processing times
                - parm_mk[2]: machines, number of operations per job
                - parm_mk[3]: jobs, job information
                - parm_mk[4]: start, start indices for each job's operations
                - parm_mk[5]: lenth, total number of operations
            parm_fj (List): FJSP parameters [job_num, machine_num, global_select, local_select]
                - parm_fj[0] (int): Number of jobs
                - parm_fj[1] (int): Number of machines
                - parm_fj[2] (int): Global selection parameter
                - parm_fj[3] (int): Local selection parameter
            batch_sizes (Optional[List[int]], optional): Batch sizes for each job.
                Defaults to [1] * job_num if not provided.
            priority (Optional[List[int]], optional): Priority for each job.
                Defaults to [0] * job_num if not provided.
            iterations (int, optional): Number of GA iterations. Defaults to 50.
            pop_size (int, optional): Population size for GA. Defaults to 50.
            crossover_prob (float, optional): Crossover probability. Defaults to 0.9.
            mutation_prob (float, optional): Mutation probability. Defaults to 0.4.
            subpopulations (int, optional): Number of subpopulations for island model.
                Defaults to 3.
            exchange_iterations (int, optional): Number of exchange iterations between
                subpopulations. Defaults to 2.
        """
        self.parm_mk = parm_mk
        self.parm_fj = parm_fj
        self.batch_sizes = batch_sizes if batch_sizes else [1] * parm_fj[0]
        self.priority = priority if priority else [0] * parm_fj[0]
        
        # GA parameters
        self.parm_ga = [
            iterations,           # iterations
            pop_size,             # pop_size
            crossover_prob,       # crossover_prob
            mutation_prob,        # mutation_prob
            subpopulations,       # subpopulations
            exchange_iterations   # exchange_iterations
        ]
        
        # Get step (number of operations per job)
        self.step = parm_mk[2].copy()
        self.exchange_ratio = 0.2
        self.weight = 1.0
        
        # Store best solution
        self.best_job = None
        self.best_machine = None
        self.best_machine_time = None
        self.best_makespan = float('inf')
    
    def solve(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Run GA to get optimal schedule.
        
        Executes the Genetic Algorithm optimization process to find the best
        schedule for the FJSP problem instance.
        
        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, float]: A tuple containing:
                - job_sequence (np.ndarray): Shape (total_ops,), sequence of job IDs
                  in the order they should be processed
                - machine_sequence (np.ndarray): Shape (total_ops,), assigned machine
                  ID (1-based) for each operation
                - machine_time_sequence (np.ndarray): Shape (total_ops,), processing
                  time for each operation on the assigned machine
                - makespan (float): The makespan (total completion time) of the
                  optimal schedule
        """
        print(f"  Running GA (iterations={self.parm_ga[0]}, pop_size={self.parm_ga[1]})...")
        
        job, machine, machine_time, all_best_individuals, best_ct = new_Multer.ga(
            self.parm_ga,
            self.parm_mk,
            self.parm_fj,
            self.batch_sizes,
            self.priority,
            self.weight,
            self.step,
            self.exchange_ratio,
            schedule_pkl_path="temp/ga_schedule.pkl"  # Temporary path for pkl
        )
        
        self.best_job = job
        self.best_machine = machine
        self.best_machine_time = machine_time
        self.best_makespan = best_ct
        
        print(f"  GA completed. Best makespan: {best_ct:.1f}")
        
        return job, machine, machine_time, best_ct
    
    def get_action_sequence(self) -> List[Tuple[int, int, int]]:
        """Convert GA solution to sequence of actions.
        
        Transforms the GA-optimized schedule into a list of actions that can be
        executed step by step in the environment.
        
        Returns:
            List[Tuple[int, int, int]]: List of actions in execution order.
                Each action is a tuple of (job_id, op_idx, machine_id) where:
                - job_id (int): ID of the job (0-based)
                - op_idx (int): Operation index within the job (0-based)
                - machine_id (int): Machine ID to process the operation (0-based)
        
        Raises:
            ValueError: If solve() has not been called before this method.
        """
        if self.best_job is None:
            raise ValueError("Must call solve() first")
        
        actions = []
        job_op_counter = {}  # Track current operation index for each job
        
        Tmachine = self.parm_mk[0]
        Tmachinetime = self.parm_mk[1]
        machines = self.parm_mk[2]
        start = self.parm_mk[4]
        lenth = self.parm_mk[5]
        
        # rember: cumulative count of operations before each job
        rember = [sum(machines[:i]) for i in range(len(machines))]
        
        for i in range(len(self.best_job)):
            job_id = int(self.best_job[i])
            
            # Get operation index for this job
            if job_id not in job_op_counter:
                job_op_counter[job_id] = 0
            op_idx = job_op_counter[job_id]
            job_op_counter[job_id] += 1
            
            # Get machine id from the solution
            # machine array is 1-based in GA output
            global_op_idx = rember[job_id] + op_idx
            machine_id = int(self.best_machine[global_op_idx]) - 1  # Convert to 0-based
            
            actions.append((job_id, op_idx, machine_id))
        
        return actions


def replay_ga_schedule(parm_mk: List, parm_fj: List, batch_sizes: List[int], 
                       priority: List[int], job_sequence: np.ndarray, 
                       machine_sequence: np.ndarray, extractor: StateFeatureExtractor, 
                       save_full_state: bool = False) -> Tuple[List, Dict]:
    """Replay GA schedule step by step and collect (state, action) pairs.
    
    Simulates the execution of a GA-optimized schedule in the FJSP environment
    and collects training data consisting of state features and corresponding
    actions.
    
    Args:
        parm_mk (List): Machine parameters containing:
            - parm_mk[0]: Tmachine, available machines for each operation
            - parm_mk[1]: Tmachinetime, processing times
            - parm_mk[2]: machines, number of operations per job
            - parm_mk[3]: jobs, job information
            - parm_mk[4]: start, start indices for each job's operations
            - parm_mk[5]: lenth, total number of operations
        parm_fj (List): FJSP parameters [job_num, machine_num, global_select, local_select]
        batch_sizes (List[int]): Batch sizes for each job
        priority (List[int]): Priorities for each job
        job_sequence (np.ndarray): Shape (total_ops,), GA optimal job sequence
            indicating the order of operations to be processed
        machine_sequence (np.ndarray): Shape (total_ops,), GA optimal machine
            sequence (1-based) indicating which machine processes each operation
        extractor (StateFeatureExtractor): State feature extractor instance used
            to convert environment states to feature vectors
        save_full_state (bool, optional): If True, save (features, action, env_state,
            parm_mk) for GNN training. If False, save only (features, action).
            Defaults to False.
    
    Returns:
        Tuple[List, Dict]: A tuple containing:
            - data (List): List of training samples. Each sample is either:
                - (features, action) if save_full_state=False
                - (features, action, state_copy, parm_mk) if save_full_state=True
              where features are extracted state features and action is a tuple
              of (job_id, op_idx, machine_id)
            - result (Dict): Schedule information containing:
                - 'makespan' (float): Total completion time
                - 'num_operations' (int): Number of operations scheduled
                - 'job_sequence' (List[int]): Actual job sequence executed
                - 'machine_sequence' (List[int]): Actual machine sequence (1-based)
                - 'schedule_details' (List[Dict]): Detailed schedule information
                  for each step including step, job_id, operation_index, machine_id,
                  and start_time
    """
    env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
    state = env.reset()
    
    data = []
    job_seq = []
    machine_seq = []
    schedule_details = []
    
    Tmachine = parm_mk[0]
    Tmachinetime = parm_mk[1]
    machines = parm_mk[2]
    start = parm_mk[4]
    lenth = parm_mk[5]
    rember = [sum(machines[:i]) for i in range(len(machines))]
    
    job_op_counter = {}
    step = 0
    done = False
    
    while not done and step < len(job_sequence):
        valid_actions = env.get_valid_actions()
        if not valid_actions:
            break
        
        # Get the action from GA schedule
        job_id = int(job_sequence[step])
        
        if job_id not in job_op_counter:
            job_op_counter[job_id] = 0
        op_idx = job_op_counter[job_id]
        
        # Get machine from GA solution
        global_op_idx = rember[job_id] + op_idx
        
        # Safety check: ensure global_op_idx is within bounds
        if global_op_idx >= len(machine_sequence):
            print(f"Warning: global_op_idx {global_op_idx} out of bounds for machine_sequence length {len(machine_sequence)}")
            print(f"  job_id={job_id}, op_idx={op_idx}, rember[{job_id}]={rember[job_id]}")
            print(f"  step={step}, job_sequence length={len(job_sequence)}")
            # Use a valid action instead - will be handled below
            machine_id = None  # Mark as invalid
        else:
            machine_id = int(machine_sequence[global_op_idx]) - 1  # Convert to 0-based
        
        action = (job_id, op_idx, machine_id)
        
        # Verify action is valid (including bounds check)
        if machine_id is None or action not in valid_actions:
            # If GA's action is not valid in current state, use a valid action
            # This can happen due to timing constraints
            # Find a valid action for the same job if possible
            valid_actions_for_job = [a for a in valid_actions if a[0] == job_id]
            if valid_actions_for_job:
                action = valid_actions_for_job[0]
            else:
                # Pick any valid action
                action = valid_actions[0]
        
        # Extract features and record
        features = extractor.extract(state)
        
        if save_full_state:
            # Save full state for GNN training
            # Create a deep copy of state to avoid reference issues
            state_copy = {k: v.copy() if isinstance(v, list) else v for k, v in state.items()}
            data.append((features, action, state_copy, parm_mk))
        else:
            # Save only features and action (backward compatible)
            data.append((features, action))
        
        job_id, op_idx, machine_id = action
        job_seq.append(int(job_id))
        machine_seq.append(int(machine_id) + 1)
        schedule_details.append({
            'step': step,
            'job_id': int(job_id),
            'operation_index': int(op_idx),
            'machine_id': int(machine_id),
            'start_time': float(env.current_time)
        })
        
        # Note: job_op_counter is already updated at the beginning of the loop
        
        state, _, done, info = env.step(action)
        step += 1
    
    result = {
        'makespan': float(info.get('makespan', 0)),
        'num_operations': len(job_seq),
        'job_sequence': job_seq,
        'machine_sequence': machine_seq,
        'schedule_details': schedule_details
    }
    
    return data, result


def collect_from_file(filepath: str, num_episodes: int = 1, 
                      ga_iterations: int = 30, ga_pop_size: int = 30,
                      save_full_state: bool = False) -> Tuple[List, List[Dict]]:
    """Collect data from single file using GA as expert.
    
    Parses an FJSP instance file, runs GA optimization multiple times,
    and collects training data by replaying the optimal schedules.
    
    Args:
        filepath (str): Path to FJSP instance file (.fjs format)
        num_episodes (int, optional): Number of GA runs. Each run may produce
            different optimal solutions due to GA's stochastic nature.
            Defaults to 1.
        ga_iterations (int, optional): Number of GA iterations per run.
            Defaults to 30.
        ga_pop_size (int, optional): GA population size. Defaults to 30.
        save_full_state (bool, optional): If True, save full state information
            for GNN training. Defaults to False.
    
    Returns:
        Tuple[List, List[Dict]]: A tuple containing:
            - data (List): List of all training samples collected from all
              episodes. Each sample is (features, action) or (features, action,
              state_copy, parm_mk) depending on save_full_state
            - results (List[Dict]): List of result dictionaries for each episode,
              each containing:
                - 'filename' (str): Name of the processed file
                - 'episode' (int): Episode number (1-based)
                - 'ga_makespan' (float): Makespan from GA optimization
                - 'replay_makespan' (float): Makespan from replay simulation
                - 'num_operations' (int): Number of operations scheduled
                - 'num_samples' (int): Number of training samples collected
                - 'job_sequence' (List[int]): Job sequence from replay
                - 'machine_sequence' (List[int]): Machine sequence from replay
                - 'schedule_details' (List[Dict]): Detailed schedule information
                - 'timestamp' (str): ISO format timestamp of collection
    """
    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
    extractor = StateFeatureExtractor()
    
    data = []
    results = []
    filename = os.path.basename(filepath).replace('.fjs', '')
    
    print(f"\nProcessing {filename}...")
    
    for episode in range(num_episodes):
        # Create GA expert with appropriate parameters based on problem size
        job_num = parm_fj[0]
        machine_num = parm_fj[1]
        total_ops = sum(parm_mk[2])
        
        # Adjust GA parameters based on problem size
        if total_ops <= 50:
            iterations = min(ga_iterations, 20)
            pop_size = min(ga_pop_size, 20)
        elif total_ops <= 100:
            iterations = ga_iterations
            pop_size = ga_pop_size
        else:
            iterations = max(ga_iterations, 50)
            pop_size = max(ga_pop_size, 50)
        
        # Use single subpopulation for faster execution during data collection
        expert = GAExpert(
            parm_mk, parm_fj, batch_sizes, priority,
            iterations=iterations,
            pop_size=pop_size,
            crossover_prob=0.9,
            mutation_prob=0.4,
            subpopulations=1,  # Use single subpopulation for speed
            exchange_iterations=0  # No exchange needed with single subpopulation
        )
        
        # Run GA to get optimal schedule
        job_seq, machine_seq, machine_time_seq, makespan = expert.solve()
        
        # Replay the schedule to collect (state, action) pairs
        episode_data, episode_result = replay_ga_schedule(
            parm_mk, parm_fj, batch_sizes, priority,
            job_seq, machine_seq, extractor,
            save_full_state=save_full_state
        )
        
        data.extend(episode_data)
        
        result = {
            'filename': filename,
            'episode': episode + 1,
            'ga_makespan': float(makespan),
            'replay_makespan': episode_result['makespan'],
            'num_operations': episode_result['num_operations'],
            'num_samples': len(episode_data),
            'job_sequence': episode_result['job_sequence'],
            'machine_sequence': episode_result['machine_sequence'],
            'schedule_details': episode_result['schedule_details'],
            'timestamp': datetime.now().isoformat()
        }
        results.append(result)
        
        print(f"  Episode {episode+1}: GA={makespan:.1f}, Replay={episode_result['makespan']:.1f}, Samples={len(episode_data)}")
    
    return data, results


def main() -> None:
    """Main data collection using GA as expert.
    
    Iterates through all configured training data sources, processes each FJSP
    instance file, runs GA optimization, and collects training data. Saves
    the collected data and generates visualization statistics.
    
    Returns:
        None
    """
    print("="*70)
    print("Collecting Expert Data using GA")
    print("="*70)
    
    all_data = []
    all_results = []
    stats = {}
    
    for source_name, source_path in config.TRAIN_SOURCES.items():
        if not os.path.exists(source_path):
            print(f"\nSkipping {source_name}: not found")
            continue
        
        print(f"\n{'='*70}")
        print(f"Processing source: {source_name}")
        print(f"Path: {source_path}")
        print(f"{'='*70}")
        
        files = [f for f in os.listdir(source_path) if f.endswith('.fjs')]
        print(f"Found {len(files)} files")
        
        # Limit files per source for efficiency
        files = files[:15]  # Process up to 15 files per source
        
        source_data = []
        source_results = []
        
        for filename in files:
            filepath = os.path.join(source_path, filename)
            
            try:
                # Use fewer episodes per file since GA is slower but higher quality
                file_data, file_results = collect_from_file(
                    filepath, 
                    num_episodes=2,  # 2 GA runs per file
                    ga_iterations=30,
                    ga_pop_size=30
                )
                source_data.extend(file_data)
                source_results.extend(file_results)
                print(f"  Total: {len(file_data)} samples")
            except Exception as e:
                print(f"  Error: {e}")
                import traceback
                traceback.print_exc()
        
        all_data.extend(source_data)
        all_results.extend(source_results)
        
        if source_results:
            avg_makespan = np.mean([r['ga_makespan'] for r in source_results])
            stats[source_name] = {
                'files': len(files),
                'episodes': len(source_results),
                'samples': len(source_data),
                'avg_ga_makespan': float(avg_makespan),
                'avg_replay_makespan': float(np.mean([r['replay_makespan'] for r in source_results]))
            }
    
    # Save data
    print(f"\n{'='*70}")
    print("Saving collected data...")
    print(f"{'='*70}")
    
    save_pickle(all_data, os.path.join(config.TRAIN_DATA_DIR, 'expert_data.pkl'))
    
    # Save JSON results
    json_path = os.path.join(config.TRAIN_DATA_DIR, 'expert_results.json')
    with open(json_path, 'w') as f:
        json.dump({
            'expert_type': 'GA',
            'stats': stats,
            'total_samples': len(all_data),
            'total_episodes': len(all_results),
            'results': all_results[:50]  # Save first 50 for reference
        }, f, indent=2)
    print(f"Results saved to {json_path}")
    
    # Visualization
    visualize_collection_stats(stats)
    
    print(f"\n{'='*70}")
    print(f"Data collection complete!")
    print(f"Total samples: {len(all_data)} from {len(all_results)} GA runs")
    print(f"{'='*70}")


def visualize_collection_stats(stats: Dict[str, Dict]) -> None:
    """Visualize data collection statistics.
    
    Creates a 2x2 subplot visualization showing samples per source,
    GA runs per source, average makespan, and files processed per source.
    Saves the visualization to the configured visualization directory.
    
    Args:
        stats (Dict[str, Dict]): Statistics dictionary where keys are source names
            and values are dictionaries containing:
            - 'files' (int): Number of files processed
            - 'episodes' (int): Number of GA runs
            - 'samples' (int): Number of samples collected
            - 'avg_ga_makespan' (float): Average GA makespan
            - 'avg_replay_makespan' (float): Average replay makespan
    
    Returns:
        None
    """
    try:
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        sources = list(stats.keys())
        
        # Samples per source
        samples = [stats[s]['samples'] for s in sources]
        axes[0, 0].bar(sources, samples, color='steelblue')
        axes[0, 0].set_ylabel('Samples')
        axes[0, 0].set_title('Samples per Source')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Episodes per source
        episodes = [stats[s]['episodes'] for s in sources]
        axes[0, 1].bar(sources, episodes, color='coral')
        axes[0, 1].set_ylabel('GA Runs')
        axes[0, 1].set_title('GA Runs per Source')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Average makespan (GA)
        ga_makespans = [stats[s]['avg_ga_makespan'] for s in sources]
        axes[1, 0].bar(sources, ga_makespans, color='green', alpha=0.7, label='GA')
        axes[1, 0].set_ylabel('Average Makespan')
        axes[1, 0].set_title('Average GA Makespan per Source')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Files processed
        files = [stats[s]['files'] for s in sources]
        axes[1, 1].bar(sources, files, color='purple', alpha=0.7)
        axes[1, 1].set_ylabel('Files')
        axes[1, 1].set_title('Files Processed per Source')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(config.VIZ_DATA_DIR, 'collection_stats.png'))
        print(f"Visualization saved to {config.VIZ_DATA_DIR}/collection_stats.png")
    except Exception as e:
        print(f"Visualization error: {e}")


if __name__ == '__main__':
    main()
