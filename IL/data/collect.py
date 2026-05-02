"""
Expert Data Collection using GA as Expert
Collects (state, action) pairs from GA-optimal schedules
"""
import os
import sys
from pathlib import Path
DATA_DIR = Path(__file__).parent
IL_DIR = DATA_DIR.parent
PROJECT_DIR = IL_DIR.parent
sys.path.insert(0, IL_DIR.as_posix())
sys.path.insert(0, (PROJECT_DIR / 'GA').as_posix())

import numpy as np
import json
import time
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
    
    def solve(self, save_viz: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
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
            schedule_pkl_path=None,  # 采集阶段不生成临时甘特图pkl
            save_viz=save_viz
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
                       save_full_state: bool = False,
                       perturbation_prob: float = 0.0) -> Tuple[List, Dict]:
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
    
    # Track which operations have been scheduled (for priority-based selection)
    scheduled_ops = set()  # Set of (job_id, op_idx) tuples
    
    step = 0
    done = False
    
    def _to_action3(a):
        """兼容(valid_action)4元组与(action)3元组，统一转为3元组。"""
        return tuple(a[:3]) if isinstance(a, (list, tuple)) and len(a) >= 3 else a
    
    while not done:
        valid_actions = env.get_valid_actions()
        
        # If no valid actions, advance time until some operations become eligible.
        # env.step() has similar internal logic, but we need to handle it here
        # since we check valid_actions before calling step().
        while not valid_actions and env.scheduled_count < env.total_operations:
            ready_times = [t for t in env.job_ready_time if t > env.current_time]
            if not ready_times:
                break
            env.current_time = min(ready_times)
            env._update_eligible_operations()
            valid_actions = env.get_valid_actions()
        
        if not valid_actions:
            break
        
        # Priority-based action selection from GA schedule:
        # Scan job_sequence in order and pick the first operation that is
        # currently eligible (in valid_actions) and not yet scheduled.
        action = None
        for candidate_job_id in job_sequence:
            candidate_job_id = int(candidate_job_id)
            candidate_op_idx = env.job_progress[candidate_job_id]
            
            # Skip if this operation is already scheduled
            if (candidate_job_id, candidate_op_idx) in scheduled_ops:
                continue
            
            # Get the machine from GA solution
            global_op_idx = rember[candidate_job_id] + candidate_op_idx
            if global_op_idx >= len(machine_sequence):
                continue
            candidate_machine_id = int(machine_sequence[global_op_idx]) - 1
            
            candidate_action = (candidate_job_id, candidate_op_idx, candidate_machine_id)
            
            # Check if this action is valid in current state
            if any(_to_action3(va) == candidate_action for va in valid_actions):
                action = candidate_action
                break
        
        # Fallback: if no GA action is eligible, pick the first valid action
        if action is None:
            action = _to_action3(valid_actions[0])
        
        # 数据增强：以一定概率随机选择非最优动作，增加数据多样性
        if perturbation_prob > 0.0 and len(valid_actions) > 1:
            import random
            if random.random() < perturbation_prob:
                # 随机选择一个不同的valid action
                other_actions = [_to_action3(a) for a in valid_actions if _to_action3(a) != action]
                if other_actions:
                    action = random.choice(other_actions)
        
        job_id, op_idx, machine_id = action
        scheduled_ops.add((job_id, op_idx))
        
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
        
        job_seq.append(int(job_id))
        machine_seq.append(int(machine_id) + 1)
        schedule_details.append({
            'step': step,
            'job_id': int(job_id),
            'operation_index': int(op_idx),
            'machine_id': int(machine_id),
            'start_time': float(env.current_time)
        })
        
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
                      ga_iterations: Optional[int] = None, ga_pop_size: Optional[int] = None,
                      save_full_state: bool = False,
                      quality_filter_percentile: Optional[float] = None,
                      perturbation_prob: Optional[float] = None) -> Tuple[List, List[Dict]]:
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
        quality_filter_percentile (float, optional): Only keep episodes with
            makespan in the bottom N percentile (lower is better). 
            100.0 means no filtering. Defaults to 100.0.
        perturbation_prob (float, optional): Probability of randomly selecting
            a non-optimal action to increase data diversity. Defaults to 0.0.
    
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
    # 从配置读取可选参数，消除硬编码
    if ga_iterations is None:
        ga_iterations = config.GA_ITERATIONS
    if ga_pop_size is None:
        ga_pop_size = config.GA_POP_SIZE
    if quality_filter_percentile is None:
        quality_filter_percentile = config.COLLECTION_QUALITY_FILTER_PERCENTILE
    if perturbation_prob is None:
        perturbation_prob = config.COLLECTION_PERTURBATION_PROB

    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
    extractor = StateFeatureExtractor()
    
    all_episode_data = []
    all_makespans = []
    results = []
    filename = os.path.basename(filepath).replace('.fjs', '')
    
    print(f"\nProcessing {filename}...")
    
    # 第一阶段：收集所有episode数据
    for episode in range(num_episodes):
        episode_start_time = time.time()
        # Create GA expert with appropriate parameters based on problem size
        job_num = parm_fj[0]
        machine_num = parm_fj[1]
        total_ops = sum(parm_mk[2])
        
        # Adjust GA parameters based on problem size
        if total_ops <= config.GA_SMALL_INSTANCE_THRESHOLD:
            iterations = min(ga_iterations, config.GA_SMALL_INSTANCE_MAX_ITER)
            pop_size = min(ga_pop_size, config.GA_SMALL_INSTANCE_MAX_POP)
        elif total_ops <= config.GA_MEDIUM_INSTANCE_THRESHOLD:
            iterations = ga_iterations
            pop_size = ga_pop_size
        else:
            iterations = max(ga_iterations, config.GA_LARGE_INSTANCE_MIN_ITER)
            pop_size = max(ga_pop_size, config.GA_LARGE_INSTANCE_MIN_POP)
        
        expert = GAExpert(
            parm_mk, parm_fj, batch_sizes, priority,
            iterations=iterations,
            pop_size=pop_size,
            crossover_prob=config.GA_CROSSOVER_PROB,
            mutation_prob=config.GA_MUTATION_PROB,
            subpopulations=config.GA_COLLECTION_SUBPOPULATIONS,
            exchange_iterations=config.GA_COLLECTION_EXCHANGE_ITERATIONS
        )
        
        # Run GA to get optimal schedule (disable viz during data collection)
        job_seq, machine_seq, machine_time_seq, makespan = expert.solve(save_viz=False)
        
        # Replay the schedule to collect (state, action) pairs
        episode_data, episode_result = replay_ga_schedule(
            parm_mk, parm_fj, batch_sizes, priority,
            job_seq, machine_seq, extractor,
            save_full_state=save_full_state,
            perturbation_prob=perturbation_prob
        )
        
        all_episode_data.append(episode_data)
        all_makespans.append(episode_result['makespan'])
        
        result = {
            'filename': filename,
            'episode': episode + 1,
            'ga_makespan': float(makespan),
            'replay_makespan': episode_result['makespan'],
            'makespan_delta': float(episode_result['makespan'] - makespan),
            'num_operations': episode_result['num_operations'],
            'num_samples': len(episode_data),
            'job_sequence': episode_result['job_sequence'],
            'machine_sequence': episode_result['machine_sequence'],
            'schedule_details': episode_result['schedule_details'],
            'episode_seconds': float(time.time() - episode_start_time),
            'timestamp': datetime.now().isoformat()
        }
        results.append(result)
        
        print(
            f"  Episode {episode+1}: GA={makespan:.1f}, Replay={episode_result['makespan']:.1f}, "
            f"Delta={episode_result['makespan'] - makespan:+.1f}, Samples={len(episode_data)}, "
            f"Time={result['episode_seconds']:.1f}s"
        )
    
    # 第二阶段：质量过滤
    if quality_filter_percentile < 100.0 and len(all_makespans) > 0:
        threshold = np.percentile(all_makespans, quality_filter_percentile)
        print(f"  Quality filter: keeping episodes with makespan <= {threshold:.1f} (bottom {quality_filter_percentile}%)")
        
        data = []
        kept_count = 0
        for episode_data, makespan in zip(all_episode_data, all_makespans):
            if makespan <= threshold:
                data.extend(episode_data)
                kept_count += 1
        print(f"  Kept {kept_count}/{num_episodes} episodes, total samples: {len(data)}")
    else:
        data = []
        for episode_data in all_episode_data:
            data.extend(episode_data)
    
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

    # 运行目录：统一保存到当前脚本目录下 result/{timestamp}
    script_dir = DATA_DIR.as_posix()
    output_root = f"{script_dir}/result"
    output_dir = output_root
    if config.COLLECTION_USE_TIMESTAMP_SUBDIR:
        run_id = datetime.now().strftime(config.COLLECTION_TIMESTAMP_FORMAT)
        output_dir = f"{output_root}/{run_id}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    all_data = []
    all_results = []
    stats = {}
    min_samples_required = max(0, int(config.MIN_SAMPLES_REQUIRED))
    save_interval = max(0, int(config.SAVE_INTERVAL))
    next_checkpoint_at = save_interval if save_interval > 0 else None
    stop_early = False
    
    for source_name, source_path in config.TRAIN_SOURCES.items():
        if stop_early:
            break
        if not os.path.exists(source_path):
            print(f"\nSkipping {source_name}: not found")
            continue
        
        print(f"\n{'='*70}")
        print(f"Processing source: {source_name}")
        print(f"Path: {source_path}")
        print(f"{'='*70}")
        
        files = [f for f in os.listdir(source_path) if f.endswith('.fjs')]
        print(f"Found {len(files)} files")
        
        # 根据配置限制文件数量（0表示全部）
        max_files = config.MAX_FILES_PER_SOURCE
        if max_files > 0:
            files = files[:max_files]
        
        source_data = []
        source_results = []
        
        for filename in files:
            filepath = f"{source_path}/{filename}"
            
            try:
                # 从config读取GA参数
                file_data, file_results = collect_from_file(
                    filepath, 
                    num_episodes=config.NUM_EPISODES,
                    ga_iterations=config.GA_ITERATIONS,
                    ga_pop_size=config.GA_POP_SIZE,
                    save_full_state=True,
                    quality_filter_percentile=config.COLLECTION_QUALITY_FILTER_PERCENTILE,
                    perturbation_prob=config.COLLECTION_PERTURBATION_PROB
                )
                source_data.extend(file_data)
                source_results.extend(file_results)
                print(f"  Total: {len(file_data)} samples")

                # 按样本数量间隔保存checkpoint（save_interval > 0时启用）
                if next_checkpoint_at is not None:
                    while len(all_data) + len(source_data) >= next_checkpoint_at:
                        checkpoint_path = f"{output_dir}/expert_data_checkpoint.pkl"
                        save_pickle(all_data + source_data, checkpoint_path)
                        print(
                            f"  [Checkpoint] Reached {next_checkpoint_at} samples, "
                            f"saved to expert_data_checkpoint.pkl"
                        )
                        next_checkpoint_at += save_interval

                # 达到最小样本要求后提前结束整个采集流程
                current_total = len(all_data) + len(source_data)
                if min_samples_required > 0 and current_total >= min_samples_required:
                    print(
                        f"  Reached min_samples_required={min_samples_required} "
                        f"(current={current_total}), stop collecting early."
                    )
                    stop_early = True
                    break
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
        
        # 中间保存：每处理完一个数据源就保存一次（兼容原逻辑）
        if all_data:
            checkpoint_path = f"{output_dir}/expert_data_checkpoint.pkl"
            save_pickle(all_data, checkpoint_path)
            print(f"  [Checkpoint] Saved {len(all_data)} samples to expert_data_checkpoint.pkl")

    if min_samples_required > 0 and len(all_data) < min_samples_required:
        print(
            f"Warning: min_samples_required={min_samples_required} not reached, "
            f"collected={len(all_data)}."
        )
    
    # Save data
    print(f"\n{'='*70}")
    print("Saving collected data...")
    print(f"{'='*70}")
    
    data_path = f"{output_dir}/expert_data.pkl"
    save_pickle(all_data, data_path)
    
    # Save JSON results
    json_path = f"{output_dir}/expert_results.json"
    with open(json_path, 'w') as f:
        json.dump({
            'expert_type': 'GA',
            'stats': stats,
            'total_samples': len(all_data),
            'total_episodes': len(all_results),
            'results': all_results[:config.COLLECTION_RESULTS_LIMIT]
        }, f, indent=2)
    print(f"Results saved to {json_path}")

    # 保存配置快照，保障复现
    if config.COLLECTION_SAVE_CONFIG_SNAPSHOT:
        snapshot_path = f"{output_dir}/config_snapshot.json"
        with open(snapshot_path, 'w', encoding='utf-8') as f:
            json.dump(config.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"Config snapshot saved to {snapshot_path}")

    # 保存最新一次采集目录指针，便于训练自动发现最新数据
    latest_run_path = f"{output_root}/latest_collection_dir.txt"
    with open(latest_run_path, 'w', encoding='utf-8') as f:
        f.write(output_dir)
    
    # 删除中间检查点
    checkpoint_path = f"{output_dir}/expert_data_checkpoint.pkl"
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print("Removed checkpoint file")
    
    # Visualization (save into current run directory)
    visualize_collection_stats(stats, output_dir)
    
    print(f"\n{'='*70}")
    print(f"Data collection complete!")
    print(f"Total samples: {len(all_data)} from {len(all_results)} GA runs")
    if all_results:
        ga_vals = [r['ga_makespan'] for r in all_results]
        replay_vals = [r['replay_makespan'] for r in all_results]
        deltas = [r['makespan_delta'] for r in all_results]
        durations = [r['episode_seconds'] for r in all_results]
        print(
            f"GA mean={np.mean(ga_vals):.2f}, Replay mean={np.mean(replay_vals):.2f}, "
            f"Delta mean={np.mean(deltas):+.2f}, Delta p95={np.percentile(deltas,95):+.2f}"
        )
        print(
            f"Episode time mean={np.mean(durations):.2f}s, max={np.max(durations):.2f}s, "
            f"min={np.min(durations):.2f}s"
        )
    print(f"Artifacts saved to: {output_dir}")
    print(f"{'='*70}")


def visualize_collection_stats(stats: Dict[str, Dict], output_dir: str) -> None:
    """Visualize data collection statistics.
    
    Creates a 2x2 subplot visualization showing samples per source,
    GA runs per source, average makespan, and files processed per source.
    Saves the visualization to current collection run directory.
    
    Args:
        stats (Dict[str, Dict]): Statistics dictionary where keys are source names
            and values are dictionaries containing:
            - 'files' (int): Number of files processed
            - 'episodes' (int): Number of GA runs
            - 'samples' (int): Number of samples collected
            - 'avg_ga_makespan' (float): Average GA makespan
            - 'avg_replay_makespan' (float): Average replay makespan
        output_dir (str): Current timestamp run directory for this collection.
    
    Returns:
        None
    """
    try:
        import matplotlib.pyplot as plt
        os.makedirs(output_dir, exist_ok=True)
        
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
        plot_name = getattr(config, 'COLLECTION_STATS_FILENAME', 'collection_stats.png')
        plot_path = f"{output_dir}/{plot_name}"
        plt.savefig(plot_path)
        print(f"Visualization saved to {plot_path}")
    except Exception as e:
        print(f"Visualization error: {e}")


if __name__ == '__main__':
    main()
