"""
Utility functions for FJSP Imitation Learning
"""
import os
import sys
import numpy as np
import random
import pickle
import json
from typing import List, Tuple, Dict, Any, Optional

sys.path.insert(0, 'GA')


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility.

    Sets the random seed for Python's random module, NumPy, and PyTorch
    (if available) to ensure reproducible results across runs.

    Args:
        seed: Random seed value. Defaults to 42.

    Returns:
        None
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_pickle(data: Any, filepath: str) -> None:
    """Save data to pickle file.

    Serializes Python objects to a pickle file. Creates the directory
    structure if it doesn't exist.

    Args:
        data: Python object to be serialized and saved.
        filepath: Path to the output pickle file.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    print(f"Saved to {filepath}")


def load_pickle(filepath: str) -> Any:
    """Load data from pickle file.

    Deserializes Python objects from a pickle file.

    Args:
        filepath: Path to the pickle file to load.

    Returns:
        The deserialized Python object.
    """
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def save_json(data: Any, filepath: str) -> None:
    """Save data to JSON file.

    Serializes Python objects to a JSON file with indentation.
    Creates the directory structure if it doesn't exist.

    Args:
        data: Python object to be serialized (must be JSON serializable).
        filepath: Path to the output JSON file.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Saved to {filepath}")


def load_json(filepath: str) -> Any:
    """Load data from JSON file.

    Deserializes Python objects from a JSON file.

    Args:
        filepath: Path to the JSON file to load.

    Returns:
        The deserialized Python object (typically dict or list).
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def parse_fjs_file(
    filepath: str,
    global_select: float = 0.2,
    local_select: float = 0.2
) -> Tuple[List[Any], List[Any], List[int], List[int]]:
    """Parse FJSP file to parameters.

    Reads and parses a Flexible Job Shop Scheduling Problem (FJSP) instance
    file in the standard format. Extracts job information, machine assignments,
    processing times, and constructs the necessary parameter arrays.

    Args:
        filepath: Path to the FJSP instance file.
        global_select: Global selection parameter. Defaults to 0.2.
        local_select: Local selection parameter. Defaults to 0.2.

    Returns:
        A tuple containing:
        - parm_mk: List containing [Tmachine, Tmachinetime, machines, work, start, lenth]
            - Tmachine (np.ndarray): Machine assignment matrix, shape (job_num, max_width)
            - Tmachinetime (np.ndarray): Processing time matrix, shape (job_num, max_width)
            - machines (List[int]): Number of operations per job
            - work (List[int]): Job index for each operation
            - start (List[List[int]]): Start indices for each operation's options
            - lenth (List[List[int]]): Number of machine options per operation
        - parm_fj: List containing [job_num, machine_num, global_select, local_select]
            - job_num (int): Total number of jobs
            - machine_num (int): Total number of machines
            - global_select (float): Global selection parameter
            - local_select (float): Local selection parameter
        - batch_sizes (List[int]): Batch size for each job (all set to 1)
        - priority (List[int]): Priority for each job (all set to 0)
    """
    with open(filepath, 'r') as f:
        lines = f.readlines()

    parsed_data = []
    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
        parsed_data.append([float(x) if '.' in x else int(x) for x in parts])

    header = parsed_data[0]
    job_num = int(header[0])
    machine_num = int(header[1])

    Tmachine_list = []
    Tmachinetime_list = []
    lenth = []
    start = []
    machines = []
    work = []
    max_width = 0

    for i in range(job_num):
        job_data = parsed_data[i + 1]
        num_ops = int(job_data[0])
        machines.append(num_ops)

        idx = 1
        mac_flat = []
        mact_flat = []
        op_lengths = []
        op_starts = []
        current_start = 0

        for j in range(num_ops):
            num_options = int(job_data[idx])
            op_lengths.append(num_options)
            idx += 1

            for _ in range(num_options):
                mac_flat.append(int(job_data[idx]))
                mact_flat.append(float(job_data[idx + 1]))
                idx += 2

            current_start += num_options
            op_starts.append(current_start)
            work.append(i)

        lenth.append(op_lengths)
        start.append(op_starts)
        Tmachine_list.append(mac_flat)
        Tmachinetime_list.append(mact_flat)
        max_width = max(max_width, len(mac_flat))

    Tmachine = np.zeros((job_num, max_width))
    Tmachinetime = np.zeros((job_num, max_width))
    for i in range(job_num):
        s = len(Tmachine_list[i])
        Tmachine[i, :s] = Tmachine_list[i]
        Tmachinetime[i, :s] = Tmachinetime_list[i]

    parm_mk = [Tmachine, Tmachinetime, machines, work, start, lenth]
    batch_sizes = [1] * job_num
    priority = [0] * job_num
    parm_fj = [job_num, machine_num, global_select, local_select]

    return parm_mk, parm_fj, batch_sizes, priority


def format_time(seconds: float) -> str:
    """Format seconds to readable time string.

    Converts a duration in seconds to a human-readable format showing
    hours, minutes, and seconds as appropriate.

    Args:
        seconds: Time duration in seconds.

    Returns:
        Formatted time string (e.g., "2h 30m 45s", "30m 45s", or "45s").
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"
