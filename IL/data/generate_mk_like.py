"""
Generate MK-like random FJS instances.
根据 Brandimarte(mk) 数据统计分布，随机生成规模相似的训练实例。
"""
import os
import random
import argparse
import json
from pathlib import Path

import numpy as np
def parse_fjs_distribution(filepath: str):
    with open(filepath, "r", encoding="utf-8") as f:
        lines = [x.strip() for x in f.readlines() if x.strip()]

    job_num, machine_num = map(int, lines[0].split()[:2])
    ops_per_job = []
    options_per_op = []
    proc_times = []

    for i in range(job_num):
        arr = [int(float(x)) for x in lines[i + 1].split()]
        idx = 0
        num_ops = arr[idx]
        idx += 1
        ops_per_job.append(num_ops)

        for _ in range(num_ops):
            num_options = arr[idx]
            idx += 1
            options_per_op.append(num_options)
            for _ in range(num_options):
                _machine_id = arr[idx]
                proc = arr[idx + 1]
                idx += 2
                proc_times.append(max(1, int(proc)))

    return {
        "job_num": job_num,
        "machine_num": machine_num,
        "ops_per_job": ops_per_job,
        "options_per_op": options_per_op,
        "proc_times": proc_times,
    }


def sample_from(values):
    return int(random.choice(values))


def build_one_instance(stats):
    job_num = sample_from(stats["job_nums"])
    machine_num = sample_from(stats["machine_nums"])
    machine_num = max(2, machine_num)

    lines = [f"{job_num} {machine_num}"]
    for _ in range(job_num):
        num_ops = max(1, sample_from(stats["ops_per_job"]))
        row = [str(num_ops)]
        for _ in range(num_ops):
            num_options = max(1, min(machine_num, sample_from(stats["options_per_op"])))
            machine_ids = random.sample(range(1, machine_num + 1), k=num_options)
            row.append(str(num_options))
            for m in machine_ids:
                p = max(1, sample_from(stats["proc_times"]))
                row.extend([str(m), str(p)])
        lines.append(" ".join(row))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Generate MK-like random FJS dataset")
    parser.add_argument("--mk_dir", default="FJSP/Brandimarte", help="Reference mk dataset directory")
    parser.add_argument("--output_dir", default="FJSP/MKLike", help="Output directory for generated .fjs files")
    parser.add_argument("--num_instances", type=int, default=60, help="How many instances to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    mk_dir = Path(args.mk_dir).as_posix()
    output_dir = Path(args.output_dir).as_posix()
    os.makedirs(output_dir, exist_ok=True)

    mk_files = sorted([f"{mk_dir}/{x}" for x in os.listdir(mk_dir) if x.endswith(".fjs") and x.startswith("mk")])
    if len(mk_files) == 0:
        raise FileNotFoundError(f"No mk files found in {mk_dir}")

    stats = {
        "job_nums": [],
        "machine_nums": [],
        "ops_per_job": [],
        "options_per_op": [],
        "proc_times": [],
    }

    for fp in mk_files:
        d = parse_fjs_distribution(fp)
        stats["job_nums"].append(d["job_num"])
        stats["machine_nums"].append(d["machine_num"])
        stats["ops_per_job"].extend(d["ops_per_job"])
        stats["options_per_op"].extend(d["options_per_op"])
        stats["proc_times"].extend(d["proc_times"])

    manifest = {
        "mk_dir": mk_dir,
        "output_dir": output_dir,
        "num_instances": int(args.num_instances),
        "seed": int(args.seed),
        "reference_files": [Path(x).name for x in mk_files],
        "distribution": {
            "job_num_min": int(min(stats["job_nums"])),
            "job_num_max": int(max(stats["job_nums"])),
            "machine_num_min": int(min(stats["machine_nums"])),
            "machine_num_max": int(max(stats["machine_nums"])),
            "ops_per_job_mean": float(np.mean(stats["ops_per_job"])),
            "options_per_op_mean": float(np.mean(stats["options_per_op"])),
            "proc_time_mean": float(np.mean(stats["proc_times"])),
        },
    }

    for i in range(1, int(args.num_instances) + 1):
        content = build_one_instance(stats)
        out_path = f"{output_dir}/mk_like_{i:03d}.fjs"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(content)

    with open(f"{output_dir}/manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"Generated {args.num_instances} instances to {output_dir}")
    print(f"Manifest: {output_dir}/manifest.json")


if __name__ == "__main__":
    main()
