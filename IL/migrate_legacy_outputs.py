"""
Migrate legacy output files into unified timestamped result directories.

Non-destructive by default: copy first, keep originals.
Use --move to move files/directories.
"""
import argparse
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def pjoin(*parts: str) -> str:
    return Path(*parts).as_posix()


def copy_or_move(src: str, dst: str, do_move: bool) -> str:
    ensure_dir(Path(dst).parent.as_posix())
    if os.path.isdir(src):
        if do_move:
            shutil.move(src, dst)
            return "moved_dir"
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        return "copied_dir"
    else:
        if do_move:
            shutil.move(src, dst)
            return "moved_file"
        shutil.copy2(src, dst)
        return "copied_file"


def add_task(tasks: List[Tuple[str, str]], src: str, dst: str):
    if os.path.exists(src):
        tasks.append((src, dst))


def main():
    parser = argparse.ArgumentParser(description="Migrate legacy IL outputs")
    parser.add_argument("--move", action="store_true", help="Move instead of copy")
    parser.add_argument("--dry_run", action="store_true", help="Only print plan")
    parser.add_argument(
        "--update_latest",
        action="store_true",
        help="Also update latest_*_dir.txt pointers to migration directories",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).parent.as_posix()
    result_root = pjoin(script_dir, "result")
    data_result_root = pjoin(script_dir, "data", "result")
    ensure_dir(result_root)
    ensure_dir(data_result_root)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    migration_tag = f"legacy_migration_{run_id}"

    train_dst_root = pjoin(result_root, "train", migration_tag)
    eval_dst_root = pjoin(result_root, "eval", migration_tag)
    ablation_dst_root = pjoin(result_root, "ablation", migration_tag)
    data_dst_root = pjoin(data_result_root, migration_tag)

    tasks: List[Tuple[str, str]] = []

    # 1) Legacy train outputs: IL/models/*
    legacy_models = pjoin(script_dir, "models")
    if os.path.isdir(legacy_models):
        for name in os.listdir(legacy_models):
            src = pjoin(legacy_models, name)
            dst = pjoin(train_dst_root, "models", name)
            add_task(tasks, src, dst)

    # 2) Legacy eval outputs: IL/results/*.json/png (exclude ablation dir)
    legacy_results = pjoin(script_dir, "results")
    if os.path.isdir(legacy_results):
        for name in os.listdir(legacy_results):
            src = pjoin(legacy_results, name)
            if name == "ablation":
                continue
            dst = pjoin(eval_dst_root, name)
            add_task(tasks, src, dst)

    # 3) Legacy ablation outputs: IL/results/ablation/*
    legacy_ablation = pjoin(script_dir, "results", "ablation")
    if os.path.isdir(legacy_ablation):
        for name in os.listdir(legacy_ablation):
            src = pjoin(legacy_ablation, name)
            dst = pjoin(ablation_dst_root, name)
            add_task(tasks, src, dst)

    # 4) Legacy visualizations
    legacy_viz = pjoin(script_dir, "visualizations")
    if os.path.isdir(legacy_viz):
        eval_viz = pjoin(legacy_viz, "eval")
        data_viz = pjoin(legacy_viz, "data")
        add_task(tasks, eval_viz, pjoin(eval_dst_root, "visualizations_eval"))
        add_task(tasks, data_viz, pjoin(data_dst_root, "visualizations_data"))

    # 5) Legacy data timestamp dirs: IL/data/YYYYMMDD_HHMMSS
    data_dir = pjoin(script_dir, "data")
    if os.path.isdir(data_dir):
        for name in os.listdir(data_dir):
            src = pjoin(data_dir, name)
            if re.fullmatch(r"\d{8}_\d{6}", name) and os.path.isdir(src):
                dst = pjoin(data_result_root, name)
                add_task(tasks, src, dst)
        # root-level legacy data files
        for fname in ["expert_data.pkl", "expert_results.json", "config_snapshot.json"]:
            src = pjoin(data_dir, fname)
            dst = pjoin(data_dst_root, fname)
            add_task(tasks, src, dst)

    manifest: Dict[str, object] = {
        "run_id": run_id,
        "mode": "move" if args.move else "copy",
        "dry_run": bool(args.dry_run),
        "task_count": len(tasks),
        "tasks": [{"src": s, "dst": d} for s, d in tasks],
        "executed": [],
        "errors": [],
    }

    if args.dry_run:
        print(f"[DRY RUN] planned tasks: {len(tasks)}")
        for s, d in tasks:
            print(f"  {s} -> {d}")
        return

    for src, dst in tasks:
        try:
            action = copy_or_move(src, dst, args.move)
            manifest["executed"].append({"src": src, "dst": dst, "action": action})
        except Exception as e:
            manifest["errors"].append({"src": src, "dst": dst, "error": str(e)})

    # Optional: update latest pointers
    if args.update_latest:
        ensure_dir(pjoin(result_root, "train"))
        ensure_dir(pjoin(result_root, "eval"))
        ensure_dir(data_result_root)
        with open(pjoin(result_root, "train", "latest_train_dir.txt"), "w", encoding="utf-8") as f:
            f.write(train_dst_root)
        with open(pjoin(result_root, "eval", "latest_eval_dir.txt"), "w", encoding="utf-8") as f:
            f.write(eval_dst_root)
        with open(pjoin(script_dir, "data", "latest_collection_dir.txt"), "w", encoding="utf-8") as f:
            f.write(data_dst_root)

    # Save migration report
    report_dir = pjoin(result_root, "migration", migration_tag)
    ensure_dir(report_dir)
    report_path = pjoin(report_dir, "migration_manifest.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("=" * 70)
    print(f"Migration finished. tasks={len(tasks)} errors={len(manifest['errors'])}")
    print(f"Report: {report_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
