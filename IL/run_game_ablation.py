"""
Run PPO game-theory ablations and export paper-ready tables.

This script:
1) Temporarily edits IL/config.json for each experiment;
2) Runs training + evaluation;
3) Saves model/eval artifacts into one timestamped directory;
4) Exports CSV (and optional Excel) summary tables.
"""
import argparse
import copy
import csv
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


EXPERIMENTS: Dict[str, Dict[str, object]] = {
    # Pure PPO baseline (no intrinsic, no game)
    "ppo_base": {
        "ppo.intrinsic_reward_coef": 0.0,
        "ppo.game_reward_enabled": False,
        "ppo.exploration_temperature": 1.0,
    },
    # PPO + GNN novelty intrinsic reward
    "ppo_intrinsic": {
        "ppo.intrinsic_reward_coef": 0.08,
        "ppo.game_reward_enabled": False,
        "ppo.exploration_temperature": 1.25,
    },
    # PPO + game-theory reward only
    "ppo_game": {
        "ppo.intrinsic_reward_coef": 0.0,
        "ppo.game_reward_enabled": True,
        "ppo.exploration_temperature": 1.0,
    },
    # PPO + intrinsic + game reward
    "ppo_intrinsic_game": {
        "ppo.intrinsic_reward_coef": 0.08,
        "ppo.game_reward_enabled": True,
        "ppo.exploration_temperature": 1.25,
    },
}


def set_nested(config_obj: dict, dotted_key: str, value):
    parts = dotted_key.split(".")
    cur = config_obj
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def run_cmd(cmd: List[str], cwd: str) -> Tuple[int, str]:
    proc = subprocess.run(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    return proc.returncode, proc.stdout


def save_csv(path: str, rows: List[dict], fieldnames: List[str]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def try_export_excel(path: str, summary_rows: List[dict], instance_rows: List[dict]):
    try:
        import pandas as pd

        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            pd.DataFrame(summary_rows).to_excel(writer, sheet_name="summary", index=False)
            pd.DataFrame(instance_rows).to_excel(writer, sheet_name="instances", index=False)
        return True, ""
    except Exception as e:
        return False, str(e)


def main():
    parser = argparse.ArgumentParser(description="Run game-theory ablations")
    parser.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS.keys()))
    parser.add_argument("--stages", nargs="+", default=["ppo"])
    parser.add_argument("--pointer_type", default="attention", choices=["attention", "bilinear"])
    parser.add_argument("--runs", type=int, default=10, help="Eval runs per instance")
    parser.add_argument("--ppo_iters", type=int, default=20)
    parser.add_argument("--ppo_epochs", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--stop_on_error", action="store_true")
    args = parser.parse_args()

    script_dir = Path(__file__).parent.as_posix()
    project_root = Path(script_dir).parent.as_posix()
    config_path = f"{script_dir}/config.json"
    train_result_root = f"{script_dir}/result/train"
    eval_result_root = f"{script_dir}/result/eval"

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = f"{script_dir}/result/ablation/{run_id}"
    logs_dir = f"{out_dir}/logs"
    models_out = f"{out_dir}/models"
    evals_out = f"{out_dir}/evals"
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(models_out, exist_ok=True)
    os.makedirs(evals_out, exist_ok=True)

    with open(config_path, "r", encoding="utf-8") as f:
        original_config = json.load(f)
    backup_text = json.dumps(original_config, indent=2, ensure_ascii=False)

    summary_rows: List[dict] = []
    instance_rows: List[dict] = []
    manifest = {
        "run_id": run_id,
        "output_dir": out_dir,
        "experiments": [],
        "stages": args.stages,
        "pointer_type": args.pointer_type,
        "device": args.device,
    }

    try:
        for exp_name in args.experiments:
            if exp_name not in EXPERIMENTS:
                print(f"[Skip] Unknown experiment: {exp_name}")
                continue

            exp_conf = copy.deepcopy(original_config)
            # Common PPO settings for all ablations
            set_nested(exp_conf, "ppo.iterations", args.ppo_iters)
            set_nested(exp_conf, "ppo.ppo_epochs", args.ppo_epochs)
            set_nested(exp_conf, "network.pointer_type", args.pointer_type)

            # Apply experiment-specific overrides
            for k, v in EXPERIMENTS[exp_name].items():
                set_nested(exp_conf, k, v)

            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(exp_conf, f, indent=2, ensure_ascii=False)

            train_cmd = [
                sys.executable,
                "IL/train_unified.py",
                "--stages",
                *args.stages,
                "--pointer_type",
                args.pointer_type,
                "--ppo_iters",
                str(args.ppo_iters),
                "--ppo_epochs",
                str(args.ppo_epochs),
                "--device",
                args.device,
            ]
            eval_cmd = [
                sys.executable,
                "IL/eval_unified.py",
                "--model",
                "",  # will be replaced by latest train run model
                "--runs",
                str(args.runs),
                "--device",
                args.device,
                "--no-schedules",
            ]

            exp_record = {
                "name": exp_name,
                "train_cmd": " ".join(train_cmd),
                "eval_cmd": " ".join(eval_cmd),
                "status": "pending",
            }

            if args.dry_run:
                exp_record["status"] = "dry_run"
                manifest["experiments"].append(exp_record)
                print(f"[DryRun] {exp_name}")
                continue

            code, out = run_cmd(train_cmd, project_root)
            with open(f"{logs_dir}/{exp_name}_train.log", "w", encoding="utf-8") as f:
                f.write(out)
            if code != 0:
                exp_record["status"] = "train_failed"
                exp_record["train_exit_code"] = code
                manifest["experiments"].append(exp_record)
                print(f"[Failed] {exp_name} train exit_code={code}")
                if args.stop_on_error:
                    break
                continue

            # Resolve latest train model path
            latest_train_marker = f"{train_result_root}/latest_train_dir.txt"
            src_model = None
            if os.path.exists(latest_train_marker):
                with open(latest_train_marker, "r", encoding="utf-8") as f:
                    latest_train_dir = Path(f.read().strip()).as_posix()
                candidate = f"{latest_train_dir}/models/unified_final.pt"
                if os.path.exists(candidate):
                    src_model = candidate
            if src_model is None:
                exp_record["status"] = "model_missing"
                manifest["experiments"].append(exp_record)
                print(f"[Failed] {exp_name} no latest train model found")
                if args.stop_on_error:
                    break
                continue
            dst_model = f"{models_out}/{exp_name}.pt"
            if os.path.exists(src_model):
                shutil.copy2(src_model, dst_model)
            eval_cmd[3] = src_model
            exp_record["eval_cmd"] = " ".join(eval_cmd)

            code, out = run_cmd(eval_cmd, project_root)
            with open(f"{logs_dir}/{exp_name}_eval.log", "w", encoding="utf-8") as f:
                f.write(out)
            if code != 0:
                exp_record["status"] = "eval_failed"
                exp_record["eval_exit_code"] = code
                manifest["experiments"].append(exp_record)
                print(f"[Failed] {exp_name} eval exit_code={code}")
                if args.stop_on_error:
                    break
                continue

            latest_eval_marker = f"{eval_result_root}/latest_eval_dir.txt"
            eval_json_default = None
            if os.path.exists(latest_eval_marker):
                with open(latest_eval_marker, "r", encoding="utf-8") as f:
                    latest_eval_dir = Path(f.read().strip()).as_posix()
                candidate_eval = f"{latest_eval_dir}/unified_evaluation.json"
                if os.path.exists(candidate_eval):
                    eval_json_default = candidate_eval

            if eval_json_default is None or not os.path.exists(eval_json_default):
                exp_record["status"] = "eval_json_missing"
                manifest["experiments"].append(exp_record)
                print(f"[Failed] {exp_name} no evaluation json")
                if args.stop_on_error:
                    break
                continue

            eval_dst = f"{evals_out}/{exp_name}.json"
            shutil.copy2(eval_json_default, eval_dst)
            with open(eval_dst, "r", encoding="utf-8") as f:
                eval_obj = json.load(f)

            avg_gap = float(eval_obj.get("summary", {}).get("average_gap", float("nan")))
            summary_rows.append(
                {
                    "experiment": exp_name,
                    "avg_gap": avg_gap,
                    "model_path": dst_model,
                    "eval_json": eval_dst,
                    "ppo_iters": args.ppo_iters,
                    "ppo_epochs": args.ppo_epochs,
                    "runs": args.runs,
                }
            )

            for k, v in eval_obj.items():
                if k == "summary":
                    continue
                instance_rows.append(
                    {
                        "experiment": exp_name,
                        "instance": k,
                        "best": v.get("best"),
                        "mean": v.get("mean"),
                        "std": v.get("std"),
                        "sota": v.get("sota"),
                        "gap": v.get("gap"),
                    }
                )

            exp_record["status"] = "success"
            manifest["experiments"].append(exp_record)
            print(f"[Done] {exp_name} avg_gap={avg_gap:.4f}")

    finally:
        # Restore original config to avoid polluting normal workflow
        with open(config_path, "w", encoding="utf-8") as f:
            f.write(backup_text + "\n")

    summary_csv = f"{out_dir}/ablation_summary.csv"
    instance_csv = f"{out_dir}/ablation_instances.csv"
    save_csv(
        summary_csv,
        summary_rows,
        ["experiment", "avg_gap", "model_path", "eval_json", "ppo_iters", "ppo_epochs", "runs"],
    )
    save_csv(
        instance_csv,
        instance_rows,
        ["experiment", "instance", "best", "mean", "std", "sota", "gap"],
    )

    excel_path = f"{out_dir}/ablation_results.xlsx"
    excel_ok, excel_err = try_export_excel(excel_path, summary_rows, instance_rows)
    manifest["summary_csv"] = summary_csv
    manifest["instance_csv"] = instance_csv
    manifest["excel_path"] = excel_path if excel_ok else None
    manifest["excel_error"] = "" if excel_ok else excel_err

    with open(f"{out_dir}/manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("=" * 70)
    print("Ablation run finished")
    print(f"Output: {out_dir}")
    print(f"Summary CSV: {summary_csv}")
    print(f"Instance CSV: {instance_csv}")
    if excel_ok:
        print(f"Excel: {excel_path}")
    else:
        print(f"Excel export skipped: {excel_err}")
    print("=" * 70)


if __name__ == "__main__":
    main()
