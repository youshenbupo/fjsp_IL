"""
Unified Training Pipeline for FJSP
整合所有改进的完整训练流程

训练阶段：
1. GA Data Collection (改进1) - 收集高质量专家数据
2. BC Pretraining (改进2+3) - 使用GNN+Pointer进行行为克隆
3. DAgger Iteration (改进4) - 在线收集，聚合数据
4. PPO Finetuning (改进4) - 强化学习微调
"""
import os
import sys
from pathlib import Path
SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, SCRIPT_DIR.as_posix())
sys.path.insert(0, (PROJECT_DIR / 'GA').as_posix())

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
import json
from datetime import datetime
from typing import List, Tuple, Dict, Optional
from collections import deque
import argparse
import re
import matplotlib.pyplot as plt

from config import config
from core.unified_model import create_unified_model, save_unified_model, load_unified_model
from core.utils import load_pickle, parse_fjs_file, set_seed, save_pickle
from core.environment import FJSPEnv
from core.feature_extractor import StateFeatureExtractor

# Import GA
import new_Multer


class TrainingPipeline:
    """
    完整训练流程
    """
    
    def __init__(self, device='cpu', model_config=None):
        self.device = device
        self.model_config = model_config or {}
        self.extractor = StateFeatureExtractor()
        self.script_dir = SCRIPT_DIR.as_posix()
        self.train_output_root = 'IL/result/train'
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = f"{self.train_output_root}/{self.run_id}"
        self.model_save_dir = f"{self.run_dir}/models"
        self.logs_dir = f"{self.run_dir}/logs"
        self.plots_dir = f"{self.run_dir}/plots"
        os.makedirs(self.model_save_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)
        os.makedirs(self.plots_dir, exist_ok=True)
        self.ppo_best_models_dir = f"{self.model_save_dir}/ppo_best_by_instance"
        os.makedirs(self.ppo_best_models_dir, exist_ok=True)
        self.ppo_best_per_instance = {}
        
        # 创建模型
        self.model = create_unified_model(device=device, **self.model_config)
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-4)
        
        # 训练记录
        self.training_history = {
            'bc': [],
            'dagger': [],
            'ppo': []
        }
        self.ppo_eval_history = []
        print(f"Training run directory: {self.run_dir}")

    def _normalize_model_path(self, model_path: Optional[str]) -> Optional[str]:
        """将配置中的模型路径标准化为相对POSIX路径。"""
        if model_path is None:
            return None
        model_path = str(model_path).strip()
        if not model_path:
            return None
        return Path(model_path).as_posix()

    def _load_model_checkpoint(self, model_path: Optional[str], stage_name: str) -> bool:
        """尝试加载指定模型权重。"""
        resolved = self._normalize_model_path(model_path)
        if resolved is None:
            return False
        if not os.path.exists(resolved):
            print(f"Warning: {stage_name} init model not found: {resolved}")
            return False
        print(f"Loading {stage_name} init weights from {resolved}")
        self.model, _ = load_unified_model(resolved, device=self.device)
        print(f"{stage_name} init weights loaded.")
        return True

    def _get_latest_train_dir(self) -> Optional[str]:
        marker = f"{self.train_output_root}/latest_train_dir.txt"
        if os.path.exists(marker):
            with open(marker, 'r', encoding='utf-8') as f:
                p = Path(f.read().strip()).as_posix()
            if p and os.path.isdir(p):
                return p
        return None

    def _find_latest_dagger_checkpoint(self, model_dir: Optional[str] = None) -> Optional[str]:
        """查找最新的 dagger_iter_x.pt 模型。"""
        model_dir = model_dir or self.model_save_dir
        if not os.path.isdir(model_dir):
            return None
        best_iter = -1
        best_path = None
        for filename in os.listdir(model_dir):
            m = re.match(r"dagger_iter_(\d+)\.pt$", filename)
            if not m:
                continue
            iter_id = int(m.group(1))
            if iter_id > best_iter:
                best_iter = iter_id
                best_path = f"{model_dir}/{filename}"
        return best_path

    def _resolve_ppo_init_model(self, configured_path: Optional[str]) -> Optional[str]:
        """解析PPO阶段初始化权重来源。"""
        # 1) 显式配置优先
        configured = self._normalize_model_path(configured_path)
        if configured:
            return configured
        # 2) 可选：优先最近DAgger
        if config.PPO_PREFER_DAGGER_CHECKPOINT:
            latest_dagger = self._find_latest_dagger_checkpoint(self.model_save_dir)
            if not latest_dagger:
                latest_train_dir = self._get_latest_train_dir()
                if latest_train_dir:
                    latest_dagger = self._find_latest_dagger_checkpoint(f"{latest_train_dir}/models")
            if latest_dagger:
                return latest_dagger
        # 3) 回退到best_bc
        local_bc_path = f"{self.model_save_dir}/best_bc.pt"
        if os.path.exists(local_bc_path):
            return local_bc_path
        latest_train_dir = self._get_latest_train_dir()
        if latest_train_dir:
            latest_bc_path = f"{latest_train_dir}/models/best_bc.pt"
            if os.path.exists(latest_bc_path):
                return latest_bc_path
        return None

    class _TeeWriter:
        """同时写入终端和文件。"""
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for s in self.streams:
                s.write(data)
                s.flush()

        def flush(self):
            for s in self.streams:
                s.flush()

    def _run_with_stage_log(self, stage_name: str, fn, *args, **kwargs):
        """将某个阶段的所有print同时写入对应日志文件。"""
        log_path = f"{self.logs_dir}/{stage_name}.log"
        stdout_old, stderr_old = sys.stdout, sys.stderr
        with open(log_path, 'a', encoding='utf-8') as log_f:
            tee = self._TeeWriter(stdout_old, log_f)
            sys.stdout = tee
            sys.stderr = tee
            print(f"\n[Log] Stage `{stage_name}` -> {log_path}")
            try:
                return fn(*args, **kwargs)
            finally:
                sys.stdout = stdout_old
                sys.stderr = stderr_old

    def _evaluate_current_model_on_dataset(self, dataset_name: str, filepath: str, num_runs: int = 1) -> float:
        """在单个测试实例上评估当前模型并返回best makespan。"""
        parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
        makespans = []

        for _ in range(max(1, int(num_runs))):
            env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
            state = env.reset()
            done = False

            while not done:
                valid_actions = env.get_valid_actions()
                if not valid_actions:
                    if env.scheduled_count < env.total_operations:
                        future_times = [t for t in env.job_ready_time if t > env.current_time]
                        if future_times:
                            env.current_time = min(future_times)
                            env._update_eligible_operations()
                            state = env.get_state()
                            continue
                    break

                state_dict = {'env_state': state, 'parm_mk': parm_mk}
                try:
                    with torch.no_grad():
                        job_id, op_idx, machine_id = self.model.select_action(state_dict, deterministic=True)
                    action = None
                    for va in valid_actions:
                        if va[0] == job_id and va[1] == op_idx and va[2] == machine_id:
                            action = va[:3]
                            break
                    if action is None:
                        for va in valid_actions:
                            if va[0] == job_id and va[1] == op_idx:
                                action = va[:3]
                                break
                    if action is None:
                        action = valid_actions[0][:3]
                except Exception:
                    action = valid_actions[0][:3]

                state, _, done, info = env.step(action)

            makespan = float(info.get('makespan', env.current_makespan))
            makespans.append(makespan)

        return float(min(makespans)) if makespans else float('inf')

    def _sanitize_dataset_name(self, name: str) -> str:
        return re.sub(r"[^a-zA-Z0-9_]+", "_", name)

    def _maybe_update_best_ppo_checkpoints(self, iteration: int, train_files: List[str], eval_runs: int) -> Dict[str, float]:
        """按实例评估当前模型，如刷新best则保存并替换旧文件。"""
        results = {}
        test_dir = config.TEST_DATA_DIR
        if not os.path.isdir(test_dir):
            return results

        for ds in config.TEST_DATASETS:
            dataset_name = ds.replace('.fjs', '')
            filepath = f"{test_dir}/{ds}"
            if not os.path.exists(filepath):
                continue

            best_makespan = self._evaluate_current_model_on_dataset(dataset_name, filepath, num_runs=eval_runs)
            results[dataset_name] = best_makespan

            prev = self.ppo_best_per_instance.get(dataset_name)
            improved = (prev is None) or (best_makespan < prev['makespan'])
            if not improved:
                continue

            if prev and prev.get('path') and os.path.exists(prev['path']):
                os.remove(prev['path'])

            safe_name = self._sanitize_dataset_name(dataset_name)
            save_path = f"{self.ppo_best_models_dir}/ppo_{safe_name}_makespan{int(best_makespan)}_iter{iteration}.pt"
            save_unified_model(
                self.model,
                save_path,
                metrics={'mk_instance': dataset_name, 'best_makespan': best_makespan, 'iteration': int(iteration)}
            )
            self.ppo_best_per_instance[dataset_name] = {'makespan': best_makespan, 'path': save_path, 'iteration': iteration}
            print(f"  [PPO Best] {dataset_name}: makespan={best_makespan:.2f}, iter={iteration}, saved={save_path}")

        return results

    def _save_ppo_curves(self, iteration: int):
        """保存PPO训练曲线，支持中途停止时查看进度。"""
        if len(self.training_history['ppo']) == 0:
            return

        hist = self.training_history['ppo']
        iters = [x['iteration'] for x in hist]
        policy_loss = [x['policy_loss'] for x in hist]
        value_loss = [x['value_loss'] for x in hist]
        entropy = [x['entropy'] for x in hist]
        env_reward = [x.get('env_reward_mean', 0.0) for x in hist]
        intrinsic_reward = [x.get('intrinsic_reward_mean', 0.0) for x in hist]
        game_reward = [x.get('game_reward_mean', 0.0) for x in hist]

        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        axes = axes.flatten()

        axes[0].plot(iters, policy_loss, label='policy_loss')
        axes[0].plot(iters, value_loss, label='value_loss')
        axes[0].set_title('PPO Loss')
        axes[0].set_xlabel('Iteration')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(iters, entropy, label='entropy', color='tab:orange')
        axes[1].set_title('Policy Entropy')
        axes[1].set_xlabel('Iteration')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        axes[2].plot(iters, env_reward, label='env_reward_mean')
        axes[2].plot(iters, intrinsic_reward, label='intrinsic_reward_mean')
        axes[2].plot(iters, game_reward, label='game_reward_mean')
        axes[2].set_title('Reward Decomposition')
        axes[2].set_xlabel('Iteration')
        axes[2].legend()
        axes[2].grid(alpha=0.3)

        if len(self.ppo_eval_history) > 0:
            eval_iters = [x['iteration'] for x in self.ppo_eval_history]
            mk_keys = sorted(self.ppo_eval_history[-1].get('results', {}).keys())
            for mk in mk_keys:
                series = [item['results'].get(mk, np.nan) for item in self.ppo_eval_history]
                axes[3].plot(eval_iters, series, label=mk)
            axes[3].set_title('MK Makespan (lower is better)')
            axes[3].set_xlabel('Iteration')
            axes[3].legend(ncol=2, fontsize=8)
            axes[3].grid(alpha=0.3)
        else:
            axes[3].set_title('MK Makespan (waiting for eval)')
            axes[3].grid(alpha=0.3)

        plt.tight_layout()
        latest_path = f"{self.plots_dir}/ppo_curves_latest.png"
        iter_path = f"{self.plots_dir}/ppo_curves_iter_{iteration}.png"
        plt.savefig(latest_path, dpi=160)
        plt.savefig(iter_path, dpi=160)
        plt.close(fig)
        print(f"  [PPO Plot] Saved: {iter_path}")
    
    # ==================== Stage 1: Data Collection ====================
    
    def collect_ga_data(self, data_sources=None, episodes_per_file=2,
                       ga_iterations=30, ga_pop_size=30) -> List:
        """
        阶段1: 使用GA收集专家数据
        
        注意：实际数据收集应该使用 IL/data/collect.py
        这里提供一个简化版本用于演示
        """
        print("="*70)
        print("Stage 1: GA Data Collection")
        print("="*70)
        print("Note: For full data collection, run: cd IL/data && python collect.py")
        print("This is a simplified version for demonstration.\n")
        
        # 这里应该调用完整的collect.py逻辑
        # 简化版本：返回空列表，提示用户使用完整版本
        print("Please use IL/data/collect.py for full data collection.")
        return []
    
    # ==================== Stage 2: BC Pretraining ====================
    
    def bc_pretrain(self, expert_data: List, epochs=None, batch_size=None,
                   validation_split=None) -> Dict:
        """
        阶段2: Behavior Cloning预训练
        
        Args:
            expert_data: 专家数据列表 [(features, action, env_state, parm_mk), ...]
            epochs: 训练轮数
            batch_size: 批次大小
            validation_split: 验证集比例
        
        Returns:
            metrics: 训练指标
        """
        print("="*70)
        print("Stage 2: BC Pretraining")
        print("="*70)
        
        if not expert_data:
            print("No expert data provided!")
            return {}

        if epochs is None:
            epochs = config.NUM_EPOCHS
        if batch_size is None:
            batch_size = config.BATCH_SIZE
        if validation_split is None:
            validation_split = 1.0 - config.TRAIN_VAL_SPLIT
        
        # 划分训练集和验证集
        n = len(expert_data)
        n_val = int(n * validation_split)
        n_train = n - n_val
        
        # 随机打乱
        indices = np.random.permutation(n)
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]
        
        train_data = [expert_data[i] for i in train_indices]
        val_data = [expert_data[i] for i in val_indices]
        
        print(f"Training samples: {len(train_data)}")
        print(f"Validation samples: {len(val_data)}")
        
        best_val_acc = 0
        
        num_batches = (len(train_data) + batch_size - 1) // batch_size
        
        for epoch in range(epochs):
            # 训练
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            # 随机采样batch（对train_data本体打乱，避免“打乱索引但未生效”）
            epoch_indices = np.random.permutation(len(train_data))
            shuffled_train_data = [train_data[i] for i in epoch_indices]
            
            for batch_idx, start in enumerate(range(0, len(shuffled_train_data), batch_size)):
                end = min(start + batch_size, len(shuffled_train_data))
                batch = shuffled_train_data[start:end]
                
                loss, correct, total = self._bc_train_step(batch)
                train_loss += loss
                train_correct += correct
                train_total += total
                
                # 每10个batch打印一次进度
                if (batch_idx + 1) % 10 == 0 or batch_idx == 0:
                    print(f"  Epoch {epoch+1}/{epochs} | Batch {batch_idx+1}/{num_batches} | Loss: {loss:.4f}", end='\r')
            
            train_acc = train_correct / train_total if train_total > 0 else 0
            train_loss = train_loss / num_batches  # 改为平均损失
            
            # 验证
            val_loss, val_acc = self._bc_evaluate(val_data)
            
            self.training_history['bc'].append({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc
            })
            
            # 每个epoch都打印摘要
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
            
            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_path = f"{self.model_save_dir}/best_bc.pt"
                save_unified_model(
                    self.model, save_path,
                    epoch=epoch,
                    metrics={'val_acc': val_acc}
                )
        
        print(f"\nBC Pretraining completed! Best val acc: {best_val_acc:.4f}")
        return {'best_val_acc': best_val_acc}
    
    def _bc_train_step(self, batch: List) -> Tuple[float, int, int]:
        """BC训练一步"""
        self.optimizer.zero_grad()

        batch_losses = []
        total_correct = 0
        total_samples = 0
        
        for sample in batch:
            if len(sample) == 4:
                features, action, env_state, parm_mk = sample
            else:
                continue
            
            state_dict = {
                'env_state': env_state,
                'parm_mk': parm_mk
            }
            
            try:
                op_logits, machine_logits, info, value = self.model(state_dict, mode='pointer')
                
                if 'error' in info:
                    continue
                
                job_id, op_idx, machine_id = action
                
                # 找到action在eligible中的索引
                eligible_ops = info['eligible_ops']
                
                # 计算该action对应的全局工序索引
                machines_per_job = parm_mk[2]
                global_op_idx = sum(machines_per_job[:job_id]) + op_idx
                
                if global_op_idx in eligible_ops:
                    op_target = eligible_ops.index(global_op_idx)
                else:
                    continue
                
                # 使用与PPO一致的log_prob计算，确保机器分支与目标工序上下文一致
                op_log_prob, machine_log_prob, _ = self.model.compute_log_prob(state_dict, action)
                if op_log_prob.item() < -1e7 or machine_log_prob.item() < -1e7:
                    continue

                # 联合NLL损失：同时监督工序和机器
                sample_loss = -(op_log_prob + machine_log_prob)
                batch_losses.append(sample_loss)

                # 统计工序分支准确率（保持与历史指标兼容）
                with torch.no_grad():
                    if len(op_logits) > 0 and op_logits.argmax().item() == op_target:
                        total_correct += 1
                total_samples += 1
                
            except Exception as e:
                continue
        
        if total_samples > 0 and batch_losses:
            total_loss = torch.stack(batch_losses).mean()
            total_loss.backward()
            self.optimizer.step()
            
            return total_loss.item(), total_correct, total_samples
        
        return 0.0, total_correct, total_samples
    
    def _bc_evaluate(self, val_data: List) -> Tuple[float, float]:
        """BC验证"""
        self.model.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            eval_data = val_data
            if config.BC_VAL_MAX_SAMPLES > 0:
                eval_data = val_data[:config.BC_VAL_MAX_SAMPLES]

            for sample in eval_data:
                if len(sample) != 4:
                    continue
                
                features, action, env_state, parm_mk = sample
                state_dict = {
                    'env_state': env_state,
                    'parm_mk': parm_mk
                }
                
                try:
                    op_logits, machine_logits, info, value = self.model(state_dict, mode='pointer')
                    
                    if 'error' in info:
                        continue
                    
                    job_id, op_idx, machine_id = action
                    machines_per_job = parm_mk[2]
                    global_op_idx = sum(machines_per_job[:job_id]) + op_idx
                    
                    eligible_ops = info['eligible_ops']
                    if global_op_idx not in eligible_ops:
                        continue
                    
                    op_target = eligible_ops.index(global_op_idx)
                    
                    if len(op_logits) > 0:
                        op_log_prob, machine_log_prob, _ = self.model.compute_log_prob(state_dict, action)
                        if op_log_prob.item() < -1e7 or machine_log_prob.item() < -1e7:
                            continue
                        total_loss += (-(op_log_prob + machine_log_prob)).item()
                        
                        if op_logits.argmax().item() == op_target:
                            total_correct += 1
                        total_samples += 1
                        
                except Exception as e:
                    continue
        
        avg_loss = total_loss / max(total_samples, 1)
        accuracy = total_correct / max(total_samples, 1)
        
        return avg_loss, accuracy
    
    # ==================== Stage 3: DAgger ====================
    
    def dagger_train(self, train_files: List[str], 
                    num_iterations=None, episodes_per_iter=None,
                    initial_beta=None, beta_decay=None) -> Dict:
        """
        阶段3: DAgger训练
        
        Args:
            train_files: 训练文件列表
            num_iterations: DAgger迭代次数
            episodes_per_iter: 每次迭代的episode数
            initial_beta: 初始专家比例
            beta_decay: beta衰减系数
        
        Returns:
            metrics: 训练指标
        """
        print("="*70)
        print("Stage 3: DAgger Training")
        print("="*70)
        
        if num_iterations is None:
            num_iterations = config.DAGGER_ITERATIONS
        if episodes_per_iter is None:
            episodes_per_iter = config.NUM_EPISODES
        if initial_beta is None:
            initial_beta = config.DAGGER_BETA_INITIAL
        if beta_decay is None:
            beta_decay = config.DAGGER_BETA_DECAY

        beta = initial_beta
        aggregated_data = []
        
        for iteration in range(num_iterations):
            print(f"\n--- DAgger Iteration {iteration+1}/{num_iterations} (beta={beta:.2f}) ---")
            
            # Rollout并收集数据
            new_data = self._dagger_rollout(train_files, episodes_per_iter, beta)
            print(f"Collected {len(new_data)} new samples")
            
            # 聚合数据
            aggregated_data.extend(new_data)
            
            # 重新训练
            print("Retraining on aggregated data...")
            self.bc_pretrain(
                aggregated_data,
                epochs=config.DAGGER_RETRAIN_EPOCHS,
                batch_size=config.DAGGER_RETRAIN_BATCH_SIZE
            )
            
            # 衰减beta
            beta *= beta_decay
            beta = max(beta, float(config.DAGGER_BETA_MIN))
            
            # 保存模型
            save_path = f"{self.model_save_dir}/dagger_iter_{iteration+1}.pt"
            save_unified_model(self.model, save_path)
            
            self.training_history['dagger'].append({
                'iteration': iteration + 1,
                'beta': beta,
                'new_samples': len(new_data),
                'total_samples': len(aggregated_data)
            })
        
        print("\nDAgger training completed!")
        return {'total_samples': len(aggregated_data)}
    
    def _dagger_rollout(self, train_files: List[str], 
                       num_episodes: int, beta: float) -> List:
        """DAgger rollout"""
        new_data = []
        
        max_files = config.DAGGER_MAX_FILES if config.DAGGER_MAX_FILES > 0 else len(train_files)
        for filepath in train_files[:max_files]:
            try:
                parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
                
                for _ in range(num_episodes):
                    episode_data = self._rollout_episode(
                        parm_mk, parm_fj, batch_sizes, priority, beta
                    )
                    new_data.extend(episode_data)
                    
            except Exception as e:
                print(f"Error processing {filepath}: {e}")
        
        return new_data
    
    def _rollout_episode(self, parm_mk, parm_fj, batch_sizes, priority,
                        beta: float) -> List:
        """执行一个episode的rollout"""
        env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
        state = env.reset()
        
        episode_data = []
        done = False
        
        while not done:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                # 尝试推进时间
                if env.scheduled_count < env.total_operations:
                    future_times = [t for t in env.job_ready_time if t > env.current_time]
                    if future_times:
                        env.current_time = min(future_times)
                        env._update_eligible_operations()
                        valid_actions = env.get_valid_actions()
                
                if not valid_actions:
                    if env.scheduled_count < env.total_operations:
                        print(f"  Warning: Deadlock at step {env.scheduled_count}/{env.total_operations}")
                    break
            
            # 决定使用专家还是模型
            use_expert = random.random() < beta
            
            if use_expert:
                # 使用GA专家（快速版本：随机启发式作为代理）
                # 实际部署时应调用GA求解当前状态的最优动作
                action = self._heuristic_expert_action(state, valid_actions, parm_mk)
            else:
                # 使用模型
                state_dict = {'env_state': state, 'parm_mk': parm_mk}
                try:
                    with torch.no_grad():
                        job_id, op_idx, machine_id = self.model.select_action(state_dict)
                    # 找到匹配的动作
                    action = None
                    for a in valid_actions:
                        if a[0] == job_id and a[1] == op_idx:
                            action = a
                            break
                    if action is None:
                        action = valid_actions[0]
                except:
                    action = valid_actions[0]
            
            # 记录数据（动作为标签）
            features = self.extractor.extract(state)
            # action 是4元组，保存前3个作为标签
            action_label = action[:3] if len(action) > 3 else action
            episode_data.append((features, action_label, state.copy(), parm_mk))
            
            # 执行动作（env.step只接受3元组）
            state, _, done, info = env.step(action[:3])
        
        return episode_data
    
    def _heuristic_expert_action(self, state, valid_actions, parm_mk):
        """启发式专家动作选择（作为GA专家的轻量级替代）
        
        在实际部署中，这里应该调用GA求解当前状态的最优动作。
        为减少计算开销，使用最短加工时间（SPT）启发式。
        """
        Tmachine = parm_mk[0]
        Tmachinetime = parm_mk[1]
        start = parm_mk[4]
        lenth = parm_mk[5]
        
        best_action = None
        best_score = float('inf')
        
        for action in valid_actions:
            job_id, op_idx, machine_id = action[:3]
            
            # 获取该动作在指定机器上的加工时间
            highs = start[job_id][op_idx]
            lows = highs - lenth[job_id][op_idx]
            proc_time = None
            for k in range(lows, highs):
                if int(Tmachine[job_id, k]) - 1 == machine_id:
                    proc_time = Tmachinetime[job_id, k]
                    break
            
            if proc_time is not None and proc_time < best_score:
                best_score = proc_time
                best_action = action
        
        return best_action if best_action else random.choice(valid_actions)
    
    # ==================== Stage 4: PPO Finetuning ====================
    
    def ppo_finetune(self, train_files: List[str],
                    num_iterations=None, episodes_per_iter=None,
                    update_epochs=None, batch_size=None,
                    lr=None, init_model_path: Optional[str] = None,
                    resume_current_model: bool = False) -> Dict:
        """
        阶段4: PPO微调
        
        Args:
            train_files: 训练文件列表
            num_iterations: PPO迭代次数
            episodes_per_iter: 每次迭代的episode数
            update_epochs: 每次更新的epoch数
            batch_size: PPO批次大小
            lr: PPO学习率
        
        Returns:
            metrics: 训练指标
        """
        print("="*70)
        print("Stage 4: PPO Finetuning")
        print("="*70)
        
        if num_iterations is None:
            num_iterations = config.PPO_ITERATIONS
        if episodes_per_iter is None:
            episodes_per_iter = config.PPO_EPISODES_PER_ITER
        if update_epochs is None:
            update_epochs = config.PPO_EPOCHS
        if batch_size is None:
            batch_size = config.PPO_BATCH_SIZE
        if lr is None:
            lr = config.PPO_LR
        eval_interval = int(max(0, config.PPO_EVAL_INTERVAL))
        eval_runs = int(max(1, config.PPO_EVAL_RUNS))
        plot_interval = int(max(1, config.PPO_PLOT_SAVE_INTERVAL))
        plot_enabled = bool(config.PPO_PLOT_ENABLED)

        # PPO超参数
        gamma = config.PPO_GAMMA
        lam = config.PPO_LAMBDA
        clip_epsilon = config.PPO_CLIP
        value_coef = config.PPO_VALUE_COEF
        entropy_coef_start = config.PPO_ENTROPY_COEF
        entropy_coef_end = config.PPO_ENTROPY_COEF_END
        
        # 选择PPO起点
        if resume_current_model:
            print("Resume PPO from current in-memory model (previous stages in same run).")
        else:
            init_ckpt = self._resolve_ppo_init_model(init_model_path)
            if init_ckpt and os.path.exists(init_ckpt):
                print(f"Loading PPO init weights from {init_ckpt}")
                self.model, _ = load_unified_model(init_ckpt, device=self.device)
                print("PPO init weights loaded successfully!")
            else:
                print("Warning: No PPO init model found. PPO will start from scratch.")
        
        # 更新学习率
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        novelty_memory = deque(maxlen=max(1, int(config.PPO_NOVELTY_MEMORY_SIZE)))
        
        for iteration in range(num_iterations):
            print(f"\n--- PPO Iteration {iteration+1}/{num_iterations} ---")
            if num_iterations > 1:
                frac = iteration / float(max(num_iterations - 1, 1))
            else:
                frac = 1.0
            entropy_coef = entropy_coef_start + (entropy_coef_end - entropy_coef_start) * frac
            
            # 收集轨迹
            trajectories = []
            max_files = config.PPO_MAX_FILES if config.PPO_MAX_FILES > 0 else len(train_files)
            for filepath in train_files[:max_files]:
                try:
                    parm_mk, parm_fj, batch_sizes, priority = parse_fjs_file(filepath)
                    
                    for _ in range(episodes_per_iter):
                        traj = self._collect_trajectory(
                            parm_mk, parm_fj, batch_sizes, priority, novelty_memory
                        )
                        trajectories.extend(traj)
                        
                except Exception as e:
                    print(f"Error: {e}")
            
            print(f"Collected {len(trajectories)} transitions")
            
            if len(trajectories) == 0:
                continue
            
            # 计算GAE
            trajectories = self._compute_gae(trajectories, gamma, lam)
            
            # PPO更新
            avg_policy_loss, avg_value_loss, avg_entropy = self._ppo_update(
                trajectories, clip_epsilon, value_coef, 
                entropy_coef, update_epochs, batch_size
            )
            
            intrinsic_rewards = [t.get('intrinsic_reward', 0.0) for t in trajectories]
            intrinsic_mean = float(np.mean(intrinsic_rewards)) if len(intrinsic_rewards) > 0 else 0.0
            game_rewards = [t.get('game_reward', 0.0) for t in trajectories]
            game_mean = float(np.mean(game_rewards)) if len(game_rewards) > 0 else 0.0
            env_rewards = [t.get('env_reward', 0.0) for t in trajectories]
            env_mean = float(np.mean(env_rewards)) if len(env_rewards) > 0 else 0.0
            print(
                f"  Avg Policy Loss: {avg_policy_loss:.4f} | Value Loss: {avg_value_loss:.4f} | "
                f"Entropy: {avg_entropy:.4f} | Entropy Coef: {entropy_coef:.4f} | "
                f"Env Mean: {env_mean:.4f} | Intrinsic Mean: {intrinsic_mean:.4f} | Game Mean: {game_mean:.4f}"
            )
            
            # 保存模型
            save_path = f"{self.model_save_dir}/ppo_iter_{iteration+1}.pt"
            save_unified_model(self.model, save_path)
            
            self.training_history['ppo'].append({
                'iteration': iteration + 1,
                'transitions': len(trajectories),
                'policy_loss': avg_policy_loss,
                'value_loss': avg_value_loss,
                'entropy': avg_entropy,
                'entropy_coef': float(entropy_coef),
                'env_reward_mean': env_mean,
                'intrinsic_reward_mean': intrinsic_mean,
                'game_reward_mean': game_mean
            })

            # 周期评估并按实例维护最佳权重
            if eval_interval > 0 and ((iteration + 1) % eval_interval == 0):
                eval_results = self._maybe_update_best_ppo_checkpoints(
                    iteration=iteration + 1,
                    train_files=train_files,
                    eval_runs=eval_runs
                )
                self.ppo_eval_history.append({
                    'iteration': iteration + 1,
                    'results': eval_results
                })
                if len(eval_results) > 0:
                    eval_str = ", ".join([f"{k}:{v:.1f}" for k, v in sorted(eval_results.items())])
                    print(f"  [PPO Eval@Iter {iteration+1}] {eval_str}")

            # 周期保存曲线，支持中途终止后查看
            if plot_enabled and ((iteration + 1) % plot_interval == 0):
                self._save_ppo_curves(iteration + 1)
        
        print("\nPPO finetuning completed!")
        if plot_enabled:
            self._save_ppo_curves(len(self.training_history['ppo']))
        if len(self.training_history['ppo']) == 0:
            return {'iterations': 0, 'avg_transitions': 0.0, 'last_env_reward_mean': 0.0}
        ppo_hist = self.training_history['ppo']
        avg_transitions = float(np.mean([x['transitions'] for x in ppo_hist]))
        return {
            'iterations': len(ppo_hist),
            'avg_transitions': avg_transitions,
            'last_env_reward_mean': float(ppo_hist[-1]['env_reward_mean']),
            'last_policy_loss': float(ppo_hist[-1]['policy_loss']),
            'last_value_loss': float(ppo_hist[-1]['value_loss']),
        }
    
    def _compute_intrinsic_reward(self, state_dict: Dict, novelty_memory: deque) -> float:
        """基于GNN状态嵌入的新颖性内在奖励。"""
        coef = float(config.PPO_INTRINSIC_REWARD_COEF)
        if coef <= 0.0:
            return 0.0

        try:
            state_emb = self.model.extract_state_embedding(state_dict).detach()
        except Exception:
            return 0.0

        if len(novelty_memory) == 0:
            novelty_memory.append(state_emb)
            return coef

        # 与记忆库最近邻距离：越远表示越新颖
        stacked = torch.stack(list(novelty_memory), dim=0).to(state_emb.device)
        dists = torch.norm(stacked - state_emb.unsqueeze(0), p=2, dim=1)
        min_dist = torch.min(dists).item()

        # 映射为[0, clip]后再乘权重
        clip_val = float(config.PPO_NOVELTY_REWARD_CLIP)
        intrinsic = min(max(min_dist, 0.0), clip_val) * coef
        novelty_memory.append(state_emb)
        return float(intrinsic)

    def _compute_congestion_potential(self, machine_workload: List[float]) -> float:
        """潜在博弈势函数：机器负载集中度（归一化平方和）。"""
        if machine_workload is None or len(machine_workload) == 0:
            return 0.0
        wl = np.array(machine_workload, dtype=np.float32)
        max_w = float(np.max(wl)) if np.max(wl) > 0 else 1.0
        wl = wl / max_w
        return float(np.mean(np.square(wl)))

    def _estimate_action_score(self, action: Tuple[int, int, int], valid_actions: List,
                               machine_workload: List[float], parm_mk, batch_sizes: List[int]) -> float:
        """
        估计动作代价（用于最佳响应差距）：
        score = 归一化加工时长 + w * 归一化机器负载
        """
        job_id, op_idx, machine_id = action
        proc_time = None
        for va in valid_actions:
            if len(va) >= 4 and va[0] == job_id and va[1] == op_idx and va[2] == machine_id:
                proc_time = float(va[3])
                break

        if proc_time is None:
            # 兜底：根据parm_mk估算该机器加工时间
            Tmachine, Tmachinetime, _, _, start, lenth = parm_mk
            highs = start[job_id][op_idx]
            lows = highs - lenth[job_id][op_idx]
            proc_time = 0.0
            for k in range(lows, highs):
                if int(Tmachine[job_id, k]) - 1 == machine_id:
                    proc_time = float(Tmachinetime[job_id, k] * batch_sizes[job_id])
                    break

        load = float(machine_workload[machine_id]) if 0 <= machine_id < len(machine_workload) else 0.0
        max_proc = max([float(a[3]) for a in valid_actions if len(a) >= 4] + [proc_time, 1.0])
        max_load = max(max(machine_workload) if len(machine_workload) > 0 else 0.0, 1.0)
        load_weight = float(config.PPO_GAME_BR_LOAD_WEIGHT)
        return float((proc_time / max_proc) + load_weight * (load / max_load))

    def _compute_game_reward(self, state: Dict, next_state: Dict, action: Tuple[int, int, int],
                             valid_actions: List, parm_mk, batch_sizes: List[int]) -> Tuple[float, float, float]:
        """计算博弈论奖励：拥堵势函数差分 + 最佳响应差距惩罚。"""
        if not bool(config.PPO_GAME_REWARD_ENABLED):
            return 0.0, 0.0, 0.0

        alpha = float(config.PPO_GAME_CONGESTION_COEF)
        beta = float(config.PPO_GAME_BR_GAP_COEF)
        gap_clip = float(config.PPO_GAME_BR_GAP_CLIP)

        # 1) 潜在博弈：势函数差分（希望势函数下降）
        phi_prev = self._compute_congestion_potential(state.get('machine_workload', []))
        phi_next = self._compute_congestion_potential(next_state.get('machine_workload', []))
        congestion_reward = -alpha * (phi_next - phi_prev)

        # 2) 最佳响应差距：当前动作代价相对局部最优代价的差值
        if len(valid_actions) > 0 and beta > 0:
            chosen_score = self._estimate_action_score(
                action, valid_actions, state.get('machine_workload', []), parm_mk, batch_sizes
            )
            candidate_scores = []
            for va in valid_actions:
                a3 = va[:3] if len(va) > 3 else va
                candidate_scores.append(
                    self._estimate_action_score(a3, valid_actions, state.get('machine_workload', []), parm_mk, batch_sizes)
                )
            best_score = min(candidate_scores) if len(candidate_scores) > 0 else chosen_score
            gap = max(0.0, (chosen_score - best_score) / (abs(best_score) + 1e-6))
            br_gap_reward = -beta * min(gap, gap_clip)
        else:
            br_gap_reward = 0.0

        return float(congestion_reward + br_gap_reward), float(congestion_reward), float(br_gap_reward)

    def _collect_trajectory(self, parm_mk, parm_fj, batch_sizes, priority, novelty_memory: deque) -> List:
        """收集一条轨迹（使用正确的log_prob计算）"""
        env = FJSPEnv(parm_mk, parm_fj, batch_sizes, priority)
        state = env.reset()
        
        trajectory = []
        done = False
        invalid_action_fallbacks = 0
        
        while not done:
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                # 与DAgger rollout保持一致：若仍有未调度工序则尝试推进时间，避免提前截断轨迹
                if env.scheduled_count < env.total_operations:
                    future_times = [t for t in env.job_ready_time if t > env.current_time]
                    if future_times:
                        env.current_time = min(future_times)
                        env._update_eligible_operations()
                        state = env.get_state()
                        continue
                break
            
            state_dict = {'env_state': state, 'parm_mk': parm_mk}
            
            try:
                with torch.no_grad():
                    op_logits, machine_logits, info, value = self.model(state_dict)
                    
                    if 'error' not in info and len(op_logits) > 0:
                        # 采样动作（stochastic policy for exploration）
                        temp = max(float(config.PPO_EXPLORATION_TEMPERATURE), 1e-6)
                        op_probs = F.softmax(op_logits / temp, dim=0)
                        op_idx_in_eligible = torch.multinomial(op_probs, 1).item()
                        op_idx_in_eligible = min(op_idx_in_eligible, len(info['eligible_ops']) - 1)
                        selected_op_idx = info['eligible_ops'][op_idx_in_eligible]
                        
                        # 获取该工序对应的job_id和op_idx
                        job_id, op_idx = self.model._op_idx_to_job_op(selected_op_idx, parm_mk)
                        
                        # 获取该工序在当前状态下的可选机器（使用valid_actions避免上下文错配）
                        eligible_machines = [va[2] for va in valid_actions if va[0] == job_id and va[1] == op_idx]
                        if len(eligible_machines) == 0:
                            eligible_machines = info.get('eligible_machines', [])
                        if len(machine_logits) > 0 and len(eligible_machines) > 0:
                            machine_probs = F.softmax(machine_logits / temp, dim=0)
                            machine_idx_in_eligible = torch.multinomial(machine_probs, 1).item()
                            machine_idx_in_eligible = min(machine_idx_in_eligible, len(eligible_machines) - 1)
                            machine_id = eligible_machines[machine_idx_in_eligible]
                        else:
                            # fallback: 从valid_actions中找到对应job_id+op_idx的action
                            machine_id = valid_actions[0][2]
                            for va in valid_actions:
                                if va[0] == job_id and va[1] == op_idx:
                                    machine_id = va[2]
                                    break
                        
                        action = (job_id, op_idx, machine_id)
                        
                        # 计算log_prob（使用compute_log_prob方法）
                        op_log_prob, machine_log_prob, _ = self.model.compute_log_prob(state_dict, action)
                        joint_log_prob = op_log_prob + machine_log_prob
                    else:
                        action = valid_actions[0][:3] if len(valid_actions[0]) > 3 else valid_actions[0]
                        joint_log_prob = torch.tensor(0.0)
                        value = torch.tensor([0.0])
            except Exception as e:
                action = valid_actions[0][:3] if len(valid_actions[0]) > 3 else valid_actions[0]
                joint_log_prob = torch.tensor(0.0)
                value = torch.tensor([0.0])

            valid_action_set = {va[:3] for va in valid_actions}
            if action not in valid_action_set:
                invalid_action_fallbacks += 1
                # 优先保持模型选中的(job, op)并投影到最近合法机器；若不存在则回退首个合法动作
                projected = None
                for va in valid_actions:
                    if va[0] == action[0] and va[1] == action[1]:
                        projected = va[:3]
                        break
                action = projected if projected is not None else valid_actions[0][:3]
                try:
                    op_log_prob, machine_log_prob, _ = self.model.compute_log_prob(state_dict, action)
                    joint_log_prob = op_log_prob + machine_log_prob
                except Exception:
                    joint_log_prob = torch.tensor(0.0)
            
            # 执行动作（env.step只接受3元组）
            next_state, reward, done, info = env.step(action)
            intrinsic_reward = self._compute_intrinsic_reward(state_dict, novelty_memory)
            game_reward, congestion_reward, br_gap_reward = self._compute_game_reward(
                state, next_state, action, valid_actions, parm_mk, batch_sizes
            )
            total_reward = reward + intrinsic_reward + game_reward
            
            trajectory.append({
                'state': {'env_state': state.copy(), 'parm_mk': parm_mk},
                'action': action,
                'reward': total_reward,
                'env_reward': reward,
                'intrinsic_reward': intrinsic_reward,
                'game_reward': game_reward,
                'congestion_reward': congestion_reward,
                'br_gap_reward': br_gap_reward,
                'value': value.item() if hasattr(value, 'item') else float(value),
                'log_prob': joint_log_prob.item() if hasattr(joint_log_prob, 'item') else float(joint_log_prob),
                'done': done
            })
            
            state = next_state
        if invalid_action_fallbacks > 0:
            print(f"  [PPO] invalid action fallbacks: {invalid_action_fallbacks}")
        
        return trajectory
    
    def _compute_gae(self, trajectories: List, gamma: float, lam: float) -> List:
        """计算GAE(λ) - 真正的广义优势估计"""
        rewards = [t['reward'] for t in trajectories]
        values = [t['value'] for t in trajectories]
        dones = [t['done'] for t in trajectories]
        
        advantages = []
        gae = 0
        
        for t in reversed(range(len(trajectories))):
            if t == len(trajectories) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + gamma * next_value * (1.0 - float(dones[t])) - values[t]
            gae = delta + gamma * lam * (1.0 - float(dones[t])) * gae
            advantages.insert(0, gae)
        
        # returns = advantages + values
        returns = [adv + val for adv, val in zip(advantages, values)]
        
        # 归一化advantages（有助于训练稳定性）
        advantages_tensor = torch.FloatTensor(advantages)
        advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (advantages_tensor.std() + 1e-8)
        
        for i, traj in enumerate(trajectories):
            traj['return'] = returns[i]
            traj['advantage'] = advantages_tensor[i].item()
        
        return trajectories
    
    def _ppo_update(self, trajectories: List, clip_epsilon: float,
                   value_coef: float, entropy_coef: float,
                   epochs: int, batch_size: int):
        """PPO更新 - 使用真正的Clipped Surrogate Objective"""
        if len(trajectories) == 0:
            return 0.0, 0.0, 0.0
        
        # 提取数据
        states = [t['state'] for t in trajectories]
        actions = [t['action'] for t in trajectories]
        returns = torch.FloatTensor([t['return'] for t in trajectories]).to(self.device)
        advantages = torch.FloatTensor([t['advantage'] for t in trajectories]).to(self.device)
        old_log_probs = torch.FloatTensor([t['log_prob'] for t in trajectories]).to(self.device)
        
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_updates = 0
        
        # 训练多个epoch
        for epoch in range(epochs):
            # 随机打乱
            indices = np.random.permutation(len(trajectories))
            
            for start in range(0, len(trajectories), batch_size):
                end = min(start + batch_size, len(trajectories))
                batch_idx = indices[start:end]
                
                batch_returns = returns[batch_idx]
                batch_advantages = advantages[batch_idx]
                batch_old_log_probs = old_log_probs[batch_idx]
                
                batch_policy_loss = torch.tensor(0.0, device=self.device)
                batch_value_loss = torch.tensor(0.0, device=self.device)
                batch_entropy = torch.tensor(0.0, device=self.device)
                valid_count = 0
                
                for j, i in enumerate(batch_idx):
                    state = states[i]
                    action = actions[i]
                    if not isinstance(state, dict) or 'env_state' not in state or 'parm_mk' not in state:
                        continue
                    
                    try:
                        state_dict = state
                        
                        # 使用compute_log_prob计算新的log_prob
                        op_log_prob, machine_log_prob, value = self.model.compute_log_prob(state_dict, action)
                        
                        # 如果log_prob是极大的负值（不可能的动作），跳过
                        if op_log_prob.item() < -1e7 or machine_log_prob.item() < -1e7:
                            continue
                        
                        new_log_prob = op_log_prob + machine_log_prob
                        
                        # 计算ratio
                        ratio = torch.exp(new_log_prob - batch_old_log_probs[j])
                        
                        # Clipped Surrogate Objective
                        adv = batch_advantages[j]
                        surr1 = ratio * adv
                        surr2 = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * adv
                        policy_loss = -torch.min(surr1, surr2)
                        
                        # Value loss
                        value_loss = F.mse_loss(value.squeeze(), batch_returns[j])
                        
                        # Entropy bonus（从op_logits计算）
                        # 需要重新forward获取op_logits用于entropy
                        op_logits, _, info, _ = self.model(state_dict, mode='pointer')
                        if len(op_logits) > 0:
                            op_probs = F.softmax(op_logits, dim=0)
                            op_entropy = -(op_probs * torch.log(op_probs + 1e-10)).sum()
                        else:
                            op_entropy = torch.tensor(0.0, device=self.device)
                        
                        # 总损失
                        loss = policy_loss + value_coef * value_loss - entropy_coef * op_entropy
                        
                        batch_policy_loss += policy_loss
                        batch_value_loss += value_loss
                        batch_entropy += op_entropy
                        valid_count += 1
                        
                    except Exception as e:
                        continue
                
                if valid_count > 0:
                    loss = (batch_policy_loss + value_coef * batch_value_loss - entropy_coef * batch_entropy) / valid_count
                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.PPO_MAX_GRAD_NORM)
                    self.optimizer.step()
                    
                    total_policy_loss += batch_policy_loss.item() / valid_count
                    total_value_loss += batch_value_loss.item() / valid_count
                    total_entropy += batch_entropy.item() / valid_count
                    total_updates += 1
            
            if (epoch + 1) % 2 == 0:
                print(f"    PPO Epoch {epoch+1}/{epochs} completed")
        
        if total_updates > 0:
            return total_policy_loss / total_updates, total_value_loss / total_updates, total_entropy / total_updates
        return 0.0, 0.0, 0.0
    
    # ==================== Full Pipeline ====================
    
    def run_full_pipeline(self, expert_data: List = None,
                         train_files: List[str] = None,
                         stages: List[str] = None,
                         ppo_iters: int = None,
                         ppo_epochs: int = None,
                         ppo_lr: float = None,
                         bc_init_model: Optional[str] = None,
                         dagger_init_model: Optional[str] = None,
                         ppo_init_model: Optional[str] = None,
                         strategy_mode: Optional[str] = None) -> Dict:
        """
        运行完整训练流程
        
        Args:
            expert_data: 专家数据（如果为None，需要提前收集）
            train_files: 训练文件列表
            stages: 要运行的阶段列表 ['bc', 'dagger', 'ppo']
            ppo_iters: PPO迭代次数
            ppo_epochs: PPO每次更新的epoch数
            ppo_lr: PPO学习率
        
        Returns:
            results: 各阶段结果
        """
        stages = stages or ['bc', 'dagger', 'ppo']
        strategy_mode = (strategy_mode or config.TRAINING_STRATEGY).strip().lower()
        if strategy_mode not in ['standard', 'explore_light', 'explore_only']:
            strategy_mode = 'standard'
        if strategy_mode == 'explore_only':
            stages = ['ppo']
        results = {}
        bc_init_model = config.BC_INIT_MODEL if bc_init_model is None else bc_init_model
        dagger_init_model = config.DAGGER_INIT_MODEL if dagger_init_model is None else dagger_init_model
        ppo_init_model = config.PPO_INIT_MODEL if ppo_init_model is None else ppo_init_model
        
        print("\n" + "="*70)
        print("Unified Training Pipeline")
        print("="*70)
        print(f"Stages: {stages}")
        print(f"Strategy: {strategy_mode}")
        print(f"Device: {self.device}")
        print(f"Model config: {self.model_config}")
        print("="*70 + "\n")
        
        # Stage 1: BC Pretraining
        bc_data = expert_data
        bc_epochs = None
        if expert_data and strategy_mode in ['explore_light', 'explore_only']:
            ratio = float(max(1e-6, min(1.0, config.EXPERT_DATA_RATIO)))
            if ratio < 1.0:
                keep_n = max(1, int(len(expert_data) * ratio))
                chosen = np.random.permutation(len(expert_data))[:keep_n]
                bc_data = [expert_data[i] for i in chosen]
                print(f"Strategy subsample expert_data: {len(expert_data)} -> {len(bc_data)} (ratio={ratio:.2f})")
        if strategy_mode == 'explore_light':
            bc_epochs = max(1, int(config.NUM_EPOCHS * float(config.EXPLORE_LIGHT_BC_EPOCH_RATIO)))

        if 'bc' in stages and bc_data:
            if len(expert_data) < 5000:
                print(
                    f"Warning: expert_data is small ({len(expert_data)} samples). "
                    "Generalization on Brandimarte may be poor; consider collecting >=5000 samples."
                )
            self._load_model_checkpoint(bc_init_model, "BC")
            results['bc'] = self._run_with_stage_log(
                'bc',
                self.bc_pretrain,
                bc_data,
                epochs=bc_epochs
            )
        
        # Stage 2: DAgger
        if 'dagger' in stages and train_files:
            # DAgger需要加载BC预训练模型或已有专家数据
            if 'bc' not in stages and expert_data:
                # 优先加载DAgger初始化权重；否则执行BC预热
                if not self._load_model_checkpoint(dagger_init_model, "DAgger"):
                    print("Pretraining with expert data before DAgger...")
                    self._run_with_stage_log(
                        'dagger_warmup_bc',
                        self.bc_pretrain,
                        expert_data,
                        epochs=config.DAGGER_WARMUP_EPOCHS,
                        batch_size=config.DAGGER_WARMUP_BATCH_SIZE
                    )
            elif 'bc' not in stages:
                self._load_model_checkpoint(dagger_init_model, "DAgger")
            dagger_kwargs = {}
            if strategy_mode == 'explore_light':
                dagger_kwargs = {
                    'num_iterations': min(int(config.DAGGER_ITERATIONS), 1),
                    'initial_beta': min(float(config.DAGGER_BETA_INITIAL), 0.4),
                    'beta_decay': min(float(config.DAGGER_BETA_DECAY), 0.6),
                }
            results['dagger'] = self._run_with_stage_log('dagger', self.dagger_train, train_files, **dagger_kwargs)
        
        # Stage 3: PPO
        if 'ppo' in stages and train_files:
            resume_current_model = (('bc' in stages) or ('dagger' in stages)) and (strategy_mode == 'standard')
            results['ppo'] = self._run_with_stage_log(
                'ppo',
                self.ppo_finetune,
                train_files, 
                num_iterations=ppo_iters,
                update_epochs=ppo_epochs,
                lr=ppo_lr,
                init_model_path=ppo_init_model,
                resume_current_model=resume_current_model
            )
        
        # 保存最终模型
        final_path = f"{self.model_save_dir}/unified_final.pt"
        save_unified_model(
            self.model, final_path,
            metrics={'stages': stages, 'results': results}
        )
        
        # 保存训练历史
        history_path = f"{self.run_dir}/training_history.json"
        self.training_history['ppo_eval'] = self.ppo_eval_history
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)

        latest_marker = f"{self.train_output_root}/latest_train_dir.txt"
        os.makedirs(self.train_output_root, exist_ok=True)
        with open(latest_marker, 'w', encoding='utf-8') as f:
            f.write(self.run_dir)
        
        print("\n" + "="*70)
        print("Training Pipeline Completed!")
        print(f"Final model saved to: {final_path}")
        print(f"Training history saved to: {history_path}")
        print("="*70)
        
        return results


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Unified FJSP Training')
    parser.add_argument('--stages', nargs='+', default=['bc'],
                       choices=['bc', 'dagger', 'ppo'],
                       help='Training stages to run')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use')
    parser.add_argument('--expert_data', default=None,
                       help='Path to expert data pickle file')
    parser.add_argument('--gnn_hidden', type=int, default=config.GNN_HIDDEN_DIM,
                       help='GNN hidden dimension')
    parser.add_argument('--gnn_layers', type=int, default=config.GNN_LAYERS,
                       help='Number of GNN layers')
    parser.add_argument('--pointer_type', type=str, default=config.POINTER_TYPE,
                       choices=['bilinear', 'attention'],
                       help='Pointer type: bilinear or attention (default: attention)')
    parser.add_argument('--gnn_residual_type', type=int, default=config.GNN_RESIDUAL_TYPE,
                       choices=[0, 1],
                       help='GNN residual type: 0=standard residual, 1=attention residual')
    parser.add_argument('--ppo_iters', type=int, default=config.PPO_ITERATIONS,
                       help='PPO iterations (default: 10)')
    parser.add_argument('--ppo_epochs', type=int, default=config.PPO_EPOCHS,
                       help='PPO update epochs per iteration (default: 4)')
    parser.add_argument('--ppo_lr', type=float, default=config.PPO_LR,
                       help='PPO learning rate (default: 0.0003)')
    parser.add_argument('--bc_init_model', type=str, default=None,
                       help='BC init model path (optional)')
    parser.add_argument('--dagger_init_model', type=str, default=None,
                       help='DAgger init model path (optional)')
    parser.add_argument('--ppo_init_model', type=str, default=None,
                       help='PPO init model path (optional)')
    parser.add_argument('--ppo_eval_interval', type=int, default=config.PPO_EVAL_INTERVAL,
                       help='Evaluate MK every X PPO iterations, 0 to disable')
    parser.add_argument('--ppo_plot_save_interval', type=int, default=config.PPO_PLOT_SAVE_INTERVAL,
                       help='Save PPO curves every X iterations')
    parser.add_argument('--strategy_mode', type=str, default=config.TRAINING_STRATEGY,
                       choices=['standard', 'explore_light', 'explore_only'],
                       help='Training strategy: standard|explore_light|explore_only')
    
    args = parser.parse_args()
    
    set_seed(config.SEED)
    config.PPO_EVAL_INTERVAL = max(0, int(args.ppo_eval_interval))
    config.PPO_PLOT_SAVE_INTERVAL = max(1, int(args.ppo_plot_save_interval))
    
    # 加载专家数据
    expert_data = None
    if args.expert_data:
        expert_data = load_pickle(args.expert_data)
    else:
        latest_run_marker = f"{config.TRAIN_DATA_DIR}/latest_collection_dir.txt"
        candidate_paths = []
        if os.path.exists(latest_run_marker):
            with open(latest_run_marker, 'r', encoding='utf-8') as f:
                latest_dir = Path(f.read().strip()).as_posix()
            candidate_paths.append(f"{latest_dir}/expert_data.pkl")
        candidate_paths.append(f"{config.TRAIN_DATA_DIR}/expert_data.pkl")
        for candidate in candidate_paths:
            if os.path.exists(candidate):
                print(f"Loading expert data from: {candidate}")
                expert_data = load_pickle(candidate)
                break
    
    # 获取训练文件
    train_files = []
    for source_name, source_path in config.TRAIN_SOURCES.items():
        if os.path.exists(source_path):
            files = [f"{source_path}/{f}" for f in os.listdir(source_path) if f.endswith('.fjs')]
            max_files = config.TRAIN_FILES_PER_SOURCE if config.TRAIN_FILES_PER_SOURCE > 0 else len(files)
            train_files.extend(files[:max_files])
    
    # 创建训练流程
    model_config = {
        'gnn_hidden_dim': args.gnn_hidden,
        'gnn_layers': args.gnn_layers,
        'gnn_residual_type': args.gnn_residual_type,
        'pointer_type': args.pointer_type,
    }
    
    pipeline = TrainingPipeline(device=args.device, model_config=model_config)
    
    # 运行训练
    results = pipeline.run_full_pipeline(
        expert_data=expert_data,
        train_files=train_files,
        stages=args.stages,
        ppo_iters=args.ppo_iters,
        ppo_epochs=args.ppo_epochs,
        ppo_lr=args.ppo_lr,
        bc_init_model=args.bc_init_model,
        dagger_init_model=args.dagger_init_model,
        ppo_init_model=args.ppo_init_model,
        strategy_mode=args.strategy_mode
    )
    
    print("\nResults:")
    for stage, result in results.items():
        print(f"  {stage}: {result}")


if __name__ == '__main__':
    main()
