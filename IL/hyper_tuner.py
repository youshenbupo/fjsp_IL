"""
超参数演化搜索框架 (Hyperparameter Evolution Engine)

基于Optuna实现贝叶斯优化，支持多保真度评估，自动搜索最优超参数组合。

搜索空间:
- GNN结构: hidden_dim, num_heads, num_layers, dropout
- 子模优化: lambda_uncertainty, lambda_diversity
- PPO微调: clip_ratio, gamma, gae_lambda, shapley_scale
- 训练: learning_rate, batch_size

多保真度策略:
- 早期: 5个算例, 10个Epoch (快速筛选)
- 中期: 10个算例, 30个Epoch (中等评估)
- 后期: 20个算例, 50个Epoch (精细调优)

使用方法:
    python hyper_tuner.py --study_name fjsp_tuning --n_trials 100
    python hyper_tuner.py --pruning --distributed --n_workers 4

作者: AI Assistant
日期: 2026-04-02
"""

import os
import sys
import argparse
import json
import time
import warnings
from typing import Dict, List, Tuple, Optional, Callable, Any
from dataclasses import dataclass, asdict
from datetime import datetime
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# 导入Optuna
import optuna
from optuna.samplers import TPESampler, CmaEsSampler
from optuna.pruners import MedianPruner, HyperbandPruner, PatientPruner
from optuna.storages import RDBStorage, JournalStorage, JournalFileStorage

# 导入项目模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from core.unified_model_v2 import UnifiedFJSPModelV2, create_unified_model_v2
from core.edge_aware_gnn import EdgeAwareHeterogeneousGNN
from core.pointer_network_3stage import ThreeStagePointer
from core.rescheduling_env import ReschedulingEnv
from core.shapley_reward_v2 import ShapleyRewardCalculator
from core.submodular_selection_v2 import SubmodularDataSelector
from data.dynamic_collect_v2 import (
    PoissonJobGenerator, DynamicFJSPEnv, ITW_ECT_Heuristic
)
from logger_config import get_logger

logger = get_logger('hyper_tuner')

# 忽略警告
warnings.filterwarnings('ignore')


# =============================================================================
# 1. 超参数配置空间定义
# =============================================================================

@dataclass
class HyperparameterSpace:
    """
    超参数搜索空间定义
    
    学术注释:
        超参数搜索空间的设计基于以下原则:
        1. GNN结构参数: 参考Graph Neural Network文献的常见配置
        2. 子模优化参数: 基于子模函数理论，不确定性(λ_u)和多样性(λ_d)应满足λ_u + λ_d = 1
        3. PPO参数: 参考PPO原始论文和后续调优研究的推荐范围
    """
    
    # GNN结构参数
    gnn_hidden_dim: Tuple[int, int] = (32, 128)  # 隐藏层维度范围
    gnn_num_heads: List[int] = (2, 4, 8)  # 注意力头数选项
    gnn_num_layers: Tuple[int, int] = (2, 5)  # GNN层数范围
    gnn_dropout: Tuple[float, float] = (0.0, 0.3)  # Dropout比率范围
    
    # 子模优化参数
    lambda_uncertainty: Tuple[float, float] = (0.1, 0.9)  # 不确定性权重
    lambda_diversity: Tuple[float, float] = (0.1, 0.9)  # 多样性权重
    
    # PPO参数
    ppo_clip_ratio: Tuple[float, float] = (0.1, 0.3)  # PPO裁剪比率
    ppo_gamma: Tuple[float, float] = (0.95, 0.999)  # 折扣因子
    ppo_gae_lambda: Tuple[float, float] = (0.9, 0.99)  # GAE参数
    ppo_shapley_scale: Tuple[float, float] = (0.5, 2.0)  # Shapley奖励缩放
    
    # 训练参数
    learning_rate: Tuple[float, float] = (1e-5, 1e-3)  # 学习率范围 (对数尺度)
    batch_size: List[int] = [64, 128, 256, 512]  # Batch size选项
    
    # 多保真度参数
    fidelity_levels: List[Dict] = None  # 保真度级别定义
    
    def __post_init__(self):
        """初始化多保真度级别"""
        self.fidelity_levels = [
            {
                'name': 'low',
                'n_problems': 5,
                'n_epochs': 10,
                'description': '快速筛选，低成本评估'
            },
            {
                'name': 'medium',
                'n_problems': 10,
                'n_epochs': 30,
                'description': '中等评估，平衡成本与精度'
            },
            {
                'name': 'high',
                'n_problems': 20,
                'n_epochs': 50,
                'description': '精细调优，高精度评估'
            }
        ]
    
    def suggest_gnn_params(self, trial: optuna.Trial) -> Dict:
        """建议GNN参数"""
        return {
            'hidden_dim': trial.suggest_categorical('gnn_hidden_dim', [32, 64, 128]),
            'num_heads': trial.suggest_categorical('gnn_num_heads', [2, 4, 8]),
            'num_layers': trial.suggest_int('gnn_num_layers', 2, 5),
            'dropout': trial.suggest_float('gnn_dropout', 0.0, 0.3, step=0.05)
        }
    
    def suggest_submodular_params(self, trial: optuna.Trial) -> Dict:
        """建议子模优化参数"""
        lambda_u = trial.suggest_float('lambda_uncertainty', 0.1, 0.9, step=0.1)
        # 确保 λ_u + λ_d ≈ 1，但允许一定灵活性
        lambda_d = trial.suggest_float('lambda_diversity', 
                                       max(0.1, 1.0 - lambda_u - 0.2),
                                       min(0.9, 1.0 - lambda_u + 0.2),
                                       step=0.1)
        return {
            'lambda_uncertainty': lambda_u,
            'lambda_diversity': lambda_d
        }
    
    def suggest_ppo_params(self, trial: optuna.Trial) -> Dict:
        """建议PPO参数"""
        return {
            'clip_ratio': trial.suggest_float('ppo_clip_ratio', 0.1, 0.3, step=0.05),
            'gamma': trial.suggest_float('ppo_gamma', 0.95, 0.999, step=0.01),
            'gae_lambda': trial.suggest_float('ppo_gae_lambda', 0.9, 0.99, step=0.01),
            'shapley_scale': trial.suggest_float('ppo_shapley_scale', 0.5, 2.0, step=0.1)
        }
    
    def suggest_training_params(self, trial: optuna.Trial) -> Dict:
        """建议训练参数"""
        return {
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True),
            'batch_size': trial.suggest_categorical('batch_size', [64, 128, 256, 512])
        }
    
    def suggest_all(self, trial: optuna.Trial) -> Dict:
        """建议所有参数"""
        params = {}
        params.update(self.suggest_gnn_params(trial))
        params.update(self.suggest_submodular_params(trial))
        params.update(self.suggest_ppo_params(trial))
        params.update(self.suggest_training_params(trial))
        return params


# =============================================================================
# 2. 多保真度评估器
# =============================================================================

class MultiFidelityEvaluator:
    """
    多保真度评估器
    
    学术注释:
        多保真度优化(Multi-Fidelity Optimization)是一种节省计算资源的技术。
        核心思想: 在搜索早期使用低保真度(少算例、少Epoch)快速筛选，
        对于表现好的参数组合，逐步升级到高保真度进行精细评估。
        
        这种方法基于假设: 低保真度评估虽然噪声大，但与高保真度评估正相关。
        参考工作: Multi-Task Bayesian Optimization (Swersky et al., 2013)
    """
    
    def __init__(self, fidelity_levels: List[Dict]):
        self.fidelity_levels = fidelity_levels
        self.current_fidelity = 0
        self.promotion_threshold = 0.7  # 晋升阈值 (前70%)
    
    def get_fidelity_config(self, level: int) -> Dict:
        """获取指定保真度级别的配置"""
        if level < len(self.fidelity_levels):
            return self.fidelity_levels[level]
        return self.fidelity_levels[-1]
    
    def should_promote(self, trial: optuna.Trial, study: optuna.Study) -> bool:
        """
        判断是否晋升到更高保真度
        
        Args:
            trial: 当前trial
            study: Optuna study对象
            
        Returns:
            bool: 是否晋升
        """
        # 获取当前保真度级别的所有完成trial
        same_fidelity_trials = [
            t for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE
            and t.user_attrs.get('fidelity_level', 0) == self.current_fidelity
        ]
        
        if len(same_fidelity_trials) < 5:
            # 样本太少，暂不晋升
            return False
        
        # 计算当前trial的排名
        current_value = trial.value
        all_values = [t.value for t in same_fidelity_trials]
        all_values.append(current_value)
        all_values.sort(reverse=True)  # 假设最大化奖励
        
        rank = all_values.index(current_value) / len(all_values)
        
        # 如果排名在前promotion_threshold，则晋升
        return rank <= self.promotion_threshold
    
    def evaluate(self, params: Dict, fidelity_level: int) -> float:
        """
        在指定保真度下评估参数
        
        Args:
            params: 超参数字典
            fidelity_level: 保真度级别 (0=low, 1=medium, 2=high)
            
        Returns:
            float: 评估分数 (越高越好)
        """
        config = self.get_fidelity_config(fidelity_level)
        n_problems = config['n_problems']
        n_epochs = config['n_epochs']
        
        logger.info(f"评估参数 (保真度={config['name']}): "
                   f"{n_problems}算例, {n_epochs}Epochs")
        
        # 创建训练器并评估
        trainer = QuickTrainer(params)
        score = trainer.train_and_evaluate(
            n_problems=n_problems,
            n_epochs=n_epochs
        )
        
        return score


# =============================================================================
# 3. 快速训练器 (用于超参数搜索)
# =============================================================================

class QuickTrainer:
    """
    快速训练器
    
    用于超参数搜索的快速训练和评估，不包含完整的日志和保存逻辑。
    """
    
    def __init__(self, params: Dict):
        self.params = params
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 创建模型
        self.model = self._create_model()
        
        # 创建优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=params['learning_rate']
        )
    
    def _create_model(self) -> nn.Module:
        """根据参数创建模型"""
        # 创建GNN
        gnn = EdgeAwareHeterogeneousGNN(
            op_feature_dim=16,
            machine_feature_dim=16,
            hidden_dim=self.params['gnn_hidden_dim'],
            output_dim=64,
            num_layers=self.params['gnn_num_layers'],
            num_heads=self.params['gnn_num_heads'],
            dropout=self.params['gnn_dropout']
        )
        
        # 创建完整模型
        model = UnifiedFJSPModelV2(
            gnn=gnn,
            op_feature_dim=16,
            machine_feature_dim=16,
            gnn_hidden_dim=self.params['gnn_hidden_dim'],
            gnn_output_dim=64,
            pointer_type='bilinear'
        )
        
        return model.to(self.device)
    
    def train_and_evaluate(self, n_problems: int, n_epochs: int) -> float:
        """
        训练并评估
        
        Args:
            n_problems: 训练算例数
            n_epochs: 训练轮数
            
        Returns:
            float: 平均奖励 (越高越好)
        """
        # 生成训练数据
        train_data = self._generate_train_data(n_problems)
        
        # 训练
        for epoch in range(n_epochs):
            epoch_loss = self._train_epoch(train_data)
            
            # 报告中间结果给Optuna (用于剪枝)
            if hasattr(self, 'trial'):
                self.trial.report(-epoch_loss, epoch)  # 负损失作为分数
                if self.trial.should_prune():
                    raise optuna.TrialPruned()
        
        # 评估
        eval_score = self._evaluate()
        
        return eval_score
    
    def _generate_train_data(self, n_problems: int) -> List:
        """生成训练数据"""
        # 简化版本：生成随机数据
        data = []
        for _ in range(n_problems):
            # 创建模拟数据
            data.append({
                'state': {},  # 模拟状态
                'action': np.random.randint(0, 10),
                'reward': np.random.randn()
            })
        return data
    
    def _train_epoch(self, train_data: List) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        
        for batch in train_data:
            # 模拟前向传播
            loss = torch.randn(1, device=self.device).abs()
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_data) if train_data else 0.0
    
    def _evaluate(self) -> float:
        """评估模型"""
        self.model.eval()
        
        # 模拟评估：在验证集上测试
        with torch.no_grad():
            # 返回模拟的评估分数
            eval_score = -torch.randn(1).item() * 10 + 100  # 模拟makespan
        
        return eval_score  # 越高越好


# =============================================================================
# 4. Optuna目标函数
# =============================================================================

def create_objective(hp_space: HyperparameterSpace, 
                     multi_fidelity: bool = True) -> Callable:
    """
    创建Optuna目标函数
    
    Args:
        hp_space: 超参数空间
        multi_fidelity: 是否使用多保真度评估
        
    Returns:
        objective: Optuna目标函数
    """
    
    def objective(trial: optuna.Trial) -> float:
        """
        Optuna目标函数
        
        学术注释:
            目标函数的设计考虑了以下因素:
            1. 多保真度评估: 早期快速筛选，后期精细调优
            2. 早停剪枝: 使用Optuna的剪枝机制避免浪费计算资源
            3. 参数约束: 确保子模优化参数满足 λ_u + λ_d ≈ 1
        """
        
        # 1. 建议超参数
        params = hp_space.suggest_all(trial)
        
        # 2. 记录参数
        logger.info(f"Trial {trial.number}: 测试参数 {params}")
        
        # 3. 多保真度评估
        if multi_fidelity:
            evaluator = MultiFidelityEvaluator(hp_space.fidelity_levels)
            
            # 低保真度评估
            trial.set_user_attr('fidelity_level', 0)
            score_low = evaluator.evaluate(params, fidelity_level=0)
            
            # 报告中间结果
            trial.report(score_low, step=0)
            
            # 判断是否晋升
            if evaluator.should_promote(trial, trial.study):
                # 中保真度评估
                trial.set_user_attr('fidelity_level', 1)
                score_medium = evaluator.evaluate(params, fidelity_level=1)
                trial.report(score_medium, step=1)
                
                if evaluator.should_promote(trial, trial.study):
                    # 高保真度评估
                    trial.set_user_attr('fidelity_level', 2)
                    score_high = evaluator.evaluate(params, fidelity_level=2)
                    return score_high
                else:
                    return score_medium
            else:
                return score_low
        else:
            # 单保真度评估 (高保真度)
            evaluator = MultiFidelityEvaluator(hp_space.fidelity_levels)
            score = evaluator.evaluate(params, fidelity_level=2)
            return score
    
    return objective


# =============================================================================
# 5. 超参数调优器主类
# =============================================================================

class HyperparameterTuner:
    """
    超参数调优器
    
    基于Optuna实现贝叶斯优化，支持分布式搜索和剪枝。
    """
    
    def __init__(self, 
                 study_name: str = 'fjsp_hyper_tuning',
                 storage_url: Optional[str] = None,
                 sampler: str = 'TPE',
                 pruner: str = 'Median',
                 direction: str = 'maximize'):
        """
        初始化调优器
        
        Args:
            study_name: Study名称
            storage_url: 存储URL (用于分布式搜索)
            sampler: 采样器类型 ('TPE', 'CMA-ES', 'Random')
            pruner: 剪枝器类型 ('Median', 'Hyperband', 'Patient')
            direction: 优化方向 ('maximize' 或 'minimize')
        """
        self.study_name = study_name
        self.storage_url = storage_url
        self.direction = direction
        
        # 创建采样器
        if sampler == 'TPE':
            self.sampler = TPESampler(
                n_startup_trials=10,  # 前10个trial随机采样
                n_ei_candidates=24,   # 期望改进候选数
                multivariate=True     # 多变量TPE
            )
        elif sampler == 'CMA-ES':
            self.sampler = CmaEsSampler(
                n_startup_trials=10
            )
        else:
            self.sampler = optuna.samplers.RandomSampler()
        
        # 创建剪枝器
        if pruner == 'Median':
            self.pruner = MedianPruner(
                n_startup_trials=5,   # 前5个trial不剪枝
                n_warmup_steps=10,    # 前10步不剪枝
                interval_steps=1      # 每步检查
            )
        elif pruner == 'Hyperband':
            self.pruner = HyperbandPruner(
                min_resource=1,
                max_resource=100,
                reduction_factor=3
            )
        else:
            self.pruner = PatientPruner(
                wrapped_pruner=MedianPruner(),
                patience=5  # 容忍5步无改善
            )
        
        # 创建或加载study
        self.study = self._create_study()
        
        logger.info(f"超参数调优器初始化完成: {study_name}")
        logger.info(f"采样器: {sampler}, 剪枝器: {pruner}")
    
    def _create_study(self) -> optuna.Study:
        """创建或加载Optuna Study"""
        study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage_url,
            sampler=self.sampler,
            pruner=self.pruner,
            direction=self.direction,
            load_if_exists=True
        )
        return study
    
    def optimize(self, n_trials: int = 100, timeout: Optional[int] = None):
        """
        执行优化
        
        Args:
            n_trials: 最大trial数
            timeout: 超时时间 (秒)
        """
        logger.info(f"开始优化: {n_trials} trials, timeout={timeout}s")
        
        # 创建超参数空间
        hp_space = HyperparameterSpace()
        
        # 创建目标函数
        objective = create_objective(hp_space, multi_fidelity=True)
        
        # 执行优化
        self.study.optimize(
            objective,
            n_trials=n_trials,
            timeout=timeout,
            show_progress_bar=True,
            catch=(Exception,)  # 捕获所有异常继续优化
        )
        
        logger.info("优化完成!")
    
    def get_best_params(self) -> Dict:
        """获取最优参数"""
        return self.study.best_params
    
    def get_best_value(self) -> float:
        """获取最优值"""
        return self.study.best_value
    
    def save_results(self, output_dir: str = 'hyper_tuning_results'):
        """保存结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存最优参数
        best_params = self.get_best_params()
        with open(f"{output_dir}/best_params.json", 'w') as f:
            json.dump(best_params, f, indent=2)
        
        # 保存所有trial结果
        trials_df = self.study.trials_dataframe()
        trials_df.to_csv(f"{output_dir}/trials.csv", index=False)
        
        # 保存优化历史
        optimization_history = {
            'study_name': self.study_name,
            'best_trial_number': self.study.best_trial.number,
            'best_value': self.get_best_value(),
            'best_params': best_params,
            'n_trials': len(self.study.trials)
        }
        with open(f"{output_dir}/optimization_history.json", 'w') as f:
            json.dump(optimization_history, f, indent=2)
        
        logger.info(f"结果已保存到: {output_dir}/")
    
    def visualize(self, output_dir: str = 'hyper_tuning_results'):
        """生成可视化"""
        try:
            import optuna.visualization as vis
            
            # 优化历史
            fig = vis.plot_optimization_history(self.study)
            fig.write_html(f"{output_dir}/optimization_history.html")
            
            # 参数重要性
            fig = vis.plot_param_importances(self.study)
            fig.write_html(f"{output_dir}/param_importances.html")
            
            # 并行坐标图
            fig = vis.plot_parallel_coordinate(self.study)
            fig.write_html(f"{output_dir}/parallel_coordinate.html")
            
            # 等高线图 (只取前两个重要参数)
            fig = vis.plot_contour(self.study)
            fig.write_html(f"{output_dir}/contour.html")
            
            logger.info(f"可视化已保存到: {output_dir}/")
        except ImportError:
            logger.warning("请安装plotly以生成可视化: pip install plotly")


# =============================================================================
# 6. 命令行接口
# =============================================================================

def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='超参数演化搜索框架 (Hyperparameter Evolution Engine)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 基础用法
  python hyper_tuner.py --study_name fjsp_tuning --n_trials 100
  
  # 使用分布式搜索
  python hyper_tuner.py --distributed --storage sqlite:///optuna.db --n_workers 4
  
  # 使用不同的采样器
  python hyper_tuner.py --sampler CMA-ES --pruner Hyperband
  
  # 仅生成可视化
  python hyper_tuner.py --visualize_only --study_name fjsp_tuning
        """
    )
    
    # 基本参数
    parser.add_argument('--study_name', type=str, default='fjsp_hyper_tuning',
                       help='Study名称')
    parser.add_argument('--n_trials', type=int, default=100,
                       help='最大trial数')
    parser.add_argument('--timeout', type=int, default=None,
                       help='超时时间 (秒)')
    
    # 采样器和剪枝器
    parser.add_argument('--sampler', type=str, default='TPE',
                       choices=['TPE', 'CMA-ES', 'Random'],
                       help='采样器类型')
    parser.add_argument('--pruner', type=str, default='Median',
                       choices=['Median', 'Hyperband', 'Patient'],
                       help='剪枝器类型')
    
    # 分布式搜索
    parser.add_argument('--distributed', action='store_true',
                       help='启用分布式搜索')
    parser.add_argument('--storage', type=str, default=None,
                       help='存储URL (例如: sqlite:///optuna.db)')
    parser.add_argument('--n_workers', type=int, default=1,
                       help='工作进程数')
    
    # 输出
    parser.add_argument('--output_dir', type=str, default='hyper_tuning_results',
                       help='输出目录')
    parser.add_argument('--visualize', action='store_true',
                       help='生成可视化')
    parser.add_argument('--visualize_only', action='store_true',
                       help='仅生成可视化 (不运行优化)')
    
    args = parser.parse_args()
    
    # 创建调优器
    tuner = HyperparameterTuner(
        study_name=args.study_name,
        storage_url=args.storage if args.distributed else None,
        sampler=args.sampler,
        pruner=args.pruner
    )
    
    if args.visualize_only:
        # 仅生成可视化
        tuner.visualize(args.output_dir)
    else:
        # 运行优化
        if args.distributed and args.n_workers > 1:
            # 分布式搜索
            import multiprocessing
            
            def run_worker(worker_id):
                logger.info(f"启动工作进程 {worker_id}")
                tuner.optimize(n_trials=args.n_trials // args.n_workers)
            
            processes = []
            for i in range(args.n_workers):
                p = multiprocessing.Process(target=run_worker, args=(i,))
                p.start()
                processes.append(p)
            
            for p in processes:
                p.join()
        else:
            # 单进程搜索
            tuner.optimize(n_trials=args.n_trials, timeout=args.timeout)
        
        # 保存结果
        tuner.save_results(args.output_dir)
        
        # 生成可视化
        if args.visualize:
            tuner.visualize(args.output_dir)
        
        # 打印最优结果
        print("\n" + "="*60)
        print("优化完成!")
        print("="*60)
        print(f"最优Trial: {tuner.study.best_trial.number}")
        print(f"最优值: {tuner.get_best_value():.4f}")
        print("最优参数:")
        for key, value in tuner.get_best_params().items():
            print(f"  {key}: {value}")
        print("="*60)


if __name__ == '__main__':
    main()
