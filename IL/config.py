"""
FJSP Imitation Learning Configuration

支持从config.json加载配置，同时保持向后兼容。
"""

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Config:
    """FJSP IL配置类"""
    
    # ==================== 路径配置 ====================
    ROOT_DIR: str = r"D:\yolo\fjsp_jyh"
    DATA_DIR: str = r"D:\yolo\fjsp_jyh\FJSP"
    GA_DIR: str = r"D:\yolo\fjsp_jyh\GA"
    OUTPUT_DIR: str = r"D:\yolo\fjsp_jyh\IL"
    MODEL_DIR: str = r"D:\yolo\fjsp_jyh\IL\models"
    MODEL_SAVE_DIR: str = r"D:\yolo\fjsp_jyh\IL\models"  # 兼容旧代码
    RESULT_DIR: str = r"D:\yolo\fjsp_jyh\IL\results"
    TEST_RESULTS_DIR: str = r"D:\yolo\fjsp_jyh\IL\results"  # 兼容旧代码
    LOG_DIR: str = r"D:\yolo\fjsp_jyh\IL\logs"
    VIZ_DIR: str = r"D:\yolo\fjsp_jyh\IL\visualizations"
    VIZ_DATA_DIR: str = r"D:\yolo\fjsp_jyh\IL\visualizations\data"
    VIZ_TRAIN_DIR: str = r"D:\yolo\fjsp_jyh\IL\visualizations\train"
    VIZ_TEST_DIR: str = r"D:\yolo\fjsp_jyh\IL\visualizations\eval"
    
    # 数据目录（兼容旧代码）
    TRAIN_DATA_DIR: str = r"D:\yolo\fjsp_jyh\IL\data"
    
    # ==================== 数据集配置 ====================
    TRAIN_SOURCES: Dict[str, str] = field(default_factory=lambda: {
        "Barnes": r"D:\yolo\fjsp_jyh\FJSP\Barnes",
        "Dauzere": r"D:\yolo\fjsp_jyh\FJSP\Dauzere", 
        "Hurink_sdata": r"D:\yolo\fjsp_jyh\FJSP\Hurink\sdata",
        "Hurink_edata": r"D:\yolo\fjsp_jyh\FJSP\Hurink\edata",
        "Hurink_rdata": r"D:\yolo\fjsp_jyh\FJSP\Hurink\rdata",
        "Hurink_vdata": r"D:\yolo\fjsp_jyh\FJSP\Hurink\vdata"
    })
    TEST_DATA_DIR: str = r"D:\yolo\fjsp_jyh\FJSP\Brandimarte"
    TEST_DATASETS: List[str] = field(default_factory=lambda: [
        "mk01.fjs", "mk02.fjs", "mk03.fjs", "mk04.fjs", "mk05.fjs",
        "mk06.fjs", "mk07.fjs", "mk08.fjs", "mk09.fjs", "mk10.fjs"
    ])
    FORBIDDEN_FOR_TRAINING: List[str] = field(default_factory=lambda: ["Brandimarte", "mk"])
    
    # SOTA目标值 (Brandimarte数据集)
    SOTA: Dict[str, int] = field(default_factory=lambda: {
        "mk01": 40, "mk02": 26, "mk03": 204, "mk04": 60, "mk05": 173,
        "mk06": 58, "mk07": 144, "mk08": 523, "mk09": 307, "mk10": 198
    })
    
    # ==================== 网络架构参数 ====================
    FEATURE_DIM: int = 16  # 手工特征维度（与graph_builder一致）
    STATE_DIM: int = 64  # 状态特征维度（与expert_data.pkl中的特征维度一致）
    HIDDEN_DIM: int = 256  # 隐藏层维度（与network.py默认值一致）
    GNN_HIDDEN_DIM: int = 64  # GNN隐藏层维度
    GNN_OUTPUT_DIM: int = 64  # GNN输出维度
    GNN_LAYERS: int = 3  # GNN层数
    POINTER_HIDDEN_DIM: int = 128  # Pointer Network隐藏维度
    MAX_JOBS: int = 50  # 最大作业数
    MAX_MACHINES: int = 30  # 最大机器数
    
    # ==================== 训练参数 ====================
    SEED: int = 42  # 随机种子
    BATCH_SIZE: int = 256
    LEARNING_RATE: float = 1e-4
    NUM_EPOCHS: int = 50
    WEIGHT_DECAY: float = 1e-4
    EARLY_STOPPING_PATIENCE: int = 10
    TRAIN_VAL_SPLIT: float = 0.8
    
    # ==================== DAgger参数 ====================
    DAGGER_ITERATIONS: int = 3
    DAGGER_BETA_INITIAL: float = 0.7
    DAGGER_BETA_DECAY: float = 0.8
    DAGGER_SAMPLES_PER_ITER: int = 1000
    DAGGER_EPOCHS_PER_ITER: int = 20
    
    # ==================== PPO参数 ====================
    PPO_ITERATIONS: int = 10
    PPO_LR: float = 3e-4
    PPO_GAMMA: float = 0.99
    PPO_LAMBDA: float = 0.95
    PPO_CLIP: float = 0.2
    PPO_VALUE_COEF: float = 0.5
    PPO_ENTROPY_COEF: float = 0.01
    PPO_MAX_GRAD_NORM: float = 0.5
    PPO_EPOCHS: int = 4
    PPO_BATCH_SIZE: int = 64
    
    # ==================== GA专家参数 ====================
    GA_ITERATIONS: int = 30
    GA_POP_SIZE: int = 30
    GA_SUBPOPULATIONS: int = 3
    GA_ELITE_SIZE: int = 5
    GA_MIGRATION_INTERVAL: int = 5
    GA_MIGRATION_RATE: float = 0.1
    GA_TIME_LIMIT: int = 300  # 秒，0表示无限制
    
    # ==================== 数据收集参数 ====================
    MAX_FILES_PER_SOURCE: int = 0  # 0表示全部
    USE_QUICK_MODE: bool = False
    MIN_SAMPLES_REQUIRED: int = 1000
    SAVE_INTERVAL: int = 100
    
    # ==================== 多目标优化参数 ====================
    MULTI_OBJECTIVE: bool = True  # 是否启用多目标优化
    OBJECTIVE_NAMES: List[str] = field(default_factory=lambda: ["makespan", "energy", "tardiness"])
    NUM_OBJECTIVES: int = 3  # 目标数量
    PREFERENCE_DIM: int = 3  # 偏好权重维度
    PREFERENCE_SAMPLES: int = 10  # 每个样本采样的偏好数量
    
    # ==================== 评估参数 ====================
    EVAL_NUM_RUNS: int = 5
    EVAL_BEAM_WIDTH: int = 3
    EVAL_SAVE_VIS: bool = True
    EVAL_COMPARE_SOTA: bool = True
    EVAL_USE_MCTS: bool = False  # 是否使用MCTS推理
    MCTS_SIMULATIONS: int = 100  # MCTS模拟次数
    
    # ==================== 设备配置 ====================
    USE_CUDA: bool = True
    CUDA_DEVICE: int = 0
    DEVICE: str = "cuda"  # 兼容旧代码，实际使用时会根据USE_CUDA和CUDA_DEVICE构建
    NUM_WORKERS: int = 4
    
    # ==================== 日志配置 ====================
    LOG_LEVEL: str = "INFO"
    LOG_SAVE_TO_FILE: bool = True
    
    # ==================== 调试选项 ====================
    DEBUG_VERIFY_SHAPES: bool = True
    DEBUG_PRINT_MODEL_SUMMARY: bool = True
    DEBUG_PROFILE_TIME: bool = False
    
    @classmethod
    def from_json(cls, json_path: str = None) -> "Config":
        """从JSON文件加载配置
        
        Args:
            json_path: JSON配置文件路径，默认为IL/config.json
            
        Returns:
            Config实例
        """
        if json_path is None:
            # 默认路径：当前文件所在目录的config.json
            json_path = os.path.join(os.path.dirname(__file__), "config.json")
        
        config = cls()
        
        if not os.path.exists(json_path):
            print(f"Warning: Config file {json_path} not found, using defaults")
            return config
        
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 映射JSON结构到Config属性
            mapping = {
                # 路径
                "paths.root_dir": "ROOT_DIR",
                "paths.data_dir": "DATA_DIR",
                "paths.ga_dir": "GA_DIR",
                "paths.output_dir": "OUTPUT_DIR",
                "paths.model_dir": "MODEL_DIR",
                "paths.model_save_dir": "MODEL_SAVE_DIR",
                "paths.result_dir": "RESULT_DIR",
                "paths.test_results_dir": "TEST_RESULTS_DIR",
                "paths.log_dir": "LOG_DIR",
                "paths.train_data_dir": "TRAIN_DATA_DIR",
                
                # 数据集
                "data.train_sources": "TRAIN_SOURCES",
                "data.test_data_dir": "TEST_DATA_DIR",
                "data.test_datasets": "TEST_DATASETS",
                "data.forbidden_for_training": "FORBIDDEN_FOR_TRAINING",
                
                # SOTA
                "sota_targets": "SOTA",
                
                # 网络
                "network.feature_dim": "FEATURE_DIM",
                "network.state_dim": "STATE_DIM",
                "network.hidden_dim": "HIDDEN_DIM",
                "network.gnn_hidden_dim": "GNN_HIDDEN_DIM",
                "network.gnn_output_dim": "GNN_OUTPUT_DIM",
                "network.gnn_layers": "GNN_LAYERS",
                "network.pointer_hidden_dim": "POINTER_HIDDEN_DIM",
                "network.max_jobs": "MAX_JOBS",
                "network.max_machines": "MAX_MACHINES",
                
                # 训练
                "training.seed": "SEED",
                "training.batch_size": "BATCH_SIZE",
                "training.learning_rate": "LEARNING_RATE",
                "training.num_epochs": "NUM_EPOCHS",
                "training.weight_decay": "WEIGHT_DECAY",
                "training.early_stopping_patience": "EARLY_STOPPING_PATIENCE",
                "training.train_val_split": "TRAIN_VAL_SPLIT",
                
                # DAgger
                "dagger.iterations": "DAGGER_ITERATIONS",
                "dagger.beta_initial": "DAGGER_BETA_INITIAL",
                "dagger.beta_decay": "DAGGER_BETA_DECAY",
                "dagger.samples_per_iter": "DAGGER_SAMPLES_PER_ITER",
                "dagger.epochs_per_iter": "DAGGER_EPOCHS_PER_ITER",
                
                # PPO
                "ppo.iterations": "PPO_ITERATIONS",
                "ppo.lr": "PPO_LR",
                "ppo.gamma": "PPO_GAMMA",
                "ppo.lambda": "PPO_LAMBDA",
                "ppo.clip": "PPO_CLIP",
                "ppo.value_coef": "PPO_VALUE_COEF",
                "ppo.entropy_coef": "PPO_ENTROPY_COEF",
                "ppo.max_grad_norm": "PPO_MAX_GRAD_NORM",
                "ppo.ppo_epochs": "PPO_EPOCHS",
                "ppo.batch_size": "PPO_BATCH_SIZE",
                
                # GA
                "ga_expert.iterations": "GA_ITERATIONS",
                "ga_expert.pop_size": "GA_POP_SIZE",
                "ga_expert.subpopulations": "GA_SUBPOPULATIONS",
                "ga_expert.elite_size": "GA_ELITE_SIZE",
                "ga_expert.migration_interval": "GA_MIGRATION_INTERVAL",
                "ga_expert.migration_rate": "GA_MIGRATION_RATE",
                "ga_expert.time_limit": "GA_TIME_LIMIT",
                
                # 数据收集
                "data_collection.max_files_per_source": "MAX_FILES_PER_SOURCE",
                "data_collection.use_quick_mode": "USE_QUICK_MODE",
                "data_collection.min_samples_required": "MIN_SAMPLES_REQUIRED",
                "data_collection.save_interval": "SAVE_INTERVAL",
                
                # 评估
                "evaluation.num_runs": "EVAL_NUM_RUNS",
                "evaluation.beam_width": "EVAL_BEAM_WIDTH",
                "evaluation.save_visualization": "EVAL_SAVE_VIS",
                "evaluation.compare_with_sota": "EVAL_COMPARE_SOTA",
                
                # 设备
                "device.use_cuda": "USE_CUDA",
                "device.cuda_device": "CUDA_DEVICE",
                "device.device": "DEVICE",
                "device.num_workers": "NUM_WORKERS",
                
                # 日志
                "logging.level": "LOG_LEVEL",
                "logging.save_to_file": "LOG_SAVE_TO_FILE",
                
                # 调试
                "debug.verify_shapes": "DEBUG_VERIFY_SHAPES",
                "debug.print_model_summary": "DEBUG_PRINT_MODEL_SUMMARY",
                "debug.profile_time": "DEBUG_PROFILE_TIME",
            }
            
            def is_comment_key(k):
                """检查是否是注释键"""
                return k.startswith('_comment')
            
            for json_key, attr_name in mapping.items():
                parts = json_key.split('.')
                value = data
                for part in parts:
                    if isinstance(value, dict):
                        # 跳过注释键
                        if is_comment_key(part):
                            value = None
                            break
                        value = value.get(part)
                        # 如果获取的值是字典，检查是否只包含注释
                        if isinstance(value, dict):
                            non_comment_keys = [k for k in value.keys() if not is_comment_key(k)]
                            if len(non_comment_keys) == 0:
                                value = None
                                break
                    else:
                        value = None
                        break
                
                if value is not None and not isinstance(value, dict):
                    setattr(config, attr_name, value)
            
            print(f"Loaded config from {json_path}")
            
        except Exception as e:
            print(f"Error loading config from {json_path}: {e}")
            print("Using default config")
        
        return config
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            k: v for k, v in self.__dict__.items() 
            if not k.startswith('_')
        }
    
    def print_config(self):
        """打印当前配置"""
        print("=" * 50)
        print("FJSP IL Configuration")
        print("=" * 50)
        for k, v in sorted(self.to_dict().items()):
            print(f"{k}: {v}")
        print("=" * 50)


# 全局配置实例（向后兼容）
config = Config.from_json()


if __name__ == "__main__":
    # 测试配置加载
    config.print_config()
