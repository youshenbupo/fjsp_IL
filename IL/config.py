"""FJSP Imitation Learning Configuration (精简版)."""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class Config:
    """仅保留当前代码实际使用的配置项。"""

    # 路径
    TRAIN_DATA_DIR: str = "IL/data"

    # 数据集
    TRAIN_SOURCES: Dict[str, str] = field(default_factory=lambda: {
        "MKLike": "FJSP/MKLike"
    })
    TEST_DATA_DIR: str = "FJSP/Brandimarte"
    TEST_DATASETS: List[str] = field(default_factory=lambda: [
        "mk01.fjs", "mk02.fjs", "mk03.fjs", "mk04.fjs", "mk05.fjs",
        "mk06.fjs", "mk07.fjs", "mk08.fjs", "mk09.fjs", "mk10.fjs"
    ])
    SOTA: Dict[str, int] = field(default_factory=lambda: {
        "mk01": 40, "mk02": 27, "mk03": 204, "mk04": 64, "mk05": 173,
        "mk06": 69, "mk07": 146, "mk08": 527, "mk09": 331, "mk10": 222
    })

    # 网络
    GNN_HIDDEN_DIM: int = 64
    GNN_LAYERS: int = 3
    GNN_RESIDUAL_TYPE: int = 0
    POINTER_TYPE: str = "attention"

    # 训练
    SEED: int = 42
    BATCH_SIZE: int = 32
    NUM_EPOCHS: int = 60
    TRAIN_VAL_SPLIT: float = 0.8
    BC_VAL_MAX_SAMPLES: int = 200
    TRAIN_FILES_PER_SOURCE: int = 5
    BC_INIT_MODEL: str = ""
    TRAINING_STRATEGY: str = "standard"  # standard | explore_light | explore_only
    EXPERT_DATA_RATIO: float = 1.0  # BC阶段使用专家样本比例（0,1]
    EXPLORE_LIGHT_BC_EPOCH_RATIO: float = 0.3  # explore_light下BC轮数缩放

    # DAgger
    DAGGER_ITERATIONS: int = 3
    DAGGER_BETA_INITIAL: float = 0.7
    DAGGER_BETA_DECAY: float = 0.8
    DAGGER_BETA_MIN: float = 0.0
    DAGGER_MAX_FILES: int = 3
    DAGGER_RETRAIN_EPOCHS: int = 8
    DAGGER_RETRAIN_BATCH_SIZE: int = 128
    DAGGER_WARMUP_EPOCHS: int = 5
    DAGGER_WARMUP_BATCH_SIZE: int = 16
    DAGGER_INIT_MODEL: str = ""

    # PPO
    PPO_ITERATIONS: int = 20
    PPO_LR: float = 3e-4
    PPO_GAMMA: float = 0.99
    PPO_LAMBDA: float = 0.95
    PPO_CLIP: float = 0.2
    PPO_VALUE_COEF: float = 0.5
    PPO_ENTROPY_COEF: float = 0.01
    PPO_ENTROPY_COEF_END: float = 0.003
    PPO_MAX_GRAD_NORM: float = 0.5
    PPO_EPOCHS: int = 6
    PPO_BATCH_SIZE: int = 64
    PPO_EPISODES_PER_ITER: int = 6
    PPO_MAX_FILES: int = 2
    PPO_EXPLORATION_TEMPERATURE: float = 1.2
    PPO_INTRINSIC_REWARD_COEF: float = 0.05
    PPO_NOVELTY_MEMORY_SIZE: int = 512
    PPO_NOVELTY_REWARD_CLIP: float = 1.0
    PPO_GAME_REWARD_ENABLED: bool = True
    PPO_GAME_CONGESTION_COEF: float = 0.05
    PPO_GAME_BR_GAP_COEF: float = 0.05
    PPO_GAME_BR_GAP_CLIP: float = 2.0
    PPO_GAME_BR_LOAD_WEIGHT: float = 0.5
    PPO_INIT_MODEL: str = ""
    PPO_PREFER_DAGGER_CHECKPOINT: bool = True
    PPO_EVAL_INTERVAL: int = 5
    PPO_EVAL_RUNS: int = 1
    PPO_PLOT_SAVE_INTERVAL: int = 2
    PPO_PLOT_ENABLED: bool = True

    # GA与采集
    GA_ITERATIONS: int = 30
    GA_POP_SIZE: int = 30
    GA_CROSSOVER_PROB: float = 0.9
    GA_MUTATION_PROB: float = 0.4
    GA_COLLECTION_SUBPOPULATIONS: int = 1
    GA_COLLECTION_EXCHANGE_ITERATIONS: int = 0
    GA_SMALL_INSTANCE_THRESHOLD: int = 50
    GA_MEDIUM_INSTANCE_THRESHOLD: int = 100
    GA_SMALL_INSTANCE_MAX_ITER: int = 20
    GA_SMALL_INSTANCE_MAX_POP: int = 20
    GA_LARGE_INSTANCE_MIN_ITER: int = 50
    GA_LARGE_INSTANCE_MIN_POP: int = 50
    NUM_EPISODES: int = 1
    MAX_FILES_PER_SOURCE: int = 2
    MIN_SAMPLES_REQUIRED: int = 5000
    SAVE_INTERVAL: int = 200
    COLLECTION_QUALITY_FILTER_PERCENTILE: float = 100.0
    COLLECTION_PERTURBATION_PROB: float = 0.0
    COLLECTION_USE_TIMESTAMP_SUBDIR: bool = True
    COLLECTION_TIMESTAMP_FORMAT: str = "%Y%m%d_%H%M%S"
    COLLECTION_RESULTS_LIMIT: int = 50
    COLLECTION_SAVE_CONFIG_SNAPSHOT: bool = True

    @classmethod
    def from_json(cls, json_path: str = None) -> "Config":
        if json_path is None:
            json_path = f"{Path(__file__).parent.as_posix()}/config.json"

        cfg = cls()
        if not os.path.exists(json_path):
            print(f"Warning: Config file {json_path} not found, using defaults")
            return cfg

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            mapping = {
                "paths.train_data_dir": "TRAIN_DATA_DIR",
                "data.train_sources": "TRAIN_SOURCES",
                "data.test_data_dir": "TEST_DATA_DIR",
                "data.test_datasets": "TEST_DATASETS",
                "sota_targets": "SOTA",
                "network.gnn_hidden_dim": "GNN_HIDDEN_DIM",
                "network.gnn_layers": "GNN_LAYERS",
                "network.gnn_residual_type": "GNN_RESIDUAL_TYPE",
                "network.pointer_type": "POINTER_TYPE",
                "training.seed": "SEED",
                "training.batch_size": "BATCH_SIZE",
                "training.num_epochs": "NUM_EPOCHS",
                "training.train_val_split": "TRAIN_VAL_SPLIT",
                "training.bc_val_max_samples": "BC_VAL_MAX_SAMPLES",
                "training.train_files_per_source": "TRAIN_FILES_PER_SOURCE",
                "training.bc_init_model": "BC_INIT_MODEL",
                "training.strategy": "TRAINING_STRATEGY",
                "training.expert_data_ratio": "EXPERT_DATA_RATIO",
                "training.explore_light_bc_epoch_ratio": "EXPLORE_LIGHT_BC_EPOCH_RATIO",
                "dagger.iterations": "DAGGER_ITERATIONS",
                "dagger.beta_initial": "DAGGER_BETA_INITIAL",
                "dagger.beta_decay": "DAGGER_BETA_DECAY",
                "dagger.beta_min": "DAGGER_BETA_MIN",
                "dagger.max_files": "DAGGER_MAX_FILES",
                "dagger.retrain_epochs": "DAGGER_RETRAIN_EPOCHS",
                "dagger.retrain_batch_size": "DAGGER_RETRAIN_BATCH_SIZE",
                "dagger.warmup_epochs": "DAGGER_WARMUP_EPOCHS",
                "dagger.warmup_batch_size": "DAGGER_WARMUP_BATCH_SIZE",
                "dagger.init_model": "DAGGER_INIT_MODEL",
                "ppo.iterations": "PPO_ITERATIONS",
                "ppo.lr": "PPO_LR",
                "ppo.gamma": "PPO_GAMMA",
                "ppo.lambda": "PPO_LAMBDA",
                "ppo.clip": "PPO_CLIP",
                "ppo.value_coef": "PPO_VALUE_COEF",
                "ppo.entropy_coef": "PPO_ENTROPY_COEF",
                "ppo.entropy_coef_end": "PPO_ENTROPY_COEF_END",
                "ppo.max_grad_norm": "PPO_MAX_GRAD_NORM",
                "ppo.ppo_epochs": "PPO_EPOCHS",
                "ppo.batch_size": "PPO_BATCH_SIZE",
                "ppo.episodes_per_iter": "PPO_EPISODES_PER_ITER",
                "ppo.max_files": "PPO_MAX_FILES",
                "ppo.exploration_temperature": "PPO_EXPLORATION_TEMPERATURE",
                "ppo.intrinsic_reward_coef": "PPO_INTRINSIC_REWARD_COEF",
                "ppo.novelty_memory_size": "PPO_NOVELTY_MEMORY_SIZE",
                "ppo.novelty_reward_clip": "PPO_NOVELTY_REWARD_CLIP",
                "ppo.game_reward_enabled": "PPO_GAME_REWARD_ENABLED",
                "ppo.game_congestion_coef": "PPO_GAME_CONGESTION_COEF",
                "ppo.game_br_gap_coef": "PPO_GAME_BR_GAP_COEF",
                "ppo.game_br_gap_clip": "PPO_GAME_BR_GAP_CLIP",
                "ppo.game_br_load_weight": "PPO_GAME_BR_LOAD_WEIGHT",
                "ppo.init_model": "PPO_INIT_MODEL",
                "ppo.prefer_dagger_checkpoint": "PPO_PREFER_DAGGER_CHECKPOINT",
                "ppo.eval_interval": "PPO_EVAL_INTERVAL",
                "ppo.eval_runs": "PPO_EVAL_RUNS",
                "ppo.plot_save_interval": "PPO_PLOT_SAVE_INTERVAL",
                "ppo.plot_enabled": "PPO_PLOT_ENABLED",
                "ga_expert.iterations": "GA_ITERATIONS",
                "ga_expert.pop_size": "GA_POP_SIZE",
                "ga_expert.crossover_prob": "GA_CROSSOVER_PROB",
                "ga_expert.mutation_prob": "GA_MUTATION_PROB",
                "ga_expert.collection_subpopulations": "GA_COLLECTION_SUBPOPULATIONS",
                "ga_expert.collection_exchange_iterations": "GA_COLLECTION_EXCHANGE_ITERATIONS",
                "ga_expert.small_instance_threshold": "GA_SMALL_INSTANCE_THRESHOLD",
                "ga_expert.medium_instance_threshold": "GA_MEDIUM_INSTANCE_THRESHOLD",
                "ga_expert.small_instance_max_iter": "GA_SMALL_INSTANCE_MAX_ITER",
                "ga_expert.small_instance_max_pop": "GA_SMALL_INSTANCE_MAX_POP",
                "ga_expert.large_instance_min_iter": "GA_LARGE_INSTANCE_MIN_ITER",
                "ga_expert.large_instance_min_pop": "GA_LARGE_INSTANCE_MIN_POP",
                "data_collection.num_episodes": "NUM_EPISODES",
                "data_collection.max_files_per_source": "MAX_FILES_PER_SOURCE",
                "data_collection.min_samples_required": "MIN_SAMPLES_REQUIRED",
                "data_collection.save_interval": "SAVE_INTERVAL",
                "data_collection.quality_filter_percentile": "COLLECTION_QUALITY_FILTER_PERCENTILE",
                "data_collection.perturbation_prob": "COLLECTION_PERTURBATION_PROB",
                "data_collection.use_timestamp_subdir": "COLLECTION_USE_TIMESTAMP_SUBDIR",
                "data_collection.timestamp_format": "COLLECTION_TIMESTAMP_FORMAT",
                "data_collection.results_limit": "COLLECTION_RESULTS_LIMIT",
                "data_collection.save_config_snapshot": "COLLECTION_SAVE_CONFIG_SNAPSHOT",
            }

            for json_key, attr_name in mapping.items():
                value = data
                for part in json_key.split("."):
                    if not isinstance(value, dict):
                        value = None
                        break
                    value = value.get(part)
                if value is not None:
                    setattr(cfg, attr_name, value)

            print(f"Loaded config from {json_path}")
        except Exception as e:
            print(f"Error loading config from {json_path}: {e}")
            print("Using default config")

        return cfg

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def print_config(self):
        print("=" * 50)
        print("FJSP IL Configuration")
        print("=" * 50)
        for k, v in sorted(self.to_dict().items()):
            print(f"{k}: {v}")
        print("=" * 50)


config = Config.from_json()


if __name__ == "__main__":
    config.print_config()
