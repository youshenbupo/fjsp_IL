# FJSP-IL-Explore

An end-to-end Flexible Job Shop Scheduling (FJSP) project that combines imitation learning and reinforcement learning with exploration-focused upgrades (GNN encoder, pointer policy, intrinsic novelty reward, and game-theoretic reward terms).

## Highlights

- Unified training pipeline: `BC -> DAgger -> PPO`
- Exploration-oriented modes: `standard`, `explore_light`, `explore_only`
- Heterogeneous GNN + pointer policy for operation-machine decisions
- Optional game-theoretic reward shaping during PPO
- Structured outputs under timestamped `result/` directories

## Repository Structure

```text
IL/                  # Training, evaluation, config, data collection
IL/core/             # Environment, model, graph builder, pointer network
IL/data/             # Data collection and MK-like data generation scripts
FJSP/                # Benchmark datasets (Brandimarte, Barnes, etc.)
GA/                  # GA-related solver components
docs/                # Legacy and detailed project documents
```

## Quick Start

### 1) Environment

```bash
conda activate rijia_gpu
cd d:/yolo/fjsp_jyh
```

### 2) Collect Expert Data

```bash
python IL/data/collect.py
```

### 3) Train

```bash
python IL/train_unified.py --stages bc dagger ppo --device cuda --pointer_type attention
```

### 4) Evaluate

```bash
python IL/eval_unified.py --runs 10 --device cuda
```

## Main Config

Edit:

- `IL/config.json`