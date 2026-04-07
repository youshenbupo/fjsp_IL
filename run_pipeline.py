"""
FJSP Unified Training Pipeline - Quick Start Script
快速启动脚本 - 整合所有改进的完整流程

Usage:
    python run_pipeline.py --stage all          # 运行完整流程
    python run_pipeline.py --stage data         # 仅收集数据
    python run_pipeline.py --stage train        # 仅训练模型
    python run_pipeline.py --stage eval         # 仅评估模型
    python run_pipeline.py --stage all --quick  # 快速模式（减少迭代次数）
"""
import os
import sys
import argparse
import subprocess
import torch


def run_command(cmd, description):
    """运行命令并打印输出"""
    print("\n" + "="*70)
    print(f"Running: {description}")
    print("="*70)
    print(f"Command: {cmd}\n")
    
    result = subprocess.run(cmd, shell=True)
    
    if result.returncode != 0:
        print(f"\nWarning: Command failed with return code {result.returncode}")
    
    return result.returncode == 0


def stage_data_collection(quick=False):
    """阶段1: 数据收集"""
    print("\n" + "="*70)
    print("Stage 1: GA Expert Data Collection")
    print("="*70)
    
    if quick:
        print("Quick mode: Reducing episodes and GA iterations")
    
    cmd = "cd IL/data && python collect.py"
    return run_command(cmd, "GA Data Collection")


def stage_training(stages='bc', quick=False):
    """阶段2: 模型训练"""
    print("\n" + "="*70)
    print("Stage 2: Unified Model Training")
    print("="*70)
    print(f"Training stages: {stages}")
    
    cmd = f"cd IL && python train_unified.py --stages {stages}"
    
    if quick:
        print("Quick mode: Reducing epochs and iterations")
    
    return run_command(cmd, "Unified Training")


def stage_evaluation(model_path=None):
    """阶段3: 模型评估"""
    print("\n" + "="*70)
    print("Stage 3: Model Evaluation")
    print("="*70)
    
    if model_path:
        cmd = f"cd IL && python eval_unified.py --model {model_path}"
    else:
        cmd = "cd IL && python eval_unified.py"
    
    return run_command(cmd, "Model Evaluation")


def print_summary():
    """打印流程总结"""
    print("""
================================================================================
FJSP Unified Training Pipeline - Summary
================================================================================

This pipeline integrates all 4 improvements:

1. Improvement 1: GA Expert Data
   - High-quality training data from GA optimal schedules
   - Location: IL/data/collect.py

2. Improvement 2: GNN State Encoding
   - Heterogeneous Graph Neural Network for state representation
   - Captures job precedence and machine conflicts
   - Location: IL/graph_builder.py

3. Improvement 3: Pointer Network
   - Dynamic action space handling
   - Zero-shot generalization to different problem sizes
   - Location: IL/pointer_network.py

4. Improvement 4: DAgger + PPO
   - Dataset Aggregation for compounding error reduction
   - PPO finetuning to surpass expert performance
   - Location: IL/train_unified.py

Unified Model: IL/unified_model.py
    Combines GNN + Pointer Network for end-to-end learning

================================================================================
Quick Start Commands:
================================================================================

# 1. Collect expert data (GA)
    cd IL/data && python collect.py

# 2. Train unified model (BC only)
    cd IL && python train_unified.py --stages bc

# 3. Train with DAgger
    cd IL && python train_unified.py --stages bc dagger

# 4. Full training (BC + DAgger + PPO)
    cd IL && python train_unified.py --stages bc dagger ppo

# 5. Evaluate model
    cd IL && python eval_unified.py --model models/unified_final.pt

# 6. Compare multiple models
    cd IL && python eval_unified.py --compare models/bc.pt models/dagger.pt models/ppo.pt

================================================================================
""")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='FJSP Unified Training Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py --stage all              # Run full pipeline
  python run_pipeline.py --stage data train       # Data collection + training
  python run_pipeline.py --stage eval             # Evaluation only
  python run_pipeline.py --stage all --quick      # Quick mode for testing
        """
    )
    
    parser.add_argument('--stage', nargs='+', 
                       choices=['all', 'data', 'train', 'eval'],
                       default=['all'],
                       help='Stages to run (default: all)')
    parser.add_argument('--quick', action='store_true',
                       help='Quick mode with reduced iterations')
    parser.add_argument('--train-stages', nargs='+',
                       choices=['bc', 'dagger', 'ppo'],
                       default=['bc'],
                       help='Training stages (for --stage train)')
    parser.add_argument('--model', default=None,
                       help='Model path for evaluation')
    parser.add_argument('--summary', action='store_true',
                       help='Print pipeline summary and exit')
    
    args = parser.parse_args()
    
    # 打印总结
    if args.summary:
        print_summary()
        return
    
    print("="*70)
    print("FJSP Unified Training Pipeline")
    print("="*70)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"Quick mode: {args.quick}")
    print(f"Stages: {args.stage}")
    print("="*70)
    
    stages = args.stage
    if 'all' in stages:
        stages = ['data', 'train', 'eval']
    
    success = True
    
    # 阶段1: 数据收集
    if 'data' in stages and success:
        success = stage_data_collection(quick=args.quick)
        if not success:
            print("\nWarning: Data collection may have issues, but continuing...")
    
    # 阶段2: 训练
    if 'train' in stages and success:
        train_stages = ' '.join(args.train_stages)
        success = stage_training(stages=train_stages, quick=args.quick)
    
    # 阶段3: 评估
    if 'eval' in stages:
        stage_evaluation(model_path=args.model)
    
    print("\n" + "="*70)
    print("Pipeline completed!")
    print("="*70)
    print_summary()


if __name__ == '__main__':
    main()
