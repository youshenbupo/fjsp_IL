"""
Training Script for FJSP Policy Network with GNN
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

from config import config
from network_gnn import create_policy_gnn, save_model
from utils import load_pickle, parse_fjs_file
from environment import FJSPEnv


class FJSPDatasetGNN(Dataset):
    """Dataset for FJSP imitation learning with GNN"""
    
    def __init__(self, data, max_jobs=50, max_machines=30):
        """
        Args:
            data: List of (features, action, env_state, parm_mk) tuples
        """
        self.data = data
        self.max_jobs = max_jobs
        self.max_machines = max_machines
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # 新格式：(features, action, env_state, parm_mk)
        # 旧格式：(features, action) - 为了兼容性
        item = self.data[idx]
        
        if len(item) == 4:
            features, (job_id, op_idx, machine_id), env_state, parm_mk = item
        else:
            features, (job_id, op_idx, machine_id) = item
            env_state = None
            parm_mk = None
        
        job_mask = torch.zeros(self.max_jobs)
        job_mask[job_id] = 1.0
        
        machine_mask = torch.zeros(self.max_machines)
        machine_mask[machine_id] = 1.0
        
        return {
            'features': torch.FloatTensor(features),
            'job_target': torch.LongTensor([job_id]),
            'machine_target': torch.LongTensor([machine_id]),
            'job_mask': job_mask,
            'machine_mask': machine_mask,
            'env_state': env_state,
            'parm_mk': parm_mk
        }


def collate_fn_gnn(batch):
    """自定义collate函数，处理可变长度的env_state和parm_mk"""
    return {
        'features': torch.stack([b['features'] for b in batch]),
        'job_target': torch.stack([b['job_target'] for b in batch]).squeeze(),
        'machine_target': torch.stack([b['machine_target'] for b in batch]).squeeze(),
        'job_mask': torch.stack([b['job_mask'] for b in batch]),
        'machine_mask': torch.stack([b['machine_mask'] for b in batch]),
        'env_states': [b['env_state'] for b in batch],
        'parm_mks': [b['parm_mk'] for b in batch],
    }


def prepare_data_with_states(data, config):
    """
    为GNN准备数据，需要重新收集包含env_state的数据
    或者从现有数据重建环境状态
    """
    print("Preparing data for GNN training...")
    
    # 检查数据格式
    if len(data) > 0 and len(data[0]) == 4:
        print("Data already contains env_state and parm_mk")
        return data
    
    # 如果数据不包含env_state，我们需要重新收集
    # 这里提供一个简化版本：使用原始特征作为fallback
    print("Warning: Data does not contain env_state. Using fallback mode.")
    print("For best results, please re-collect data with the new collect.py")
    
    # 创建一个模拟的env_state和parm_mk（简化版本）
    # 实际使用时应该重新收集数据
    new_data = []
    for features, action in data:
        # 创建最小化的env_state
        env_state = {
            'job_num': config.MAX_JOBS,
            'machine_num': config.MAX_MACHINES,
            'scheduled_count': 0,
            'total_operations': 100,
            'current_time': 0.0,
            'eligible_ops': [],
            'machine_available_time': [0.0] * config.MAX_MACHINES,
            'machine_workload': [0.0] * config.MAX_MACHINES,
            'job_progress': [0] * config.MAX_JOBS,
            'job_remaining_ops': [5] * config.MAX_JOBS,
            'job_ready_time': [0.0] * config.MAX_JOBS,
        }
        
        # 创建最小化的parm_mk
        parm_mk = [
            np.zeros((config.MAX_JOBS, 10)),  # Tmachine
            np.ones((config.MAX_JOBS, 10)),   # Tmachinetime
            [5] * config.MAX_JOBS,             # machines
            list(range(config.MAX_JOBS)),      # work
            [[5] * 5 for _ in range(config.MAX_JOBS)],  # start
            [[1] * 5 for _ in range(config.MAX_JOBS)],  # lenth
        ]
        
        new_data.append((features, action, env_state, parm_mk))
    
    return new_data


def train():
    """Train GNN-based policy network"""
    print("="*70)
    print("Training GNN-based Policy Network")
    print("="*70)
    
    # Load data
    data_path = os.path.join(config.TRAIN_DATA_DIR, "expert_data.pkl")
    print(f"Loading data from {data_path}...")
    raw_data = load_pickle(data_path)
    print(f"Loaded {len(raw_data)} samples")
    
    # 准备数据（添加env_state和parm_mk）
    data = prepare_data_with_states(raw_data, config)
    
    # Split train/val
    np.random.seed(config.SEED)
    indices = np.random.permutation(len(data))
    split = int(len(data) * config.TRAIN_VAL_SPLIT)
    train_indices = indices[:split]
    val_indices = indices[split:]
    
    train_data = [data[i] for i in train_indices]
    val_data = [data[i] for i in val_indices]
    
    print(f"Train: {len(train_data)}, Val: {len(val_data)}")
    
    # Create datasets
    train_dataset = FJSPDatasetGNN(train_data, config.MAX_JOBS, config.MAX_MACHINES)
    val_dataset = FJSPDatasetGNN(val_data, config.MAX_JOBS, config.MAX_MACHINES)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=True,
        collate_fn=collate_fn_gnn
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.BATCH_SIZE,
        collate_fn=collate_fn_gnn
    )
    
    # Create model
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = create_policy_gnn(
        device=device,
        max_jobs=config.MAX_JOBS,
        max_machines=config.MAX_MACHINES,
        gnn_hidden_dim=64,
        gnn_output_dim=64,
        gnn_layers=3
    )
    
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    # Training loop
    best_val_acc = 0
    train_losses = []
    val_losses = []
    train_job_accs = []
    val_job_accs = []
    train_machine_accs = []
    val_machine_accs = []
    
    for epoch in range(config.NUM_EPOCHS):
        # Train
        model.train()
        train_loss = 0
        train_job_correct = 0
        train_machine_correct = 0
        train_total = 0
        
        for batch in train_loader:
            # 构建状态字典列表
            state_dicts = []
            for i in range(len(batch['env_states'])):
                state_dicts.append({
                    'env_state': batch['env_states'][i],
                    'parm_mk': batch['parm_mks'][i],
                    'features': batch['features'][i]
                })
            
            job_targets = batch['job_target'].to(device)
            machine_targets = batch['machine_target'].to(device)
            
            optimizer.zero_grad()
            
            # 逐个样本前向传播（因为图结构不同）
            batch_job_logits = []
            batch_machine_logits = []
            for state_dict in state_dicts:
                job_logits, machine_logits, _ = model(state_dict)
                batch_job_logits.append(job_logits)
                batch_machine_logits.append(machine_logits)
            
            job_logits = torch.stack(batch_job_logits)
            machine_logits = torch.stack(batch_machine_logits)
            
            job_loss = nn.CrossEntropyLoss()(job_logits, job_targets)
            machine_loss = nn.CrossEntropyLoss()(machine_logits, machine_targets)
            loss = job_loss + machine_loss
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_job_correct += (job_logits.argmax(dim=1) == job_targets).sum().item()
            train_machine_correct += (machine_logits.argmax(dim=1) == machine_targets).sum().item()
            train_total += len(state_dicts)
        
        # Validate
        model.eval()
        val_loss = 0
        val_job_correct = 0
        val_machine_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                state_dicts = []
                for i in range(len(batch['env_states'])):
                    state_dicts.append({
                        'env_state': batch['env_states'][i],
                        'parm_mk': batch['parm_mks'][i],
                        'features': batch['features'][i]
                    })
                
                job_targets = batch['job_target'].to(device)
                machine_targets = batch['machine_target'].to(device)
                
                batch_job_logits = []
                batch_machine_logits = []
                for state_dict in state_dicts:
                    job_logits, machine_logits, _ = model(state_dict)
                    batch_job_logits.append(job_logits)
                    batch_machine_logits.append(machine_logits)
                
                job_logits = torch.stack(batch_job_logits)
                machine_logits = torch.stack(batch_machine_logits)
                
                job_loss = nn.CrossEntropyLoss()(job_logits, job_targets)
                machine_loss = nn.CrossEntropyLoss()(machine_logits, machine_targets)
                loss = job_loss + machine_loss
                
                val_loss += loss.item()
                val_job_correct += (job_logits.argmax(dim=1) == job_targets).sum().item()
                val_machine_correct += (machine_logits.argmax(dim=1) == machine_targets).sum().item()
                val_total += len(state_dicts)
        
        # Metrics
        train_loss_avg = train_loss / len(train_loader)
        val_loss_avg = val_loss / len(val_loader)
        train_job_acc = train_job_correct / train_total
        train_machine_acc = train_machine_correct / train_total
        val_job_acc = val_job_correct / val_total
        val_machine_acc = val_machine_correct / val_total
        
        train_losses.append(train_loss_avg)
        val_losses.append(val_loss_avg)
        train_job_accs.append(train_job_acc)
        val_job_accs.append(val_job_acc)
        train_machine_accs.append(train_machine_acc)
        val_machine_accs.append(val_machine_acc)
        
        print(f"Epoch {epoch+1}/{config.NUM_EPOCHS}")
        print(f"  Train Loss: {train_loss_avg:.4f}, Job Acc: {train_job_acc:.4f}, Machine Acc: {train_machine_acc:.4f}")
        print(f"  Val Loss: {val_loss_avg:.4f}, Job Acc: {val_job_acc:.4f}, Machine Acc: {val_machine_acc:.4f}")
        
        # Save best model
        combined_acc = (val_job_acc + val_machine_acc) / 2
        if combined_acc > best_val_acc:
            best_val_acc = combined_acc
            model_path = os.path.join(config.MODEL_SAVE_DIR, 'best_model_gnn.pt')
            save_model(model, model_path, epoch=epoch, 
                      metrics={'val_job_acc': val_job_acc, 'val_machine_acc': val_machine_acc})
            print(f"  Saved best model (combined acc: {combined_acc:.4f})")
        
        scheduler.step(val_loss_avg)
    
    # Visualizations
    visualize_training(train_losses, val_losses, train_job_accs, val_job_accs, 
                      train_machine_accs, val_machine_accs)
    
    print(f"\nTraining complete. Best validation accuracy: {best_val_acc:.4f}")
    return model


def visualize_training(train_losses, val_losses, train_job_accs, val_job_accs,
                       train_machine_accs, val_machine_accs):
    """Visualize training progress"""
    viz_dir = config.VIZ_TRAIN_DIR
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Loss
    axes[0, 0].plot(train_losses, label='Train Loss', color='blue')
    axes[0, 0].plot(val_losses, label='Val Loss', color='orange')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss (GNN)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Job Accuracy
    axes[0, 1].plot(train_job_accs, label='Train Job Acc', color='blue')
    axes[0, 1].plot(val_job_accs, label='Val Job Acc', color='orange')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Job Selection Accuracy (GNN)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Machine Accuracy
    axes[1, 0].plot(train_machine_accs, label='Train Machine Acc', color='blue')
    axes[1, 0].plot(val_machine_accs, label='Val Machine Acc', color='orange')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].set_title('Machine Selection Accuracy (GNN)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Combined Accuracy
    train_combined = [(j + m) / 2 for j, m in zip(train_job_accs, train_machine_accs)]
    val_combined = [(j + m) / 2 for j, m in zip(val_job_accs, val_machine_accs)]
    axes[1, 1].plot(train_combined, label='Train Combined', color='blue')
    axes[1, 1].plot(val_combined, label='Val Combined', color='orange')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].set_title('Combined Accuracy (GNN)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'training_curves_gnn.png'), dpi=150)
    plt.close()
    
    print(f"Training visualization saved to {viz_dir}/training_curves_gnn.png")


if __name__ == '__main__':
    train()
