"""
Training Script for FJSP Policy Network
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
from train.network import create_policy, save_model
from core.utils import load_pickle


class FJSPDataset(Dataset):
    """Dataset for FJSP imitation learning"""
    
    def __init__(self, data, max_jobs=50, max_machines=30):
        self.data = data
        self.max_jobs = max_jobs
        self.max_machines = max_machines
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        features, (job_id, op_idx, machine_id) = self.data[idx]
        
        job_mask = torch.zeros(self.max_jobs)
        job_mask[job_id] = 1.0
        
        machine_mask = torch.zeros(self.max_machines)
        machine_mask[machine_id] = 1.0
        
        return (
            torch.FloatTensor(features),
            torch.LongTensor([job_id]),
            torch.LongTensor([machine_id]),
            job_mask,
            machine_mask
        )


def train():
    """Train policy network"""
    print("="*70)
    print("STEP 2: Training Policy Network")
    print("="*70)
    
    # Load data
    data_path = os.path.join(config.TRAIN_DATA_DIR, "expert_data.pkl")
    print(f"Loading data from {data_path}...")
    data = load_pickle(data_path)
    print(f"Loaded {len(data)} samples")
    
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
    train_dataset = FJSPDataset(train_data, config.MAX_JOBS, config.MAX_MACHINES)
    val_dataset = FJSPDataset(val_data, config.MAX_JOBS, config.MAX_MACHINES)
    
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE)
    
    # Create model
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = create_policy(device, state_dim=config.STATE_DIM, hidden_dim=config.HIDDEN_DIM,
                         max_jobs=config.MAX_JOBS, max_machines=config.MAX_MACHINES)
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
        
        for features, job_targets, machine_targets, _, _ in train_loader:
            features = features.to(device)
            job_targets = job_targets.squeeze().to(device)
            machine_targets = machine_targets.squeeze().to(device)
            
            optimizer.zero_grad()
            
            job_logits, machine_logits, _ = model(features)
            
            job_loss = nn.CrossEntropyLoss()(job_logits, job_targets)
            machine_loss = nn.CrossEntropyLoss()(machine_logits, machine_targets)
            loss = job_loss + machine_loss
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_job_correct += (job_logits.argmax(dim=1) == job_targets).sum().item()
            train_machine_correct += (machine_logits.argmax(dim=1) == machine_targets).sum().item()
            train_total += len(features)
        
        # Validate
        model.eval()
        val_loss = 0
        val_job_correct = 0
        val_machine_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for features, job_targets, machine_targets, _, _ in val_loader:
                features = features.to(device)
                job_targets = job_targets.squeeze().to(device)
                machine_targets = machine_targets.squeeze().to(device)
                
                job_logits, machine_logits, _ = model(features)
                
                job_loss = nn.CrossEntropyLoss()(job_logits, job_targets)
                machine_loss = nn.CrossEntropyLoss()(machine_logits, machine_targets)
                loss = job_loss + machine_loss
                
                val_loss += loss.item()
                val_job_correct += (job_logits.argmax(dim=1) == job_targets).sum().item()
                val_machine_correct += (machine_logits.argmax(dim=1) == machine_targets).sum().item()
                val_total += len(features)
        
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
            model_path = os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt')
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
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Job Accuracy
    axes[0, 1].plot(train_job_accs, label='Train Job Acc', color='blue')
    axes[0, 1].plot(val_job_accs, label='Val Job Acc', color='orange')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Job Selection Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Machine Accuracy
    axes[1, 0].plot(train_machine_accs, label='Train Machine Acc', color='blue')
    axes[1, 0].plot(val_machine_accs, label='Val Machine Acc', color='orange')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].set_title('Machine Selection Accuracy')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Combined Accuracy
    train_combined = [(j + m) / 2 for j, m in zip(train_job_accs, train_machine_accs)]
    val_combined = [(j + m) / 2 for j, m in zip(val_job_accs, val_machine_accs)]
    axes[1, 1].plot(train_combined, label='Train Combined', color='blue')
    axes[1, 1].plot(val_combined, label='Val Combined', color='orange')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].set_title('Combined Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'training_curves.png'), dpi=150)
    plt.close()
    
    print(f"Training visualization saved to {viz_dir}/training_curves.png")


if __name__ == '__main__':
    train()
