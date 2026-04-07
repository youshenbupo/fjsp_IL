"""
Neural Network for FJSP Policy
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FJSPPolicyNetwork(nn.Module):
    """Policy network for FJSP scheduling"""
    
    def __init__(self, state_dim=64, hidden_dim=256, num_layers=3, dropout=0.1, 
                 max_jobs=50, max_machines=30):
        super().__init__()
        
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.max_jobs = max_jobs
        self.max_machines = max_machines
        
        layers = []
        in_dim = state_dim
        for i in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        
        self.encoder = nn.Sequential(*layers)
        
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.job_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, max_jobs)
        )
        
        self.machine_head = nn.Sequential(
            nn.Linear(hidden_dim + max_jobs, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, max_machines)
        )
    
    def forward(self, state):
        """Forward pass"""
        features = self.encoder(state)
        value = self.value_head(features)
        job_logits = self.job_head(features)
        
        job_soft = F.softmax(job_logits, dim=-1)
        combined = torch.cat([features, job_soft], dim=-1)
        machine_logits = self.machine_head(combined)
        
        return job_logits, machine_logits, value


def create_policy(device='cpu', state_dim=64, hidden_dim=256, max_jobs=50, max_machines=30):
    """Create policy network"""
    model = FJSPPolicyNetwork(state_dim, hidden_dim, max_jobs=max_jobs, max_machines=max_machines)
    return model.to(device)


def save_model(model, filepath, epoch=None, metrics=None):
    """Save model checkpoint"""
    import os
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_config': {
            'state_dim': model.state_dim,
            'hidden_dim': model.hidden_dim,
            'max_jobs': model.max_jobs,
            'max_machines': model.max_machines
        }
    }
    
    if epoch is not None:
        checkpoint['epoch'] = epoch
    if metrics is not None:
        checkpoint['metrics'] = metrics
    
    torch.save(checkpoint, filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath, device='cpu'):
    """Load model from checkpoint"""
    checkpoint = torch.load(filepath, map_location=device)
    config = checkpoint['model_config']
    
    model = FJSPPolicyNetwork(
        state_dim=config['state_dim'],
        hidden_dim=config['hidden_dim'],
        max_jobs=config['max_jobs'],
        max_machines=config['max_machines']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, checkpoint
