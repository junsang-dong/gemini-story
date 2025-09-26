"""
Neural network architecture for AlphaGo-like Go engine.
Small CNN with shared trunk and dual heads (policy and value).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ResidualBlock(nn.Module):
    """Residual block with two convolutional layers."""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
    
    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = F.relu(x + residual)
        return x


class GoNet(nn.Module):
    """
    Neural network for Go with policy and value heads.
    Input: (batch, 3, 9, 9) tensor
    Output: 
        - policy: (batch, 82) logits for 81 board positions + 1 pass
        - value: (batch, 1) value in [-1, 1]
    """
    
    def __init__(self, num_blocks: int = 4, channels: int = 64):
        super().__init__()
        
        # Input convolution
        self.input_conv = nn.Conv2d(3, channels, kernel_size=3, padding=1)
        self.input_bn = nn.BatchNorm2d(channels)
        
        # Residual blocks (shared trunk)
        self.res_blocks = nn.ModuleList([
            ResidualBlock(channels) for _ in range(num_blocks)
        ])
        
        # Policy head
        self.policy_conv = nn.Conv2d(channels, 2, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * 9 * 9, 82)
        
        # Value head
        self.value_conv = nn.Conv2d(channels, 1, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(9 * 9, 256)
        self.value_fc2 = nn.Linear(256, 1)
    
    def forward(self, x):
        """
        Forward pass.
        Args:
            x: Input tensor of shape (batch, 3, 9, 9)
        Returns:
            policy_logits: (batch, 82)
            value: (batch, 1) in range [-1, 1]
        """
        # Shared trunk
        x = F.relu(self.input_bn(self.input_conv(x)))
        
        for block in self.res_blocks:
            x = block(x)
        
        # Policy head
        policy = F.relu(self.policy_bn(self.policy_conv(x)))
        policy = policy.view(policy.size(0), -1)
        policy_logits = self.policy_fc(policy)
        
        # Value head
        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.view(value.size(0), -1)
        value = F.relu(self.value_fc1(value))
        value = torch.tanh(self.value_fc2(value))
        
        return policy_logits, value
    
    def predict(self, state: np.ndarray, device: str = 'cpu'):
        """
        Make prediction for a single state.
        Args:
            state: Board tensor of shape (3, 9, 9)
            device: Device to use for inference
        Returns:
            policy: Probability distribution over actions (82,)
            value: Value estimate (scalar)
        """
        self.eval()
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            policy_logits, value = self(state_tensor)
            policy = F.softmax(policy_logits, dim=1).squeeze(0).cpu().numpy()
            value = value.squeeze().cpu().item()
        return policy, value
    
    def save_checkpoint(self, path: str, optimizer=None, step: int = 0):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'step': step
        }
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str, optimizer=None, device: str = 'cpu'):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=device)
        self.load_state_dict(checkpoint['model_state_dict'])
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        return checkpoint.get('step', 0)