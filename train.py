"""
Training script for AlphaGo-like Go engine.
Trains the neural network using self-play data.
"""

import argparse
import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm
from datetime import datetime

from net import GoNet
from utils import set_seed, get_device, ensure_dir, ReplayBuffer, augment_data


def compute_loss(net: GoNet, states: torch.Tensor, target_policies: torch.Tensor, 
                 target_values: torch.Tensor, l2_reg: float = 1e-4):
    """
    Compute combined loss for training.
    Args:
        net: Neural network
        states: Batch of states (batch, 3, 9, 9)
        target_policies: Target policies (batch, 82)
        target_values: Target values (batch, 1)
        l2_reg: L2 regularization weight
    Returns:
        total_loss, policy_loss, value_loss
    """
    # Forward pass
    policy_logits, values = net(states)
    
    # Policy loss (cross-entropy)
    policy_loss = F.cross_entropy(policy_logits, target_policies)
    
    # Value loss (MSE)
    value_loss = F.mse_loss(values, target_values)
    
    # L2 regularization
    l2_loss = 0
    for param in net.parameters():
        l2_loss += torch.norm(param, 2)
    
    # Combined loss
    total_loss = policy_loss + value_loss + l2_reg * l2_loss
    
    return total_loss, policy_loss.item(), value_loss.item()


def train_step(net: GoNet, optimizer: optim.Optimizer, replay_buffer: ReplayBuffer,
               batch_size: int, l2_reg: float, device: str, augment: bool = True):
    """
    Single training step.
    Args:
        net: Neural network
        optimizer: Optimizer
        replay_buffer: Replay buffer with training data
        batch_size: Batch size
        l2_reg: L2 regularization weight
        device: Device for training
        augment: Whether to use data augmentation
    Returns:
        Dictionary with loss values
    """
    net.train()
    
    # Sample batch from replay buffer
    states, policies, values = replay_buffer.sample(batch_size)
    
    # Data augmentation
    if augment:
        augmented_states = []
        augmented_policies = []
        augmented_values = []
        
        for i in range(len(states)):
            # Randomly select one augmentation per sample
            augmentations = augment_data(
                states[i].numpy(),
                policies[i].numpy(),
                values[i].item()
            )
            idx = np.random.randint(len(augmentations))
            aug_state, aug_policy, aug_value = augmentations[idx]
            
            augmented_states.append(torch.FloatTensor(aug_state))
            augmented_policies.append(torch.FloatTensor(aug_policy))
            augmented_values.append(aug_value)
        
        states = torch.stack(augmented_states)
        policies = torch.stack(augmented_policies)
        values = torch.FloatTensor(augmented_values).unsqueeze(1)
    
    # Move to device
    states = states.to(device)
    policies = policies.to(device)
    values = values.to(device)
    
    # Compute loss
    total_loss, policy_loss, value_loss = compute_loss(net, states, policies, values, l2_reg)
    
    # Backward pass
    optimizer.zero_grad()
    total_loss.backward()
    
    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
    
    # Update weights
    optimizer.step()
    
    return {
        'total_loss': total_loss.item(),
        'policy_loss': policy_loss,
        'value_loss': value_loss
    }


def train(args):
    """Main training loop."""
    # Setup
    set_seed(args.seed)
    device = get_device()
    ensure_dir('checkpoints')
    
    print(f"Using device: {device}")
    print(f"Training for {args.steps} steps")
    
    # Initialize model
    net = GoNet(num_blocks=args.blocks, channels=args.channels).to(device)
    
    # Load checkpoint if specified
    start_step = 0
    if args.checkpoint:
        if os.path.exists(args.checkpoint):
            print(f"Loading checkpoint from {args.checkpoint}")
            start_step = net.load_checkpoint(args.checkpoint, device=device)
            print(f"Resuming from step {start_step}")
        else:
            print(f"Checkpoint {args.checkpoint} not found, starting from scratch")
    
    # Initialize optimizer
    optimizer = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0)
    
    # Learning rate scheduler
    scheduler = CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.01)
    
    # Load replay buffer
    replay_buffer = ReplayBuffer(max_size=args.buffer_size)
    
    if args.data_path:
        if os.path.exists(args.data_path):
            print(f"Loading replay buffer from {args.data_path}")
            replay_buffer.load(args.data_path)
            print(f"Loaded {len(replay_buffer)} samples")
        else:
            print(f"Data path {args.data_path} not found")
    else:
        # Load most recent replay buffer
        data_files = glob.glob('data/replay_buffer_*.pt')
        if data_files:
            latest_file = max(data_files, key=os.path.getctime)
            print(f"Loading replay buffer from {latest_file}")
            replay_buffer.load(latest_file)
            print(f"Loaded {len(replay_buffer)} samples")
        else:
            print("Warning: No replay buffer found. Please run selfplay.py first.")
            return
    
    if len(replay_buffer) < args.batch_size:
        print(f"Error: Replay buffer has only {len(replay_buffer)} samples, need at least {args.batch_size}")
        return
    
    # Training loop
    losses = {'total': [], 'policy': [], 'value': []}
    
    with tqdm(range(start_step, args.steps), desc="Training") as pbar:
        for step in pbar:
            # Training step
            loss_dict = train_step(net, optimizer, replay_buffer, args.batch_size,
                                  args.l2_reg, device, args.augment)
            
            # Update learning rate
            scheduler.step()
            
            # Track losses
            losses['total'].append(loss_dict['total_loss'])
            losses['policy'].append(loss_dict['policy_loss'])
            losses['value'].append(loss_dict['value_loss'])
            
            # Update progress bar
            current_lr = scheduler.get_last_lr()[0]
            pbar.set_postfix({
                'Loss': f"{loss_dict['total_loss']:.4f}",
                'Policy': f"{loss_dict['policy_loss']:.4f}",
                'Value': f"{loss_dict['value_loss']:.4f}",
                'LR': f"{current_lr:.6f}"
            })
            
            # Save checkpoint periodically
            if (step + 1) % args.save_interval == 0:
                checkpoint_path = f"checkpoints/model_step_{step+1}.pt"
                net.save_checkpoint(checkpoint_path, optimizer, step + 1)
                
                # Also save as latest
                net.save_checkpoint("checkpoints/model_latest.pt", optimizer, step + 1)
                
                # Print average losses
                avg_total = np.mean(losses['total'][-args.save_interval:])
                avg_policy = np.mean(losses['policy'][-args.save_interval:])
                avg_value = np.mean(losses['value'][-args.save_interval:])
                print(f"\nStep {step+1}: Avg Loss={avg_total:.4f}, "
                      f"Policy={avg_policy:.4f}, Value={avg_value:.4f}")
    
    # Save final checkpoint
    final_path = f"checkpoints/model_final_{args.steps}.pt"
    net.save_checkpoint(final_path, optimizer, args.steps)
    net.save_checkpoint("checkpoints/model_latest.pt", optimizer, args.steps)
    
    print(f"\nTraining complete! Final model saved to {final_path}")
    
    # Print final statistics
    print(f"Final average loss (last 100 steps): {np.mean(losses['total'][-100:]):.4f}")
    print(f"Final policy loss: {np.mean(losses['policy'][-100:]):.4f}")
    print(f"Final value loss: {np.mean(losses['value'][-100:]):.4f}")


def main():
    parser = argparse.ArgumentParser(description='Train AlphaGo-like Go engine')
    
    # Training parameters
    parser.add_argument('--steps', type=int, default=2000,
                       help='Number of training steps')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Initial learning rate')
    parser.add_argument('--l2-reg', type=float, default=1e-4,
                       help='L2 regularization weight')
    
    # Model parameters
    parser.add_argument('--blocks', type=int, default=4,
                       help='Number of residual blocks in network')
    parser.add_argument('--channels', type=int, default=64,
                       help='Number of channels in network')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    # Data parameters
    parser.add_argument('--data-path', type=str, default=None,
                       help='Path to replay buffer data')
    parser.add_argument('--buffer-size', type=int, default=100000,
                       help='Maximum size of replay buffer')
    parser.add_argument('--augment', action='store_true', default=True,
                       help='Use data augmentation')
    
    # Other parameters
    parser.add_argument('--save-interval', type=int, default=100,
                       help='Save checkpoint every N steps')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    train(args)


if __name__ == '__main__':
    main()