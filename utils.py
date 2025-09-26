"""
Utility functions for the AlphaGo-like Go engine.
"""

import torch
import numpy as np
import random
import os
from typing import List, Tuple
import pickle


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    """Get the best available device (cuda or cpu)."""
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def ensure_dir(path: str):
    """Ensure directory exists."""
    os.makedirs(path, exist_ok=True)


def save_replay_buffer(buffer: List[Tuple], path: str):
    """
    Save replay buffer to file.
    Args:
        buffer: List of (state, policy, value) tuples
        path: Path to save file
    """
    torch.save(buffer, path)


def load_replay_buffer(path: str) -> List[Tuple]:
    """
    Load replay buffer from file.
    Args:
        path: Path to saved file
    Returns:
        List of (state, policy, value) tuples
    """
    return torch.load(path)


def augment_data(state: np.ndarray, policy: np.ndarray, value: float) -> List[Tuple]:
    """
    Augment data with rotations and reflections.
    Args:
        state: Board state tensor (3, 9, 9)
        policy: Policy vector (82,)
        value: Value scalar
    Returns:
        List of augmented (state, policy, value) tuples
    """
    augmented = []
    
    # Original
    augmented.append((state, policy, value))
    
    # Helper to transform policy vector
    def transform_policy(policy: np.ndarray, transform_fn) -> np.ndarray:
        # Reshape board part of policy (first 81 elements)
        board_policy = policy[:81].reshape(9, 9)
        # Apply transformation
        board_policy = transform_fn(board_policy)
        # Flatten back and append pass move
        new_policy = np.zeros(82)
        new_policy[:81] = board_policy.flatten()
        new_policy[81] = policy[81]  # Pass move unchanged
        return new_policy
    
    # 90 degree rotation
    state_rot90 = np.rot90(state, k=1, axes=(1, 2))
    policy_rot90 = transform_policy(policy, lambda p: np.rot90(p, k=1))
    augmented.append((state_rot90, policy_rot90, value))
    
    # 180 degree rotation
    state_rot180 = np.rot90(state, k=2, axes=(1, 2))
    policy_rot180 = transform_policy(policy, lambda p: np.rot90(p, k=2))
    augmented.append((state_rot180, policy_rot180, value))
    
    # 270 degree rotation
    state_rot270 = np.rot90(state, k=3, axes=(1, 2))
    policy_rot270 = transform_policy(policy, lambda p: np.rot90(p, k=3))
    augmented.append((state_rot270, policy_rot270, value))
    
    # Horizontal flip
    state_fliph = np.flip(state, axis=2)
    policy_fliph = transform_policy(policy, lambda p: np.flip(p, axis=1))
    augmented.append((state_fliph, policy_fliph, value))
    
    # Vertical flip
    state_flipv = np.flip(state, axis=1)
    policy_flipv = transform_policy(policy, lambda p: np.flip(p, axis=0))
    augmented.append((state_flipv, policy_flipv, value))
    
    # Diagonal flip (transpose)
    state_transpose = np.transpose(state, (0, 2, 1))
    policy_transpose = transform_policy(policy, lambda p: p.T)
    augmented.append((state_transpose, policy_transpose, value))
    
    # Anti-diagonal flip
    state_antidiag = np.rot90(np.flip(state, axis=1), k=1, axes=(1, 2))
    policy_antidiag = transform_policy(policy, lambda p: np.rot90(np.flip(p, axis=0), k=1))
    augmented.append((state_antidiag, policy_antidiag, value))
    
    return augmented


def temperature_schedule(move_num: int) -> float:
    """
    Temperature schedule for MCTS during self-play.
    Args:
        move_num: Current move number in the game
    Returns:
        Temperature value
    """
    if move_num < 10:
        return 1.0  # High temperature for early moves
    else:
        return 0.1  # Low temperature for later moves


class ReplayBuffer:
    """Replay buffer for training data."""
    
    def __init__(self, max_size: int = 100000):
        self.buffer = []
        self.max_size = max_size
    
    def add(self, state: np.ndarray, policy: np.ndarray, value: float):
        """Add a sample to the buffer."""
        self.buffer.append((state, policy, value))
        if len(self.buffer) > self.max_size:
            self.buffer.pop(0)
    
    def add_game(self, game_data: List[Tuple[np.ndarray, np.ndarray]], winner: int):
        """
        Add data from a complete game.
        Args:
            game_data: List of (state, policy) tuples
            winner: Winner of the game (1 for black, 2 for white, None for draw)
        """
        for i, (state, policy) in enumerate(game_data):
            # Determine value based on winner and current player
            # State channel 2 indicates current player (1 for black, 0 for white)
            current_player = 1 if state[2, 0, 0] == 1.0 else 2
            
            if winner is None:
                value = 0.0
            elif winner == current_player:
                value = 1.0
            else:
                value = -1.0
            
            self.add(state, policy, value)
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample a batch from the buffer.
        Returns:
            states: (batch_size, 3, 9, 9)
            policies: (batch_size, 82)
            values: (batch_size, 1)
        """
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
        
        batch = random.sample(self.buffer, batch_size)
        
        states = torch.FloatTensor([s for s, _, _ in batch])
        policies = torch.FloatTensor([p for _, p, _ in batch])
        values = torch.FloatTensor([[v] for _, _, v in batch])
        
        return states, policies, values
    
    def save(self, path: str):
        """Save buffer to file."""
        torch.save(self.buffer, path)
    
    def load(self, path: str):
        """Load buffer from file."""
        self.buffer = torch.load(path)
    
    def __len__(self):
        return len(self.buffer)