"""
Self-play data generation for AlphaGo-like Go engine.
Generates training data through self-play games with MCTS.
"""

import argparse
import os
import torch
import numpy as np
from tqdm import tqdm
from datetime import datetime
from typing import List, Tuple

from game import GoGame
from net import GoNet
from mcts import MCTS
from utils import set_seed, get_device, ensure_dir, temperature_schedule, ReplayBuffer


def play_game(net: GoNet, mcts_sims: int, device: str = 'cpu') -> Tuple[List[Tuple], int]:
    """
    Play a self-play game.
    Args:
        net: Neural network for evaluation
        mcts_sims: Number of MCTS simulations per move
        device: Device for inference
    Returns:
        game_data: List of (state, policy) tuples
        winner: Winner of the game (1 for black, 2 for white, None for draw)
    """
    game = GoGame()
    mcts = MCTS(net, c_puct=1.0, device=device)
    game_data = []
    move_num = 0
    
    while not game.is_game_over():
        # Get state representation
        state = game.get_board_tensor()
        
        # Determine temperature based on move number
        temperature = temperature_schedule(move_num)
        
        # Run MCTS to get action probabilities
        policy = mcts.get_action_probs(game, mcts_sims, temperature)
        
        # Store training data
        game_data.append((state, policy))
        
        # Sample action from policy
        action = np.random.choice(82, p=policy)
        
        # Make move
        game.make_move(action)
        move_num += 1
        
        # Prevent infinite games (max 200 moves)
        if move_num > 200:
            break
    
    # Get game winner
    winner = game.get_winner()
    
    return game_data, winner


def self_play(args):
    """Run self-play games to generate training data."""
    # Setup
    set_seed(args.seed)
    device = get_device()
    ensure_dir('data')
    ensure_dir('checkpoints')
    
    print(f"Using device: {device}")
    print(f"Generating {args.games} self-play games with {args.sims} simulations per move")
    
    # Initialize or load model
    net = GoNet(num_blocks=args.blocks, channels=args.channels).to(device)
    
    if args.checkpoint:
        if os.path.exists(args.checkpoint):
            print(f"Loading checkpoint from {args.checkpoint}")
            net.load_checkpoint(args.checkpoint, device=device)
        else:
            print(f"Checkpoint {args.checkpoint} not found, starting with random weights")
    else:
        print("Starting with random network weights")
    
    # Initialize replay buffer
    replay_buffer = ReplayBuffer(max_size=args.buffer_size)
    
    # Generate games
    wins = {'black': 0, 'white': 0, 'draw': 0}
    
    with tqdm(total=args.games, desc="Self-play games") as pbar:
        for game_idx in range(args.games):
            # Play game
            game_data, winner = play_game(net, args.sims, device)
            
            # Update statistics
            if winner == 1:
                wins['black'] += 1
            elif winner == 2:
                wins['white'] += 1
            else:
                wins['draw'] += 1
            
            # Add to replay buffer
            replay_buffer.add_game(game_data, winner)
            
            # Update progress bar
            pbar.update(1)
            pbar.set_postfix({
                'Black wins': wins['black'],
                'White wins': wins['white'],
                'Draws': wins['draw'],
                'Buffer size': len(replay_buffer)
            })
            
            # Save replay buffer periodically
            if (game_idx + 1) % args.save_interval == 0:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                buffer_path = f"data/replay_buffer_{timestamp}.pt"
                replay_buffer.save(buffer_path)
                print(f"\nSaved replay buffer to {buffer_path}")
    
    # Save final replay buffer
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    buffer_path = f"data/replay_buffer_{timestamp}_final.pt"
    replay_buffer.save(buffer_path)
    print(f"\nFinal replay buffer saved to {buffer_path}")
    
    # Print final statistics
    total_games = sum(wins.values())
    print("\nSelf-play complete!")
    print(f"Total games: {total_games}")
    print(f"Black wins: {wins['black']} ({100*wins['black']/total_games:.1f}%)")
    print(f"White wins: {wins['white']} ({100*wins['white']/total_games:.1f}%)")
    print(f"Draws: {wins['draw']} ({100*wins['draw']/total_games:.1f}%)")
    print(f"Total positions in buffer: {len(replay_buffer)}")


def main():
    parser = argparse.ArgumentParser(description='Self-play for AlphaGo-like Go engine')
    
    # Game parameters
    parser.add_argument('--games', type=int, default=64,
                       help='Number of self-play games to generate')
    parser.add_argument('--sims', type=int, default=256,
                       help='Number of MCTS simulations per move')
    
    # Model parameters
    parser.add_argument('--blocks', type=int, default=4,
                       help='Number of residual blocks in network')
    parser.add_argument('--channels', type=int, default=64,
                       help='Number of channels in network')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint to load')
    
    # Data parameters
    parser.add_argument('--buffer-size', type=int, default=100000,
                       help='Maximum size of replay buffer')
    parser.add_argument('--save-interval', type=int, default=10,
                       help='Save replay buffer every N games')
    
    # Other parameters
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    self_play(args)


if __name__ == '__main__':
    main()