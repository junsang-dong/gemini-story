"""
Evaluation script for AlphaGo-like Go engine.
Evaluates model performance through self-play games.
"""

import argparse
import os
import torch
import numpy as np
from tqdm import tqdm
from typing import Tuple, Optional

from game import GoGame
from net import GoNet
from mcts import MCTS
from utils import set_seed, get_device, ensure_dir


def play_evaluation_game(net1: GoNet, net2: Optional[GoNet], mcts_sims: int, 
                        device: str = 'cpu', verbose: bool = False) -> Tuple[int, int]:
    """
    Play an evaluation game between two networks.
    Args:
        net1: First network (plays as black)
        net2: Second network (plays as white), or None for self-play
        mcts_sims: Number of MCTS simulations per move
        device: Device for inference
        verbose: Whether to print game progress
    Returns:
        winner: Winner of the game (1 for black/net1, 2 for white/net2)
        num_moves: Total number of moves in the game
    """
    game = GoGame()
    mcts1 = MCTS(net1, c_puct=1.0, device=device)
    mcts2 = MCTS(net2 if net2 else net1, c_puct=1.0, device=device)
    
    move_num = 0
    
    if verbose:
        print("\nStarting evaluation game...")
        print("Black: Network 1")
        print("White: Network 2" if net2 else "Network 1 (self-play)")
    
    while not game.is_game_over() and move_num < 200:
        # Choose MCTS based on current player
        if game.current_player == game.BLACK:
            mcts = mcts1
            net_name = "Net1 (Black)"
        else:
            mcts = mcts2
            net_name = "Net2 (White)" if net2 else "Net1 (White)"
        
        # Get action probabilities (no exploration noise, low temperature)
        policy = mcts.get_action_probs(game, mcts_sims, temperature=0.1)
        
        # Choose best action (deterministic for evaluation)
        action = np.argmax(policy)
        
        if verbose and move_num < 20:  # Print first 20 moves
            if action == 81:
                print(f"Move {move_num + 1}: {net_name} passes")
            else:
                row, col = action // 9, action % 9
                print(f"Move {move_num + 1}: {net_name} plays ({row}, {col})")
        
        # Make move
        game.make_move(action)
        move_num += 1
    
    winner = game.get_winner()
    
    if verbose:
        print(f"\nGame finished after {move_num} moves")
        if winner == 1:
            print("Black wins!")
        elif winner == 2:
            print("White wins!")
        else:
            print("Draw!")
        
        # Print final board
        print("\nFinal board:")
        for i in range(9):
            row_str = ""
            for j in range(9):
                if game.board[i, j] == game.BLACK:
                    row_str += "● "
                elif game.board[i, j] == game.WHITE:
                    row_str += "○ "
                else:
                    row_str += "· "
            print(row_str)
    
    return winner, move_num


def evaluate_model(args):
    """Evaluate model through self-play games."""
    # Setup
    set_seed(args.seed)
    device = get_device()
    
    print(f"Using device: {device}")
    print(f"Evaluating with {args.n} games, {args.sims} simulations per move")
    
    # Load first model
    net1 = GoNet(num_blocks=args.blocks, channels=args.channels).to(device)
    
    if args.model1:
        if os.path.exists(args.model1):
            print(f"Loading model 1 from {args.model1}")
            net1.load_checkpoint(args.model1, device=device)
        else:
            print(f"Model 1 checkpoint {args.model1} not found")
            return
    else:
        # Try to load latest model
        if os.path.exists("checkpoints/model_latest.pt"):
            print("Loading model 1 from checkpoints/model_latest.pt")
            net1.load_checkpoint("checkpoints/model_latest.pt", device=device)
        else:
            print("No model checkpoint found. Using random weights.")
    
    # Load second model if specified (for comparison)
    net2 = None
    if args.model2:
        if os.path.exists(args.model2):
            print(f"Loading model 2 from {args.model2}")
            net2 = GoNet(num_blocks=args.blocks, channels=args.channels).to(device)
            net2.load_checkpoint(args.model2, device=device)
        else:
            print(f"Model 2 checkpoint {args.model2} not found")
            return
    
    # Run evaluation games
    wins = {'model1': 0, 'model2': 0, 'draw': 0}
    total_moves = 0
    move_counts = []
    
    # Play games with alternating colors
    with tqdm(total=args.n, desc="Evaluation games") as pbar:
        for game_idx in range(args.n):
            # Alternate who plays black
            if game_idx % 2 == 0:
                # Model 1 plays black
                winner, num_moves = play_evaluation_game(
                    net1, net2, args.sims, device, 
                    verbose=(args.verbose and game_idx < args.verbose_games)
                )
                if winner == 1:
                    wins['model1'] += 1
                elif winner == 2:
                    wins['model2'] += 1
                else:
                    wins['draw'] += 1
            else:
                # Model 2 (or model 1 in self-play) plays black
                if net2:
                    winner, num_moves = play_evaluation_game(
                        net2, net1, args.sims, device,
                        verbose=(args.verbose and game_idx < args.verbose_games)
                    )
                    if winner == 1:
                        wins['model2'] += 1
                    elif winner == 2:
                        wins['model1'] += 1
                    else:
                        wins['draw'] += 1
                else:
                    # Self-play
                    winner, num_moves = play_evaluation_game(
                        net1, None, args.sims, device,
                        verbose=(args.verbose and game_idx < args.verbose_games)
                    )
                    if winner == 1:
                        wins['model1'] += 1
                    elif winner == 2:
                        wins['model2'] += 1
                    else:
                        wins['draw'] += 1
            
            total_moves += num_moves
            move_counts.append(num_moves)
            
            # Update progress bar
            pbar.update(1)
            if net2:
                pbar.set_postfix({
                    'Model1': wins['model1'],
                    'Model2': wins['model2'],
                    'Draws': wins['draw'],
                    'Avg moves': f"{total_moves/(game_idx+1):.1f}"
                })
            else:
                pbar.set_postfix({
                    'Black': wins['model1'],
                    'White': wins['model2'],
                    'Draws': wins['draw'],
                    'Avg moves': f"{total_moves/(game_idx+1):.1f}"
                })
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    if net2:
        # Model vs Model
        total_games = sum(wins.values())
        print(f"Total games: {total_games}")
        print(f"Model 1 wins: {wins['model1']} ({100*wins['model1']/total_games:.1f}%)")
        print(f"Model 2 wins: {wins['model2']} ({100*wins['model2']/total_games:.1f}%)")
        print(f"Draws: {wins['draw']} ({100*wins['draw']/total_games:.1f}%)")
        
        # Calculate Elo difference (simplified)
        if wins['model1'] + wins['model2'] > 0:
            win_rate = wins['model1'] / (wins['model1'] + wins['model2'])
            if win_rate > 0 and win_rate < 1:
                elo_diff = 400 * np.log10(win_rate / (1 - win_rate))
                print(f"\nEstimated Elo difference: {elo_diff:+.0f} (Model 1 perspective)")
    else:
        # Self-play statistics
        total_games = sum(wins.values())
        print(f"Total games: {total_games}")
        print(f"Black wins: {wins['model1']} ({100*wins['model1']/total_games:.1f}%)")
        print(f"White wins: {wins['model2']} ({100*wins['model2']/total_games:.1f}%)")
        print(f"Draws: {wins['draw']} ({100*wins['draw']/total_games:.1f}%)")
        
        # Check for balance
        black_advantage = wins['model1'] / total_games
        print(f"\nBlack win rate: {100*black_advantage:.1f}%")
        if black_advantage > 0.55:
            print("Note: Black appears to have significant advantage")
        elif black_advantage < 0.45:
            print("Note: White appears to have significant advantage")
        else:
            print("Game appears reasonably balanced")
    
    # Game length statistics
    print(f"\nAverage game length: {np.mean(move_counts):.1f} moves")
    print(f"Shortest game: {min(move_counts)} moves")
    print(f"Longest game: {max(move_counts)} moves")
    print(f"Median game length: {np.median(move_counts):.0f} moves")


def main():
    parser = argparse.ArgumentParser(description='Evaluate AlphaGo-like Go engine')
    
    # Evaluation parameters
    parser.add_argument('--n', type=int, default=200,
                       help='Number of evaluation games')
    parser.add_argument('--sims', type=int, default=256,
                       help='Number of MCTS simulations per move')
    
    # Model parameters
    parser.add_argument('--model1', type=str, default=None,
                       help='Path to first model checkpoint')
    parser.add_argument('--model2', type=str, default=None,
                       help='Path to second model checkpoint (for comparison)')
    parser.add_argument('--blocks', type=int, default=4,
                       help='Number of residual blocks in network')
    parser.add_argument('--channels', type=int, default=64,
                       help='Number of channels in network')
    
    # Display parameters
    parser.add_argument('--verbose', action='store_true',
                       help='Print detailed game information')
    parser.add_argument('--verbose-games', type=int, default=2,
                       help='Number of games to show in verbose mode')
    
    # Other parameters
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    evaluate_model(args)


if __name__ == '__main__':
    main()