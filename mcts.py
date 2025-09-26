"""
Monte Carlo Tree Search with UCT for Go.
Maintains Q (action values), N (visit counts), P (prior probabilities).
"""

import numpy as np
import math
from typing import Dict, Optional, Tuple
from game import GoGame
from net import GoNet


class MCTSNode:
    """Node in the MCTS tree."""
    
    def __init__(self, game_state: GoGame, parent: Optional['MCTSNode'] = None, 
                 action: Optional[int] = None, prior: float = 0.0):
        self.game_state = game_state
        self.parent = parent
        self.action = action  # Action that led to this node
        self.prior = prior  # Prior probability P(s, a)
        
        self.visits = 0  # N(s, a)
        self.value_sum = 0.0  # Sum of values for Q calculation
        self.children = {}  # action -> MCTSNode
        
        self.is_expanded = False
    
    @property
    def q_value(self) -> float:
        """Average action value Q(s, a)."""
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits
    
    def ucb_score(self, c_puct: float = 1.0) -> float:
        """
        Calculate UCB score for selection.
        UCB = Q(s, a) + c_puct * P(s, a) * sqrt(N(s)) / (1 + N(s, a))
        """
        if self.parent is None:
            return 0.0
        
        exploration = c_puct * self.prior * math.sqrt(self.parent.visits) / (1 + self.visits)
        return self.q_value + exploration
    
    def is_leaf(self) -> bool:
        """Check if node is a leaf (not expanded or terminal)."""
        return not self.is_expanded
    
    def select_child(self, c_puct: float = 1.0) -> 'MCTSNode':
        """Select best child according to UCB."""
        return max(self.children.values(), key=lambda n: n.ucb_score(c_puct))
    
    def expand(self, priors: np.ndarray):
        """
        Expand node by creating children for all legal actions.
        Args:
            priors: Prior probabilities for all actions (82,)
        """
        legal_moves = self.game_state.get_legal_moves()
        
        for action in range(82):
            if legal_moves[action]:
                new_state = self.game_state.copy()
                new_state.make_move(action)
                self.children[action] = MCTSNode(
                    game_state=new_state,
                    parent=self,
                    action=action,
                    prior=priors[action]
                )
        
        self.is_expanded = True
    
    def backup(self, value: float):
        """
        Backup value through the tree.
        Args:
            value: Value from the perspective of the player who just moved
        """
        self.visits += 1
        self.value_sum += value
        
        if self.parent is not None:
            # Flip value for parent (opponent's perspective)
            self.parent.backup(-value)


class MCTS:
    """Monte Carlo Tree Search for Go."""
    
    def __init__(self, net: GoNet, c_puct: float = 1.0, device: str = 'cpu'):
        """
        Initialize MCTS.
        Args:
            net: Neural network for position evaluation
            c_puct: Exploration constant
            device: Device for neural network inference
        """
        self.net = net
        self.c_puct = c_puct
        self.device = device
    
    def search(self, root_state: GoGame, num_simulations: int, 
               temperature: float = 1.0, add_noise: bool = False) -> Tuple[np.ndarray, MCTSNode]:
        """
        Run MCTS simulations from root state.
        Args:
            root_state: Initial game state
            num_simulations: Number of simulations to run
            temperature: Temperature for action selection (higher = more exploration)
            add_noise: Whether to add Dirichlet noise to root priors
        Returns:
            policy: Probability distribution over actions (82,)
            root: Root node of the search tree
        """
        root = MCTSNode(root_state)
        
        # Evaluate root and expand
        state_tensor = root_state.get_board_tensor()
        priors, value = self.net.predict(state_tensor, self.device)
        
        # Mask illegal moves
        legal_moves = root_state.get_legal_moves()
        priors = priors * legal_moves
        priors_sum = priors.sum()
        if priors_sum > 0:
            priors = priors / priors_sum
        else:
            # All legal moves have equal probability
            priors = legal_moves.astype(np.float32)
            priors = priors / priors.sum()
        
        # Add Dirichlet noise at root for exploration
        if add_noise:
            epsilon = 0.25
            alpha = 0.3  # Dirichlet alpha
            noise = np.random.dirichlet([alpha] * 82)
            priors = (1 - epsilon) * priors + epsilon * noise
            # Re-mask illegal moves
            priors = priors * legal_moves
            priors = priors / priors.sum()
        
        root.expand(priors)
        
        # Run simulations
        for _ in range(num_simulations):
            node = root
            path = [node]
            
            # Selection: traverse tree until leaf
            while not node.is_leaf():
                node = node.select_child(self.c_puct)
                path.append(node)
            
            # Check if game is over
            if node.game_state.is_game_over():
                # Terminal node - use actual game outcome
                value = node.game_state.get_reward(node.game_state.current_player)
            else:
                # Expansion and Evaluation
                state_tensor = node.game_state.get_board_tensor()
                priors, value = self.net.predict(state_tensor, self.device)
                
                # Mask illegal moves
                legal_moves = node.game_state.get_legal_moves()
                priors = priors * legal_moves
                priors_sum = priors.sum()
                if priors_sum > 0:
                    priors = priors / priors_sum
                else:
                    priors = legal_moves.astype(np.float32)
                    priors = priors / priors.sum()
                
                node.expand(priors)
            
            # Backup
            node.backup(value)
        
        # Extract policy from visit counts
        visits = np.zeros(82)
        for action, child in root.children.items():
            visits[action] = child.visits
        
        if temperature == 0:
            # Deterministic: choose most visited
            policy = np.zeros(82)
            policy[np.argmax(visits)] = 1.0
        else:
            # Apply temperature
            visits_temp = np.power(visits, 1.0 / temperature)
            policy = visits_temp / visits_temp.sum()
        
        return policy, root
    
    def get_action_probs(self, game_state: GoGame, num_simulations: int,
                         temperature: float = 1.0) -> np.ndarray:
        """
        Get action probabilities for a game state.
        Args:
            game_state: Current game state
            num_simulations: Number of MCTS simulations
            temperature: Temperature for action selection
        Returns:
            Action probabilities (82,)
        """
        policy, _ = self.search(game_state, num_simulations, temperature, add_noise=True)
        return policy