"""
Go game logic for 9x9 board.
Implements basic Go rules: liberties, captures, ko rule.
"""

import numpy as np
from typing import Set, Tuple, Optional, List
import copy


class GoGame:
    """9x9 Go game with basic rules."""
    
    EMPTY = 0
    BLACK = 1
    WHITE = 2
    BOARD_SIZE = 9
    
    def __init__(self):
        """Initialize empty 9x9 board."""
        self.board = np.zeros((self.BOARD_SIZE, self.BOARD_SIZE), dtype=np.int8)
        self.current_player = self.BLACK
        self.ko_point = None  # (row, col) of ko restriction
        self.pass_count = 0
        self.captured_stones = {self.BLACK: 0, self.WHITE: 0}
        self.history = []  # For tracking board states
        
    def copy(self):
        """Deep copy of game state."""
        new_game = GoGame()
        new_game.board = self.board.copy()
        new_game.current_player = self.current_player
        new_game.ko_point = self.ko_point
        new_game.pass_count = self.pass_count
        new_game.captured_stones = self.captured_stones.copy()
        new_game.history = self.history.copy()
        return new_game
    
    def get_legal_moves(self) -> np.ndarray:
        """
        Get legal moves for current player.
        Returns: Boolean array of shape (82,) - 81 board positions + 1 pass move.
        """
        legal = np.zeros(82, dtype=bool)
        
        # Check each board position
        for i in range(self.BOARD_SIZE):
            for j in range(self.BOARD_SIZE):
                if self.is_legal_move(i, j):
                    legal[i * self.BOARD_SIZE + j] = True
        
        # Pass is always legal
        legal[81] = True
        
        return legal
    
    def is_legal_move(self, row: int, col: int) -> bool:
        """Check if placing a stone at (row, col) is legal."""
        # Check if position is empty
        if self.board[row, col] != self.EMPTY:
            return False
        
        # Check ko rule
        if self.ko_point == (row, col):
            return False
        
        # Place stone temporarily
        self.board[row, col] = self.current_player
        
        # Check for suicide (no liberties and doesn't capture)
        has_liberties = self._get_liberties(row, col)
        captures_stones = False
        
        opponent = 3 - self.current_player
        for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nr, nc = row + dr, col + dc
            if 0 <= nr < self.BOARD_SIZE and 0 <= nc < self.BOARD_SIZE:
                if self.board[nr, nc] == opponent:
                    if not self._get_liberties(nr, nc):
                        captures_stones = True
                        break
        
        # Remove temporary stone
        self.board[row, col] = self.EMPTY
        
        # Move is legal if it has liberties or captures stones
        return has_liberties or captures_stones
    
    def make_move(self, action: int) -> bool:
        """
        Make a move. Action 0-80 are board positions, 81 is pass.
        Returns True if move was made successfully.
        """
        if action == 81:  # Pass
            self.pass_count += 1
            self.current_player = 3 - self.current_player
            self.ko_point = None
            return True
        
        row = action // self.BOARD_SIZE
        col = action % self.BOARD_SIZE
        
        if not self.is_legal_move(row, col):
            return False
        
        # Save board state for ko detection
        old_board = self.board.copy()
        
        # Place stone
        self.board[row, col] = self.current_player
        self.pass_count = 0
        
        # Capture opponent stones
        opponent = 3 - self.current_player
        captured_groups = []
        
        for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nr, nc = row + dr, col + dc
            if 0 <= nr < self.BOARD_SIZE and 0 <= nc < self.BOARD_SIZE:
                if self.board[nr, nc] == opponent:
                    if not self._get_liberties(nr, nc):
                        captured = self._remove_group(nr, nc)
                        captured_groups.append(captured)
                        self.captured_stones[self.current_player] += len(captured)
        
        # Check for ko
        self.ko_point = None
        if len(captured_groups) == 1 and len(captured_groups[0]) == 1:
            # Single stone capture - check for ko
            cap_row, cap_col = captured_groups[0][0]
            # Would opponent's immediate recapture restore previous board?
            test_board = self.board.copy()
            test_board[cap_row, cap_col] = opponent
            # Check if placing here would capture our stone
            would_capture = False
            for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                nr, nc = cap_row + dr, cap_col + dc
                if 0 <= nr < self.BOARD_SIZE and 0 <= nc < self.BOARD_SIZE:
                    if test_board[nr, nc] == self.current_player:
                        if not self._would_have_liberties(test_board, nr, nc):
                            would_capture = True
                            break
            
            if would_capture:
                self.ko_point = (cap_row, cap_col)
        
        # Switch player
        self.current_player = opponent
        self.history.append(old_board)
        
        return True
    
    def _get_liberties(self, row: int, col: int) -> bool:
        """Check if group at (row, col) has any liberties."""
        color = self.board[row, col]
        if color == self.EMPTY:
            return True
        
        visited = set()
        return self._has_liberties_dfs(row, col, color, visited)
    
    def _has_liberties_dfs(self, row: int, col: int, color: int, visited: Set[Tuple[int, int]]) -> bool:
        """DFS to check if group has liberties."""
        if (row, col) in visited:
            return False
        
        if not (0 <= row < self.BOARD_SIZE and 0 <= col < self.BOARD_SIZE):
            return False
        
        if self.board[row, col] == self.EMPTY:
            return True
        
        if self.board[row, col] != color:
            return False
        
        visited.add((row, col))
        
        # Check all four directions
        for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            if self._has_liberties_dfs(row + dr, col + dc, color, visited):
                return True
        
        return False
    
    def _would_have_liberties(self, board: np.ndarray, row: int, col: int) -> bool:
        """Check if group would have liberties on given board state."""
        color = board[row, col]
        if color == self.EMPTY:
            return True
        
        visited = set()
        return self._would_have_liberties_dfs(board, row, col, color, visited)
    
    def _would_have_liberties_dfs(self, board: np.ndarray, row: int, col: int, 
                                  color: int, visited: Set[Tuple[int, int]]) -> bool:
        """DFS helper for checking liberties on test board."""
        if (row, col) in visited:
            return False
        
        if not (0 <= row < self.BOARD_SIZE and 0 <= col < self.BOARD_SIZE):
            return False
        
        if board[row, col] == self.EMPTY:
            return True
        
        if board[row, col] != color:
            return False
        
        visited.add((row, col))
        
        for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            if self._would_have_liberties_dfs(board, row + dr, col + dc, color, visited):
                return True
        
        return False
    
    def _remove_group(self, row: int, col: int) -> List[Tuple[int, int]]:
        """Remove a captured group and return list of removed positions."""
        color = self.board[row, col]
        if color == self.EMPTY:
            return []
        
        removed = []
        stack = [(row, col)]
        
        while stack:
            r, c = stack.pop()
            if not (0 <= r < self.BOARD_SIZE and 0 <= c < self.BOARD_SIZE):
                continue
            if self.board[r, c] != color:
                continue
            
            self.board[r, c] = self.EMPTY
            removed.append((r, c))
            
            for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                stack.append((r + dr, c + dc))
        
        return removed
    
    def is_game_over(self) -> bool:
        """Check if game is over (two consecutive passes)."""
        return self.pass_count >= 2
    
    def get_winner(self) -> Optional[int]:
        """
        Get winner using area scoring (Chinese rules).
        Returns BLACK (1), WHITE (2), or None for tie.
        """
        if not self.is_game_over():
            return None
        
        # Count territory using flood fill
        territory = {self.BLACK: 0, self.WHITE: 0}
        visited = set()
        
        for i in range(self.BOARD_SIZE):
            for j in range(self.BOARD_SIZE):
                if (i, j) not in visited:
                    if self.board[i, j] == self.EMPTY:
                        # Find territory owner
                        owner, area = self._get_territory_owner(i, j, visited)
                        if owner in [self.BLACK, self.WHITE]:
                            territory[owner] += area
                    elif self.board[i, j] in [self.BLACK, self.WHITE]:
                        # Count stones
                        territory[self.board[i, j]] += 1
                        visited.add((i, j))
        
        # Add komi for white (6.5 points)
        black_score = territory[self.BLACK]
        white_score = territory[self.WHITE] + 6.5
        
        if black_score > white_score:
            return self.BLACK
        elif white_score > black_score:
            return self.WHITE
        else:
            return None
    
    def _get_territory_owner(self, row: int, col: int, visited: Set[Tuple[int, int]]) -> Tuple[Optional[int], int]:
        """
        Find owner of empty territory starting from (row, col).
        Returns (owner, area_size).
        """
        if self.board[row, col] != self.EMPTY:
            return None, 0
        
        area = []
        borders = set()
        stack = [(row, col)]
        
        while stack:
            r, c = stack.pop()
            if (r, c) in visited:
                continue
            if not (0 <= r < self.BOARD_SIZE and 0 <= c < self.BOARD_SIZE):
                continue
            
            if self.board[r, c] == self.EMPTY:
                visited.add((r, c))
                area.append((r, c))
                
                for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                    stack.append((r + dr, c + dc))
            else:
                borders.add(self.board[r, c])
        
        # Territory belongs to a player if bordered only by their stones
        if len(borders) == 1:
            owner = borders.pop()
            return owner, len(area)
        else:
            # Neutral territory
            return None, 0
    
    def get_board_tensor(self) -> np.ndarray:
        """
        Get board representation for neural network.
        Returns tensor of shape (3, 9, 9):
        - Channel 0: Current player stones
        - Channel 1: Opponent stones
        - Channel 2: Current player indicator (all 1s or 0s)
        """
        tensor = np.zeros((3, self.BOARD_SIZE, self.BOARD_SIZE), dtype=np.float32)
        
        opponent = 3 - self.current_player
        
        # Current player stones
        tensor[0] = (self.board == self.current_player).astype(np.float32)
        # Opponent stones
        tensor[1] = (self.board == opponent).astype(np.float32)
        # Current player indicator
        tensor[2] = np.full((self.BOARD_SIZE, self.BOARD_SIZE), 
                           1.0 if self.current_player == self.BLACK else 0.0,
                           dtype=np.float32)
        
        return tensor
    
    def get_reward(self, player: int) -> float:
        """
        Get reward for player (-1, 0, or 1).
        """
        winner = self.get_winner()
        if winner is None:
            return 0.0
        elif winner == player:
            return 1.0
        else:
            return -1.0