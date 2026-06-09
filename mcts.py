"""
mcts.py – Monte Carlo Tree Search skeleton for Hex.

Only the data structures and the parts of the algorithm that were
already working are kept.  Unimplemented stubs (simulate / backpropagate
/ best_child) are marked clearly so they are easy to fill in later.
"""

from __future__ import annotations

import copy
import math
import random
from typing import Optional

import numpy as np

from board import Board


class Node:
    """A single node in the MCTS search tree."""

    __slots__ = ("board", "move", "parent", "player", "children",
                 "unexplored_moves", "visits", "wins")

    def __init__(
        self,
        board:  Board,
        move:   Optional[int] = None,
        parent: Optional["Node"] = None,
        player: Optional[int] = 0,
    ) -> None:
        self.board            = board
        self.move             = move          # index that led to this state
        self.parent           = parent
        self.player           = player        # whose turn it is from this node
        self.children:        list["Node"]  = []
        self.unexplored_moves: set[int]   = board.empty_cells()
        self.visits: int = 0
        self.wins:   int = 0

    @property
    def is_fully_expanded(self) -> bool:
        return len(self.unexplored_moves) == 0

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


class MCTS:
    """
    Monte Carlo Tree Search for Hex.

    Usage::

        mcts = MCTS(board, player=PLAYER_BLUE)
        best_move = mcts.run(iterations=1000)
    """

    def __init__(
        self,
        board:                Board,
        player:               int,
        exploration_constant: float = math.sqrt(2),
    ) -> None:
        self.root                 = Node(copy.deepcopy(board)   , player=player)
        self.player               = player
        self.exploration_constant = exploration_constant

    def run(self, iterations: int) -> Optional[int]:
        """
        Run MCTS for *iterations* playouts.

        Returns the move (cell index) of the most-visited child of the root,
        or None if the root has no children (terminal state).
        """
        for _ in range(iterations):
            node   = self._select(self.root)
            node   = self._expand(node)
            result = self._simulate(node)
            self._backpropagate(node, result)

        return self._best_child(self.root)

    def _select(self, node: Node) -> Node:
        """Descend the tree, choosing the child with highest UCT value."""
        while node.is_fully_expanded and not node.is_leaf:
            if node.visits == 0:
                return node
            best_score = -1.0
            best_child = None
            log_parent = math.log(node.visits)

            for child in node.children:
                if child.visits == 0:
                    return child          # unvisited nodes always win, short-circuit
                score = (child.wins / child.visits) + self.exploration_constant * math.sqrt(log_parent / child.visits)
                if score > best_score:
                    best_score = score
                    best_child = child

            node = best_child
        return node

    def _expand(self, node: Node) -> Node:
        """Add one new child for a random unexplored move."""
        if len(node.unexplored_moves) == 0:
            return node  # terminal node – nothing to expand

        move = node.unexplored_moves.pop()
        
        next_player = node.player ^ 1

        child_board = copy.deepcopy(node.board)
        child_board.make_move(node.player, move)

        child = Node(child_board, move=move, parent=node, player=next_player)
        node.children.append(child)
        return child

    def _simulate(self, node: Node) -> float:
        """
        Roll out a random game from *node* and return the result.
        Returns 1.0 if the current player wins, 0.0 if they lose.
        """
        board = copy.deepcopy(node.board)
        player = node.player
        moves = list(board.empty_cells())
        random.shuffle(moves)
        
        for move in moves:
            board.make_move(player, move)
            if board.check_win(player):
                return 1.0 if player == self.player else 0.0
            player ^= 1
        
        # while True:
            
        #     if len(moves) == 0:
        #         break
            
        #     board.make_move(player, int(np.random.choice(empty)))
            
        #     if board.check_win(player):
        #         return 1.0 if player == self.player else 0.0
        
        #     player ^= 1
        
        return 0.0  # draw (shouldn't happen)

    def _backpropagate(self, node: Node, result: float) -> None:
        """
        Walk up the tree from *node* to the root, updating statistics.
        """
        while node is not None:
            node.visits += 1
            node.wins   += result
            node = node.parent
    
    def _best_child(self, node: Node) -> Optional[int]:
        """Return the move of the most-visited child (robust child criterion)."""
        if not node.children:
            return None
        return max(node.children, key=lambda c: c.visits).move