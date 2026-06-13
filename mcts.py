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
from node import Node
from mcts_config import MCTSConfig, UCTVariant, BasicConfig, RaveConfig, ProgWideConfig
from constants import PLAYER_BLUE, PLAYER_RED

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
        config:               MCTSConfig = BasicConfig(),
    ) -> None:
        self.root                 = Node(copy.deepcopy(board), config=config, player=player)
        self.player               = player
        self.config               = config

    def run(self) -> Optional[int]:
        """
        Run MCTS with specified config.

        Returns the move (cell index) of the most-visited child of the root,
        or None if the root has no children (terminal state).
        """
        for _ in range(self.config.iterations):
            node   = self._select(self.root)
            node   = self._expand(node)
            result, move_played = self._simulate(node)
            self._backpropagate(node, result, move_played)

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
                # not moved to separated func for performance reasons
                if isinstance(self.config, RaveConfig):
                    cfg  = self.config           # RaveConfig
                    q    = child.wins / child.visits
                    uct  = cfg.exploration_constant * math.sqrt(log_parent / child.visits)

                    if child.move is None or node.amaf_visits is None:
                        score = q + uct
                    else:
                        av   = node.amaf_visits[child.move]
                        aw   = node.amaf_wins[child.move]
                        q_rave = aw / av if av > 0 else 0.0

                        beta = math.sqrt(cfg.k / (3 * child.visits + cfg.k))
                        score =  (1 - beta) * q + beta * q_rave + uct
                else:
                    score = node.wins / node.visits + self.config.exploration_constant * math.sqrt(log_parent / node.visits)
                    
                if score > best_score:
                    best_score = score
                    best_child = child

            node = best_child
        return node

    def _expand(self, node: Node) -> Node:
        """Add one new child for a random unexplored move."""
        if not node.unexplored_moves:
            return node  # terminal node – nothing to expand

        if isinstance(self.config, ProgWideConfig):
            allowed = int(self.config.k * (node.visits ** self.config.alpha))
            if len(node.children) >= max(1, allowed):
                return node

        idx  = random.randrange(len(node.unexplored_moves))
        move = node.unexplored_moves[idx]
        node.unexplored_moves[idx] = node.unexplored_moves[-1]
        node.unexplored_moves.pop()
                
        child_board = copy.deepcopy(node.board)
        child_board.make_move(node.player, move)

        child = Node(child_board, self.config, move, parent=node, player=node.player ^ 1)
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
        moves_played: list[int] = []
        
        random.shuffle(moves)
        
        for move in moves:
            board.make_move(player, move)
            moves_played.append(move)
            if board.check_win(player):
                result = 1.0 if player == self.player else 0.0
                return result, moves_played
            player ^= 1
        
        return 0.0, moves_played  # draw (shouldn't happen)

    def _backpropagate(self, node: Node, result: float, moves_played: list[int]) -> None:
        """
        Walk up the tree from *node* to the root, updating statistics.
        """
        while node is not None:
            node.visits += 1
            node.wins   += result
            
            if isinstance(self.config, RaveConfig) and node.amaf_visits is not None:
                for move in moves_played:
                    node.amaf_visits[move] += 1
                    node.amaf_wins[move]   += result

            node = node.parent
    
    def _best_child(self, node: Node) -> Optional[int]:
        """Return the move of the most-visited child (robust child criterion)."""
        if not node.children:
            return None
        return max(node.children, key=lambda c: c.visits).move