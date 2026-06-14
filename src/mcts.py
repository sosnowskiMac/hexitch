"""
mcts.py – Monte Carlo Tree Search for Hex.
"""

from __future__ import annotations

import copy
import math
import random
from typing import Optional

import numpy as np

from board      import Board
from node       import Node
from mcts_config import MCTSConfig, UCTVariant, BasicConfig, RaveConfig, ProgWideConfig
from constants  import PLAYER_BLUE, PLAYER_RED
from rollout    import rollout_batch, rollout_with_moves, board_to_arrays


class MCTS:
    """Monte Carlo Tree Search for Hex."""

    def __init__(
        self,
        board:  Board,
        player: int,
        config: MCTSConfig = BasicConfig(),
    ) -> None:
        self.root   = Node(copy.deepcopy(board), config=config, player=player)
        self.player = player
        self.config = config
        self._is_rave     = isinstance(config, RaveConfig)
        self._is_progwide = isinstance(config, ProgWideConfig)
        self._C           = config.exploration_constant

    # ------------------------------------------------------------------ run

    def run(self) -> Optional[int]:
        for _ in range(self.config.iterations):
            node                     = self._select(self.root)
            node                     = self._expand(node)
            result, moves_played     = self._simulate(node)
            self._backpropagate(node, result, moves_played)
        return self._best_child(self.root)

    # --------------------------------------------------------------- select

    def _select(self, node: Node) -> Node:
        C          = self._C
        is_rave    = self._is_rave
        rave_k     = self.config.k if is_rave else 0.0
        root_player = self.player

        while node.is_fully_expanded and not node.is_leaf:
            if node.visits == 0:
                return node

            best_score = -1e18
            best_child = None
            log_parent = math.log(node.visits)

            amaf_v = node.amaf_visits if is_rave else None
            amaf_w = node.amaf_wins   if is_rave else None

            # wins are accumulated from the root player's perspective; when it is
            # the opponent's turn at this node, the chooser wants to MINIMISE the
            # root's win rate, so children are evaluated from their perspective.
            flip = (node.player != root_player)

            for child in node.children:
                cv = child.visits
                if cv == 0:
                    return child              # unvisited → always explore first

                q   = child.wins / cv
                if flip:
                    q = 1.0 - q
                uct = C * math.sqrt(log_parent / cv)

                if is_rave and child.move is not None and amaf_v is not None:
                    av     = amaf_v[child.move]
                    aw     = amaf_w[child.move]
                    if av > 0:
                        q_rave = aw / av
                        if flip:
                            q_rave = 1.0 - q_rave
                    else:
                        q_rave = 0.0
                    beta   = math.sqrt(rave_k / (3 * cv + rave_k))
                    score  = (1.0 - beta) * q + beta * q_rave + uct
                else:
                    score  = q + uct

                if score > best_score:
                    best_score = score
                    best_child = child

            node = best_child
        return node

    # --------------------------------------------------------------- expand

    def _expand(self, node: Node) -> Node:
        if not node.unexplored_moves:
            return node

        if self._is_progwide:
            allowed = int(self.config.k * (max(node.visits, 1) ** self.config.alpha))
            if len(node.children) >= max(1, allowed):
                return node

        # pop a random unexplored move (O(1) swap-and-pop)
        idx  = random.randrange(len(node.unexplored_moves))
        move = node.unexplored_moves[idx]
        node.unexplored_moves[idx] = node.unexplored_moves[-1]
        node.unexplored_moves.pop()

        child_board = copy.deepcopy(node.board)
        child_board.make_move(node.player, move)

        child = Node(child_board, self.config, move, parent=node, player=node.player ^ 1)
        node.children.append(child)
        return child

    # -------------------------------------------------------------- simulate

    def _simulate(self, node: Node) -> tuple[float, list[int]]:
        """
        Run one random rollout via the Numba kernel.

        For RAVE we use rollout_with_moves which records the move sequence
        inside the compiled kernel — no extra Python rollout needed.
        """
        board = node.board
        state, uf0p, uf0r, uf1p, uf1r, empty, n_empty = board_to_arrays(board)

        if self._is_rave:
            # reuse a per-MCTS buffer to avoid allocating per call
            if not hasattr(self, '_move_buf') or len(self._move_buf) < n_empty:
                self._move_buf = np.empty(board.size * board.size, dtype=np.int32)
            result, n_played = rollout_with_moves(
                state, uf0p, uf0r, uf1p, uf1r,
                empty, n_empty, board.size,
                node.player, self.player,
                self._move_buf,
            )
            # pass a view — avoids list allocation; backprop reads it as numpy
            moves_played = self._move_buf[:n_played]
        else:
            result = rollout_batch(
                state, uf0p, uf0r, uf1p, uf1r,
                empty, n_empty, board.size,
                node.player, self.player,
                1,
            )
            moves_played = []

        return float(result), moves_played

    # --------------------------------------------------------- backpropagate

    def _backpropagate(self, node: Node, result: float, moves_played) -> None:
        is_rave = self._is_rave
        if is_rave:
            # AMAF must credit each node only with the moves played by the player
            # to move at that node. The rollout starts with the leaf's player and
            # alternates, so even-offset moves belong to the leaf player and
            # odd-offset moves to the opponent. Nodes sharing the leaf's parity
            # use the even moves, the others use the odd moves.
            leaf_player = node.player
            moves_even  = moves_played[0::2]
            moves_odd   = moves_played[1::2]
        while node is not None:
            node.visits += 1
            node.wins   += result
            if is_rave and node.amaf_visits is not None:
                sel = moves_even if node.player == leaf_player else moves_odd
                node.amaf_visits[sel] += 1
                node.amaf_wins[sel]   += result
            node = node.parent

    # ----------------------------------------------------------- best_child

    def _best_child(self, node: Node) -> Optional[int]:
        if not node.children:
            return None
        return max(node.children, key=lambda c: c.visits).move