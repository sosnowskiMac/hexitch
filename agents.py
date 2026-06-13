"""
agents.py – Pluggable move-selection agents.

Each agent exposes a single method:
    select_move(board, player, last_opponent_move) -> int
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod

from board      import Board
from heuristics import ordered_moves, bridge_save_moves


class Agent(ABC):
    """Base class for all move-selection agents."""

    @abstractmethod
    def select_move(
        self,
        board:                Board,
        player:               int,
        last_opponent_move:   int | None = None,
    ) -> int:
        ...

    def __repr__(self) -> str:
        return self.__class__.__name__


# ---------------------------------------------------------------------------
# Concrete agents
# ---------------------------------------------------------------------------

class RandomAgent(Agent):
    """Picks a uniformly random empty cell."""

    def select_move(self, board, player, last_opponent_move=None) -> int:
        return random.choice(list(board.empty_cells()))


class BridgeAgent(Agent):
    """
    Pure heuristic agent based on bridge detection.

    Decision priority:
      1. Save a bridge threatened by the opponent's last move.
      2. Play a move that creates or completes a bridge.
      3. Fall back to a random empty cell.

    No simulations, no tree search — purely board pattern analysis.
    """

    def select_move(self, board, player, last_opponent_move=None) -> int:
        # forced bridge save
        saves = bridge_save_moves(board, player, last_opponent_move)
        if saves:
            return saves[0]

        # best bridge-creating move
        moves = ordered_moves(board, player, last_opponent_move)
        if moves:
            return moves[0]


class MCTSAgent(Agent):
    """
    MCTS-based agent.

    Wraps the MCTS class so it has the same interface as other agents.
    """

    def __init__(self, config) -> None:
        self.config = config

    def select_move(self, board, player, last_opponent_move=None) -> int:
        from mcts import MCTS   # local import avoids circular dependency
        mcts = MCTS(board, player, self.config)
        return mcts.run()

    def __repr__(self) -> str:
        return f"MCTSAgent({self.config.variant.name})"