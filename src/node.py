from __future__ import annotations

from typing import Optional

import numpy as np

from board import Board
from mcts_config import MCTSConfig, UCTVariant

class Node:
    """A single node in the MCTS search tree."""

    __slots__ = ("board", "move", "parent", "player", "children",
                 "unexplored_moves", "visits", "wins",
                 "amaf_wins", "amaf_visits")

    def __init__(
        self,
        board:  Board,
        config: MCTSConfig,
        move:   Optional[int] = None,
        parent: Optional["Node"] = None,
        player: Optional[int] = 0,
    ) -> None:
        self.board            = board
        self.move             = move          # index that led to this state
        self.parent           = parent
        self.player           = player        # whose turn it is from this node
        self.children:        list["Node"]  = []
        self.unexplored_moves: list[int] = list(board.empty_cells())
        self.visits: int = 0
        self.wins:   int = 0
        
        # RAVE tables – only allocated when needed
        if config.variant == UCTVariant.RAVE:
            n = board.size * board.size
            self.amaf_wins:   np.ndarray = np.zeros(n, dtype=np.float32)
            self.amaf_visits: np.ndarray = np.zeros(n, dtype=np.int32)
        else:
            self.amaf_wins   = None
            self.amaf_visits = None

    @property
    def is_fully_expanded(self) -> bool:
        return len(self.unexplored_moves) == 0

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0