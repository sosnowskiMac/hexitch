from __future__ import annotations

from typing import Optional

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