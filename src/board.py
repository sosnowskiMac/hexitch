"""
board.py – Board state, move validation, and win detection for Hex.
 
The board is stored as a flat 1-D NumPy array of length ``size * size``.
Cell ``(row, col)`` maps to index ``row * size + col``.
 
Two UnionFind structures (one per player) track connectivity.
Each structure has ``size*size + 4`` nodes; the last four are virtual
edge nodes (LEFT, RIGHT, TOP, BOTTOM) imported from union_find.
"""
 
from __future__ import annotations
 
import numpy as np
 
from union_find import UnionFind    , LEFT, RIGHT, TOP, BOTTOM
from constants  import PLAYER_BLUE, PLAYER_RED, EMPTY
 
 
class Board:
    """Mutable game state for a single Hex match."""
 
    def __init__(self, size: int) -> None:
        self.size = size
        self._n   = size * size
        self.state: np.ndarray = np.full(self._n, EMPTY, dtype=np.int8)
        self._empty: set[int] = set(range(self._n))
        self._uf: list[UnionFind] = [
            UnionFind(self._n + 4),
            UnionFind(self._n + 4),
        ]
        self._neighbour_cache: list[list[int]] = [
            self._compute_neighbours(i) for i in range(self._n)
        ]
 
    def __deepcopy__(self, memo: dict) -> "Board":
        clone        = Board.__new__(Board)
        clone.size   = self.size
        clone._n     = self._n
        clone.state  = self.state.copy()
        clone._empty  = self._empty.copy()
        clone._uf    = [_copy_union_find(self._uf[0]), _copy_union_find(self._uf[1])]
        clone._neighbour_cache = self._neighbour_cache
        memo[id(self)] = clone
        return clone

    def make_move(self, player: int, index: int) -> bool:
        """
        Place *player*'s stone at *index*.
 
        Returns True on success, False if the move is illegal.
        """
        if not self.is_valid_move(index):
            return False
 
        self.state[index] = player
        self._connect_edges(player, index)
        self._connect_neighbours(player, index)
        self._empty.discard(index)
        return True
 
    def is_valid_move(self, index: int) -> bool:
        """Return True iff *index* is inside the board and unoccupied."""
        return 0 <= index < self._n and self.state[index] == EMPTY
    
    def empty_cells(self) -> set[int]:
        """Return a set of indices of all empty cells."""
        return self._empty
 
    def check_win(self, player: int) -> bool:
        """Return True if *player* has connected their two edges."""
        if player == PLAYER_BLUE:
            return self._uf[PLAYER_BLUE].connected(LEFT, RIGHT)
        return self._uf[PLAYER_RED].connected(TOP, BOTTOM)        
    
    def _connect_edges(self, player: int, index: int) -> None:
        """Union *index* with any virtual edge node it touches."""
        if player == PLAYER_BLUE:
            col = index % self.size
            if col == 0:
                self._uf[player].union(index, LEFT)
            if col == self.size - 1:
                self._uf[player].union(index, RIGHT)
        else:  # PLAYER_RED
            row = index // self.size
            if row == 0:
                self._uf[player].union(index, TOP)
            if row == self.size - 1:
                self._uf[player].union(index, BOTTOM)
 
    def _connect_neighbours(self, player: int, index: int) -> None:
        """Union *index* with all adjacent cells already owned by *player*."""
        for nb in self._neighbours(index):
            if self.state[nb] == player:
                self._uf[player].union(index, nb)
 
    def _compute_neighbours(self, index: int) -> list[int]:
        """
        Return valid neighbour indices for *index* on the hex grid.
 
        In the standard flat-top orientation the six neighbours of
        ``(row, col)`` are:
            (row,   col-1), (row,   col+1),
            (row-1, col),   (row-1, col+1),
            (row+1, col-1), (row+1, col)
        """
        row, col  = divmod(index, self.size)
        candidates = [
            (row,     col - 1),
            (row,     col + 1),
            (row - 1, col    ),
            (row + 1, col - 1),
            (row - 1, col + 1),
            (row + 1, col    ),
        ]
        return [
            r * self.size + c
            for r, c in candidates
            if 0 <= r < self.size and 0 <= c < self.size
        ]
        
    def _neighbours(self, index: int) -> list[int]:
        """Return cached neighbour indices for *index*."""
        return self._neighbour_cache[index]
        
def _copy_union_find(uf: UnionFind) -> UnionFind:
    clone = UnionFind.__new__(UnionFind)
    clone._parent = uf._parent.copy()
    clone._rank   = uf._rank.copy()
    return clone

