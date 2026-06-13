"""
rollout.py – Numba-JIT random rollout kernel for Hex.

Board encoding (mirrors board.py)
----------------------------------
state          int8  [size*size]      EMPTY=2, BLUE=0, RED=1
uf_parent      int32 [size*size + 4]  union-find parent array
Virtual nodes appended after real cells:
  n+0 = LEFT, n+1 = RIGHT, n+2 = TOP, n+3 = BOTTOM
  accessed as size*size - 4 .. size*size - 1 :
  LEFT=-4, RIGHT=-3, TOP=-2, BOTTOM=-1
"""

from __future__ import annotations

import numpy as np
from numba import njit, uint8
import numba


_BLUE  = 0
_RED   = 1
_EMPTY = 2


# ═══════════════════════════════════════════════════════════════════════════
# Low-level union-find
# ═══════════════════════════════════════════════════════════════════════════

@njit(cache=True, inline="always")
def _uf_find(parent: np.ndarray, node: int) -> int:
    root = node
    while parent[root] != root:
        root = parent[root]
    # path compression
    while parent[node] != root:
        nxt = parent[node]
        parent[node] = root
        node = nxt
    return root


@njit(cache=True, inline="always")
def _uf_union(parent: np.ndarray, rank: np.ndarray, a: int, b: int) -> None:
    ra = _uf_find(parent, a)
    rb = _uf_find(parent, b)
    if ra == rb:
        return
    if rank[ra] > rank[rb]:
        parent[rb] = ra
    elif rank[ra] < rank[rb]:
        parent[ra] = rb
    else:
        parent[rb] = ra
        rank[ra] += 1


@njit(cache=True, inline="always")
def _uf_connected(parent: np.ndarray, a: int, b: int) -> bool:
    return _uf_find(parent, a) == _uf_find(parent, b)


# ═══════════════════════════════════════════════════════════════════════════
# Neighbour computation
# ═══════════════════════════════════════════════════════════════════════════

@njit(cache=True, inline="always")
def _connect_after_place(
    state: np.ndarray,
    uf_parent: np.ndarray,
    uf_rank:   np.ndarray,
    idx:       int,
    player:    int,
    size:      int,
    n:         int,
) -> None:
    """Union idx with edges and same-colour neighbours."""
    row = idx // size
    col = idx  % size

    # virtual edge connections
    if player == _BLUE:
        if col == 0:
            _uf_union(uf_parent, uf_rank, idx, n)      # LEFT  = n+0
        if col == size - 1:
            _uf_union(uf_parent, uf_rank, idx, n + 1)  # RIGHT = n+1
    else:
        if row == 0:
            _uf_union(uf_parent, uf_rank, idx, n + 2)  # TOP    = n+2
        if row == size - 1:
            _uf_union(uf_parent, uf_rank, idx, n + 3)  # BOTTOM = n+3

    # six hex neighbours
    DROW = (-1, -1,  0,  0,  1,  1)
    DCOL = ( 0,  1, -1,  1, -1,  0)
    for d in range(6):
        r = row + DROW[d]
        c = col + DCOL[d]
        if 0 <= r < size and 0 <= c < size:
            nb = r * size + c
            if state[nb] == player:
                _uf_union(uf_parent, uf_rank, idx, nb)


@njit(cache=True, inline="always")
def _check_win(uf_parent: np.ndarray, player: int, n: int) -> bool:
    if player == _BLUE:
        return _uf_connected(uf_parent, n, n + 1)    # LEFT–RIGHT
    else:
        return _uf_connected(uf_parent, n + 2, n + 3)  # TOP–BOTTOM


# ═══════════════════════════════════════════════════════════════════════════
# Fisher-Yates inside Numba
# ═══════════════════════════════════════════════════════════════════════════

@njit(cache=True, inline="always")
def _shuffle(arr: np.ndarray, length: int) -> None:
    for i in range(length - 1, 0, -1):
        j = int(np.random.randint(0, i + 1))
        arr[i], arr[j] = arr[j], arr[i]


# ═══════════════════════════════════════════════════════════════════════════
# Single rollout
# ═══════════════════════════════════════════════════════════════════════════

@njit(cache=True)
def _single_rollout(
    state_in:       np.ndarray,   # int8 [n]
    uf0_parent_in:  np.ndarray,   # int32 [n+4]
    uf0_rank_in:    np.ndarray,   # int32 [n+4]
    uf1_parent_in:  np.ndarray,   # int32 [n+4]
    uf1_rank_in:    np.ndarray,   # int32 [n+4]
    empty_in:       np.ndarray,   # int32 [n_empty] - indices of empty cells
    n_empty:        int,
    size:           int,
    current_player: int,
    root_player:    int,
) -> float:
    n = size * size

    # local copies
    state     = state_in.copy()
    uf0p      = uf0_parent_in.copy()
    uf0r      = uf0_rank_in.copy()
    uf1p      = uf1_parent_in.copy()
    uf1r      = uf1_rank_in.copy()
    empty     = empty_in[:n_empty].copy()

    _shuffle(empty, n_empty)

    player = current_player
    for i in range(n_empty):
        idx = empty[i]
        state[idx] = player

        if player == _BLUE:
            _connect_after_place(state, uf0p, uf0r, idx, player, size, n)
            if _check_win(uf0p, player, n):
                return 1.0 if player == root_player else 0.0
        else:
            _connect_after_place(state, uf1p, uf1r, idx, player, size, n)
            if _check_win(uf1p, player, n):
                return 1.0 if player == root_player else 0.0

        player ^= 1

    return 0.0  # draw fallback


# ═══════════════════════════════════════════════════════════════════════════
# Batch rollouts
# ═══════════════════════════════════════════════════════════════════════════

@njit(cache=True, parallel=False)
def rollout_batch(
    state:          np.ndarray,
    uf0_parent:     np.ndarray,
    uf0_rank:       np.ndarray,
    uf1_parent:     np.ndarray,
    uf1_rank:       np.ndarray,
    empty:          np.ndarray,
    n_empty:        int,
    size:           int,
    current_player: int,
    root_player:    int,
    n_rollouts:     int,
) -> float:
    """
    Run n_rollouts random simulations from the given board state.
    Returns the win fraction for root_player.
    """
    wins = 0.0
    for _ in range(n_rollouts):
        wins += _single_rollout(
            state, uf0_parent, uf0_rank,
            uf1_parent, uf1_rank,
            empty, n_empty, size, current_player, root_player,
        )
    return wins / n_rollouts if n_rollouts > 0 else 0.0


# ═══════════════════════════════════════════════════════════════════════════
# Helper: extract raw arrays from a Board object
# ═══════════════════════════════════════════════════════════════════════════

def board_to_arrays(board):
    """
    Extract the five numpy arrays needed by rollout_batch from a Board.
    Returns (state, uf0_parent, uf0_rank, uf1_parent, uf1_rank, empty, n_empty).
    """
    state      = board.state.astype(np.int8)
    uf0_parent = board._uf[0]._parent
    uf0_rank   = board._uf[0]._rank
    uf1_parent = board._uf[1]._parent
    uf1_rank   = board._uf[1]._rank
    empty_list = np.array(sorted(board._empty), dtype=np.int32)
    return state, uf0_parent, uf0_rank, uf1_parent, uf1_rank, empty_list, len(empty_list)


# ═══════════════════════════════════════════════════════════════════════════
# RAVE variant
# ═══════════════════════════════════════════════════════════════════════════

@njit(cache=True)
def rollout_with_moves(
    state_in:       np.ndarray,
    uf0_parent_in:  np.ndarray,
    uf0_rank_in:    np.ndarray,
    uf1_parent_in:  np.ndarray,
    uf1_rank_in:    np.ndarray,
    empty_in:       np.ndarray,
    n_empty:        int,
    size:           int,
    current_player: int,
    root_player:    int,
    out_moves:      np.ndarray,   # pre-allocated int32[n_empty]
) -> tuple:
    """
    Like _single_rollout but also records every move played into out_moves.
    Returns (win_result: float, n_moves_played: int).
    Caller passes a pre-allocated buffer to avoid allocation per call.
    """
    n = size * size

    state = state_in.copy()
    uf0p  = uf0_parent_in.copy()
    uf0r  = uf0_rank_in.copy()
    uf1p  = uf1_parent_in.copy()
    uf1r  = uf1_rank_in.copy()
    empty = empty_in[:n_empty].copy()

    _shuffle(empty, n_empty)

    player    = current_player
    n_played  = 0
    for i in range(n_empty):
        idx = empty[i]
        state[idx] = player
        out_moves[n_played] = idx
        n_played += 1

        if player == _BLUE:
            _connect_after_place(state, uf0p, uf0r, idx, player, size, n)
            if _check_win(uf0p, player, n):
                result = 1.0 if player == root_player else 0.0
                return result, n_played
        else:
            _connect_after_place(state, uf1p, uf1r, idx, player, size, n)
            if _check_win(uf1p, player, n):
                result = 1.0 if player == root_player else 0.0
                return result, n_played

        player ^= 1

    return 0.0, n_played


# ═══════════════════════════════════════════════════════════════════════════
# Warm-up
# ═══════════════════════════════════════════════════════════════════════════

def _warmup() -> None:
    size = 5
    n    = size * size
    state      = np.full(n, _EMPTY, dtype=np.int8)
    uf0_parent = np.arange(n + 4, dtype=np.int32)
    uf0_rank   = np.zeros(n + 4, dtype=np.int32)
    uf1_parent = np.arange(n + 4, dtype=np.int32)
    uf1_rank   = np.zeros(n + 4, dtype=np.int32)
    empty      = np.arange(n, dtype=np.int32)
    rollout_batch(state, uf0_parent, uf0_rank, uf1_parent, uf1_rank,
                  empty, n, size, 0, 0, 2)
    out = np.empty(n, dtype=np.int32)
    rollout_with_moves(state, uf0_parent, uf0_rank, uf1_parent, uf1_rank,
                       empty, n, size, 0, 0, out)


print("[rollout] Compiling Numba kernel (one-time)…", flush=True)
_warmup()
print("[rollout] Kernel ready.", flush=True)