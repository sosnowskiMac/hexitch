"""
heuristics.py – Hex-specific heuristics for move ordering and evaluation.

Bridge heuristic
----------------
A bridge is a pair of same-player stones that share exactly two empty
common neighbours.  If the opponent occupies one of those two cells,
the other becomes a *forced save* — playing there restores the virtual
connection.  Bridges are the backbone of strong Hex play.

Move priority
-------------
  3 – saves a bridge that the opponent just threatened
  2 – completes/creates a new bridge
  1 – neutral (no bridge involvement)
"""

from __future__ import annotations
import random
import numpy as np
from board import Board
from constants import EMPTY

NO_PRIO = 0
BRIDGE = 2
BRIDGE_SAVE = 3


def ordered_moves(board: Board, player: int, last_opponent_move: int | None) -> list[int]:
    """
    Return all empty cells sorted by bridge priority (highest first).

    Moves with priority 3 (forced saves) come first, then 2 (bridge
    creations), then everything else.
    """
    priorities = _score_moves(board, player, last_opponent_move)
    empty      = list(board.empty_cells())
    
    if not any(priorities[m] > 1 for m in empty):
        random.shuffle(empty)
        return empty
    
    empty.sort(key=lambda m: priorities[m], reverse=True)
    return empty


def bridge_save_moves(board: Board, player: int, last_opponent_move: int | None) -> list[int]:
    """
    Return only the forced bridge-save moves (priority 3).

    If the opponent's last move threatens a bridge, these are the cells
    that must be played to preserve it.  May be empty.
    """
    if last_opponent_move is None:
        return []
    priorities = _score_moves(board, player, last_opponent_move)
    return [m for m in board.empty_cells() if priorities[m] == BRIDGE_SAVE]


def _score_moves(
    board: Board,
    player: int,
    last_opponent_move: int | None,
) -> np.ndarray:
    """
    Return a priority array of length board._n.

    Only empty cells get a meaningful score; occupied cells stay at 0.
    """
    priorities = np.zeros(board._n, dtype=np.int8)
    size       = board.size

    player_val   = player
    opponent_val = player ^ 1

    for idx in range(board._n):
        if board.state[idx] != player_val:
            continue

        for partner in _bridge_partners(idx, size):
            if board.state[partner] != player_val:
                continue

            carries = _bridge_carries(idx, partner, size)
            if carries is None:
                continue

            c1, c2 = carries
            s1 = board.state[c1]
            s2 = board.state[c2]

            # both carry cells empty - intact bridge, mark as bridge-creation
            if s1 == EMPTY and s2 == EMPTY:
                priorities[c1] = max(priorities[c1], BRIDGE)
                priorities[c2] = max(priorities[c2], BRIDGE)

            # opponent played one carry cell - save the other
            elif last_opponent_move is not None:
                if s1 == opponent_val and c1 == last_opponent_move and s2 == EMPTY:
                    priorities[c2] = max(priorities[c2], BRIDGE_SAVE)
                elif s2 == opponent_val and c2 == last_opponent_move and s1 == EMPTY:
                    priorities[c1] = max(priorities[c1], BRIDGE_SAVE)

    return priorities


def _bridge_partners(idx: int, size: int) -> list[int]:
    """
    Return the six cells that could form a bridge with *idx*.

    A bridge partner is exactly two hex-steps away in one of the six
    bridge directions.  These are the standard Hex bridge offsets.
    """
    row, col = divmod(idx, size)
    # (delta_row, delta_col) for each of the 6 bridge directions
    offsets = [
        (-2,  1), (-1,  2),
        ( 1, 1), ( 2,  -1),
        ( 1, -2), ( -1, -1),
    ]
    result = []
    for dr, dc in offsets:
        r, c = row + dr, col + dc
        if 0 <= r < size and 0 <= c < size:
            result.append(r * size + c)
    return result


def _bridge_carries(a: int, b: int, size: int) -> tuple[int, int] | None:
    """
    Return the two carry cells shared by stones at *a* and *b*, or None
    if (a, b) is not a valid bridge pair.

    The carry cells are the two cells that are neighbours of both *a* and *b*.
    """
    def neighbours(idx: int) -> set[int]:
        row, col = divmod(idx, size)
        cands = [
            (row,     col - 1), (row,     col + 1),
            (row - 1, col    ), (row - 1, col + 1),
            (row + 1, col - 1), (row + 1, col    ),
        ]
        return {
            r * size + c
            for r, c in cands
            if 0 <= r < size and 0 <= c < size
        }

    shared = neighbours(a) & neighbours(b)
    if len(shared) == 2:
        c1, c2 = shared
        return c1, c2
    return None