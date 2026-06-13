# Virtual node indices appended after the real board cells.
# For a board of N cells, the union-find structure has N+4 nodes:
#   [0 .. N-1]  real board cells
#   N+0  LEFT   (left edge, used by player 0)
#   N+1  RIGHT  (right edge, used by player 0)
#   N+2  TOP    (top edge,  used by player 1)
#   N+3  BOTTOM (bottom edge, used by player 1)
LEFT   = -4
RIGHT  = -3
TOP    = -2
BOTTOM = -1

import numpy as np


class UnionFind:
    """Weighted quick-union with path compression.

    Internal arrays are numpy int32 so they can be read directly by the
    Numba rollout kernel (zero-copy) and copied cheaply via .copy().
    """

    __slots__ = ("_parent", "_rank")

    def __init__(self, size: int) -> None:
        self._parent = np.arange(size, dtype=np.int32)
        self._rank   = np.zeros(size, dtype=np.int32)

    def find(self, node: int) -> int:
        """Return the root of *node* with path compression."""
        root = node
        while self._parent[root] != root:
            root = int(self._parent[root])
        # path compression
        while self._parent[node] != root:
            nxt = int(self._parent[node])
            self._parent[node] = root
            node = nxt
        return root

    def union(self, a: int, b: int) -> None:
        """Merge the sets containing *a* and *b* (union by rank)."""
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a == root_b:
            return
        if self._rank[root_a] > self._rank[root_b]:
            self._parent[root_b] = root_a
        elif self._rank[root_a] < self._rank[root_b]:
            self._parent[root_a] = root_b
        else:
            self._parent[root_b] = root_a
            self._rank[root_a] += 1

    def connected(self, a: int, b: int) -> bool:
        """Return True if *a* and *b* belong to the same set."""
        return self.find(a) == self.find(b)