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


class UnionFind:
    """Weighted quick-union with path compression."""

    def __init__(self, size: int) -> None:
        self._parent: list[int] = list(range(size))
        self._rank:   list[int] = [0] * size

    def find(self, node: int) -> int:
        """Return the root of *node* with path compression."""
        if self._parent[node] != node:
            self._parent[node] = self.find(self._parent[node])
        return self._parent[node]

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