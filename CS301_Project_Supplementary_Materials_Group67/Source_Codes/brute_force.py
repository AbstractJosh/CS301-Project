"""Exact algorithm for Minimum Area Polygonization: exhaustive backtracking (CS301 Group 67).

Every simple polygon on the point set is a cyclic order of the points. We fix point 0 as
the start (removes rotations), enumerate every order of the remaining n-1 points by
depth-first backtracking, abandon a partial path as soon as its newest edge hits an
earlier edge (pruning), and keep the closed simple polygon with minimum area. Each
polygon is reached twice (once per direction); we keep only order[1] < order[-1].
"""
from geometry import area2, overlaps_at, segments_intersect


def brute_force_map(points):
    """Return (order, twice_area) of a minimum-area simple polygon, or (None, None) if none exists."""
    n = len(points)
    if n < 3:
        raise ValueError("need at least 3 points")
    P = points
    best = [None, None]                       # [order, twice_area]
    path, used = [0], [False] * n
    used[0] = True

    def edge_ok(u, v):
        """Can edge path[-1]=u -> v be appended to the current path without hitting it?"""
        k = len(path)
        for i in range(k - 2):                # non-adjacent path edges: must not touch at all
            if segments_intersect(P[path[i]], P[path[i + 1]], P[u], P[v]):
                return False
        return k < 2 or not overlaps_at(P[u], P[path[-2]], P[v])

    def closing_ok():
        """Is the closing edge path[-1] -> path[0] legal?"""
        u, s = path[-1], path[0]
        for i in range(1, n - 2):             # skip the two edges adjacent to the closing edge
            if segments_intersect(P[path[i]], P[path[i + 1]], P[u], P[s]):
                return False
        return not overlaps_at(P[u], P[path[-2]], P[s]) and not overlaps_at(P[s], P[path[1]], P[u])

    def extend():
        if len(path) == n:
            if path[1] < path[-1] and closing_ok():
                a = area2(P, path)
                if best[1] is None or a < best[1]:
                    best[0], best[1] = path[:], a
            return
        u = path[-1]
        for v in range(1, n):
            if not used[v] and edge_ok(u, v):
                used[v] = True
                path.append(v)
                extend()
                path.pop()
                used[v] = False

    extend()
    return best[0], best[1]
