"""Greedy incremental heuristic for Minimum Area Polygonization (CS301 Group 67).

Sweep the points in lexicographic (x, then y) order. Start from the triangle on the
first three points. Each next point p lies outside the convex hull of the polygon built
so far, so p sees at least one polygon edge completely (proof in the report, Sec. 3.2.1).
Among the edges (a, b) that p sees completely, pick the one whose triangle (a, b, p) has
the smallest area and replace edge a-b by a-p-b. This is a greedy algorithm: every step
makes the locally cheapest area increase and never revisits a decision.

Input must be in general position (distinct points, no three collinear) with integer
coordinates of absolute value <= 10^9. Then every orientation value fits in int64
(|value| < 2^61), so the numpy arithmetic below is exact. numpy only vectorizes the
O(k) loop over polygon edges; the algorithm is identical to the pseudocode.
"""
import numpy as np

MAX_COORD = 10**9


def _orient(ax, ay, bx, by, cx, cy):
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def sees_edge(px, py, i, p):
    """True if point p sees edge i (polygon vertex i -> vertex i+1) completely, i.e. the
    triangle (v_i, v_i+1, p) contains no other boundary point of the polygon.
    px, py: int64 arrays with the polygon's vertex coordinates in boundary order."""
    k = len(px)
    j = (i + 1) % k
    qx, qy = p
    ax, ay, bx, by = px[i], py[i], px[j], py[j]
    cx, cy = px, py                                   # every edge C -> D
    dx, dy = np.roll(px, -1), np.roll(py, -1)
    s_cd_p = np.sign(_orient(cx, cy, dx, dy, qx, qy))
    blocked = np.zeros(k, dtype=bool)
    for ex, ey in ((ax, ay), (bx, by)):               # proper crossings with p-A and p-B
        blocked |= ((np.sign(_orient(qx, qy, ex, ey, cx, cy)) * np.sign(_orient(qx, qy, ex, ey, dx, dy)) < 0)
                    & (s_cd_p * np.sign(_orient(cx, cy, dx, dy, ex, ey)) < 0))
    blocked[i] = False                                # the edge itself
    o1 = np.sign(_orient(ax, ay, bx, by, cx, cy))     # vertex C strictly inside triangle A, B, p
    o2 = np.sign(_orient(bx, by, qx, qy, cx, cy))
    o3 = np.sign(_orient(qx, qy, ax, ay, cx, cy))
    inside = (o1 != 0) & (o1 == o2) & (o2 == o3)
    inside[i] = inside[j] = False                     # A and B themselves
    return not (blocked.any() or inside.any())


def heuristic_map(points):
    """Return a list of point indices: a simple polygon through all points with small area."""
    n = len(points)
    if n < 3:
        raise ValueError("need at least 3 points")
    if len(set(points)) != n:
        raise ValueError("points must be distinct")
    if any(abs(c) > MAX_COORD for pt in points for c in pt):
        raise ValueError(f"coordinates must be integers with |c| <= {MAX_COORD}")
    order = sorted(range(n), key=lambda i: points[i])
    poly = order[:3]
    px = np.array([points[v][0] for v in poly], dtype=np.int64)
    py = np.array([points[v][1] for v in poly], dtype=np.int64)
    for q in order[3:]:
        p = points[q]
        # candidate edges, cheapest (smallest added triangle) first
        added = np.abs(_orient(px, py, np.roll(px, -1), np.roll(py, -1), p[0], p[1]))
        for i in np.argsort(added, kind="stable"):
            i = int(i)
            if sees_edge(px, py, i, p):
                poly.insert(i + 1, q)
                px = np.insert(px, i + 1, p[0])
                py = np.insert(py, i + 1, p[1])
                break
        else:  # impossible for inputs in general position (Lemma in report Sec. 3.2.1)
            raise ValueError("no completely visible edge: input is not in general position")
    return poly
