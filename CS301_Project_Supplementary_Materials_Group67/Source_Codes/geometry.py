"""Exact integer geometry primitives shared by every algorithm (CS301 Group 67).

Points are (x, y) tuples of Python ints, so every predicate below is exact:
no floating-point rounding can ever make a valid polygon look invalid or vice versa.
"""


def orient(a, b, c):
    """> 0 if a->b->c turns left (counter-clockwise), < 0 if right, 0 if collinear."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _in_box(a, b, c):
    """For c collinear with segment ab: True if c lies on the closed segment ab."""
    return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])


def segments_intersect(a, b, c, d):
    """True if the closed segments ab and cd share at least one point (CLRS 33.1)."""
    d1, d2 = orient(c, d, a), orient(c, d, b)
    d3, d4 = orient(a, b, c), orient(a, b, d)
    if d1 * d2 < 0 and d3 * d4 < 0:
        return True
    return ((d1 == 0 and _in_box(c, d, a)) or (d2 == 0 and _in_box(c, d, b)) or
            (d3 == 0 and _in_box(a, b, c)) or (d4 == 0 and _in_box(a, b, d)))


def segments_cross(a, b, c, d):
    """True if ab and cd cross at one point that is interior to both (a proper crossing)."""
    return orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0


def strictly_inside_triangle(q, a, b, c):
    """True if q lies in the open interior of triangle abc."""
    o1, o2, o3 = orient(a, b, q), orient(b, c, q), orient(c, a, q)
    return (o1 > 0 and o2 > 0 and o3 > 0) or (o1 < 0 and o2 < 0 and o3 < 0)


def overlaps_at(shared, x, y):
    """Two edges shared-x and shared-y meet at `shared`; True if they also overlap (fold back)."""
    return orient(shared, x, y) == 0 and \
        (x[0] - shared[0]) * (y[0] - shared[0]) + (x[1] - shared[1]) * (y[1] - shared[1]) > 0


def area2(points, order):
    """Twice the area of the polygon visiting points in `order` (shoelace formula, exact int)."""
    s = 0
    for i in range(len(order)):
        x1, y1 = points[order[i - 1]]
        x2, y2 = points[order[i]]
        s += x1 * y2 - x2 * y1
    return abs(s)


def is_simple_polygon(points, order):
    """Independent validity checker, used only by the tests and experiments.

    True iff `order` is a permutation of all point indices and the closed polygon it
    describes is simple: non-adjacent edges never touch, adjacent edges meet only at
    their shared vertex. Brute-force O(n^2) pair check, deliberately simple so that it
    can serve as a trustworthy test oracle.
    """
    n = len(points)
    if n < 3 or sorted(order) != list(range(n)) or len(set(points)) != n:
        return False
    v = [points[i] for i in order]
    for i in range(n):
        a, b = v[i], v[(i + 1) % n]
        for j in range(i + 1, n):
            c, d = v[j], v[(j + 1) % n]
            if j == i + 1:                      # edges share vertex b == c
                if overlaps_at(b, a, d):
                    return False
            elif i == 0 and j == n - 1:         # edges share vertex a == d
                if overlaps_at(a, b, c):
                    return False
            elif segments_intersect(a, b, c, d):
                return False
    return True


def in_general_position(points):
    """True if all points are distinct and no three are collinear. O(n^3), tests only."""
    n = len(points)
    if len(set(points)) != n:
        return False
    return all(orient(points[i], points[j], points[k]) != 0
               for i in range(n) for j in range(i + 1, n) for k in range(j + 1, n))
