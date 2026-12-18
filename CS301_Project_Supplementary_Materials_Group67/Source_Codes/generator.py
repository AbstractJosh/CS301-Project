"""Random instance generator for Minimum Area Polygonization (CS301 Group 67).

Usage:  python generator.py N [SEED]   -> prints N points, one "x y" per line.
"""
import random
import sys
from itertools import combinations

from geometry import orient


def generate_points(n, coord_max=10**9, seed=None):
    """Return n distinct random lattice points in [0, coord_max]^2, in general position.

    Each coordinate is drawn uniformly at random. Duplicates are rejected. For n <= 100
    a candidate collinear with any two chosen points is also rejected (exact check).
    ponytail: that exact check costs O(n^2) per point, so it only runs for n <= 100. For
    larger n with coord_max = 1e9, the expected number of collinear triples is ~ n^3 * 1e-18
    (< 1e-5 for every n used in the experiments), so rejection is unnecessary in practice.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    rng = random.Random(seed)
    pts, seen = [], set()
    while len(pts) < n:
        q = (rng.randint(0, coord_max), rng.randint(0, coord_max))
        if q in seen:
            continue
        if n <= 100 and any(orient(a, b, q) == 0 for a, b in combinations(pts, 2)):
            continue
        pts.append(q)
        seen.add(q)
    return pts


if __name__ == "__main__":
    n = int(sys.argv[1])
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else None
    for x, y in generate_points(n, seed=seed):
        print(x, y)
