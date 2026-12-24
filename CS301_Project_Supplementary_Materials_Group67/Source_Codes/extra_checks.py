"""Two small measurements quoted in the Discussion (report Section 8). CS301 Group 67.

1. Average number of sees_edge calls per inserted point on random instances.
2. How often heuristic_map returns an invalid polygon when its general-position
   assumption is violated (8 points on a 6 x 6 grid with at least one collinear triple).

Run:  python extra_checks.py
"""
import random

import heuristic
from generator import generate_points
from geometry import in_general_position, is_simple_polygon


def checks_per_insertion(n, instances):
    calls = 0
    original = heuristic.sees_edge

    def counting(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    heuristic.sees_edge = counting
    try:
        for s in range(instances):
            heuristic.heuristic_map(generate_points(n, seed=900 + s))
    finally:
        heuristic.sees_edge = original
    return calls / instances / (n - 3)


def collinear_failures(total=500):
    rng = random.Random(1)
    done = invalid = errors = 0
    while done < total:
        pts = list({(rng.randint(0, 5), rng.randint(0, 5)) for _ in range(8)})
        if len(pts) < 8 or in_general_position(pts):
            continue
        done += 1
        try:
            invalid += not is_simple_polygon(pts, heuristic.heuristic_map(pts))
        except ValueError:
            errors += 1
    return invalid, errors, total


if __name__ == "__main__":
    for n, instances in ((100, 30), (1000, 10), (5000, 3)):
        print(f"n={n:5d}  sees_edge calls per insertion: {checks_per_insertion(n, instances):.2f}")
    print("collinear inputs: {} invalid polygons, {} errors raised, out of {}".format(*collinear_failures()))
