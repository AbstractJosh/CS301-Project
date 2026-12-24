"""Functional tests for the heuristic implementation (report Section 7). CS301 Group 67.

Run:  python -m unittest -v test_map

Methods used:
  * Black-box, equivalence partitioning + boundary values (n < 3, n = 3, n = 4, duplicates,
    equal x-coordinates, hand-made instances with a known optimum).
  * White-box: each branch of sees_edge (crossing edge, vertex inside triangle, visible)
    and of heuristic_map (input validation, insertion loop) is exercised. Only the final
    "no completely visible edge" error is not: it is unreachable for valid input (Theorem 3).
  * Random testing with an independent oracle: is_simple_polygon checks every output;
    brute_force_map gives a lower bound the heuristic may never beat.
"""
import random
import unittest

import numpy as np

from brute_force import brute_force_map
from generator import generate_points
from geometry import area2, in_general_position, is_simple_polygon, segments_intersect
from heuristic import heuristic_map, sees_edge


def sees(pts, p, i):
    """sees_edge on the polygon visiting pts in the given order."""
    return sees_edge(np.array([x for x, _ in pts]), np.array([y for _, y in pts]), i, p)


class TestGeometry(unittest.TestCase):
    def test_area_of_square(self):
        sq = [(0, 0), (4, 0), (4, 4), (0, 4)]
        self.assertEqual(area2(sq, [0, 1, 2, 3]), 32)

    def test_segments(self):
        self.assertTrue(segments_intersect((0, 0), (2, 2), (0, 2), (2, 0)))    # X
        self.assertTrue(segments_intersect((0, 0), (2, 0), (1, 0), (1, 5)))    # T touch
        self.assertFalse(segments_intersect((0, 0), (1, 0), (2, 0), (3, 0)))   # collinear, apart

    def test_simplicity_checker(self):
        sq = [(0, 0), (4, 0), (4, 4), (0, 4)]
        self.assertTrue(is_simple_polygon(sq, [0, 1, 2, 3]))
        self.assertFalse(is_simple_polygon(sq, [0, 2, 1, 3]))                  # bow-tie
        self.assertFalse(is_simple_polygon(sq, [0, 1, 2]))                     # misses a point
        self.assertFalse(is_simple_polygon([(0, 0), (1, 0), (2, 0)], [0, 1, 2]))  # degenerate


class TestBruteForce(unittest.TestCase):
    def test_known_optimum(self):
        # square + inner point: digging from the top edge removes the biggest triangle
        pts = [(0, 0), (4, 0), (4, 4), (0, 4), (2, 1)]
        order, a2 = brute_force_map(pts)
        self.assertEqual(a2, 20)                       # area 10
        self.assertTrue(is_simple_polygon(pts, order))

    def test_triangle(self):
        pts = [(0, 0), (5, 0), (0, 5)]
        self.assertEqual(brute_force_map(pts)[1], 25)

    def test_too_few_points(self):
        with self.assertRaises(ValueError):
            brute_force_map([(0, 0), (1, 1)])


class TestHeuristicBlackBox(unittest.TestCase):
    def check_valid(self, pts):
        poly = heuristic_map(pts)
        self.assertTrue(is_simple_polygon(pts, poly), f"invalid polygon for {pts}")
        return poly

    def test_below_minimum_size(self):
        for pts in ([], [(0, 0)], [(0, 0), (1, 2)]):
            with self.assertRaises(ValueError):
                heuristic_map(pts)

    def test_duplicates_rejected(self):
        with self.assertRaises(ValueError):
            heuristic_map([(0, 0), (1, 2), (1, 2), (5, 1)])

    def test_minimum_size(self):
        self.assertEqual(sorted(self.check_valid([(0, 0), (5, 1), (2, 7)])), [0, 1, 2])

    def test_four_points(self):
        self.check_valid([(0, 0), (4, 0), (4, 4), (1, 3)])

    def test_known_instance_not_below_optimum(self):
        # optimum is 20 (twice the area); a heuristic may miss it but can never beat it
        pts = [(0, 0), (4, 0), (4, 4), (0, 4), (2, 1)]
        self.assertGreaterEqual(area2(pts, self.check_valid(pts)), 20)

    def test_equal_x_coordinates(self):
        # columns of points with equal x exercise the (x, y) tie-break of the sweep
        pts = [(0, 0), (0, 5), (3, 1), (3, 8), (6, 4), (6, 13), (9, 2)]
        self.assertTrue(in_general_position(pts))
        self.check_valid(pts)

    def test_convex_position(self):
        pts = [(10, 0), (7, 7), (0, 10), (-7, 7), (-10, 0), (-7, -7), (0, -10), (7, -7)]
        self.check_valid(pts)

    def test_coordinate_range_enforced(self):
        with self.assertRaises(ValueError):
            heuristic_map([(0, 0), (10**9 + 1, 0), (0, 5)])

    def test_input_not_modified_and_deterministic(self):
        pts = generate_points(50, seed=7)
        copy = list(pts)
        self.assertEqual(heuristic_map(pts), heuristic_map(pts))
        self.assertEqual(pts, copy)


class TestHeuristicWhiteBox(unittest.TestCase):
    # polygon (0,0)-(10,0)-(10,10)-(5,2)-(0,10): a notch dug in from the top
    pts = [(0, 0), (10, 0), (10, 10), (5, 2), (0, 10)]

    def test_visible_edge(self):
        self.assertTrue(sees(self.pts, (20, 5), 1))        # right edge, seen from the right

    def test_edge_blocked_by_crossing(self):
        self.assertFalse(sees(self.pts, (20, 5), 4))       # left edge, behind the polygon

    def test_edge_blocked_by_vertex_inside(self):
        # triangle A=(0,0), B=(10,0), Z=(5,2); from p=(5,20) no edge crosses pA or pB,
        # only the vertex-in-triangle branch can reject edge AB (Z lies inside ABp)
        pts = [(0, 0), (10, 0), (5, 2)]
        self.assertFalse(sees(pts, (5, 20), 0))
        self.assertTrue(sees(pts, (5, 20), 1))             # edge B-Z is visible


class TestHeuristicRandom(unittest.TestCase):
    def test_random_validity(self):
        rng = random.Random(301)
        for _ in range(300):
            n = rng.randint(3, 80)
            pts = generate_points(n, seed=rng.random())
            self.assertTrue(is_simple_polygon(pts, heuristic_map(pts)), f"n={n}")

    def test_small_coordinate_grid(self):
        # small grid -> many near-degenerate configurations (still general position)
        for s in range(100):
            pts = generate_points(12, coord_max=30, seed=s)
            self.assertTrue(is_simple_polygon(pts, heuristic_map(pts)))

    def test_never_beats_optimum(self):
        for s in range(40):
            pts = generate_points(7, seed=s)
            _, opt = brute_force_map(pts)
            self.assertGreaterEqual(area2(pts, heuristic_map(pts)), opt)

    def test_large_instance(self):
        pts = generate_points(1500, seed=67)
        self.assertTrue(is_simple_polygon(pts, heuristic_map(pts)))


if __name__ == "__main__":
    unittest.main()
