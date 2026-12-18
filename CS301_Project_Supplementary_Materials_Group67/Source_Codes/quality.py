"""Section 6: solution quality of the heuristic vs the exact brute force. CS301 Group 67.

For each n we solve INSTANCES random instances exactly and with the heuristic and record
the approximation ratio  heuristic_area / optimal_area  (>= 1, 1 = optimal).

Run:  python quality.py      -> writes ../Experiment_Results/quality.{csv,png}
"""
import csv
import math
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from brute_force import brute_force_map
from generator import generate_points
from geometry import area2
from heuristic import heuristic_map

SIZES = range(4, 13)
INSTANCES = 30
Z95 = statistics.NormalDist().inv_cdf(0.975)
OUT = Path(__file__).resolve().parent.parent / "Experiment_Results"


def main():
    OUT.mkdir(exist_ok=True)
    rows, raw = [], []
    for n in SIZES:
        ratios, bf_times = [], []
        for s in range(INSTANCES):
            pts = generate_points(n, seed=n * 1000 + s)
            t0 = time.perf_counter()
            _, opt = brute_force_map(pts)
            bf_times.append(time.perf_counter() - t0)
            r = area2(pts, heuristic_map(pts)) / opt
            ratios.append(r)
            raw.append((n, s, r))
        m = statistics.fmean(ratios)
        b = Z95 * statistics.stdev(ratios) / math.sqrt(INSTANCES)
        hits = sum(r == 1 for r in ratios) / INSTANCES
        rows.append((n, m, b, min(ratios), max(ratios), hits, statistics.fmean(bf_times)))
        print(f"n={n:2d}  mean ratio={m:.3f} ± {b:.3f}  max={max(ratios):.3f}  "
              f"optimal in {hits:.0%}  brute force avg {statistics.fmean(bf_times):.3f}s", flush=True)

    with open(OUT / "quality.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "mean_ratio", "ci95_half_width", "min_ratio", "max_ratio",
                    "fraction_optimal", "brute_force_mean_seconds"])
        w.writerows(rows)
    with open(OUT / "quality_raw.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "instance", "ratio"])
        w.writerows(raw)

    ns = [r[0] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].errorbar(ns, [r[1] for r in rows], yerr=[r[2] for r in rows], fmt="o-", capsize=3, label="mean (95% CI)")
    axes[0].plot(ns, [r[4] for r in rows], "s--", label="worst instance")
    axes[0].axhline(1, color="gray", lw=0.8)
    axes[0].set_xlabel("number of points n")
    axes[0].set_ylabel("heuristic area / optimal area")
    axes[0].set_title("Approximation ratio")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].semilogy(ns, [r[6] for r in rows], "o-")
    axes[1].set_xlabel("number of points n")
    axes[1].set_ylabel("brute force mean time (s)")
    axes[1].set_title("Brute force running time")
    axes[1].grid(True, which="both", alpha=0.3)
    fig.suptitle("Heuristic solution quality (CS301 Group 67)")
    fig.tight_layout()
    fig.savefig(OUT / "quality.png", dpi=150)


if __name__ == "__main__":
    main()
