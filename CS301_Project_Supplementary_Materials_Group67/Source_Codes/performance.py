"""Section 5: experimental running-time analysis of the heuristic. CS301 Group 67.

For each input size n we time the heuristic on fresh random instances until the 95%
confidence interval [a - b, a + b] of the mean running time satisfies b / a < 0.1
(at least MIN_RUNS runs; normal approximation is valid because MIN_RUNS >= 30).
Then we fit log T = k log n + c by least squares, i.e. T(n) ~ e^c * n^k.

Run:  python performance.py      -> writes ../Experiment_Results/performance.{csv,png}
"""
import csv
import math
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generator import generate_points
from heuristic import heuristic_map

SIZES = [10, 20, 50, 100, 200, 500, 1000, 1500, 2000, 3000, 4000, 5000]
CONFIDENCE = 0.95
MIN_RUNS, MAX_RUNS = 30, 2000
OUT = Path(__file__).resolve().parent.parent / "Experiment_Results"


def measure(n, seed_base):
    z = statistics.NormalDist().inv_cdf(0.5 + CONFIDENCE / 2)
    times = []
    while True:
        pts = generate_points(n, seed=seed_base + len(times))
        t0 = time.perf_counter()
        heuristic_map(pts)
        times.append(time.perf_counter() - t0)
        if len(times) >= MIN_RUNS:
            a = statistics.fmean(times)
            b = z * statistics.stdev(times) / math.sqrt(len(times))
            if b / a < 0.1 or len(times) >= MAX_RUNS:
                return a, b, len(times)


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for n in SIZES:
        a, b, runs = measure(n, seed_base=n * 100_000)
        rows.append((n, a, b, b / a, runs))
        print(f"n={n:5d}  mean={a:.6f}s  CI=[{a - b:.6f}, {a + b:.6f}]  b/a={b / a:.4f}  runs={runs}", flush=True)

    ns = [r[0] for r in rows]
    means = [r[1] for r in rows]
    k, c = statistics.linear_regression([math.log(n) for n in ns], [math.log(t) for t in means])
    r2 = statistics.correlation([math.log(n) for n in ns], [math.log(t) for t in means]) ** 2
    fit = f"T(n) = {math.exp(c):.3e} * n^{k:.3f}   (log-log fit, R^2 = {r2:.4f})"
    print(fit)

    with open(OUT / "performance.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "mean_seconds", "ci_half_width_b", "b_over_a", "runs", f"confidence={CONFIDENCE}"])
        w.writerows(rows)
        w.writerow([])
        w.writerow([fit])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, log in zip(axes, (False, True)):
        ax.errorbar(ns, means, yerr=[r[2] for r in rows], fmt="o", capsize=3, label="mean running time (95% CI)")
        xs = [ns[0] * (ns[-1] / ns[0]) ** (i / 200) for i in range(201)]
        ax.plot(xs, [math.exp(c) * x ** k for x in xs], "-", label=f"fit: {math.exp(c):.2e}·n^{k:.2f}")
        ax.set_xlabel("number of points n")
        ax.set_ylabel("running time (s)")
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_title(("log-log" if log else "linear") + " scale")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    fig.suptitle("Heuristic running time (CS301 Group 67)")
    fig.tight_layout()
    fig.savefig(OUT / "performance.png", dpi=150)


if __name__ == "__main__":
    main()
