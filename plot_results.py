"""
plot_results.py - Generates a graph (results.png) from results.csv.

Author : Moitrayan Chakravarty (Roll No. 230710007034)
Subject: Distributed Systems - Distributed vs. Normal Matrix Multiplication

Requires matplotlib (pip install matplotlib).
Usage: python plot_results.py [results.csv]
"""

import csv
import sys

try:
    import matplotlib
    matplotlib.use("Agg")          # render directly to a file; no display required
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib is not installed. Install it with: pip install matplotlib")

path = sys.argv[1] if len(sys.argv) > 1 else "results.csv"
with open(path) as f:
    rows = list(csv.DictReader(f))

sizes = [int(r["N"]) for r in rows]
normal = [float(r["normal_ms"]) for r in rows]
dist = [float(r["distributed_ms"]) for r in rows]
speedup = [float(r["speedup"]) for r in rows]

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

# Left: execution time of both approaches. Logarithmic axes are used because
# sizes and times span several orders of magnitude.
left.plot(sizes, normal, "o-", label="Normal (1 node)")
left.plot(sizes, dist, "s-", label="Distributed (2 nodes)")
left.set_xscale("log")
left.set_yscale("log")
left.set_xlabel("Matrix size N")
left.set_ylabel("Time (ms)")
left.set_title("Execution time")
left.legend()
left.grid(True, which="both", alpha=0.3)

# Right: speedup. The dashed line at 1.0 marks the break-even point.
right.plot(sizes, speedup, "o-", color="green")
right.axhline(1.0, linestyle="--", color="gray")
right.set_xscale("log")
right.set_xlabel("Matrix size N")
right.set_ylabel("Speedup (normal / distributed)")
right.set_title("Speedup (above the dashed line: distributed is faster)")
right.grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.savefig("results.png", dpi=150)
print("Saved results.png")
