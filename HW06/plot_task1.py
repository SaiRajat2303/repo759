import csv
import math
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data_file = sys.argv[1] if len(sys.argv) > 1 else "task1_times.csv"

times_by_tpb = defaultdict(list)

with open(data_file, newline="") as file:
    for row in csv.DictReader(file):
        n = int(row["n"])
        tpb = int(row["threads_per_block"])
        time_ms = float(row["time_ms"])
        times_by_tpb[tpb].append((n, time_ms))

fig, ax = plt.subplots(figsize=(8, 5))

for tpb in sorted(times_by_tpb):
    points = sorted(times_by_tpb[tpb])
    sizes = [point[0] for point in points]
    times = [point[1] for point in points]
    ax.plot(sizes, times, marker="o", label=f"{tpb} threads per block")

all_sizes = sorted({n for points in times_by_tpb.values() for n, _ in points})
ax.set_xscale("log", base=2)
ax.set_xticks(all_sizes)
ax.set_xticklabels([f"$2^{{{int(math.log2(n))}}}$" for n in all_sizes])

ax.set_xlabel("Matrix dimension, n")
ax.set_ylabel("Execution time (ms)")
ax.set_title("CUDA matrix multiplication")
ax.set_yscale("linear")
ax.grid(True, alpha=0.3)
ax.legend()

fig.tight_layout()
fig.savefig("task1.pdf")