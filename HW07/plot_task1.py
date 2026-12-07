import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


data_file = sys.argv[1] if len(sys.argv) > 1 else "task1_times.csv"
block_dim = int(sys.argv[2]) if len(sys.argv) > 2 else 16

matrix_sizes = []
int_times = []
float_times = []
double_times = []

with open(data_file, newline="") as file:
    for row in csv.DictReader(file):
        matrix_sizes.append(int(row["n"]))
        int_times.append(float(row["int_time_ms"]))
        float_times.append(float(row["float_time_ms"]))
        double_times.append(float(row["double_time_ms"]))

expected_sizes = [2**exponent for exponent in range(5, 15)]
if matrix_sizes != expected_sizes:
    raise ValueError(f"Expected matrix sizes {expected_sizes}, got {matrix_sizes}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(matrix_sizes, int_times, marker="o", label="int")
ax.plot(matrix_sizes, float_times, marker="s", label="float")
ax.plot(matrix_sizes, double_times, marker="^", label="double")

ax.set_xlabel("Matrix dimension, n")
ax.set_ylabel("Execution time (ms)")
ax.set_title(f"Tiled CUDA matrix multiplication (block_dim = {block_dim})")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(matrix_sizes)
ax.set_xticklabels([f"$2^{{{exponent}}}$" for exponent in range(5, 15)])
ax.grid(True, which="both", alpha=0.3)
ax.legend()

fig.tight_layout()
fig.savefig("task1.pdf")
plt.close(fig)

