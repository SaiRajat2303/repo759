import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


data_file = sys.argv[1] if len(sys.argv) > 1 else "task1c_times.csv"

block_dims = []
int_times = []
float_times = []
double_times = []

with open(data_file, newline="") as file:
    for row in csv.DictReader(file):
        block_dims.append(int(row["block_dim"]))
        int_times.append(float(row["int_time_ms"]))
        float_times.append(float(row["float_time_ms"]))
        double_times.append(float(row["double_time_ms"]))

expected_block_dims = [4, 8, 16, 32]
if block_dims != expected_block_dims:
    raise ValueError(
        f"Expected block dimensions {expected_block_dims}, got {block_dims}"
    )

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(block_dims, int_times, marker="o", label="int")
ax.plot(block_dims, float_times, marker="s", label="float")
ax.plot(block_dims, double_times, marker="^", label="double")

ax.set_xlabel("Block dimension")
ax.set_ylabel("Execution time (ms)")
ax.set_title("Tiled CUDA matrix multiplication (n = 16384)")
ax.set_xticks(expected_block_dims)
ax.set_xscale("linear")
ax.set_yscale("linear")
ax.grid(True, alpha=0.3)
ax.legend()

fig.tight_layout()
fig.savefig("task1c.pdf")
plt.close(fig)

