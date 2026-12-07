import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


data_file = sys.argv[1] if len(sys.argv) > 1 else "task2_times.csv"
tpb_main = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
tpb_compare = int(sys.argv[3]) if len(sys.argv) > 3 else 512

sizes = []
times_main = []
times_compare = []

with open(data_file, newline="") as file:
    for row in csv.DictReader(file):
        sizes.append(int(row["n"]))
        times_main.append(float(row[f"time_{tpb_main}_ms"]))
        times_compare.append(float(row[f"time_{tpb_compare}_ms"]))

expected_sizes = [2**exponent for exponent in range(10, 31)]
if sizes != expected_sizes:
    raise ValueError(
        f"Expected input sizes {expected_sizes}, got {sizes}"
    )

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    sizes,
    times_main,
    marker="o",
    label=f"{tpb_main} threads per block",
)
ax.plot(
    sizes,
    times_compare,
    marker="s",
    label=f"{tpb_compare} threads per block",
)

ax.set_xlabel("Input length, n")
ax.set_ylabel("Reduction time (ms)")
ax.set_title("CUDA reduction scaling")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(sizes)
ax.set_xticklabels(
    [f"$2^{{{exponent}}}$" for exponent in range(10, 31)],
    rotation=45,
    ha="right",
)
ax.grid(True, which="both", alpha=0.3)
ax.legend()

fig.tight_layout()
fig.savefig("task2.pdf")
plt.close(fig)

print("Saved task2.pdf")
