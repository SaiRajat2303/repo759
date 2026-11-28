import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


configs = [
    (512, "task2_512_times.csv"),
    (1024, "task2_1024_times.csv"),
]
expected_sizes = [1 << exponent for exponent in range(10, 30)]

fig, ax = plt.subplots(figsize=(10, 6))

for threads, filename in configs:
    times_by_size = {}

    with open(filename, newline="") as file:
        for row in csv.DictReader(file):
            times_by_size[int(row["n"])] = float(row["time_ms"])

    missing = set(expected_sizes) - times_by_size.keys()
    if missing:
        exponents = sorted(n.bit_length() - 1 for n in missing)
        raise ValueError(f"{filename} is missing exponents {exponents}")

    times = [times_by_size[n] for n in expected_sizes]
    if any(time <= 0 for time in times):
        raise ValueError(f"{filename} contains a non-positive time.")

    ax.plot(
        expected_sizes,
        times,
        marker="o",
        label=f"{threads} threads per block",
    )

labels = [f"$2^{{{exponent}}}$" for exponent in range(10, 30)]

ax.set_xlabel("Input length, n")
ax.set_ylabel("Stencil execution time (ms)")
ax.set_title("CUDA stencil scaling (R = 128)")
ax.set_xscale("log", base=2)
ax.set_xticks(expected_sizes)
ax.set_xticklabels(labels, rotation=45)
ax.set_yscale("log")
ax.grid(True, which="both", alpha=0.3)
ax.legend()

fig.tight_layout()
fig.savefig("task2.pdf")
print("Saved task2.pdf")