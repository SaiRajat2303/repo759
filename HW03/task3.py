import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

thresholds = []
times = []

with open("task3_ts_times.csv", newline="") as file:
    for row in csv.DictReader(file):
        thresholds.append(int(row["threshold"]))
        times.append(float(row["time_ms"]))

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(thresholds, times, marker="o")

ax.set_xlabel("Threshold, ts")
ax.set_ylabel("Execution time (ms)")
ax.set_title("OpenMP merge sort (n = 1,000,000, t = 8)")

# Logarithmic threshold axis and linear execution-time axis.
ax.set_xscale("log", base=2)
ax.set_yscale("linear")

ax.set_xticks([2**i for i in range(1, 11)])
ax.set_xticklabels([str(2**i) for i in range(1, 11)])

ax.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig("task3_ts.pdf")
plt.close(fig)