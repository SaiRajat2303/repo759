import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

threads = []
times = []

with open("task3_t_times.csv", newline="") as file:
    for row in csv.DictReader(file):
        threads.append(int(row["threads"]))
        times.append(float(row["time_ms"]))

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(threads, times, marker="o")

ax.set_xlabel("Number of threads, t")
ax.set_ylabel("Execution time (ms)")
ax.set_title("OpenMP merge sort (n = 1,000,000, ts = 256)")
ax.set_xticks(range(1, 21))
ax.set_xscale("linear")
ax.set_yscale("linear")
ax.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig("task3_t.pdf")
plt.close(fig)