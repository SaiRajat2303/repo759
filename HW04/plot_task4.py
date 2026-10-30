import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

with PdfPages("task4.pdf") as pdf:
    for policy in ["static", "dynamic", "guided"]:
        threads = []
        times = []

        with open(f"task4_{policy}_times.csv", newline="") as file:
            for row in csv.DictReader(file):
                threads.append(int(row["threads"]))
                times.append(float(row["time_ms"]))

        if threads != list(range(1, 9)):
            raise ValueError(
                f"Expected thread counts 1 through 8 for {policy}"
            )

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(threads, times, marker="o")

        ax.set_xlabel("Number of threads")
        ax.set_ylabel("Execution time (ms)")
        ax.set_title(
            f"N-body simulation: {policy} scheduling\n"
            "N = 150, simulation end time = 150"
        )
        ax.set_xticks(range(1, 9))
        ax.set_xscale("linear")
        ax.set_yscale("linear")
        ax.set_ylim(0, 4500)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

print("Saved task4.pdf")