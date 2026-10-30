#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -t 0-00:30:00
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -J task4
#SBATCH -o task4.out
#SBATCH -e task4.err

# Run from the directory containing the source and plotting files.
cd "$SLURM_SUBMIT_DIR" || exit 1

for policy in static dynamic guided; do
    g++ "task4_${policy}.cpp" -Wall -O3 -std=c++17 \
        -o "task4_${policy}" -fopenmp || exit 1
done

for policy in static dynamic guided; do
    echo "threads,time_ms" > "task4_${policy}_times.csv"

    for t in {1..8}; do
        echo "Running $policy with $t threads"
        output=$("./task4_${policy}" 150 150 "$t") || exit 1

        # Program output format: time: 123.45ms
        elapsed_ms=$(printf '%s\n' "$output" | python3 -c '
import re
import sys
matches = re.findall(r"^time:\s*([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)\s*ms\s*$", sys.stdin.read(), re.MULTILINE)
if len(matches) != 1:
    sys.exit("Expected exactly one timing line: time: <number>ms")
print(matches[0])
') || exit 1

        echo "$t,$elapsed_ms" >> "task4_${policy}_times.csv"
    done
done

python3 plot_task4.py || exit 1