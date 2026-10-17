#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -t 0-00:30:00
#SBATCH -N 1 -c 8
#SBATCH --ntasks=1
#SBATCH -J task3_ts
#SBATCH -o task3_ts.out -e task3_ts.err

g++ task3.cpp msort.cpp -Wall -O3 -std=c++17 -o task3 -fopenmp || exit 1

echo "threshold,time_ms" > task3_ts_times.csv

for exponent in {1..10}; do
    threshold=$((2 ** exponent))

    output=$(./task3 1000000 8 "$threshold") || exit 1
    elapsed_ms=$(printf '%s\n' "$output" | tail -n 1)

    echo "$threshold,$elapsed_ms" >> task3_ts_times.csv
done

python3 task3.py