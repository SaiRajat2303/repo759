#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -t 0-00:30:00
#SBATCH -N 1 -c 20
#SBATCH -J task1
#SBATCH -o task1.out -e task1.err

g++ task1.cpp matmul.cpp -Wall -O3 -std=c++17 -o task1 -fopenmp || exit 1

echo "threads,time_ms" > task1_times.csv

for t in {1..20}; do
    output=$(./task1 1024 "$t") || exit 1
    elapsed_ms=$(printf '%s\n' "$output" | tail -n 1)
    echo "$t,$elapsed_ms" >> task1_times.csv
done