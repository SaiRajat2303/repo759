#!/usr/bin/env bash

#SBATCH -p instruction
#SBATCH -J task2-sweep
#SBATCH -o task2-sweep.out
#SBATCH -e task2-sweep.err
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH -t 0-00:30:00

module load nvidia/cuda || exit 1

nvcc task2.cu reduce.cu \
    -O3 -std=c++17 -Xcompiler -Wall \
    -o task2 || exit 1

echo "n,time_1024_ms,time_512_ms" > task2_times.csv

for exponent in {10..30}; do
    n=$((2 ** exponent))
    echo "Running n = 2^$exponent = $n"

    output_1024=$(./task2 "$n" 1024) || exit 1
    time_1024=$(printf '%s\n' "$output_1024" | tail -n 1)

    output_512=$(./task2 "$n" 512) || exit 1
    time_512=$(printf '%s\n' "$output_512" | tail -n 1)

    echo "$n,$time_1024,$time_512" >> task2_times.csv
done

python3 plot_task2.py task2_times.csv 1024 512 || exit 1
