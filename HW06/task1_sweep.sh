#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -t 0-01:00:00
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH -J task1_sweep
#SBATCH -o task1.out
#SBATCH -e task1.err

module purge
module load nvidia/cuda || exit 1

nvcc task1.cu matmul.cu \
    -Xcompiler -O3 \
    -Xcompiler -Wall \
    -Xptxas -O3 \
    -std=c++17 \
    -o task1 || exit 1

echo "n,threads_per_block,time_ms" > task1_times.csv

for exponent in {5..14}; do
    n=$((1 << exponent))

    for tpb in 1024 32; do
        output=$(./task1 "$n" "$tpb") || exit 1
        elapsed_ms=$(printf '%s\n' "$output" | tail -n 1)
        echo "$n,$tpb,$elapsed_ms" >> task1_times.csv
    done
done

python3 plot_task1.py task1_times.csv