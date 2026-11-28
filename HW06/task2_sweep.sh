#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -t 0-00:30:00
#SBATCH -N 1 -c 20
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH -J task2_sweep
#SBATCH -o task2_sweep.out -e task2_sweep.err

module load stack/2024-06 || exit 1
module load cuda/11.8.0 || exit 1

nvcc task2.cu stencil.cu -O3 -std=c++17 -o task2 || exit 1

R=128

for threads_per_block in 512 1024; do
    csv_file="task2_${threads_per_block}_times.csv"
    echo "n,time_ms" > "$csv_file"

    for exponent in {10..29}; do
        n=$((1 << exponent))
        output=$(./task2 "$n" "$R" "$threads_per_block") || exit 1
        elapsed_ms=$(printf '%s\n' "$output" | tail -n 1)
        echo "$n,$elapsed_ms" >> "$csv_file"
    done
done

python3 plot_task2.py || exit 1