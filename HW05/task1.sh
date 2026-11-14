#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -t 0-00:30:00
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1
#SBATCH -J task1
#SBATCH -o task1.out
#SBATCH -e task1.err

module load nvidia/cuda || exit 1

nvcc task1.cu -Xcompiler -O3 -Xcompiler -Wall \
    -Xptxas -O3 -std=c++17 -o task1 || exit 1

./task1 || exit 1