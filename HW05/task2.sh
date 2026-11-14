#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -t 0-00:10:00
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH -J task2
#SBATCH -o task2.out
#SBATCH -e task2.err

module load nvidia/cuda || exit 1

nvcc task2.cu -Xcompiler -O3 -Xcompiler -Wall \
    -Xptxas -O3 -std=c++17 -o task2 || exit 1

srun ./task2