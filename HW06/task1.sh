#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -t 0-00:10:00
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH -J task1
#SBATCH -o task1.out
#SBATCH -e task1.err

module purge
module load nvidia/cuda || exit 1

nvidia-smi
nvcc --version

nvcc task1.cu matmul.cu \
    -Xcompiler -O3 \
    -Xcompiler -Wall \
    -Xptxas -O3 \
    -std=c++17 \
    -o task1 || exit 1

./task1 1024 32