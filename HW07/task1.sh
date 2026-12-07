#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -t 0-00:30:00
#SBATCH -N 1 -c 20
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH -J task1
#SBATCH -o task1.out
#SBATCH -e task1.err

module load nvidia/cuda || exit 1

nvcc task1.cu matmul.cu \
    -Xcompiler -O3 -Xcompiler -Wall \
    -Xptxas -O3 -std=c++17 -o task1 || exit 1

n=${1:-1024}
block_dim=${2:-16}

./task1 "$n" "$block_dim"