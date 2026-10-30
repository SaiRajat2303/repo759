#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -t 0-00:30:00
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -J task3
#SBATCH -o task3.out
#SBATCH -e task3.err

g++ task3.cpp -Wall -O3 -std=c++17 -o task3 -fopenmp || exit 1

# Arguments: number of particles, simulation end time, threads
./task3 100 100 8 || exit 1