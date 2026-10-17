#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -t 0-00:30:00
#SBATCH -N 1 -c 20
#SBATCH --ntasks=1
#SBATCH -J task2
#SBATCH -o task2.out -e task2.err

g++ task2.cpp convolution.cpp -Wall -O3 -std=c++17 -o task2 -fopenmp || exit 1

echo "threads,time_ms" > task2_times.csv

for t in {1..20}; do
    output=$(./task2 1024 "$t") || exit 1
    elapsed_ms=$(printf '%s\n' "$output" | tail -n 1)
    echo "$t,$elapsed_ms" >> task2_times.csv
done

python3 task2.py
~                                                                         
~                            