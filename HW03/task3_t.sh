#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -t 0-00:30:00
#SBATCH -N 1 -c 20
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH -J task3_t
#SBATCH -o task3_t.out -e task3_t.err

g++ task3.cpp msort.cpp -Wall -O3 -std=c++17 -o task3 -fopenmp || exit 1

echo "threads,time_ms" > task3_t_times.csv

for t in {1..20}; do
    output=$(./task3 1000000 "$t" 256) || exit 1
    elapsed_ms=$(printf '%s\n' "$output" | tail -n 1)

    echo "$t,$elapsed_ms" >> task3_t_times.csv
done

python3 task3_t.py 
