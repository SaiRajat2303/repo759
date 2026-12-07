#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -t 0-00:30:00
#SBATCH -N 1 -c 20
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH -J task1c
#SBATCH -o task1c.out
#SBATCH -e task1c.err

module load nvidia/cuda || exit 1

nvcc task1.cu matmul.cu \
    -Xcompiler -O3 -Xcompiler -Wall \
    -Xptxas -O3 -std=c++17 -o task1 || exit 1

n=16384
csv_file=task1c_times.csv
echo "block_dim,int_time_ms,float_time_ms,double_time_ms" > "$csv_file"

for bd in 4 8 16 32; do
    echo "Running n=$n with block_dim=$bd"

    output=$(./task1 "$n" "$bd") || exit 1

    int_ms=$(printf '%s\n' "$output" | sed -n '3p')
    float_ms=$(printf '%s\n' "$output" | sed -n '6p')
    double_ms=$(printf '%s\n' "$output" | sed -n '9p')

    if [[ -z "$int_ms" || -z "$float_ms" || -z "$double_ms" ]]; then
        print -u2 "Could not read all three timings for block_dim=$bd"
        exit 1
    fi

    echo "$bd,$int_ms,$float_ms,$double_ms" >> "$csv_file"
done

python3 plot_task1c.py "$csv_file" || exit 1

echo "Saved runtimes to $csv_file"
echo "Saved plot to task1c.pdf"
