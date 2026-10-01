#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -t 0-00:30:00
#SBATCH -J Task1
#SBATCH -o task1-%j.out -e task1-%j.err

#SBATCH -c 1
#SBATCH --mem=16G #memory allocation to hold massive arrays

# 1. Compile the code
g++ scan.cpp task1.cpp -Wall -O3 -std=c++17 -o task1

# 2. Capture runtime results in a CSV
RUNTIME_RESULTS="runtime_results.csv"
echo "n,time" > $RUNTIME_RESULTS #first line of the file - acts as the column header for the CSV

# 3. Run the scaling sweep
for i in {10..30}; do
  n=$((2 ** i))
  echo "Running with n = 2^$i = $n"
  
  # Execute task1 and capture ONLY the last line of output - contains runtime
  EXEC_TIME=$(./task1 $n | tail -n 1)
  
  # Save the data point
  echo "$n,$EXEC_TIME" >> $RUNTIME_RESULTS
done    

# Generate plot for scaling analysis
python plot_task1.py $RUNTIME_RESULTS