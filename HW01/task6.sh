#!/usr/bin/env zsh
#SBATCH -p instruction
#SBATCH -t 0-00:30:00
#SBATCH -c 1
#SBATCH -J task6
#SBATCH -o task6.out
#SBATCH -e task6.err

# Print the hostname of the compute node 
hostname

g++ task6.cpp -Wall -O3 -std=c++17 -o task6
./task6 $1
~                                                                                                                                             
~                                                                                                                                             
~                                                                                                                                             
~                                                                                                                                             
~                                                                                                                                             
~                       