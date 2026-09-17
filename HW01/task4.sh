#!/usr/bin/env zsh
#SBATCH -c 2
#SBATCH -J FirstSlurm
#SBATCH -o FirstSlurm.out
#SBATCH -e FirstSlurm.err

# Print the hostname of the compute node 
hostname