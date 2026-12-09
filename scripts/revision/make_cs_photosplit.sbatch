#!/bin/bash
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=24G
#SBATCH -p cpu
#SBATCH --time=00:30:00
#SBATCH --job-name=rv_cspg
#SBATCH --output=/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_audit/slurm_%x_%j.out
set -eo pipefail
source /home3/vzcl68/Code/MedCAL-Bench/MedCAL/bin/activate
cd /home3/vzcl68/Code/Active_Learning_Benchmarking
python -u scripts/revision/make_cs_photosplit.py
