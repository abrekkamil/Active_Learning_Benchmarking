#!/bin/bash
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=24G
#SBATCH -p cpu
#SBATCH --time=00:30:00
#SBATCH --job-name=rv_neardup
#SBATCH --output=/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_audit/slurm_%x_%j.out
set -eo pipefail
source /home3/vzcl68/Code/MedCAL-Bench/MedCAL/bin/activate
cd /home3/vzcl68/Code/Active_Learning_Benchmarking
python -u scripts/revision/neardup_crackseg9k.py --out results/revision_audit/crackseg9k_neardup_20261209 --workers 16
