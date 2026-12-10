#!/bin/bash
# B5 (addendum C): build the redundancy pools, check them, compute the label-free index. CPU only.
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -p cpu
#SBATCH --time=03:00:00
#SBATCH --job-name=rv_b5data
#SBATCH --output=/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_B5/slurm_%x_%j.out
set -eo pipefail
source /home3/vzcl68/Code/MedCAL-Bench/MedCAL/bin/activate
cd /home3/vzcl68/Code/Active_Learning_Benchmarking
echo "node $HOSTNAME | $(date) | code $(git rev-parse --short HEAD)"
python -I -u scripts/revision/make_cs_redundancy.py
python -I -u -W ignore scripts/revision/tests/test_redundancy.py --built /home3/vzcl68/Datasets
python -I -u -W ignore scripts/revision/redundancy_index.py --out results/revision_B5/index --workers 16
echo "end $(date)"
