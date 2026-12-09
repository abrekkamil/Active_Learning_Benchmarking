#!/bin/bash
# OmniCrack30k 256 px cache (CPU only, resumable). 15 min.
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=16G
#SBATCH -p cpu
#SBATCH --time=00:15:00
#SBATCH --job-name=rv_occache
#SBATCH --output=/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_smoke/slurm_%x_%j.out
set -eo pipefail
source /home3/vzcl68/Code/MedCAL-Bench/MedCAL/bin/activate
python -I /home3/vzcl68/Code/Active_Learning_Benchmarking/scripts/revision/make_oc_cache.py \
  /home3/vzcl68/Code/Federated_Learning/manifests/omnicrack30k_9kformat.csv \
  /home3/vzcl68/Datasets/OmniCrack30k_cache256 16
du -sh /home3/vzcl68/Datasets/OmniCrack30k_cache256
