#!/bin/bash
# B6 (addendum D) on NCC CPU: model-free mask statistics for the 3 datasets, W3 and the inference script's test on
# the three BN-fix smoke checkpoints (test output only, in results/revision_B6/_test_smoke_infer).
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -p cpu
#SBATCH --time=03:00:00
#SBATCH --job-name=rv_b6cpu
#SBATCH --output=/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_B6/slurm_%x_%j.out
set -eo pipefail
source /home3/vzcl68/Code/MedCAL-Bench/MedCAL/bin/activate
R=/home3/vzcl68/Code/Active_Learning_Benchmarking; cd $R
echo "node $HOSTNAME | $(date) | code $(git rev-parse --short HEAD)"
python -I -W ignore scripts/revision/tests/test_b6.py
SM=$(ls results/revision_bnsmoke_ham/12_09/*.json)
python -I -u -W ignore scripts/revision/b6_masks.py --out results/revision_B6/masks --workers 12
python -I -u -W ignore scripts/revision/b6_masks.py --out results/revision_B6/masks --datasets deepcrack --w3 $SM
python -I -u -W ignore scripts/revision/b6_infer.py $SM --masks results/revision_B6/masks \
  --out results/revision_B6/_test_smoke_infer \
  --map /nobackup/vzcl68/alb/Active_Learning_Benchmarking/results/revision_bnsmoke/checkpoints=$R/results/revision_B6/_test_smoke_ckpts \
        /nobackup/vzcl68/alb/Datasets=/home3/vzcl68/Datasets 2>&1 | grep -v -E "^\[DeepCrack|initialized" || true
echo "end $(date)"
