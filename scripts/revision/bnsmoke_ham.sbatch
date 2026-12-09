#!/bin/bash
# Addendum B smoke (revision/2026-12-09_addendum_B_bn_recompute.md): one config per job, 1 H200, 15 min.
#SBATCH -p cuda
#SBATCH --gres=gpu:h200_nvl:1
#SBATCH --time=00:15:00
#SBATCH --output=/nobackup/vzcl68/alb/Active_Learning_Benchmarking/results/slurm_ham/%x_%j.out
set -eo pipefail
module load python/3.10.8; source /nobackup/vzcl68/envs/alb/bin/activate
B=/nobackup/vzcl68/alb; R=$B/Active_Learning_Benchmarking; cd $R
export WANDB_MODE=disabled PYTHONPATH="$R" ALB_DATASETS=$B/Datasets ALB_MANIFESTS=$B/manifests
echo "node $HOSTNAME | $(date) | job $SLURM_JOB_ID | code $(cat COMMIT_ON_HAMILTON) | $(nvidia-smi -L | head -1)"
mkdir -p config/revision_bnsmoke_ham results/revision_bnsmoke
c=$1; o=config/revision_bnsmoke_ham/$(basename $c)
sed -e "s#/home3/vzcl68/Code/Active_Learning_Benchmarking#$R#g" -e "s#/home3/vzcl68/Datasets#$B/Datasets#g" \
    -e "s#/home3/vzcl68/Code/Federated_Learning/manifests#$B/manifests#g" $c > $o
grep -q /home3/ $o && { echo "unmapped path in $o"; exit 1; }
python -u scripts/run_one_leakage.py --config $o 2>&1 \
  | tr '\r' '\n' | grep --line-buffered -v -E '^\s*(cycle [0-9]+|Validation|Epoch [0-9]+/)'
echo "done $(date)"
