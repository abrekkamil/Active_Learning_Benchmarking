#!/bin/bash
# Drops diagnosis on Hamilton8 (revision/2026-12-09_drops_diagnosis.md): one config per job.
#SBATCH -p cuda
#SBATCH --gres=gpu:h200_nvl:1
#SBATCH --time=00:15:00
#SBATCH --output=/nobackup/vzcl68/alb/Active_Learning_Benchmarking/results/slurm_ham/%x_%j.out
set -eo pipefail
module load python/3.10.8; source /nobackup/vzcl68/envs/alb/bin/activate
B=/nobackup/vzcl68/alb; R=$B/Active_Learning_Benchmarking; cd $R
export WANDB_MODE=disabled PYTHONPATH="$R"
echo "node $HOSTNAME | $(date) | code $(cat COMMIT_ON_HAMILTON) | $(nvidia-smi -L | head -1)"
mkdir -p config/revision_diag_ham results/revision_diag
c=$1; o=config/revision_diag_ham/$(basename $c)
sed -e "s#/home3/vzcl68/Code/Active_Learning_Benchmarking#$R#g" -e "s#/home3/vzcl68/Datasets#$B/Datasets#g" $c > $o
grep -q /home3/ $o && { echo "unmapped path in $o"; exit 1; }
python -u scripts/revision/diag_drops.py --config $o --out results/revision_diag/$(basename $c .yaml).json 2>&1 \
  | tr '\r' '\n' | grep --line-buffered -E 'DIAG|TEST CURVE|FINAL TEST|Error|Traceback|completed'
echo "done $(date)"
