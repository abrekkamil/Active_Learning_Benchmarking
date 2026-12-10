#!/bin/bash
# B6 part 4 (addendum D) on Hamilton8: inference of every B1 + B3 run's final checkpoint (last.pth) on its test set;
# per-image counts (W1 against the logs), thin/medium/wide skeleton recall, clDice, components (b6_infer.py).
# Submit only after every B1 + B3 job has finished (addendum D, section 7). Needs results/revision_B6/masks synced
# from NCC (model-free width edges). Output results/revision_B6/infer/<experiment>.json; finished runs are skipped,
# so a resubmission continues. Fetch with scripts/revision/fetch_ham_B.sh.
# Usage: sbatch --time=02:00:00 scripts/revision/run_B6_ham.sbatch     (1 GPU; no -c/--mem on cuda)
#SBATCH -p cuda
#SBATCH --gres=gpu:h200_nvl:1
#SBATCH --job-name=B6_infer
#SBATCH --output=/nobackup/vzcl68/alb/Active_Learning_Benchmarking/results/slurm_ham/%x_%j.out
set -eo pipefail
module load python/3.10.8
source /nobackup/vzcl68/envs/alb/bin/activate
B=/nobackup/vzcl68/alb; R=$B/Active_Learning_Benchmarking
cd $R
export PYTHONPATH="$R" ALB_DATASETS=$B/Datasets ALB_MANIFESTS=$B/manifests
echo "node $HOSTNAME | $(date) | job ${SLURM_JOB_ID:-} | code $(cat COMMIT_ON_HAMILTON) | $(nvidia-smi -L 2>/dev/null | head -1)"
RUNS=$(find results/revision_B/B1 results/revision_B/B3 -name 'rvB_*.json' | sort)
echo "$(echo "$RUNS" | wc -l) runs"
python -u -W ignore scripts/revision/b6_infer.py $RUNS --masks results/revision_B6/masks --out results/revision_B6/infer \
  2>&1 | grep -v -E '^\[(DeepCrack|CrackSeg9K|OmniCrack30k)\]|initialized'
echo "end $(date)"
