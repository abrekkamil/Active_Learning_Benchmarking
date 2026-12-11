#!/bin/bash
# CACAIE revision, Group C stage 1 (schedule room). Runs the given schedule arms of one dataset x seed in turn,
# on one GPU, so every stage-1 contrast of a seed is within one GPU.
# Usage: sbatch -p gpu-bigmem --gres=gpu:1 --time=.. -J .. run_C_ncc.sbatch <dataset> <seed> <kind> [<kind> ...]
#   kind = even | front | back  (config/revision_C/S1/rvC_<dataset>_<kind>_s<seed>.yaml)
# A run whose result json already exists is skipped (never rerun over a result).
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --output=/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_C/slurm/%x_%j.out
set -eo pipefail
source /etc/profile || true
source /home3/vzcl68/Code/MedCAL-Bench/MedCAL/bin/activate
cd /home3/vzcl68/Code/Active_Learning_Benchmarking
export WANDB_MODE=disabled PYTHONPATH="$PWD"
DS=$1; SEED=$2; shift 2
echo "node $HOSTNAME | $(date) | job $SLURM_JOB_ID | commit $(git rev-parse --short HEAD) | $(nvidia-smi -L | head -2 | tr "\n" " ")"
for KIND in "$@"; do
  EXP=rvC_${DS}_${KIND}_s${SEED}
  if ls results/revision_C/S1/$DS/*/${EXP}_*.json >/dev/null 2>&1; then echo "=== $EXP has a result; skipping"; continue; fi
  echo "=== $EXP start $(date +%T)"
  python -u scripts/run_one_leakage.py --config config/revision_C/S1/$EXP.yaml 2>&1 \
    | tr '\r' '\n' | grep --line-buffered -v -E '^\s*(cycle [0-9]+|Validation|Epoch [0-9]+/)' \
    || { echo "=== $EXP FAILED $(date +%T)"; exit 1; }
  echo "=== $EXP done $(date +%T)"
done
echo "end $(date)"
