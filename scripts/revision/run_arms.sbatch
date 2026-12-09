#!/bin/bash
# CACAIE revision, Group A. Runs the given arms of one dataset and seed, in order.
# Usage: sbatch [-p ... --gres=gpu:<type>:1 --time=...] run_arms.sbatch <dataset> <seed> <arm> [<arm> ...]
#   arm "sched" first writes its config from the finished dyn_rl of the same dataset/seed.
# The same job may be submitted to two GPU types: a lock lets only the first to start run
# each arm; the later copy finds the lock and exits.
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --job-name=rv_arms
#SBATCH --output=/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_2026-12/slurm/%x_%j.out
set -eo pipefail
source /etc/profile || true
source /home3/vzcl68/Code/MedCAL-Bench/MedCAL/bin/activate
cd /home3/vzcl68/Code/Active_Learning_Benchmarking
export WANDB_MODE=disabled PYTHONPATH="$PWD"
DS=$1; SEED=$2; shift 2
LOCKS=results/revision_2026-12/locks; mkdir -p $LOCKS
echo "node $HOSTNAME | $(date) | job $SLURM_JOB_ID | commit $(git rev-parse --short HEAD) | $(nvidia-smi -L | head -2 | tr "\n" " ")"
for ARM in "$@"; do
  EXP=rv_${DS}_${ARM}_s${SEED}
  DYN=$LOCKS/rv_${DS}_dyn_rl_s${SEED}
  if [ "$ARM" = sched ] && ! grep -q '^done' $DYN/owner 2>/dev/null; then
    echo "=== $EXP: dyn_rl not finished here; the copy running dyn_rl does sched next. skipping"; continue
  fi
  if ! mkdir $LOCKS/$EXP 2>/dev/null; then
    echo "=== $EXP already taken by $(cat $LOCKS/$EXP/owner 2>/dev/null); skipping"; continue
  fi
  echo "$SLURM_JOB_ID $HOSTNAME $(date +%FT%T)" > $LOCKS/$EXP/owner
  if [ "$ARM" = sched ] && [ ! -f config/revision/$EXP.yaml ]; then
    python -u scripts/revision/make_sched_config.py --dataset $DS --seed $SEED
  fi
  echo "=== $EXP start $(date +%T)"
  python -u scripts/run_one_leakage.py --config config/revision/$EXP.yaml 2>&1 \
    | tr '\r' '\n' | grep --line-buffered -v -E '^\s*(cycle [0-9]+|Validation|Epoch [0-9]+/)' \
    || { echo "=== $EXP FAILED $(date +%T)"; echo failed >> $LOCKS/$EXP/owner; exit 1; }
  echo "=== $EXP done $(date +%T)"
  echo done >> $LOCKS/$EXP/owner
done
echo "end $(date)"
