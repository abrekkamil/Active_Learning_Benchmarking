#!/bin/bash
# Group B on NCC (draft addendum F, 13 Dec: Hamilton8's GPU node is drained). Same as run_B_ham.sbatch, but the
# configs already carry NCC paths, so nothing is mapped. One job = one dataset and seed (or several seeds in turn),
# so every arm of a dataset x seed that is compared runs on NCC (check V8).
# Each item is <stage>:<arm>, mapped to config/revision_B/<stage>/<prefix>_<dataset>_<arm>_s<seed>.yaml:
#   B2:R25_fixed_rl ... B2:R200_dyn_rl, and for DeepCrack B2:R50_fixed_rl B2:R50_dyn_rl (addendum F)   (prefix rvB2)
#   B4:oe2_fixed_rl ... B4:oe15_dyn_rl, and B4:oe5_fixed_rl B4:oe5_dyn_rl (addendum F)                 (prefix rvB4)
#   B5:m8_random ... B5:m1_full, B5smoke:m8_random B5smoke:m8_coreset                                     (rvB5, rvB5smoke)
# A run whose result json already exists is skipped; a lock per run (results/revision_B/locks/<name>) stops a
# second copy. A job killed by its limit leaves a lock without 'done'/'failed': move the half-written result aside
# (never delete), then remove that lock before resubmitting.
# Usage: sbatch -p gpu-bigmem --gres=gpu:turing:1 --time=HH:MM:SS -J B_<ds>_s<seed> run_B_ncc.sbatch \
#          <dataset> "<seed> [<seed> ...]" <stage:arm> [...]
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --output=/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_B/slurm/%x_%j.out
set -eo pipefail
source /etc/profile || true
source /home3/vzcl68/Code/MedCAL-Bench/MedCAL/bin/activate
cd /home3/vzcl68/Code/Active_Learning_Benchmarking
export WANDB_MODE=disabled PYTHONPATH="$PWD"
DS=$1; SEEDS=$2; shift 2
OUT=results/revision_B; LOCKS=$OUT/locks; mkdir -p $LOCKS
echo "node $HOSTNAME | $(date) | job ${SLURM_JOB_ID:-dry} | commit $(git rev-parse --short HEAD) | $(nvidia-smi -L 2>/dev/null | head -1)"
for SEED in $SEEDS; do
 for ITEM in "$@"; do
  ST=${ITEM%%:*}; ARM=${ITEM#*:}
  case $ST in B2) PFX=rvB2 ;; B4) PFX=rvB4 ;; B5) PFX=rvB5 ;; B5smoke) PFX=rvB5smoke ;; *) echo "bad stage in $ITEM"; exit 1 ;; esac
  EXP=${PFX}_${DS}_${ARM}_s${SEED}; CFG=config/revision_B/$ST/$EXP.yaml
  [ -f $CFG ] || { echo "=== $EXP: no config $CFG"; exit 1; }
  if ls $OUT/$ST/$DS/*/${EXP}_*.json >/dev/null 2>&1; then echo "=== $EXP has a result; skipping"; continue; fi
  if [ -n "$DRY" ]; then echo "=== $EXP: would run $CFG"; continue; fi
  if ! mkdir $LOCKS/$EXP 2>/dev/null; then echo "=== $EXP already taken: $(cat $LOCKS/$EXP/owner)"; continue; fi
  echo "$SLURM_JOB_ID $HOSTNAME $(date +%FT%T)" > $LOCKS/$EXP/owner
  echo "=== $EXP start $(date +%T)"
  python -u scripts/run_one_leakage.py --config $CFG 2>&1 \
    | tr '\r' '\n' | grep --line-buffered -v -E '^\s*(cycle [0-9]+|Validation|Epoch [0-9]+/)' \
    || { echo "=== $EXP FAILED $(date +%T)"; echo failed >> $LOCKS/$EXP/owner; exit 1; }
  echo "=== $EXP done $(date +%T)"; echo done >> $LOCKS/$EXP/owner
 done
done
echo "end $(date)"
