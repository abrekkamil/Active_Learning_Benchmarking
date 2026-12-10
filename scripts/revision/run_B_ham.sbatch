#!/bin/bash
# Group B on Hamilton8 (revision/2026-12-09_preregistration_groupB*.md). One job = one dataset and seed,
# so every arm of that dataset x seed runs on one cluster (check V8). Arms run in the order given.
# Each item is <stage>:<arm>, mapped to config/revision_B/<stage>/<prefix>_<dataset>_<arm>_s<seed>.yaml:
#   B1:dyn_rl B1:sched B1:fixed_rl B1:entropy B1:random B1:rand_filt B1:full   (prefix rvB)
#   B3:coreset                                                                 (prefix rvB)
#   B2:R25_fixed_rl ... B2:R200_dyn_rl                                         (prefix rvB2)
#   B4:oe2_fixed_rl ... B4:oe15_dyn_rl                                         (prefix rvB4)
#   B5:m8_random ... B5:m1_full (addendum C; dataset crackseg9k_pg)            (prefix rvB5)
#   B5smoke:m8_random B5smoke:m8_coreset                                       (prefix rvB5smoke)
# B1:sched first writes its config from this seed's finished B1 dyn_rl (make_sched_config.py --group B).
# A lock per run (results/revision_B/locks/<name>) stops a second copy from running it.
#   A job killed by its time limit leaves a lock whose owner file has no 'done'/'failed' line: check its log,
#   move the half-written result aside (never delete), then remove that lock before resubmitting the run.
# DRY=1: map configs and print what would run, no training (safe on a login node).
# Usage: sbatch --time=HH:MM:SS -J B_<ds>_s<seed> run_B_ham.sbatch <dataset> <seed> <stage:arm> [...]
#   (no -c/--mem on Hamilton8's cuda partition; 1 GPU)
#SBATCH -p cuda
#SBATCH --gres=gpu:h200_nvl:1
#SBATCH --job-name=rvB
#SBATCH --output=/nobackup/vzcl68/alb/Active_Learning_Benchmarking/results/slurm_ham/%x_%j.out
set -eo pipefail
module load python/3.10.8
source /nobackup/vzcl68/envs/alb/bin/activate
B=/nobackup/vzcl68/alb; R=$B/Active_Learning_Benchmarking
cd $R
export WANDB_MODE=disabled PYTHONPATH="$R" ALB_DATASETS=$B/Datasets ALB_MANIFESTS=$B/manifests
DS=$1; SEED=$2; shift 2
OUT=results/revision_B; LOCKS=$OUT/locks; mkdir -p $LOCKS
map() { sed -e "s#/home3/vzcl68/Code/Active_Learning_Benchmarking#$R#g" \
            -e "s#/home3/vzcl68/Datasets#$B/Datasets#g" \
            -e "s#/home3/vzcl68/Code/Federated_Learning/manifests#$B/manifests#g" "$1" > "$2"
        if grep -q /home3/ "$2"; then echo "unmapped NCC path in $2"; grep /home3/ "$2"; exit 1; fi; }
echo "node $HOSTNAME | $(date) | job ${SLURM_JOB_ID:-dry} | code $(cat COMMIT_ON_HAMILTON) | $(nvidia-smi -L 2>/dev/null | head -1)"
for ITEM in "$@"; do
  ST=${ITEM%%:*}; ARM=${ITEM#*:}
  case $ST in B1|B3) PFX=rvB ;; B2) PFX=rvB2 ;; B4) PFX=rvB4 ;; B5) PFX=rvB5 ;; B5smoke) PFX=rvB5smoke ;; *) echo "bad stage in $ITEM"; exit 1 ;; esac
  EXP=${PFX}_${DS}_${ARM}_s${SEED}
  SRC=config/revision_B/$ST/$EXP.yaml; DST=config/revision_B_ham/$ST/$EXP.yaml
  mkdir -p config/revision_B_ham/$ST
  if [ "$ST:$ARM" = B1:sched ]; then
    if ! grep -q '^done' $LOCKS/rvB_${DS}_dyn_rl_s${SEED}/owner 2>/dev/null; then
      echo "=== $EXP: B1 dyn_rl of this seed not finished here; skipping"; continue; fi
    if [ ! -f $DST ]; then
      [ -n "$DRY" ] && { echo "=== $EXP: would write sched config"; continue; }
      python -u scripts/revision/make_sched_config.py --dataset $DS --seed $SEED --group B
      mv config/revision_B/B1/$EXP.yaml $DST   # written with Hamilton8 paths; keep it beside the mapped ones
    fi
  else
    [ -f $SRC ] || { echo "=== $EXP: no config $SRC"; exit 1; }
    map $SRC $DST
  fi
  if [ -n "$DRY" ]; then
    echo "=== $EXP: would run $DST ($(grep -E '^(query_strategy|val_count|val_reserve|oracle_epochs|bn_recompute|save_cycle_ckpts|data_dir):' $DST | tr '\n' ' '))"
    continue
  fi
  if ! mkdir $LOCKS/$EXP 2>/dev/null; then echo "=== $EXP already taken: $(cat $LOCKS/$EXP/owner)"; continue; fi
  echo "$SLURM_JOB_ID $HOSTNAME $(date +%FT%T)" > $LOCKS/$EXP/owner
  echo "=== $EXP start $(date +%T)"
  python -u scripts/run_one_leakage.py --config $DST 2>&1 \
    | tr '\r' '\n' | grep --line-buffered -v -E '^\s*(cycle [0-9]+|Validation|Epoch [0-9]+/)' \
    || { echo "=== $EXP FAILED $(date +%T)"; echo failed >> $LOCKS/$EXP/owner; exit 1; }
  echo "=== $EXP done $(date +%T)"; echo done >> $LOCKS/$EXP/owner
done
echo "end $(date)"
