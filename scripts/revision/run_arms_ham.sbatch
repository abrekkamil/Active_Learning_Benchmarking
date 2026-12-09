#!/bin/bash
# Hamilton8 twin of run_arms.sbatch (CACAIE revision). Same arms, same configs: the committed
# NCC configs are copied with NCC paths mapped to Hamilton8 paths. Results stay on Hamilton8
# until fetched to NCC (add-only) with scripts/revision/fetch_ham.sh.
# Usage: sbatch [--time=..] run_arms_ham.sbatch <cfgdir: revision|revision_smoke> <dataset> <seed> <arm> [...]
#   (no -c/--mem on Hamilton8's cuda partition)
#SBATCH -p cuda
#SBATCH --gres=gpu:h200_nvl:1
#SBATCH --job-name=rvH_arms
#SBATCH --output=/nobackup/vzcl68/alb/Active_Learning_Benchmarking/results/slurm_ham/%x_%j.out
set -eo pipefail
module load python/3.10.8
source /nobackup/vzcl68/envs/alb/bin/activate
B=/nobackup/vzcl68/alb; R=$B/Active_Learning_Benchmarking
cd $R
export WANDB_MODE=disabled PYTHONPATH="$R" ALB_DATASETS=$B/Datasets ALB_MANIFESTS=$B/manifests
CFG=$1; DS=$2; SEED=$3; shift 3
if [ "$CFG" = revision_smoke ]; then PFX=smoke; OUT=results/revision_smoke; else PFX=rv; OUT=results/revision_2026-12; fi
LOCKS=$OUT/locks; mkdir -p $LOCKS config/${CFG}_ham
map() { sed -e "s#/home3/vzcl68/Code/Active_Learning_Benchmarking#$R#g" \
            -e "s#/home3/vzcl68/Datasets#$B/Datasets#g" \
            -e "s#/home3/vzcl68/Code/Federated_Learning/manifests#$B/manifests#g" "$1" > "$2"
        if grep -q /home3/ "$2"; then echo "unmapped NCC path in $2"; grep /home3/ "$2"; exit 1; fi; }
echo "node $HOSTNAME | $(date) | job $SLURM_JOB_ID | code $(cat COMMIT_ON_HAMILTON) | $(nvidia-smi -L | head -2 | tr '\n' ' ')"
for ARM in "$@"; do
  EXP=${PFX}_${DS}_${ARM}_s${SEED}
  if [ "$ARM" = sched ] && [ "$CFG" = revision ] && ! grep -q '^done' $LOCKS/${PFX}_${DS}_dyn_rl_s${SEED}/owner 2>/dev/null; then
    echo "=== $EXP: dyn_rl not finished here; skipping"; continue; fi
  if ! mkdir $LOCKS/$EXP 2>/dev/null; then echo "=== $EXP already taken: $(cat $LOCKS/$EXP/owner)"; continue; fi
  echo "$SLURM_JOB_ID $HOSTNAME $(date +%FT%T)" > $LOCKS/$EXP/owner
  if [ "$ARM" = sched ] && [ "$CFG" = revision ] && [ ! -f config/revision/$EXP.yaml ]; then
    python -u scripts/revision/make_sched_config.py --dataset $DS --seed $SEED
  fi
  map config/$CFG/$EXP.yaml config/${CFG}_ham/$EXP.yaml
  echo "=== $EXP start $(date +%T)"
  python -u scripts/run_one_leakage.py --config config/${CFG}_ham/$EXP.yaml 2>&1 \
    | tr '\r' '\n' | grep --line-buffered -v -E '^\s*(cycle [0-9]+|Validation|Epoch [0-9]+/)' \
    || { echo "=== $EXP FAILED $(date +%T)"; echo failed >> $LOCKS/$EXP/owner; exit 1; }
  echo "=== $EXP done $(date +%T)"; echo done >> $LOCKS/$EXP/owner
done
[ "$CFG" = revision_smoke ] && python -u scripts/revision/check_runs.py results/revision_smoke --prefix smoke_ || true
echo "end $(date)"
