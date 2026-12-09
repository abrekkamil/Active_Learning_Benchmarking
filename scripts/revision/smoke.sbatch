#!/bin/bash
# SMOKE ONLY (CACAIE revision, Dec 2026): every arm on DeepCrack, 2 cycles x 5 steps. 1 GPU, 15 min.
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --qos=debug
#SBATCH --time=00:15:00
#SBATCH --job-name=rv_smoke
#SBATCH --output=/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_smoke/slurm_%x_%j.out
set -eo pipefail
source /etc/profile || true
source /home3/vzcl68/Code/MedCAL-Bench/MedCAL/bin/activate
cd /home3/vzcl68/Code/Active_Learning_Benchmarking
export WANDB_MODE=disabled PYTHONPATH="$PWD"
echo "node $HOSTNAME | $(date) | commit $(git rev-parse --short HEAD) + working tree"
nvidia-smi --query-gpu=name --format=csv,noheader || true
for arm in dyn_rl fixed_rl entropy random rand_filt sched full; do
  echo "=== $arm $(date +%T)"
  python -u scripts/run_one_leakage.py --config config/revision_smoke/smoke_deepcrack_${arm}_s42.yaml 2>&1 | tr '\r' '\n' | grep -v -E '^\s*(cycle|Validation|Epoch)' || { echo "ARM FAILED: $arm"; exit 1; }
done
python -u scripts/revision/check_runs.py results/revision_smoke --prefix smoke_
echo "end $(date)"
