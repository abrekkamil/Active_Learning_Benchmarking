#!/bin/bash
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH -J rvC3_smoke
#SBATCH --output=/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_C/S3_smoke/%x_%j.out
source /etc/profile || true
source /home3/vzcl68/Code/MedCAL-Bench/MedCAL/bin/activate
cd /home3/vzcl68/Code/Active_Learning_Benchmarking
export WANDB_MODE=disabled PYTHONPATH="$PWD"
echo "node $HOSTNAME | $(date) | commit $(git rev-parse --short HEAD) | $(nvidia-smi -L | head -1)"
for A in BS BgF; do
  echo "=== $A $(date +%T)"
  python -u scripts/run_one_leakage.py --config results/revision_C/S3_smoke/cfg/rvC3smoke_deepcrack_${A}_s42.yaml 2>&1 | tr '\r' '\n' | grep -v -E '^\s*(cycle [0-9]+|Validation|Epoch [0-9]+/)' | grep -E "Group C|FINAL|Error|Traceback|rror|budget|STOP" 
done
echo "end $(date)"
