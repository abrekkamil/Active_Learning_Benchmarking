#!/bin/bash
# Noise check: one config, NCC MIG slice, 15 min.
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -p res-gpu-small
#SBATCH --gres=gpu:1g.10gb:1
#SBATCH --time=00:15:00
#SBATCH --output=/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_noise/slurm_%x_%j.out
set -eo pipefail
source /home3/vzcl68/Code/MedCAL-Bench/MedCAL/bin/activate
cd /home3/vzcl68/Code/Active_Learning_Benchmarking
export WANDB_MODE=disabled PYTHONPATH="$PWD"
echo "node $HOSTNAME | $(date) | $(git rev-parse --short HEAD) | $(nvidia-smi -L | head -2 | tr '\n' ' ')"
python -u scripts/run_one_leakage.py --config $1 2>&1 | tr '\r' '\n' | grep --line-buffered -E 'TEST CURVE|FINAL TEST|Error|Traceback|completed'
