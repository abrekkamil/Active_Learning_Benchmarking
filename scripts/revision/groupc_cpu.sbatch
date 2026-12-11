#!/bin/bash
# Group C, CPU only (NCC): tests or a small command. Usage: sbatch scripts/revision/groupc_cpu.sbatch <command...>
#SBATCH -p cpu
#SBATCH --qos=debug
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH -J rvC_cpu
#SBATCH -o /home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_C/slurm/%x_%j.out
source /etc/profile || true
source /home3/vzcl68/Code/MedCAL-Bench/MedCAL/bin/activate
cd /home3/vzcl68/Code/Active_Learning_Benchmarking
export WANDB_MODE=disabled PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=
echo "node $HOSTNAME | $(date) | commit $(git rev-parse --short HEAD) + working tree"
"$@"
