#!/bin/bash
# Group C stage 2 on Hamilton8 CPU (shared): train pi_B and pi_S in the simulator for one dataset, then the
# descriptive simulator evaluation. Pre-registration revision/2026-12-11_preregistration_groupC.md + addendum A.
# Usage (on Hamilton8, in /nobackup/vzcl68/alb/Active_Learning_Benchmarking):
#   sbatch -J rvC_train_<ds> --time=<hh:mm:ss> scripts/revision/run_groupc_train_ham.sbatch <dataset> <warmup> <steps>
#SBATCH -p shared
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=32G
#SBATCH -o /nobackup/vzcl68/alb/Active_Learning_Benchmarking/results/revision_C/slurm/%x_%j.out
set -eo pipefail
module load python/3.10.8 2>/dev/null || true
source /nobackup/vzcl68/envs/alb/bin/activate
cd /nobackup/vzcl68/alb/Active_Learning_Benchmarking
# Hamilton8 sets OMP_PROC_BIND=spread / OMP_PLACES=cores: with forked workers this pinned all of them to core 0
# (11 Dec, jobs 19712560-62). Unset, and the script restores each worker's CPU mask.
unset OMP_PROC_BIND OMP_PLACES
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
DS=$1; W=$2; S=$3
echo "cpus $(nproc) | node $HOSTNAME | $(date) | job $SLURM_JOB_ID | commit $(cat COMMIT_ON_HAMILTON 2>/dev/null)"
python -u scripts/revision/groupc_train.py --cache /nobackup/vzcl68/alb/Datasets/groupc_cache64_20261211/${DS}_64.npz \
  --dataset $DS --out results/revision_C/S2/${DS} --workers $((SLURM_CPUS_PER_TASK / 2)) --threads 2 --warmup $W --steps $S
echo "end $(date)"
