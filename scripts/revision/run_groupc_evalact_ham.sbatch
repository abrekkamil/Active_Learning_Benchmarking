#!/bin/bash
# Group C addendum B part 1 on Hamilton8 CPU (shared): greedy vs sampled frozen policies in the simulator.
# Usage (on Hamilton8, in /nobackup/vzcl68/alb/Active_Learning_Benchmarking):
#   sbatch -J rvC_act_<ds> --time=03:00:00 scripts/revision/run_groupc_evalact_ham.sbatch <dataset>
#SBATCH -p shared
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=32G
#SBATCH -o /nobackup/vzcl68/alb/Active_Learning_Benchmarking/results/revision_C/slurm/%x_%j.out
set -eo pipefail
module load python/3.10.8 2>/dev/null || true
source /nobackup/vzcl68/envs/alb/bin/activate
cd /nobackup/vzcl68/alb/Active_Learning_Benchmarking
# Hamilton8's OMP_PROC_BIND pins forked workers to one core (11 Dec); unset it (the script restores CPU masks too).
unset OMP_PROC_BIND OMP_PLACES
export PYTHONPATH="$PWD" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
DS=$1
echo "node $HOSTNAME | $(date) | job $SLURM_JOB_ID | commit $(cat COMMIT_ON_HAMILTON 2>/dev/null)"
python -u scripts/revision/groupc_eval_act.py --cache /nobackup/vzcl68/alb/Datasets/groupc_cache64_20261211/${DS}_64.npz \
  --run results/revision_C/S2/${DS} --out results/revision_C/S2_act/${DS} --workers $((SLURM_CPUS_PER_TASK / 2)) --threads 2
echo "end $(date)"
