#!/bin/bash
# B6 part 4 (addendum D) on Hamilton8 CPU (dated change 13 Dec: the GPU node gn1 is drained). Same inference as
# run_B6_ham.sbatch (b6_infer.py falls back to the CPU; W1 was tested on CPU on 10 Dec). Array job: task i of N takes
# every N-th run of the sorted list, so tasks write different files. Finished runs are skipped, so a resubmission
# continues. Output results/revision_B6/infer/<experiment>.json; fetch with scripts/revision/fetch_ham_B.sh.
# ONLY=<regex> limits the runs (test). Usage:
#   sbatch -p shared --array=0-5 --time=06:00:00 scripts/revision/run_B6_ham_cpu.sbatch
#   sbatch -p test --time=00:15:00 --export=ALL,ONLY=rvB_deepcrack_random_s42 scripts/revision/run_B6_ham_cpu.sbatch
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --job-name=B6_cpu
#SBATCH --output=/nobackup/vzcl68/alb/Active_Learning_Benchmarking/results/slurm_ham/%x_%A_%a.out
set -eo pipefail
module load python/3.10.8
source /nobackup/vzcl68/envs/alb/bin/activate
B=/nobackup/vzcl68/alb; R=$B/Active_Learning_Benchmarking
cd $R
# Hamilton8 sets OMP_PROC_BIND/OMP_PLACES; with forked DataLoader workers this pinned everything to one core (11 Dec).
unset OMP_PROC_BIND OMP_PLACES
export PYTHONPATH="$R" ALB_DATASETS=$B/Datasets ALB_MANIFESTS=$B/manifests OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
N=${SLURM_ARRAY_TASK_COUNT:-1}; I=${SLURM_ARRAY_TASK_ID:-0}
echo "node $HOSTNAME | $(date) | job ${SLURM_JOB_ID:-} task $I/$N | cpus $(nproc) | code $(cat COMMIT_ON_HAMILTON)"
RUNS=$(find results/revision_B/B1 results/revision_B/B3 -name 'rvB_*.json' | sort | grep -E "${ONLY:-.}" | awk -v n=$N -v i=$I 'NR%n==i')
echo "$(echo "$RUNS" | grep -c .) runs in this task"
python -u -W ignore scripts/revision/b6_infer.py $RUNS --masks results/revision_B6/masks --out results/revision_B6/infer \
  2>&1 | grep -v -E '^\[(DeepCrack|CrackSeg9K|OmniCrack30k)\]|initialized'
echo "end $(date)"
