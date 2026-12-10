#!/bin/bash
# B6 (addendum D) on Hamilton8 CPU: model-free mask statistics in Hamilton8's own file order (the B1/B3 runs ran
# here; DeepCrack test and CrackSeg9k folders are listed in directory order), W3 on the BN-fix smoke logs, and the
# inference script's test on the three smoke checkpoints (test output only: results/revision_B6/_test_smoke_infer).
#SBATCH -p shared
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=B6_masks
#SBATCH --output=/nobackup/vzcl68/alb/Active_Learning_Benchmarking/results/slurm_ham/%x_%j.out
set -eo pipefail
module load python/3.10.8
source /nobackup/vzcl68/envs/alb/bin/activate
B=/nobackup/vzcl68/alb; R=$B/Active_Learning_Benchmarking
cd $R
export PYTHONPATH="$R" ALB_DATASETS=$B/Datasets ALB_MANIFESTS=$B/manifests
echo "node $HOSTNAME | $(date) | code $(cat COMMIT_ON_HAMILTON)"
python -W ignore scripts/revision/tests/test_b6.py
python -u -W ignore scripts/revision/b6_masks.py --out results/revision_B6/masks --workers 12 \
  2>&1 | grep -v -E '^\[(DeepCrack|CrackSeg9K|OmniCrack30k)\]|initialized'
SM=$(ls results/revision_bnsmoke/12_09/*.json)
python -u -W ignore scripts/revision/b6_masks.py --out results/revision_B6/masks --datasets deepcrack --w3 $SM \
  2>&1 | grep -v initialized
python -u -W ignore scripts/revision/b6_infer.py $SM --masks results/revision_B6/masks \
  --out results/revision_B6/_test_smoke_infer 2>&1 | grep -v -E '^\[DeepCrack\]|initialized'
echo "end $(date)"
