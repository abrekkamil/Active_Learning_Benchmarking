#!/bin/bash
# Fetch Hamilton8 revision results to NCC, add-only (never overwrites): results/revision_2026-12_ham/
set -e
D=/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_2026-12_ham
mkdir -p $D
rsync -a --ignore-existing --exclude 'checkpoints/' hamilton8:/nobackup/vzcl68/alb/Active_Learning_Benchmarking/results/revision_2026-12/ $D/
rsync -a --ignore-existing hamilton8:/nobackup/vzcl68/alb/Active_Learning_Benchmarking/results/slurm_ham/ $D/slurm/
echo "fetched to $D"
