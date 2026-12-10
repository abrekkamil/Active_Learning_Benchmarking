#!/bin/bash
# Fetch Group B results from Hamilton8 to NCC, add-only (never overwrites): results/revision_B_ham/
# Also the sched configs written on Hamilton8 (config/revision_B_ham/B1/*sched*) for the record.
set -e
H=hamilton8:/nobackup/vzcl68/alb/Active_Learning_Benchmarking
D=/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_B_ham
mkdir -p $D/slurm $D/configs_ham
rsync -a --ignore-existing --exclude 'checkpoints/' --exclude 'locks/' $H/results/revision_B/ $D/
rsync -a --ignore-existing $H/results/slurm_ham/ $D/slurm/
rsync -a --ignore-existing $H/config/revision_B_ham/ $D/configs_ham/
[ "$(ssh hamilton8 ls /nobackup/vzcl68/alb/Active_Learning_Benchmarking/results/revision_B6/infer 2>/dev/null | head -1)" ] && \
  { mkdir -p /home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_B6/infer; rsync -a --ignore-existing $H/results/revision_B6/infer/ /home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_B6/infer/; }
echo "fetched to $D (checkpoints stay on Hamilton8: $H/results/revision_B/*/checkpoints)"
