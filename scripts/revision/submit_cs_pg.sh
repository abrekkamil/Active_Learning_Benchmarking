#!/bin/bash
# CrackSeg9k on the photo-grouped split (addendum A), Group A seed 42. --go to submit.
set -e
cd /home3/vzcl68/Code/Active_Learning_Benchmarking
GO=${1:-}; S=scripts/revision/run_arms.sbatch
MIG="-p res-gpu-small --gres=gpu:1g.10gb:1"; TUR="-p gpu-bigmem --gres=gpu:turing:1"; A100="-p gpu-bigmem --gres=gpu:ampere:1"
sub() { cmd="sbatch $1 --time=$2 -J $3 $S crackseg9k_pg 42 ${*:4}"; echo "$cmd"; [ "$GO" = --go ] && eval "$cmd" || true; }
for arms in "dyn_rl sched" fixed_rl entropy random rand_filt; do
  n=rvA_cspg_${arms%% *}
  if [ "$arms" = "dyn_rl sched" ]; then tm=7:00:00; tt=5:00:00; else tm=4:00:00; tt=3:00:00; fi
  sub "$MIG" $tm $n $arms
  sub "$TUR" $tt $n $arms
done
sub "$A100" 3:00:00 rvA_cspg_full full
sub "$TUR"  4:30:00 rvA_cspg_full full
