#!/bin/bash
# CACAIE revision, Group A (seed 42). Prints the sbatch commands; runs them only with --go.
# Each job is sent to two GPU types; the first copy to start runs it (locks in run_arms.sbatch).
# NCC limit: 4 GPUs at once, so the rest wait in the queue.
set -e
cd /home3/vzcl68/Code/Active_Learning_Benchmarking
mkdir -p results/revision_2026-12/slurm
GO=${1:-}
S=scripts/revision/run_arms.sbatch
MIG="-p res-gpu-small --gres=gpu:1g.10gb:1"
TUR="-p gpu-bigmem --gres=gpu:turing:1"
A100="-p gpu-bigmem --gres=gpu:ampere:1"
H200="-p gpu-bigmem --gres=gpu:hopper:1"
sub() {  # <resources> <time> <name> <dataset> <arms...>
  local res=$1 t=$2 n=$3; shift 3
  cmd="sbatch $res --time=$t -J $n $S $1 42 ${*:2}"
  echo "$cmd"
  if [ "$GO" = --go ]; then eval "$cmd"; fi
}
# DeepCrack: all arms in one small job (MIG is enough)
sub "$MIG"  1:30:00 rvA_dc  deepcrack dyn_rl sched fixed_rl entropy random rand_filt full
# CrackSeg9k
for arms in "dyn_rl sched" fixed_rl entropy random rand_filt; do
  n=rvA_cs_${arms%% *}
  if [ "$arms" = "dyn_rl sched" ]; then tm=7:00:00; tt=4:00:00; else tm=4:00:00; tt=2:30:00; fi
  sub "$TUR" $tt $n crackseg9k $arms
  sub "$MIG" $tm $n crackseg9k $arms
done
sub "$A100" 3:00:00 rvA_cs_full crackseg9k full
sub "$TUR"  4:30:00 rvA_cs_full crackseg9k full
# OmniCrack30k (dedup)
for arms in "dyn_rl sched" fixed_rl entropy random rand_filt; do
  n=rvA_oc_${arms%% *}
  if [ "$arms" = "dyn_rl sched" ]; then tm=12:00:00; ta=4:30:00; else tm=7:00:00; ta=2:30:00; fi
  sub "$A100" $ta $n omnicrack30k $arms
  sub "$MIG"  $tm $n omnicrack30k $arms
done
sub "$A100" 4:00:00 rvA_oc_full omnicrack30k full
sub "$H200" 3:00:00 rvA_oc_full omnicrack30k full
