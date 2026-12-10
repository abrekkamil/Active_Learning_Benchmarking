#!/bin/bash
# Group B submission plan for Hamilton8 (run ON Hamilton8 in /nobackup/vzcl68/alb/Active_Learning_Benchmarking).
# Default: print the sbatch lines only. --submit actually submits (only after Kamil's approval of the stage).
# One job per dataset x seed; time limits from Group A's measured H200 times (+~50 %).
#   B1+B3: dyn_rl first (sched needs it), coreset with its seed's B1 arms (same cluster, V8).
#   B5 (addendum C): one job per level x seed, all arms, 1.5 h; B5smoke: one 15-min job.
# Usage: bash scripts/revision/submit_B_ham.sh <B1B3|B2|B4|B5|B5smoke> [--submit]
set -e
PLAN=$1; GO=$2
declare -A T13=([deepcrack]=01:00:00 [crackseg9k_pg]=03:30:00 [omnicrack30k]=07:30:00)
declare -A T2=([deepcrack]=00:30:00 [crackseg9k_pg]=04:00:00 [omnicrack30k]=08:00:00)
run() { if [ "$GO" = --submit ]; then sbatch "$@"; else echo sbatch "$@"; fi; }
for SEED in 42 123 2026; do
  case $PLAN in
    B1B3) for DS in deepcrack crackseg9k_pg omnicrack30k; do
            run --time=${T13[$DS]} -J B1_${DS}_s$SEED scripts/revision/run_B_ham.sbatch $DS $SEED \
                B1:dyn_rl B1:sched B1:fixed_rl B1:rand_filt B1:entropy B1:random B3:coreset B1:full
          done ;;
    B2) for DS in crackseg9k_pg omnicrack30k; do
          items=""; for K in 25 50 100 200; do items="$items B2:R${K}_fixed_rl B2:R${K}_dyn_rl"; done
          run --time=${T2[$DS]} -J B2_${DS}_s$SEED scripts/revision/run_B_ham.sbatch $DS $SEED $items
        done
        run --time=${T2[deepcrack]} -J B2_deepcrack_s$SEED scripts/revision/run_B_ham.sbatch deepcrack $SEED \
            B2:R25_fixed_rl B2:R25_dyn_rl ;;
    B4) run --time=03:00:00 -J B4_cs_s$SEED scripts/revision/run_B_ham.sbatch crackseg9k_pg $SEED \
            B4:oe2_fixed_rl B4:oe2_dyn_rl B4:oe15_fixed_rl B4:oe15_dyn_rl ;;
    B5) for M in 8 4 2 1; do
          items=""; for A in random entropy fixed_rl rand_filt coreset full; do items="$items B5:m${M}_$A"; done
          run --time=01:30:00 -J B5_m${M}_s$SEED scripts/revision/run_B_ham.sbatch crackseg9k_pg $SEED $items
        done ;;
    B5smoke) [ $SEED != 42 ] || run --time=00:15:00 -J B5smoke scripts/revision/run_B_ham.sbatch crackseg9k_pg 42 \
               B5smoke:m8_random B5smoke:m8_coreset ;;
    *) echo "plan: B1B3 | B2 | B4 | B5 | B5smoke"; exit 1 ;;
  esac
done
