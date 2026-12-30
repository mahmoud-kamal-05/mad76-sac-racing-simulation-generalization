#!/bin/bash
# Second part of the fresh-track test: the other three main Stage 3 actors, with the filter 7 settings chosen on V1/V2.
# Decided on 27 Dec 2026, before the filter results of the first part were opened. Each system is tested once.
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1 FRESH=1 TORCH_THREADS=1
[ -f data/fresh/f8_params.mat ] || { echo "NO FRESH TRACKS"; exit 1; }
R=results/fresh2; mkdir -p $R; FR="f1 f2 f3 f4 f5 f6 f7 f8"
B7="--headway 0.15 --lat 0.055 --version 7 --t-act 0.8 --clear 0.09 --backup 12"
ev () { echo "----- $1"; shift; python eval_gen2.py --maps $FR "$@"; }
sys () { T=$1; N=$2; shift 2; A=runs/gen3_$T/actor_bestval.pt; [ -s $R/$T.txt ] && return
  { ev "$N, three opponents, no filter" --actor $A --n-opp 3; ev "$N, filter 7" --actor $A --n-opp 3 $B7 "$@"; ev "$N, opponent-free" --actor $A --no-opp; } > $R/$T.txt 2>&1
  echo "$(date) FRESH2 $T DONE"; }
sys A_s1 "Baseline s1" --v-pass 0.20 --horizon 8 --lanes all &
sys B_s0 "Wide-Perception s0" --v-pass 0.10 --horizon 8 --lanes own &
sys B_s1 "Wide-Perception s1" --v-pass 0.20 --horizon 4 --lanes own &
wait
rm -f fresh2_results.zip; zip -qr fresh2_results.zip $R
echo "$(date) RESULTS FRESH2 PACKED"
