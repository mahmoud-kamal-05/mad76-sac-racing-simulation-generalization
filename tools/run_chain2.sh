#!/bin/bash
# Runs the rest of the plan one step after another, up to (not including) the robustness tests:
#   waits for filter 6 -> final training (runs GA and GS, seed 0) together with filter 7 on all actors
#   -> tests -> seed 1 of runs GA and GS if seed 0 clearly gains. Videos continue in the background.
# usage: nohup ./tools/run_chain2.sh > run_chain2.log 2>&1 &
cd ~/mad76_rl
until grep -q "RESULTS F6 PACKED" run_f6.log 2>/dev/null; do sleep 300; done
echo "$(date) filter 6 results ready -> final training (GA, GS) and filter 7"
nohup ./tools/run_final.sh 0 > run_final_s0.log 2>&1 &
sleep 60
nohup ./tools/run_f7.sh 2 > run_f7.log 2>&1 &
until grep -q "RESULTS FINAL SEED 0 PACKED" run_final_s0.log 2>/dev/null; do sleep 300; done
# second seed only if seed 0 clearly gains: at least 4 more laps (of 48) than run A seed 0, without a filter or with filter 7
source .venv/bin/activate
L () { python tools/laps_total.py $1 "$2"; }
GAn=$(L results/final/s3GA_s0.txt "TEST validation-selected, no filter"); GSn=$(L results/final/s3GS_s0.txt "TEST validation-selected, no filter")
GA7=$(L results/final/s3GA_s0.txt "TEST validation-selected, filter 7"); GS7=$(L results/final/s3GS_s0.txt "TEST validation-selected, filter 7")
A0n=$(L results/f7/test_s3A_s0.txt "TEST no filter"); A07=$(L results/f7/test_s3A_s0.txt "TEST filter 7")
echo "$(date) seed 0: no filter GA $GAn GS $GSn (run A $A0n) | filter 7 GA $GA7 GS $GS7 (run A $A07)"
if [ $((GAn - A0n)) -ge 4 ] || [ $((GSn - A0n)) -ge 4 ] || [ $((GA7 - A07)) -ge 4 ] || [ $((GS7 - A07)) -ge 4 ]; then
  echo "$(date) clear gain -> seed 1 of runs GA and GS"
  until grep -q "ALL FINAL SEED 0 DONE" run_final_s0.log 2>/dev/null; do sleep 300; done
  ./tools/run_final.sh 1 > run_final_s1.log 2>&1
else
  echo "$(date) no clear gain -> no second seed"
fi
echo "$(date) CHAIN DONE (robustness tests not started)"
