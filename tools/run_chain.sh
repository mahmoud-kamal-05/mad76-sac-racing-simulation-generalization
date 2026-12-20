#!/bin/bash
# Runs the plan one step after another, up to (not including) the robustness tests:
#   waits for filter 6 (step 1) -> filter 6 with a wider view (step 1b) -> recipe steps 2-4 (runs GA and GB).
# The videos of each step continue in the background while the next step starts.
# usage: nohup ./tools/run_chain.sh > run_chain.log 2>&1 &
cd ~/mad76_rl
until grep -q "RESULTS F6 PACKED" run_f6.log 2>/dev/null; do sleep 300; done
echo "$(date) filter 6 results ready -> step 1b"
nohup ./tools/run_f6wide.sh > run_f6wide.log 2>&1 &
until grep -q "RESULTS F6W PACKED" run_f6wide.log 2>/dev/null; do sleep 300; done
echo "$(date) filter 6 wide results ready -> recipe steps 2-4"
nohup ./tools/run_recipe.sh 0 > run_recipe_s0.log 2>&1 &
until grep -q "RESULTS RECIPE SEED 0 PACKED" run_recipe_s0.log 2>/dev/null; do sleep 300; done
# second seed only if seed 0 clearly improves on its starting actor: at least 4 more laps (of 48) without a filter
source .venv/bin/activate
GA=$(python tools/laps_total.py results/recipe/s3GA_s0.txt "TEST validation-selected, no filter")
GB=$(python tools/laps_total.py results/recipe/s3GB_s0.txt "TEST validation-selected, no filter")
A0=$(python tools/laps_total.py results/f6/test_s3A_s0.txt "TEST no filter"); B0=$(python tools/laps_total.py results/f6/test_s3B_s0.txt "TEST no filter")
echo "$(date) seed 0: GA $GA (run A $A0), GB $GB (run B $B0)"
if [ $((GA - A0)) -ge 4 ] || [ $((GB - B0)) -ge 4 ]; then
  echo "$(date) clear gain -> seed 1 of runs GA and GB"
  until grep -q "ALL RECIPE SEED 0 DONE" run_recipe_s0.log 2>/dev/null; do sleep 300; done
  ./tools/run_recipe.sh 1 > run_recipe_s1.log 2>&1
else
  echo "$(date) no clear gain -> no second seed"
fi
echo "$(date) CHAIN DONE (robustness tests not started)"
