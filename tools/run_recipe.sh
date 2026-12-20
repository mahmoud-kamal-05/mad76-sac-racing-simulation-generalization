#!/bin/bash
# Recipe steps 2-4: two Stage 3 training runs side by side, seed 0, 1,500 episodes, filter OFF while learning.
#   run GA: from run A (seed 0, validation-selected, 19 inputs)
#   run GB: from run B (seed 0, validation-selected, wider view, 29 inputs)
# Both: Stage 3 recipe + history of 3 observations (new input weights start at zero), graded collision penalty
# (0.5 + ego speed / 0.45 m/s, at most 1.5), 30 % of the episodes start with a stationary or slow car in the own lane
# 0.25-0.6 m ahead, opponent lane changes every 0.5-2.0 s, tracks shorter than 4 m drawn twice as often, and a quarter
# of every batch from a memory of the last 40 steps before each collision.
# Control for GA: run C (same 1,500 episodes from run A without these changes, already done).
# Tests: validation-selected and last without a filter, opponent-free, filter 5, filter 6 and filter 6 wide
# (settings of the starting actor), diagnostic; then pictures and videos.
# usage: nohup ./tools/run_recipe.sh [seed] > run_recipe.log 2>&1 &   (seed 0 default; both runs start from the seed-0 actors)
S=${1:-0}
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1 TORCH_THREADS=1
TEST="map3 map5 map7 x6 z1 z8"; R=results/recipe; mkdir -p $R
COMMON="--seed $S --actor-lr 3e-5 --p-hard 0.5 --stand-frac 0.6 --near-prob 0.5 --close-pen 0.5 --close-T 0.6 --val-drives 48 --max-episodes 1500 --n-opp 3"
NEW="--history 3 --coll-grade 1.0 --scen 0.3 --lane-change 0.5 2.0 --short-x2 --coll-replay 0.25"
train_one () {   # $1 run name, $2 starting actor, $3 extra flags
  OUT=runs/gen3_$1_s$S
  python live_media_g2.py --run-dir $OUT --maps mad76 map4 newmap x5 --video-map newmap --n-opp 3 > $R/media_$1.log 2>&1 &
  MP=$!
  echo "$(date) Stage 3 run $1 seed $S -> $OUT"
  python train_gen2.py --init-actor $2 $COMMON $NEW $3 --out $OUT > train_s3$1_s$S.log 2>&1
  sleep 120; kill $MP 2>/dev/null
  echo "$(date) TRAINING $1 DONE"
}
train_one GA runs/gen3_A_s0/actor_bestval.pt "" &
P1=$!
sleep 30
train_one GB runs/gen3_B_s0/actor_bestval.pt "--wide" &
P2=$!
wait $P1 $P2
F5="--headway 0.3 --lat 0.055 --version 5 --t-act 0.8 --clear 0.09"
for RUN in GA GB; do
  OUT=runs/gen3_${RUN}_s$S; BASE=s3${RUN:1:1}_s0
  VP=$(grep "chosen v_pass" results/f5/sel_$BASE.txt | awk '{print $3}'); S6=$(cat results/f6/setting_$BASE.txt)
  {
    echo "===== Stage 3 run $RUN seed $S: $(cat $OUT/bestval.json)"
    echo "----- TEST validation-selected, no filter";     python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 --csv $R/${RUN}_s${S}_bestval.csv
    echo "----- TEST last, no filter";                    python eval_gen2.py --actor $OUT/actor_last.pt --maps $TEST --n-opp 3 --csv $R/${RUN}_s${S}_last.csv
    echo "----- TEST validation-selected, opponent-free"; python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --no-opp
    echo "----- TEST validation-selected, filter 5";     python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 $F5 --v-pass $VP
    echo "----- TEST validation-selected, filter 6";     python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 $S6
    echo "----- TEST validation-selected, filter 6 wide"; python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 $S6 --sense-wide
    echo "----- DIAG validation-selected";              python diag_g2.py --actor $OUT/actor_bestval.pt --n-opp 3 --csv $R/${RUN}_s${S}_diag_bestval.csv
    echo "----- DIAG last";                             python diag_g2.py --actor $OUT/actor_last.pt --n-opp 3 --csv $R/${RUN}_s${S}_diag_last.csv
  } > $R/s3${RUN}_s$S.txt 2>&1
  echo "$(date) TESTS $RUN SEED $S DONE"
  mkdir -p $R/train_${RUN}_s$S && cp $OUT/{evals.csv,val_evals.csv,bestval.json,episodes.csv,progress.json} $R/train_${RUN}_s$S/ 2>/dev/null
  cp -r $OUT/history $R/train_${RUN}_s$S/ 2>/dev/null
done
rm -f recipe_results_s$S.zip; zip -qr recipe_results_s$S.zip $R train_s3GA_s$S.log train_s3GB_s$S.log
echo "$(date) RESULTS RECIPE SEED $S PACKED"
renice -n 15 $$ > /dev/null
for RUN in GA GB; do
  OUT=runs/gen3_${RUN}_s$S; BASE=s3${RUN:1:1}_s0; S6=$(cat results/f6/setting_$BASE.txt)
  python record_drives.py --actor $OUT/actor_bestval.pt --set test --n-opp 3
  python record_drives.py --actor $OUT/actor_bestval.pt --set test --n-opp 3 $S6
done
python render_drives.py "media/drives/gen3_G*_s${S}_actor_bestval/test/3opp_*"
for RUN in GA GB; do
  B=media/drives/gen3_${RUN}_s${S}_actor_bestval/test; F6S=$(basename $(ls -d $B/3opp_filter6_* | head -1))
  python tools/compare_videos.py --base $B --sets 3opp_nofilter $F6S --out media/compare/gen3_${RUN}_s${S}_actor_bestval
done
rm -f recipe_media_s$S.zip; zip -qr recipe_media_s$S.zip media/drives/gen3_G*_s${S}_actor_bestval/test/*/index.csv media/drives/gen3_G*_s${S}_actor_bestval/test/*/*_end.png media/compare/gen3_G*_s${S}_actor_bestval/index.csv
echo "$(date) ALL RECIPE SEED $S DONE"
