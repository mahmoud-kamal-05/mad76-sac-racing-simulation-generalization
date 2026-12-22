#!/bin/bash
# Final training: two Stage 3 runs side by side from run A (seed 0, validation-selected), 1,500 episodes each.
# Both: Stage 3 recipe + history of 3 observations, 30 % of the episodes with a stationary or slow car in the own lane
# 0.25-0.6 m ahead, opponent lane changes every 0.5-2.0 s and sudden braking (0.2 events per second and opponent),
# tracks shorter than 4 m twice as often, a quarter of every batch from the memory of the last 40 steps before each
# collision, collision penalty in the manner of GT Sophy (0.3 for every collision, up to 1.3 when the ego car is at
# fault) and a bonus of 1.0 for every opponent passed.
#   run GA: no filter while learning; checkpoint chosen on V1/V2 without a filter
#   run GS: filter 7 active while learning (horizon 4, all lanes, v_pass 0.15 = setting of filter 6 for run A, seed 0),
#           penalty 0.1 per corrected step times the size of the correction; checkpoint chosen on V1/V2 with filter 7
# Tests (one each): no filter, filter 7 (setting chosen for run A, seed 0), filter 6, opponent-free with and without
# filter 7, diagnostic; last checkpoints too. Then pictures and videos.
# usage: nohup ./tools/run_final.sh [seed] > run_final_s0.log 2>&1 &
S=${1:-0}
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1 TORCH_THREADS=1
TEST="map3 map5 map7 x6 z1 z8"; R=results/final; mkdir -p $R
COMMON="--seed $S --actor-lr 3e-5 --p-hard 0.5 --stand-frac 0.6 --near-prob 0.5 --close-pen 0.5 --close-T 0.6 --val-drives 48 --max-episodes 1500 --n-opp 3"
NEW="--history 3 --scen 0.3 --lane-change 0.5 2.0 --opp-brake 0.2 --short-x2 --coll-replay 0.25 --fault-pen 1.0 --pass-bonus 1.0"
train_one () {   # $1 run name, $2 extra flags
  OUT=runs/gen3_$1_s$S
  python live_media_g2.py --run-dir $OUT --maps mad76 map4 newmap x5 --video-map newmap --n-opp 3 > $R/media_$1_s$S.log 2>&1 &
  MP=$!
  echo "$(date) Stage 3 run $1 seed $S -> $OUT"
  python train_gen2.py --init-actor runs/gen3_A_s0/actor_bestval.pt $COMMON $NEW $2 --out $OUT > train_s3$1_s$S.log 2>&1
  sleep 120; kill $MP 2>/dev/null
  echo "$(date) TRAINING $1 SEED $S DONE"
}
train_one GA "" &
P1=$!
sleep 30
train_one GS "--shield-train 7 --sh7 4_all_0.15 --shield-pen 0.1 --val-shield" &
P2=$!
wait $P1 $P2
until [ -f results/f7/setting_s3A_s0.txt ]; do sleep 300; done
S7=$(cat results/f7/setting_s3A_s0.txt); S6=$(cat results/f6/setting_s3A_s0.txt)
for RUN in GA GS; do
  OUT=runs/gen3_${RUN}_s$S
  {
    echo "===== Stage 3 run $RUN seed $S: $(cat $OUT/bestval.json) | filter 7: $S7"
    echo "----- TEST validation-selected, no filter";        python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 --csv $R/${RUN}_s${S}_bestval.csv
    echo "----- TEST validation-selected, filter 7";         python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 $S7
    echo "----- TEST validation-selected, filter 6";         python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 $S6
    echo "----- TEST validation-selected, opponent-free";    python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --no-opp
    echo "----- TEST validation-selected, opponent-free, filter 7"; python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --no-opp $S7
    echo "----- TEST last, no filter";                       python eval_gen2.py --actor $OUT/actor_last.pt --maps $TEST --n-opp 3 --csv $R/${RUN}_s${S}_last.csv
    echo "----- TEST last, filter 7";                        python eval_gen2.py --actor $OUT/actor_last.pt --maps $TEST --n-opp 3 $S7
    echo "----- DIAG validation-selected, no filter";        python diag_g2.py --actor $OUT/actor_bestval.pt --n-opp 3 --csv $R/${RUN}_s${S}_diag_bestval.csv
    echo "----- DIAG validation-selected, filter 7";        python diag_g2.py --actor $OUT/actor_bestval.pt --n-opp 3 $S7 --csv $R/${RUN}_s${S}_diag_bestval_f7.csv
  } > $R/s3${RUN}_s$S.txt 2>&1
  echo "$(date) TESTS $RUN SEED $S DONE"
  mkdir -p $R/train_${RUN}_s$S && cp $OUT/{evals.csv,val_evals.csv,bestval.json,episodes.csv,progress.json,shield.csv} $R/train_${RUN}_s$S/ 2>/dev/null
  cp -r $OUT/history $R/train_${RUN}_s$S/ 2>/dev/null
done
rm -f final_results_s$S.zip; zip -qr final_results_s$S.zip $R train_s3GA_s$S.log train_s3GS_s$S.log
echo "$(date) RESULTS FINAL SEED $S PACKED"
renice -n 15 $$ > /dev/null
for RUN in GA GS; do
  OUT=runs/gen3_${RUN}_s$S
  python record_drives.py --actor $OUT/actor_bestval.pt --set test --n-opp 3
  python record_drives.py --actor $OUT/actor_bestval.pt --set test --n-opp 3 $S7
done
python render_drives.py "media/drives/gen3_G*_s${S}_actor_bestval/test/3opp_*"
for RUN in GA GS; do
  B=media/drives/gen3_${RUN}_s${S}_actor_bestval/test; F7S=$(basename $(ls -d $B/3opp_filter7_* | head -1))
  python tools/compare_videos.py --base $B --sets 3opp_nofilter $F7S --out media/compare/gen3_${RUN}_s${S}_actor_bestval
done
rm -f final_media_s$S.zip; zip -qr final_media_s$S.zip media/drives/gen3_G*_s${S}_actor_bestval/test/*/index.csv media/drives/gen3_G*_s${S}_actor_bestval/test/*/*_end.png media/compare/gen3_G*_s${S}_actor_bestval/index.csv
echo "$(date) ALL FINAL SEED $S DONE"
