#!/bin/bash
# Stage 3, shielded training (run S): same as run A (start: attempt 5, seed 0, validation-selected actor; three
# opponents; attempt-5 recipe; 4,000 episodes), but the throttle-and-steering safety filter is active while the agent
# learns. A corrected step costs 0.5 times the size of the correction (at most 1), and the replay buffer stores the
# actor's own action with that penalty. Evaluation, validation and checkpoint selection run WITHOUT the filter.
# Tests afterwards exactly as for runs A and B; then the "after" pictures and videos.
# usage: nohup ./tools/run_s3_shield.sh 0 > run_s3_shield_s0.log 2>&1 &
S=${1:-0}
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1 TORCH_THREADS=1
TEST="map3 map5 map7 x6 z1 z8"
R=results/s3; mkdir -p $R
COMMON="--seed $S --actor-lr 3e-5 --p-hard 0.5 --stand-frac 0.6 --near-prob 0.5 --close-pen 0.5 --close-T 0.6 --val-drives 48 --max-episodes 4000 --n-opp 3"
OUT=runs/gen3_S_s$S

# ---------- training (pictures and a validation video at every checkpoint)
python live_media_g2.py --run-dir $OUT --maps mad76 map4 newmap x5 --video-map newmap --n-opp 3 > $R/media_S_s$S.log 2>&1 &
MP=$!
echo "$(date) shielded training, Stage 3 run S seed $S -> $OUT"
python train_gen2.py --init-actor runs/gen2_v5/actor_bestval.pt $COMMON --shield-train 2 --shield-pen 0.5 --out $OUT > train_s3S_s$S.log 2>&1
sleep 120; kill $MP 2>/dev/null
echo "$(date) TRAINING S SEED $S DONE"

# ---------- tests (same as runs A and B)
F1="--headway 0.3 --lat 0.055"; F2="--headway 0.3 --lat 0.055 --version 2 --t-act 0.8 --clear 0.09"
{
  echo "===== Stage 3 run S (shielded training) seed $S: $(cat $OUT/bestval.json)"
  echo "----- TEST validation-selected, no filter";  python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 --csv $R/S_s${S}_bestval.csv
  echo "----- TEST last, no filter";                 python eval_gen2.py --actor $OUT/actor_last.pt --maps $TEST --n-opp 3 --csv $R/S_s${S}_last.csv
  echo "----- TEST validation-selected, opponent-free"; python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --no-opp
  echo "----- TEST last, opponent-free";             python eval_gen2.py --actor $OUT/actor_last.pt --maps $TEST --no-opp
  echo "----- TEST validation-selected, filter 1";   python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 $F1
  echo "----- TEST validation-selected, filter 2";   python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 $F2
  echo "----- DIAG validation-selected";            python diag_g2.py --actor $OUT/actor_bestval.pt --n-opp 3 --csv $R/S_s${S}_diag_bestval.csv
  echo "----- DIAG last";                           python diag_g2.py --actor $OUT/actor_last.pt --n-opp 3 --csv $R/S_s${S}_diag_last.csv
} > $R/s3S_s$S.txt 2>&1
echo "$(date) TESTS S SEED $S DONE"

# ---------- filters 3 and 4: horizon chosen on V1/V2, then one test on H1-H6
V=$R/filtersel_S_s$S.txt; : > $V
for H in 8 12 16; do echo -n "$H " >> $V; python diag_g2.py --actor $OUT/actor_bestval.pt --n-opp 3 --version 3 --horizon $H | grep "^===" >> $V; done
HB=$(python tools/pick_filter.py $V); echo "chosen horizon $HB" >> $V
{
  echo "----- VALIDATION filter 4, horizon $HB"; python diag_g2.py --actor $OUT/actor_bestval.pt --n-opp 3 $F1 --version 4 --t-act 0.8 --clear 0.09 --horizon $HB | grep "^==="
  echo "----- TEST filter 3, horizon $HB";       python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 --version 3 --horizon $HB
  echo "----- TEST filter 4, horizon $HB";       python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 $F1 --version 4 --t-act 0.8 --clear 0.09 --horizon $HB
  echo "----- TEST opponent-free, filter 3";      python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --no-opp --version 3 --horizon $HB
} >> $V 2>&1
echo "$(date) NEW FILTERS S DONE"

# ---------- pack the results
Z=s3_results_shield_s$S.zip; rm -f $Z; rm -rf /tmp/s3packS; mkdir -p /tmp/s3packS/S
zip -qr $Z $R/s3S_s$S.txt $R/S_s${S}_*.csv $V $R/media_S_s$S.log train_s3S_s$S.log
cp $OUT/{evals.csv,val_evals.csv,bestval.json,episodes.csv,progress.json,shield.csv} /tmp/s3packS/S/ 2>/dev/null
cp -r $OUT/history /tmp/s3packS/S/ 2>/dev/null
(cd /tmp/s3packS && zip -qr ~/mad76_rl/$Z .)
echo "$(date) RESULTS S SEED $S PACKED"

# ---------- "after" pictures and videos (all 48 test drives in six versions, comparison videos)
RUNS=S ZTAG=_shield ./tools/s3_media.sh after $S
echo "$(date) ALL S3 SHIELD SEED $S DONE"
