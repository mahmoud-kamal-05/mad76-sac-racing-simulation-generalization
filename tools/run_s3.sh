#!/bin/bash
# Stage 3 on several tracks: three opponents, transfer learning from the two best Stage 2 actors.
#   run A: starts from attempt 5, seed 0, validation-selected actor (19 inputs)
#   run B: starts from attempt 6 continued, seed 0, validation-selected actor (29 inputs, extended perception range)
# Same recipe as attempt 5 apart from --n-opp 3 and 4,000 episodes. Rules (Chapter 3) fixed before training.
# usage: nohup ./tools/run_s3.sh 0 > run_s3_s0.log 2>&1 &      (seed as argument; seed 1 later)
S=${1:-0}
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1
TEST="map3 map5 map7 x6 z1 z8"
R=results/s3; mkdir -p $R
COMMON="--seed $S --actor-lr 3e-5 --p-hard 0.5 --stand-frac 0.6 --near-prob 0.5 --close-pen 0.5 --close-T 0.6 --val-drives 48 --max-episodes 4000 --n-opp 3"

# ---------- training
for RUN in A B; do
  OUT=runs/gen3_${RUN}_s$S
  if [ "$RUN" = A ]; then INIT="--init-actor runs/gen2_v5/actor_bestval.pt"; else INIT="--init-actor runs/gen2_v6x/actor_bestval.pt --wide"; fi
  python live_media_g2.py --run-dir $OUT --maps mad76 map4 newmap x5 --video-map newmap --n-opp 3 > $R/media_${RUN}_s$S.log 2>&1 &
  MP=$!
  echo "$(date) training Stage 3 run $RUN seed $S -> $OUT"
  python train_gen2.py $INIT $COMMON --out $OUT > train_s3${RUN}_s$S.log 2>&1
  sleep 120; kill $MP 2>/dev/null
  echo "$(date) TRAINING $RUN SEED $S DONE"
done

# ---------- tests with the filters chosen in Stage 2 (three opponents)
F1="--headway 0.3 --lat 0.055"; F2="--headway 0.3 --lat 0.055 --version 2 --t-act 0.8 --clear 0.09"
for RUN in A B; do
  OUT=runs/gen3_${RUN}_s$S; T=$R/s3${RUN}_s$S.txt
  {
    echo "===== Stage 3 run $RUN seed $S: $(cat $OUT/bestval.json)"
    echo "----- TEST validation-selected, no filter";  python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 --csv $R/${RUN}_s${S}_bestval.csv
    echo "----- TEST last, no filter";                 python eval_gen2.py --actor $OUT/actor_last.pt --maps $TEST --n-opp 3 --csv $R/${RUN}_s${S}_last.csv
    echo "----- TEST validation-selected, opponent-free"; python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --no-opp
    echo "----- TEST last, opponent-free";             python eval_gen2.py --actor $OUT/actor_last.pt --maps $TEST --no-opp
    echo "----- TEST validation-selected, filter 1";   python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 $F1
    echo "----- TEST validation-selected, filter 2";   python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 $F2
    echo "----- DIAG validation-selected";            python diag_g2.py --actor $OUT/actor_bestval.pt --n-opp 3 --csv $R/${RUN}_s${S}_diag_bestval.csv
    echo "----- DIAG last";                           python diag_g2.py --actor $OUT/actor_last.pt --n-opp 3 --csv $R/${RUN}_s${S}_diag_last.csv
  } > $T 2>&1
  echo "$(date) TESTS $RUN SEED $S DONE"
done

# ---------- baseline: the two starting actors without Stage 3 training, same three-opponent test (seed 0 only)
if [ "$S" = 0 ]; then
  {
    echo "----- BASELINE attempt 5 s0 val.-sel., three opponents";           python eval_gen2.py --actor runs/gen2_v5/actor_bestval.pt --maps $TEST --n-opp 3 --csv $R/base_A_test.csv
    echo "----- BASELINE attempt 6 continued s0 val.-sel., three opponents"; python eval_gen2.py --actor runs/gen2_v6x/actor_bestval.pt --maps $TEST --n-opp 3 --csv $R/base_B_test.csv
    echo "----- BASELINE DIAG attempt 5 s0 val.-sel.";                       python diag_g2.py --actor runs/gen2_v5/actor_bestval.pt --n-opp 3 --csv $R/base_A_diag.csv
    echo "----- BASELINE DIAG attempt 6 continued s0 val.-sel.";             python diag_g2.py --actor runs/gen2_v6x/actor_bestval.pt --n-opp 3 --csv $R/base_B_diag.csv
  } > $R/baseline.txt 2>&1
  echo "$(date) BASELINE DONE"
fi

# ---------- new filters 3 (track boundary) and 4 (combined): horizon chosen on V1/V2, then one test on H1-H6
sel_and_test () {   # $1 actor, $2 opponents, $3 tag
  V=$R/filtersel_$3.txt; : > $V
  for H in 8 12 16; do
    echo -n "$H " >> $V; python diag_g2.py --actor $1 --n-opp $2 --version 3 --horizon $H | grep "^===" >> $V
  done
  HB=$(python tools/pick_filter.py $V); echo "chosen horizon $HB" >> $V
  {
    echo "----- VALIDATION filter 4, horizon $HB"; python diag_g2.py --actor $1 --n-opp $2 --headway 0.3 --lat 0.055 --version 4 --t-act 0.8 --clear 0.09 --horizon $HB | grep "^==="
    echo "----- TEST filter 3, horizon $HB";       python eval_gen2.py --actor $1 --maps $TEST --n-opp $2 --version 3 --horizon $HB
    echo "----- TEST filter 4, horizon $HB";       python eval_gen2.py --actor $1 --maps $TEST --n-opp $2 $F1 --version 4 --t-act 0.8 --clear 0.09 --horizon $HB
    echo "----- TEST opponent-free, filter 3";      python eval_gen2.py --actor $1 --maps $TEST --no-opp --version 3 --horizon $HB
  } >> $V 2>&1
  echo "$(date) NEW FILTERS $3 DONE"
}
sel_and_test runs/gen3_A_s$S/actor_bestval.pt 3 A_s$S
sel_and_test runs/gen3_B_s$S/actor_bestval.pt 3 B_s$S
[ "$S" = 0 ] && sel_and_test runs/gen2_v5/actor_bestval.pt 1 stage2_best

# ---------- pack the results
Z=s3_results_s$S.zip; rm -f $Z; rm -rf /tmp/s3pack
zip -qr $Z $R train_s3A_s$S.log train_s3B_s$S.log
for RUN in A B; do
  OUT=runs/gen3_${RUN}_s$S
  mkdir -p /tmp/s3pack/$RUN && cp $OUT/{evals.csv,val_evals.csv,bestval.json,episodes.csv,progress.json} /tmp/s3pack/$RUN/ 2>/dev/null
  cp -r $OUT/history /tmp/s3pack/$RUN/ 2>/dev/null
done
(cd /tmp/s3pack && zip -qr ~/mad76_rl/$Z .)
echo "$(date) ALL S3 SEED $S DONE"
