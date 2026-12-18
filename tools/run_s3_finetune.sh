#!/bin/bash
# Stage 3, shielded fine-tuning (run F) and its control (run C), seed 0. Both start from run A, seed 0,
# validation-selected (31/48 laps), with three opponents, the Stage 3 recipe and 1,500 episodes.
#   run F: filter 2 active while learning, but (1) penalty 0.1 per corrected step instead of 0.5, (2) the filter fades
#          out: used in an episode with probability 1 - episode/900, so it is off for the last 600 episodes, and
#          (3) the executed (corrected) action is stored as well, with the plain reward.
#   run C: the same 1,500 episodes without the filter, so that a gain of run F can be told apart from more training.
# Evaluation, validation and checkpoint selection without the filter; tests as for run S; then the "after" media.
# usage: nohup ./tools/run_s3_finetune.sh 0 > run_s3_finetune_s0.log 2>&1 &
S=${1:-0}
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1 TORCH_THREADS=1
TEST="map3 map5 map7 x6 z1 z8"; R=results/s3; mkdir -p $R
COMMON="--init-actor runs/gen3_A_s0/actor_bestval.pt --seed $S --actor-lr 3e-5 --p-hard 0.5 --stand-frac 0.6 --near-prob 0.5 --close-pen 0.5 --close-T 0.6 --val-drives 48 --max-episodes 1500 --n-opp 3"
F1="--headway 0.3 --lat 0.055"; F2="$F1 --version 2 --t-act 0.8 --clear 0.09"; HB=8
for RUN in F C; do
  OUT=runs/gen3_${RUN}_s$S
  if [ "$RUN" = F ]; then EXTRA="--shield-train 2 --shield-pen 0.1 --shield-fade 0.6 --shield-both"; else EXTRA=""; fi
  python live_media_g2.py --run-dir $OUT --maps mad76 map4 newmap x5 --video-map newmap --n-opp 3 > $R/media_${RUN}_s$S.log 2>&1 &
  MP=$!
  echo "$(date) Stage 3 run $RUN seed $S -> $OUT ($EXTRA)"
  python train_gen2.py $COMMON $EXTRA --out $OUT > train_s3${RUN}_s$S.log 2>&1
  sleep 120; kill $MP 2>/dev/null
  echo "$(date) TRAINING $RUN SEED $S DONE"
  {
    echo "===== Stage 3 run $RUN seed $S: $(cat $OUT/bestval.json)"
    echo "----- TEST validation-selected, no filter";     python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 --csv $R/${RUN}_s${S}_bestval.csv
    echo "----- TEST last, no filter";                    python eval_gen2.py --actor $OUT/actor_last.pt --maps $TEST --n-opp 3 --csv $R/${RUN}_s${S}_last.csv
    echo "----- TEST validation-selected, opponent-free"; python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --no-opp
    echo "----- TEST validation-selected, filter 1";     python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 $F1
    echo "----- TEST validation-selected, filter 2";     python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 $F2
    echo "----- TEST validation-selected, filter 3";     python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 --version 3 --horizon $HB
    echo "----- TEST validation-selected, filter 4";     python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --n-opp 3 $F1 --version 4 --t-act 0.8 --clear 0.09 --horizon $HB
    echo "----- DIAG validation-selected";              python diag_g2.py --actor $OUT/actor_bestval.pt --n-opp 3 --csv $R/${RUN}_s${S}_diag_bestval.csv
  } > $R/s3${RUN}_s$S.txt 2>&1
  echo "chosen horizon $HB" > $R/filtersel_${RUN}_s$S.txt
  echo "$(date) TESTS $RUN SEED $S DONE"
done
Z=s3_results_finetune_s$S.zip; rm -f $Z; rm -rf /tmp/s3packFC; mkdir -p /tmp/s3packFC
zip -qr $Z $R/s3F_s$S.txt $R/s3C_s$S.txt $R/F_s${S}_*.csv $R/C_s${S}_*.csv train_s3F_s$S.log train_s3C_s$S.log
for RUN in F C; do mkdir -p /tmp/s3packFC/$RUN; cp runs/gen3_${RUN}_s$S/{evals.csv,val_evals.csv,bestval.json,episodes.csv,progress.json,shield.csv} /tmp/s3packFC/$RUN/ 2>/dev/null; cp -r runs/gen3_${RUN}_s$S/history /tmp/s3packFC/$RUN/ 2>/dev/null; done
(cd /tmp/s3packFC && zip -qr ~/mad76_rl/$Z .)
echo "$(date) RESULTS FINETUNE SEED $S PACKED"
RUNS="F C" ZTAG=_finetune ./tools/s3_media.sh after $S
echo "$(date) ALL S3 FINETUNE SEED $S DONE"
