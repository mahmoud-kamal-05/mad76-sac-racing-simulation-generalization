#!/bin/bash
# Attempt 6 extended: both seeds continue from their state at episode 1,500 to 4,000 episodes in total
# (the budget of attempts 1-4). The 1,500-episode runs stay untouched: each is copied to a new folder first.
# Same tests as before, fixed before training.
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1
mkdir -p results/v6x
TEST="map3 map5 map7 x6 z1 z8"
echo "$(date) start attempt 6 extension"

for S in 0 1; do
  SRC=runs/gen2_v6; OUT=runs/gen2_v6x; [ "$S" = 1 ] && SRC=runs/gen2_v6_s1 && OUT=runs/gen2_v6x_s1
  if [ ! -d $OUT ]; then cp -r $SRC $OUT; rm -rf $OUT/live_media $OUT/history $OUT/actor_ep*.pt; fi
  python live_media_g2.py --run-dir $OUT --maps mad76 map4 newmap x5 --video-map newmap > results/v6x/media_s$S.log 2>&1 &
  MP=$!
  echo "$(date) training seed $S -> $OUT (episodes 1501 to 4000)"
  python train_gen2.py --init-actor runs/gen2_v4/actor_bestval.pt --wide --seed $S --actor-lr 3e-5 --p-hard 0.5 \
      --stand-frac 0.6 --near-prob 0.5 --close-pen 0.5 --close-T 0.6 --val-drives 48 --max-episodes 4000 \
      --out $OUT --resume > train_v6x_s$S.log 2>&1
  sleep 120; kill $MP 2>/dev/null
  echo "$(date) TRAINING SEED $S DONE"
done

for S in 0 1; do
  OUT=runs/gen2_v6x; [ "$S" = 1 ] && OUT=runs/gen2_v6x_s1
  R=results/v6x/v6x_s$S.txt
  {
    echo "===== attempt 6 extended, seed $S: $(cat $OUT/bestval.json)"
    echo "----- TEST validation-selected, no filter";   python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --csv results/v6x/s${S}_bestval.csv
    echo "----- TEST last, no filter";                  python eval_gen2.py --actor $OUT/actor_last.pt --maps $TEST --csv results/v6x/s${S}_last.csv
    echo "----- TEST validation-selected, SOLO";        python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --no-opp
    echo "----- TEST last, SOLO";                      python eval_gen2.py --actor $OUT/actor_last.pt --maps $TEST --no-opp
    echo "----- TEST validation-selected, filter v1";   python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --headway 0.3 --lat 0.055
    echo "----- TEST validation-selected, filter v2";   python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --headway 0.3 --lat 0.055 --version 2 --t-act 0.8 --clear 0.09
    echo "----- DIAG validation-selected";             python diag_g2.py --actor $OUT/actor_bestval.pt --csv results/v6x/s${S}_diag_bestval.csv
    echo "----- DIAG last";                            python diag_g2.py --actor $OUT/actor_last.pt --csv results/v6x/s${S}_diag_last.csv
  } > $R 2>&1
  echo "$(date) TESTS SEED $S DONE"
done
rm -f v6x_results.zip
mkdir -p /tmp/v6x && rm -f /tmp/v6x/*
for S in 0 1; do
  OUT=runs/gen2_v6x; [ "$S" = 1 ] && OUT=runs/gen2_v6x_s1
  for f in evals.csv val_evals.csv bestval.json episodes.csv; do cp $OUT/$f /tmp/v6x/s${S}_$f; done
done
zip -qr v6x_results.zip results/v6x && zip -qj v6x_results.zip /tmp/v6x/*
zip -qr v6x_results.zip runs/gen2_v6x/history runs/gen2_v6x_s1/history runs/gen2_v6x/live_media runs/gen2_v6x_s1/live_media 2>/dev/null
echo "$(date) ALL V6X DONE"
