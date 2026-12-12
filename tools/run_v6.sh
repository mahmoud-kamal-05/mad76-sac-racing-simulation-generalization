#!/bin/bash
# Attempt 6 (wider sensing): waits for the crash-video saving to finish, trains seed 0 and seed 1
# (same recipe as attempt 5, only --wide added), then runs all tests. Rules fixed before training.
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1
mkdir -p results/v6
TEST="map3 map5 map7 x6 z1 z8"

until grep -q "MEDIA DONE" save_v2_media.log 2>/dev/null; do sleep 60; done
echo "$(date) start attempt 6"

for S in 0 1; do
  OUT=runs/gen2_v6; [ "$S" = 1 ] && OUT=runs/gen2_v6_s1
  python live_media_g2.py --run-dir $OUT --maps mad76 map4 newmap x5 --video-map newmap > results/v6/media_s$S.log 2>&1 &
  MP=$!
  echo "$(date) training seed $S -> $OUT"
  python train_gen2.py --init-actor runs/gen2_v4/actor_bestval.pt --wide --seed $S --actor-lr 3e-5 --p-hard 0.5 \
      --stand-frac 0.6 --near-prob 0.5 --close-pen 0.5 --close-T 0.6 --val-drives 48 --max-episodes 1500 \
      --out $OUT > train_v6_s$S.log 2>&1
  sleep 120; kill $MP 2>/dev/null
  echo "$(date) TRAINING SEED $S DONE"
done

for S in 0 1; do
  OUT=runs/gen2_v6; [ "$S" = 1 ] && OUT=runs/gen2_v6_s1
  R=results/v6/v6_s$S.txt
  {
    echo "===== attempt 6 seed $S: $(cat $OUT/bestval.json)"
    echo "----- TEST validation-selected, no filter";   python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --csv results/v6/s${S}_bestval.csv
    echo "----- TEST last, no filter";                  python eval_gen2.py --actor $OUT/actor_last.pt --maps $TEST --csv results/v6/s${S}_last.csv
    echo "----- TEST validation-selected, SOLO";        python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --no-opp
    echo "----- TEST validation-selected, filter v1";   python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --headway 0.3 --lat 0.055
    echo "----- TEST validation-selected, filter v2";   python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --headway 0.3 --lat 0.055 --version 2 --t-act 0.8 --clear 0.09
    echo "----- DIAG validation-selected";             python diag_g2.py --actor $OUT/actor_bestval.pt --csv results/v6/s${S}_diag_bestval.csv
    echo "----- DIAG last";                            python diag_g2.py --actor $OUT/actor_last.pt --csv results/v6/s${S}_diag_last.csv
  } > $R 2>&1
  echo "$(date) TESTS SEED $S DONE"
done
cd results && zip -qr ../v6_results.zip v6 && cd ..
zip -qj v6_results.zip runs/gen2_v6/{evals.csv,val_evals.csv,bestval.json,episodes.csv} 2>/dev/null
mkdir -p /tmp/v6s1 && cp runs/gen2_v6_s1/{evals.csv,val_evals.csv,bestval.json,episodes.csv} /tmp/v6s1/ 2>/dev/null
for f in /tmp/v6s1/*; do mv "$f" "/tmp/v6s1/s1_$(basename $f)"; done; zip -qj v6_results.zip /tmp/v6s1/* 2>/dev/null
echo "$(date) ALL V6 DONE"
