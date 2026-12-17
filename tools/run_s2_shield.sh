#!/bin/bash
# Stage 2, seventh attempt: shielded training. Same as attempt 5 (start: attempt 4, validation-selected actor; one
# opponent; time-to-contact penalty; 1,500 episodes; seeds 0 and 1), but the throttle-and-steering filter is active
# while the agent learns; a corrected step costs 0.5 times the size of the correction (at most 1) and the replay buffer
# stores the actor's own action. Evaluation, validation and checkpoint selection run WITHOUT the filter.
# Tests as for attempt 5, plus filters 3 and 4 with the Stage 2 horizon (8); then pictures and videos.
# usage: nohup ./tools/run_s2_shield.sh > run_s2_shield.log 2>&1 &
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1 TORCH_THREADS=1
TEST="map3 map5 map7 x6 z1 z8"; R=results/v7; mkdir -p $R
F1="--headway 0.3 --lat 0.055"; F2="$F1 --version 2 --t-act 0.8 --clear 0.09"; HB=8
for S in 0 1; do
  OUT=runs/gen2_v7; [ "$S" = 1 ] && OUT=runs/gen2_v7_s1
  python live_media_g2.py --run-dir $OUT --maps mad76 map4 newmap x5 --video-map newmap > $R/media_s$S.log 2>&1 &
  MP=$!
  echo "$(date) shielded training, Stage 2 attempt 7 seed $S -> $OUT"
  python train_gen2.py --init-actor runs/gen2_v4/actor_bestval.pt --seed $S --actor-lr 3e-5 --p-hard 0.5 \
      --stand-frac 0.6 --near-prob 0.5 --close-pen 0.5 --close-T 0.6 --val-drives 48 --max-episodes 1500 \
      --shield-train 2 --shield-pen 0.5 --out $OUT > train_v7_s$S.log 2>&1
  sleep 120; kill $MP 2>/dev/null
  echo "$(date) TRAINING SEED $S DONE"
  {
    echo "===== attempt 7 (shielded training) seed $S: $(cat $OUT/bestval.json)"
    echo "----- TEST validation-selected, no filter";     python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --csv $R/s${S}_bestval.csv
    echo "----- TEST last, no filter";                    python eval_gen2.py --actor $OUT/actor_last.pt --maps $TEST --csv $R/s${S}_last.csv
    echo "----- TEST validation-selected, opponent-free"; python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --no-opp
    echo "----- TEST last, opponent-free";               python eval_gen2.py --actor $OUT/actor_last.pt --maps $TEST --no-opp
    echo "----- TEST validation-selected, filter 1";     python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST $F1
    echo "----- TEST validation-selected, filter 2";     python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST $F2
    echo "----- TEST validation-selected, filter 3";     python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST --version 3 --horizon $HB
    echo "----- TEST validation-selected, filter 4";     python eval_gen2.py --actor $OUT/actor_bestval.pt --maps $TEST $F1 --version 4 --t-act 0.8 --clear 0.09 --horizon $HB
    echo "----- DIAG validation-selected";              python diag_g2.py --actor $OUT/actor_bestval.pt --csv $R/s${S}_diag_bestval.csv
    echo "----- DIAG last";                             python diag_g2.py --actor $OUT/actor_last.pt --csv $R/s${S}_diag_last.csv
  } > $R/v7_s$S.txt 2>&1
  echo "$(date) TESTS SEED $S DONE"
  mkdir -p $R/train_s$S && cp $OUT/{evals.csv,val_evals.csv,bestval.json,episodes.csv,progress.json,shield.csv} $R/train_s$S/ 2>/dev/null
  cp -r $OUT/history $R/train_s$S/ 2>/dev/null
done
rm -f v7_results.zip; zip -qr v7_results.zip $R train_v7_s0.log train_v7_s1.log
echo "$(date) RESULTS V7 PACKED"

# pictures and videos after training: validation-selected actors, all 48 test drives in six versions, comparison videos
renice -n 15 $$ > /dev/null
for S in 0 1; do
  OUT=runs/gen2_v7; [ "$S" = 1 ] && OUT=runs/gen2_v7_s1
  A=$OUT/actor_bestval.pt; N=$(basename $OUT); B=media/drives/${N}_actor_bestval/test
  python record_drives.py --actor $A --set test
  python record_drives.py --actor $OUT/actor_last.pt --set test
  python record_drives.py --actor $A --set test $F1
  python record_drives.py --actor $A --set test $F2
  python record_drives.py --actor $A --set test --version 3 --horizon $HB
  python record_drives.py --actor $A --set test $F1 --version 4 --t-act 0.8 --clear 0.09 --horizon $HB
  python record_drives.py --actor $A --set test --no-opp
  python render_drives.py "media/drives/${N}_actor_*/test/*"
  python tools/compare_videos.py --base $B --sets nofilter filter_hw0.3_lat0.055 filter2 filter3_h$HB filter4_h$HB solo --out media/compare/${N}_actor_bestval
done
rm -f v7_media.zip; zip -qr v7_media.zip media/drives/gen2_v7*_actor_*/test/*/index.csv media/drives/gen2_v7*_actor_*/test/*/*_end.png media/compare/gen2_v7*_actor_bestval/index.csv
echo "$(date) ALL V7 DONE"
