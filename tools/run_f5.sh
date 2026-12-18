#!/bin/bash
# Filter 5: filter 2 that does not wait behind a stationary car (shield5.py). No training.
# For every actor, v_pass is chosen on the 64 validation drives on V1/V2 (10, 15 or 20 cm/s; rule of pick_filter.py:
# most laps, then fewer departures, then fewer collisions, then the lower speed), then ONE test on H1-H6 (48 drives).
# Actors: Stage 3 runs A and B, seeds 0 and 1 (validation-selected, three opponents) and the best Stage 2 actor
# (attempt 5, seed 0, validation-selected, one opponent). Then videos of the 48 test drives of the seed-0 Stage 3 actors.
# usage: nohup ./tools/run_f5.sh > run_f5.log 2>&1 &
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1 TORCH_THREADS=1
TEST="map3 map5 map7 x6 z1 z8"; R=results/f5; mkdir -p $R
F5="--headway 0.3 --lat 0.055 --version 5 --t-act 0.8 --clear 0.09"
run_one () {   # $1 actor, $2 opponents, $3 tag
  V=$R/sel_$3.txt; : > $V
  for VP in 10 15 20; do
    echo -n "$VP " >> $V; python diag_g2.py --actor $1 --n-opp $2 $F5 --v-pass 0.$VP | grep "^===" >> $V
  done
  VB=$(python tools/pick_filter.py $V); echo "chosen v_pass 0.$VB" >> $V
  {
    echo "===== filter 5, actor $1, $2 opponent(s), v_pass 0.$VB m/s"
    echo "----- TEST no filter";              python eval_gen2.py --actor $1 --maps $TEST --n-opp $2
    echo "----- TEST filter 5";               python eval_gen2.py --actor $1 --maps $TEST --n-opp $2 $F5 --v-pass 0.$VB
    echo "----- TEST opponent-free, filter 5"; python eval_gen2.py --actor $1 --maps $TEST --no-opp $F5 --v-pass 0.$VB
    echo "----- DIAG filter 5";               python diag_g2.py --actor $1 --n-opp $2 $F5 --v-pass 0.$VB --csv $R/diag_$3.csv
  } > $R/test_$3.txt 2>&1
  echo "$(date) FILTER 5 $3 DONE (v_pass 0.$VB)"
}
run_one runs/gen3_A_s0/actor_bestval.pt 3 s3A_s0
run_one runs/gen3_B_s0/actor_bestval.pt 3 s3B_s0
until grep -q "ALL S3 SEED 1 DONE\|TESTS B SEED 1 DONE" run_s3_s1.log 2>/dev/null; do sleep 300; done
run_one runs/gen3_A_s1/actor_bestval.pt 3 s3A_s1
run_one runs/gen3_B_s1/actor_bestval.pt 3 s3B_s1
run_one runs/gen2_v5/actor_bestval.pt 1 s2_att5_s0
rm -f f5_results.zip; zip -qr f5_results.zip $R
echo "$(date) RESULTS F5 PACKED"
renice -n 15 $$ > /dev/null
for RUN in A B; do
  VB=$(grep "chosen v_pass" $R/sel_s3${RUN}_s0.txt | awk '{print $3}')
  python record_drives.py --actor runs/gen3_${RUN}_s0/actor_bestval.pt --set test --n-opp 3 $F5 --v-pass $VB
done
python render_drives.py "media/drives/gen3_*_s0_actor_bestval/test/3opp_filter5_*"
rm -f f5_media.zip; zip -qr f5_media.zip media/drives/gen3_*_s0_actor_bestval/test/3opp_filter5_*/index.csv media/drives/gen3_*_s0_actor_bestval/test/3opp_filter5_*/*_end.png
echo "$(date) ALL F5 DONE"
