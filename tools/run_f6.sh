#!/bin/bash
# Filter 6: predictive safety filter (shield6.py) = filter 5 + backup check. No training.
# Per actor: the setting is chosen on the 64 validation drives on V1/V2 among horizon 4 or 8 steps and opponent
# prediction on its own lateral offset ("own") or on every lane ("all"), coded 41, 42, 81, 82 for pick_filter.py
# (most laps, then fewer departures, then fewer collisions, then the lower code = shorter horizon, own lanes first).
# The passing speed of filter 5 is the one chosen for filter 5 (results/f5), 0.15 m/s where none was chosen.
# Then ONE test on H1-H6 (48 drives), the opponent-free control and the diagnostic; then videos.
# usage: nohup ./tools/run_f6.sh > run_f6.log 2>&1 &
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1 TORCH_THREADS=1
TEST="map3 map5 map7 x6 z1 z8"; R=results/f6; mkdir -p $R
F6="--headway 0.3 --lat 0.055 --version 6 --t-act 0.8 --clear 0.09 --backup 12"
vp_of () { f=results/f5/sel_$1.txt; if [ -f $f ]; then grep "chosen v_pass" $f | awk '{print $3}'; else echo 0.15; fi; }
run_one () {   # $1 actor, $2 opponents, $3 tag
  [ -f "$1" ] || { echo "$(date) SKIP $3 (no $1)"; return; }
  [ -f $R/setting_$3.txt ] && { echo "$(date) $3 already done"; return; }
  VP=$(vp_of $3); V=$R/sel_$3.txt; : > $V
  for C in 41 42 81 82; do
    H=${C:0:1}; L=own; [ "${C:1:1}" = 2 ] && L=all
    echo -n "$C " >> $V; python diag_g2.py --actor $1 --n-opp $2 $F6 --v-pass $VP --horizon $H --lanes $L | grep "^===" >> $V
  done
  CB=$(python tools/pick_filter.py $V); HB=${CB:0:1}; LB=own; [ "${CB:1:1}" = 2 ] && LB=all
  echo "chosen horizon $HB lanes $LB v_pass $VP" >> $V
  S="$F6 --v-pass $VP --horizon $HB --lanes $LB"
  {
    echo "===== filter 6, actor $1, $2 opponent(s), horizon $HB, lanes $LB, v_pass $VP"
    echo "----- TEST no filter";              python eval_gen2.py --actor $1 --maps $TEST --n-opp $2
    echo "----- TEST filter 6";               python eval_gen2.py --actor $1 --maps $TEST --n-opp $2 $S
    echo "----- TEST opponent-free, filter 6"; python eval_gen2.py --actor $1 --maps $TEST --no-opp $S
    echo "----- DIAG filter 6";               python diag_g2.py --actor $1 --n-opp $2 $S --csv $R/diag_$3.csv
  } > $R/test_$3.txt 2>&1
  echo "$S" > $R/setting_$3.txt
  echo "$(date) FILTER 6 $3 DONE (horizon $HB, lanes $LB, v_pass $VP)"
}
# up to 4 actors at the same time (one thread each); an actor whose setting file exists is already done and skipped
slot () { while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 60; done; }
slot; run_one runs/gen3_A_s0/actor_bestval.pt 3 s3A_s0 &
slot; run_one runs/gen3_B_s0/actor_bestval.pt 3 s3B_s0 &
slot; run_one runs/gen3_A_s1/actor_bestval.pt 3 s3A_s1 &
slot; run_one runs/gen3_B_s1/actor_bestval.pt 3 s3B_s1 &
slot; run_one runs/gen3_F_s0/actor_bestval.pt 3 s3F_s0 &
slot; run_one runs/gen2_v5/actor_bestval.pt 1 s2_att5_s0 &
slot; run_one runs/gen2_v5_s1/actor_bestval.pt 1 s2_att5_s1 &
wait
rm -f f6_results.zip; zip -qr f6_results.zip $R
echo "$(date) RESULTS F6 PACKED"
renice -n 15 $$ > /dev/null
for T in s3A_s0 s3B_s0 s3A_s1 s3B_s1; do
  RUN=${T:2:1}; SD=${T:5:1}; A=runs/gen3_${RUN}_s${SD}/actor_bestval.pt
  python record_drives.py --actor $A --set test --n-opp 3 $(cat $R/setting_$T.txt)
done
python render_drives.py "media/drives/gen3_*_actor_bestval/test/3opp_filter6_*"
for RUN in A B; do
  B=media/drives/gen3_${RUN}_s0_actor_bestval/test
  F5=$(basename $(ls -d $B/3opp_filter5_* | head -1)); F6S=$(basename $(ls -d $B/3opp_filter6_* | head -1))
  python tools/compare_videos.py --base $B --sets 3opp_nofilter $F5 $F6S --out media/compare_f6/gen3_${RUN}_s0_actor_bestval
done
rm -f f6_media.zip; zip -qr f6_media.zip media/drives/gen3_*_actor_bestval/test/3opp_filter6_*/index.csv media/drives/gen3_*_actor_bestval/test/3opp_filter6_*/*_end.png media/compare_f6/*/index.csv
echo "$(date) ALL F6 DONE"
