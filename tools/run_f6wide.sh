#!/bin/bash
# Step 1b: filter 6 with a wider view (the filter, not the actor, watches the opponents 0.50 m ahead and 0.15 m behind).
# Every actor keeps the filter-6 setting chosen for it in step 1 (results/f6/setting_*.txt); only --sense-wide is added.
# ONE test on H1-H6, the opponent-free control and the diagnostic; then videos and comparison videos.
# usage: nohup ./tools/run_f6wide.sh > run_f6wide.log 2>&1 &
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1 TORCH_THREADS=1
TEST="map3 map5 map7 x6 z1 z8"; R=results/f6w; mkdir -p $R
declare -A ACT=( [s3A_s0]="runs/gen3_A_s0/actor_bestval.pt 3" [s3B_s0]="runs/gen3_B_s0/actor_bestval.pt 3" [s3A_s1]="runs/gen3_A_s1/actor_bestval.pt 3"
                 [s3B_s1]="runs/gen3_B_s1/actor_bestval.pt 3" [s3F_s0]="runs/gen3_F_s0/actor_bestval.pt 3" [s2_att5_s0]="runs/gen2_v5/actor_bestval.pt 1"
                 [s2_att5_s1]="runs/gen2_v5_s1/actor_bestval.pt 1" )
one () {
  T=$1; set -- ${ACT[$T]}; A=$1; N=$2; F=results/f6/setting_$T.txt
  [ -f "$A" ] && [ -f "$F" ] || { echo "$(date) SKIP $T"; return; }
  grep -q "^----- DIAG" $R/test_$T.txt 2>/dev/null && [ -s $R/diag_$T.csv ] && { echo "$(date) $T already done"; return; }
  S="$(cat $F) --sense-wide"
  {
    echo "===== filter 6 with a wider view, actor $A, $N opponent(s): $S"
    echo "----- TEST filter 6 wide";               python eval_gen2.py --actor $A --maps $TEST --n-opp $N $S
    echo "----- TEST opponent-free, filter 6 wide"; python eval_gen2.py --actor $A --maps $TEST --no-opp $S
    echo "----- DIAG filter 6 wide";               python diag_g2.py --actor $A --n-opp $N $S --csv $R/diag_$T.csv
  } > $R/test_$T.txt 2>&1
  echo "$(date) FILTER 6 WIDE $T DONE"
}
# up to 4 actors at the same time (one thread each)
slot () { while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 60; done; }
for T in s3A_s0 s3B_s0 s3A_s1 s3B_s1 s3F_s0 s2_att5_s0 s2_att5_s1; do slot; one $T & done
wait
rm -f f6w_results.zip; zip -qr f6w_results.zip $R
echo "$(date) RESULTS F6W PACKED"
renice -n 15 $$ > /dev/null
for RUN in A B; do
  T=s3${RUN}_s0; A=runs/gen3_${RUN}_s0/actor_bestval.pt
  python record_drives.py --actor $A --set test --n-opp 3 $(cat results/f6/setting_$T.txt) --sense-wide
done
python render_drives.py "media/drives/gen3_*_s0_actor_bestval/test/3opp_filter6_*_wide"
for RUN in A B; do
  B=media/drives/gen3_${RUN}_s0_actor_bestval/test
  F6S=$(basename $(ls -d $B/3opp_filter6_* | grep -v _wide | head -1)); F6W=$(basename $(ls -d $B/3opp_filter6_*_wide | head -1))
  python tools/compare_videos.py --base $B --sets 3opp_nofilter $F6S $F6W --out media/compare_f6w/gen3_${RUN}_s0_actor_bestval
done
rm -f f6w_media.zip; zip -qr f6w_media.zip media/drives/gen3_*_s0_actor_bestval/test/3opp_filter6_*_wide/index.csv media/drives/gen3_*_s0_actor_bestval/test/3opp_filter6_*_wide/*_end.png media/compare_f6w/*/index.csv
echo "$(date) ALL F6W DONE"
