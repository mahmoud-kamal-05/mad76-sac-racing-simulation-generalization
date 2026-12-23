#!/bin/bash
# Final test on fresh tracks (thesis Section "Final Test on Fresh Tracks"). No training.
# Eight tracks of different styles are generated from fixed seeds (tools/make_fresh_tracks.py) right before the test; they were never
# plotted or driven before. Every system below was fixed before; each is tested ONCE, 8 starts per track (64 drives),
# exactly as on H1-H6, so the two results can be compared directly.
# usage: nohup ./tools/run_fresh.sh > run_fresh.log 2>&1 &
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1 FRESH=1 TORCH_THREADS=1
[ -f data/fresh/f8_params.mat ] || python tools/make_fresh_tracks.py
FR="f1 f2 f3 f4 f5 f6 f7 f8"; R=results/fresh; mkdir -p $R
F2="--headway 0.3 --lat 0.055 --version 2 --t-act 0.8 --clear 0.09"
F5="--headway 0.3 --lat 0.055 --version 5 --t-act 0.8 --clear 0.09 --v-pass $(grep 'chosen v_pass' results/f5/sel_s3A_s0.txt | awk '{print $3}')"
F6=$(cat results/f6/setting_s3A_s0.txt); F7=$(cat results/f7/setting_s3A_s0.txt)
ev () { echo "----- $1"; shift; python eval_gen2.py --maps $FR "$@"; }
one () {   # $1 tag, rest: commands
  T=$1; shift; [ -s $R/$T.txt ] && return
  "$@" > $R/$T.txt 2>&1; echo "$(date) FRESH $T DONE"
}
slot () { while [ $(jobs -rp | wc -l) -ge 4 ]; do sleep 60; done; }
gen () {
  ev "No-Position + Random-Start + Multi-Map, seeds 0-2 (last), opponent-free" --actor runs/gen_B/actor_last.pt --no-opp
  ev "seed 1" --actor runs/gen_B_s1/actor_last.pt --no-opp; ev "seed 2" --actor runs/gen_B_s2/actor_last.pt --no-opp; }
s2 () {
  ev "Stage 2 attempt 5 s0, one opponent, no filter" --actor runs/gen2_v5/actor_bestval.pt --n-opp 1
  ev "Stage 2 attempt 5 s0, one opponent, filter 2" --actor runs/gen2_v5/actor_bestval.pt --n-opp 1 $F2
  ev "Stage 2 attempt 5 s0, opponent-free" --actor runs/gen2_v5/actor_bestval.pt --no-opp; }
s3 () {
  A=runs/gen3_A_s0/actor_bestval.pt
  ev "Stage 3 Baseline s0, three opponents, no filter" --actor $A --n-opp 3
  ev "Stage 3 Baseline s0, filter 5" --actor $A --n-opp 3 $F5
  ev "Stage 3 Baseline s0, filter 6" --actor $A --n-opp 3 $F6
  ev "Stage 3 Baseline s0, filter 7" --actor $A --n-opp 3 $F7
  ev "Stage 3 Baseline s0, opponent-free" --actor $A --no-opp; }
fin () {
  for RUN in GA GS; do A=runs/gen3_${RUN}_s0/actor_bestval.pt
    ev "final run $RUN s0, three opponents, no filter" --actor $A --n-opp 3
    ev "final run $RUN s0, filter 7" --actor $A --n-opp 3 $F7
    ev "final run $RUN s0, opponent-free" --actor $A --no-opp
  done; }
slot; one gen gen & slot; one stage2 s2 & slot; one stage3 s3 & slot; one final fin &
wait
rm -f fresh_results.zip; zip -qr fresh_results.zip $R data/fresh
echo "$(date) RESULTS FRESH PACKED"
# videos and end pictures of every drive on the fresh tracks, for the main systems
renice -n 15 $$ > /dev/null
python record_drives.py --actor runs/gen_B/actor_last.pt --set fresh --no-opp
python record_drives.py --actor runs/gen2_v5/actor_bestval.pt --set fresh --n-opp 1
A=runs/gen3_A_s0/actor_bestval.pt
python record_drives.py --actor $A --set fresh --n-opp 3
python record_drives.py --actor $A --set fresh --n-opp 3 $F6
python record_drives.py --actor $A --set fresh --n-opp 3 $F7
for RUN in GA GS; do
  python record_drives.py --actor runs/gen3_${RUN}_s0/actor_bestval.pt --set fresh --n-opp 3
  python record_drives.py --actor runs/gen3_${RUN}_s0/actor_bestval.pt --set fresh --n-opp 3 $F7
done
python render_drives.py "media/drives/*/fresh/*"
rm -f fresh_media.zip; zip -qr fresh_media.zip media/drives/*/fresh/*/index.csv media/drives/*/fresh/*/*_end.png
echo "$(date) ALL FRESH DONE"
