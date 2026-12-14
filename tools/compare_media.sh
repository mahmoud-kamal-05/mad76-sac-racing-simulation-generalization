#!/bin/bash
# Six versions of every held-out test drive of the best Stage 2 actor (attempt 5, seed 0, validation-selected):
# no filter, throttle filter, throttle-and-steering filter, track-boundary filter, throttle + steering + track-boundary
# filter, and opponent-free; rendered with road edges and joined into side-by-side comparison videos.
# Waits until the extra Stage 2 tests have finished (they choose the horizon of the track-boundary filter).
# usage: nohup ./tools/compare_media.sh > compare_media.log 2>&1 &
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1
renice -n 15 $$ > /dev/null
until grep -q "ALL REAR FILTERS DONE" run_rear_filters.log 2>/dev/null; do sleep 300; done
HB=$(grep "chosen horizon" results/rear/filtersel_stage2.txt | awk '{print $3}'); HB=${HB:-8}
A=runs/gen2_v5/actor_bestval.pt; B=media/drives/gen2_v5_actor_bestval/test
F="--headway 0.3 --lat 0.055"
python record_drives.py --actor $A --set test $F
python record_drives.py --actor $A --set test $F --version 2 --t-act 0.8 --clear 0.09
python record_drives.py --actor $A --set test --version 3 --horizon $HB
python record_drives.py --actor $A --set test $F --version 4 --t-act 0.8 --clear 0.09 --horizon $HB
python record_drives.py --actor $A --set test --no-opp
python render_drives.py "$B/nofilter" --force
python render_drives.py "$B/filter_hw0.3_lat0.055" "$B/filter2" "$B/filter3_h$HB" "$B/filter4_h$HB" "$B/solo"
python tools/compare_videos.py --base $B --sets nofilter filter_hw0.3_lat0.055 filter2 filter3_h$HB filter4_h$HB solo --out media/compare/gen2_v5_actor_bestval
rm -f compare_stage2.zip; zip -qr compare_stage2.zip media/compare/gen2_v5_actor_bestval/index.csv $B/*/index.csv $B/*/*_end.png
echo "$(date) COMPARE STAGE 2 DONE"
