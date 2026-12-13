#!/bin/bash
# Stage 2, extra evaluation (rules in Chapter 3, fixed before running):
#  1. horizon of the track-boundary filter chosen once on V1/V2 with the best Stage 2 actor (attempt 5, seed 0, validation-selected)
#  2. all 23 Stage 2 actors on the 48 test drives: rear-axle violations without a filter, with filter 3 and filter 4, and opponent-free
#  3. the overtaking drive on H1 (attempt 4, drive 7) recorded and rendered with filters 3 and 4
#  4. the key videos rendered again with road edges and rear-axle marking
# Runs at low priority next to the Stage 3 training.   usage: nohup ./tools/run_rear_filters.sh > run_rear_filters.log 2>&1 &
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1
renice -n 15 $$ > /dev/null
R=results/rear; mkdir -p $R
V=$R/filtersel_stage2.txt; : > $V
for H in 8 12 16; do echo -n "$H " >> $V; python diag_g2.py --actor runs/gen2_v5/actor_bestval.pt --version 3 --horizon $H | grep "^===" >> $V; done
HB=$(python tools/pick_filter.py $V); echo "chosen horizon $HB" >> $V; echo "$(date) horizon $HB chosen"

# 3 + 4 first (short)
A4=runs/gen2_v4/actor_bestval.pt
python record_drives.py --actor $A4 --set test --version 3 --horizon $HB
python record_drives.py --actor $A4 --set test --version 4 --headway 0.3 --lat 0.055 --t-act 0.8 --clear 0.09 --horizon $HB
python render_drives.py "media/drives/gen2_v4_actor_bestval/test/nofilter" "media/drives/gen2_v4_actor_bestval/test/filter_hw0.3_lat0.055" \
       "media/drives/gen2_v4_actor_bestval/test/filter3_h$HB" "media/drives/gen2_v4_actor_bestval/test/filter4_h$HB" --pick map3:7 --force
python tools/publish_videos.py --repo ~/mad76-github --zips /tmp/unused --no-zips --rerender > $R/keyvideos.log 2>&1
echo "$(date) EXACT DRIVE AND KEY VIDEOS DONE"

# 2 all 23 actors
python tools/test_speeds.py --out $R/nofilter > $R/nofilter.log 2>&1;              echo "$(date) NO FILTER DONE"
python tools/test_speeds.py --no-opp --out $R/opponent_free > $R/opponent_free.log 2>&1; echo "$(date) OPPONENT-FREE DONE"
python tools/test_speeds.py --filter 3 --horizon $HB --out $R/filter3 > $R/filter3.log 2>&1; echo "$(date) FILTER 3 DONE"
python tools/test_speeds.py --filter 4 --horizon $HB --out $R/filter4 > $R/filter4.log 2>&1; echo "$(date) FILTER 4 DONE"

rm -f rear_filters_results.zip
zip -qr rear_filters_results.zip $R media/drives/gen2_v4_actor_bestval/test/*/map3_drive07* \
    media/drives/gen2_v4_actor_bestval/test/*/index.csv ~/mad76-github/assets/videos/drives/README.md
echo "$(date) ALL REAR FILTERS DONE"
