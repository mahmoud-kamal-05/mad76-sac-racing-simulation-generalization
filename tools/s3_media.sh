#!/bin/bash
# Pictures and videos of Stage 3 for the thesis: BEFORE training (the two starting actors with three opponents)
# and AFTER training (validation-selected and last actors). Runs niced, next to the training.
#   ./tools/s3_media.sh before          (once, now)
#   ./tools/s3_media.sh after 0         (after "ALL S3 SEED 0 DONE"; seed as second argument)
#   RUNS=S ZTAG=_shield ./tools/s3_media.sh after 0     (only the shielded-training run S)
MODE=$1; S=${2:-0}
cd ~/mad76_rl && source .venv/bin/activate
export EXTRA_MAPS=1 EXTRA_X=1
renice -n 15 $$ > /dev/null
TRAINV="--maps mad76 map4 newmap x5 --video-map newmap"; TESTV="--maps map3 map7 x6 z8 --video-map map7"

pics () {   # $1 actor, $2 folder name: monitoring pictures + video on training/validation maps and on test maps
  for K in "" _test; do
    D=runs/$2$K; mkdir -p $D; cp $1 $D/actor_ep0.pt
    if [ -z "$K" ]; then V=$TRAINV; else V=$TESTV; fi
    python live_media_g2.py --run-dir $D $V --n-opp 3 --once
  done
}
drives () { # $1 actor, then extra options: record the 48 test drives with three opponents and render them
  A=$1; shift
  python record_drives.py --actor $A --set test --n-opp 3 "$@"
}

if [ "$MODE" = before ]; then
  pics runs/gen2_v5/actor_bestval.pt gen3_before_A
  pics runs/gen2_v6x/actor_bestval.pt gen3_before_B
  drives runs/gen2_v5/actor_bestval.pt
  drives runs/gen2_v6x/actor_bestval.pt
  python render_drives.py "media/drives/gen2_v5_actor_bestval/test/3opp_*" "media/drives/gen2_v6x_actor_bestval/test/3opp_*"
  Z=s3_media_before.zip; rm -f $Z
  zip -qr $Z runs/gen3_before_*/history media/drives/gen2_v5_actor_bestval/test/3opp_*/{index.csv,*_end.png} \
                media/drives/gen2_v6x_actor_bestval/test/3opp_*/{index.csv,*_end.png}
  echo "$(date) S3 MEDIA BEFORE DONE"
else
  for RUN in ${RUNS:-A B}; do
    OUT=runs/gen3_${RUN}_s$S
    for CK in bestval last; do pics $OUT/actor_$CK.pt gen3_after_${RUN}_s${S}_$CK; done
    drives $OUT/actor_bestval.pt; drives $OUT/actor_last.pt
    HB=$(grep "chosen horizon" results/s3/filtersel_${RUN}_s$S.txt | awk '{print $3}'); HB=${HB:-12}
    drives $OUT/actor_bestval.pt --headway 0.3 --lat 0.055
    drives $OUT/actor_bestval.pt --headway 0.3 --lat 0.055 --version 2 --t-act 0.8 --clear 0.09
    drives $OUT/actor_bestval.pt --version 3 --horizon $HB
    drives $OUT/actor_bestval.pt --version 4 --headway 0.3 --lat 0.055 --t-act 0.8 --clear 0.09 --horizon $HB
    python record_drives.py --actor $OUT/actor_bestval.pt --set test --no-opp
    BD=media/drives/gen3_${RUN}_s${S}_actor_bestval/test
    python render_drives.py "media/drives/gen3_${RUN}_s${S}_actor_*/test/3opp_*" "$BD/solo"
    python tools/compare_videos.py --base $BD --sets 3opp_nofilter 3opp_filter_hw0.3_lat0.055 3opp_filter2 3opp_filter3_h$HB 3opp_filter4_h$HB solo \
           --out media/compare/gen3_${RUN}_s${S}_actor_bestval
  done
  Z=s3_media_after_s$S${ZTAG}.zip; rm -f $Z; L=""
  for RUN in ${RUNS:-A B}; do
    L="$L runs/gen3_after_${RUN}_s${S}_*/history media/drives/gen3_${RUN}_s${S}_actor_*/test/*/index.csv media/drives/gen3_${RUN}_s${S}_actor_*/test/*/*_end.png media/compare/gen3_${RUN}_s${S}_actor_bestval/index.csv"
  done
  zip -qr $Z $L
  echo "$(date) S3 MEDIA AFTER SEED $S DONE"
fi
