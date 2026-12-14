#!/bin/sh
# usage: run_groups.sh v3|karan   -- runs every batch in runplan/ for that model, skipping finished ones
K=/c/Users/Sneha/Downloads/wayanad_final/kerala_all; S=$K/scripts; KP=/c/Users/Sneha/Downloads/karan_repo/kb/pipeline
PL=/c/Users/Sneha/OneDrive/Desktop/Kerala_Change_Platform
cd $K
if [ "$1" = v3 ]; then
  for f in runplan/gB*.txt; do b=$(basename $f .txt)
    [ -f $b/outputs/village_stats.csv ] && { echo "$(date +%H:%M) $b already done"; continue; }
    echo "$(date +%H:%M) $b start"
    python -I $S/make_batch.py $b $(cat $f) > /dev/null
    mkdir -p $b/data
    for c in $(cat $f); do for t in batch0?/data/*-${c}_*.tif; do [ -f "$t" ] && cp -n "$t" $b/data/; done; done
    ( cd $b && python -I $S/extract_tiles.py > extract.log 2>&1 && python -I $S/candidates.py > cand.log 2>&1 &&
      python -I $S/ts_hilly.py . > ts.log 2>&1 && python -I $S/score_v3.py . > score.log 2>&1 &&
      python -I $S/village_stats.py . > stats.log 2>&1 ) && echo "$(date +%H:%M) $b DONE" || echo "$(date +%H:%M) $b FAILED"
  done
else
  for f in runplan/kA*.txt; do b=karan_$(basename $f .txt)
    [ -f $b/scores_A.csv ] && { echo "$(date +%H:%M) $b already done"; continue; }
    echo "$(date +%H:%M) $b start"; mkdir -p $b
    export GEE_PROJECT=dynamic-baseline VILLAGES=$(tr ' ' ',' < $f) OUT_DIR=$K/$b DW_MIN_PX=3
    ( cd $KP && python p1_dw_rule.py > $K/$b/run.log 2>&1 && python p2_infill_rule.py >> $K/$b/run.log 2>&1 &&
      python p3_features.py dw >> $K/$b/run.log 2>&1 && python $PL/karan_score.py >> $K/$b/run.log 2>&1 ) &&
      echo "$(date +%H:%M) $b DONE" || echo "$(date +%H:%M) $b FAILED"
  done
fi
echo "$(date +%H:%M) ALL FINISHED $1"
