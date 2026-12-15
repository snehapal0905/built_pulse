#!/bin/sh
# Logistic regression on Group A batches (runplan/kA*.txt). Resumable: skips finished batches and finished steps.
# Same as run_groups.sh karan, but uses the parallel feature step (logreg_p3_fast.py, checked identical to p3_features.py).
K=/c/Users/Sneha/Downloads/wayanad_final/kerala_all; KP=/c/Users/Sneha/Downloads/karan_repo/kb/pipeline
PL=/c/Users/Sneha/OneDrive/Desktop/Kerala_Change_Platform
cd $K
for f in runplan/kA*.txt; do b=karan_$(basename $f .txt)
  [ -f $b/scores_A.csv ] && { echo "$(date +%H:%M) $b already done"; continue; }
  echo "$(date +%H:%M) $b start"; mkdir -p $b
  export GEE_PROJECT=dynamic-baseline VILLAGES=$(tr ' ' ',' < $f) OUT_DIR=$K/$b DW_MIN_PX=3
  ( cd $KP &&
    { [ -f $K/$b/dw_patches.geojson ] || python p1_dw_rule.py >> $K/$b/run.log 2>&1; } &&
    { [ -f $K/$b/infill_patches.geojson ] || python p2_infill_rule.py >> $K/$b/run.log 2>&1; } &&
    { [ -f $K/$b/dw_features.csv ] || python $K/scripts/logreg_p3_fast.py dw >> $K/$b/run.log 2>&1; } &&
    python $PL/karan_score.py >> $K/$b/run.log 2>&1 ) &&
    echo "$(date +%H:%M) $b DONE $(python -c "import json;print(len(json.load(open('$b/dw_patches.geojson'))['features']),'A-patches',len(json.load(open('$b/infill_patches.geojson'))['features']),'infill')")" ||
    echo "$(date +%H:%M) $b FAILED"
done
echo "$(date +%H:%M) ALL FINISHED karan"
