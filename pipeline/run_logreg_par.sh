#!/bin/sh
# Parallel-safe Logistic regression Group A runner.  usage: run_logreg_par.sh <gee_project> <profile_dir|-> <fwd|rev>
# Two copies (two GEE accounts) can run together: each batch is claimed with an atomic lock dir, one goes forward, one backward.
K=/c/Users/Sneha/Downloads/wayanad_final/kerala_all; KP=/c/Users/Sneha/Downloads/karan_repo/kb/pipeline
PL=/c/Users/Sneha/OneDrive/Desktop/Kerala_Change_Platform
PROJ=$1; PROF=$2; ORD=$3; cd $K
[ "$PROF" != "-" ] && export USERPROFILE="$PROF"
L=$(ls runplan/kA*.txt); [ "$ORD" = rev ] && L=$(ls runplan/kA*.txt | sort -r)
for f in $L; do b=karan_$(basename $f .txt)
  [ -f $b/scores_A.csv ] && continue
  mkdir $b.lock 2>/dev/null || { echo "$(date +%H:%M) $b taken by other runner"; continue; }
  echo "$(date +%H:%M) $b start [$PROJ]"; mkdir -p $b
  export GEE_PROJECT=$PROJ VILLAGES=$(tr ' ' ',' < $f) OUT_DIR=$K/$b DW_MIN_PX=3
  ( cd $KP &&
    { [ -f $K/$b/dw_patches.geojson ] || python p1_dw_rule.py >> $K/$b/run.log 2>&1; } &&
    { [ -f $K/$b/infill_patches.geojson ] || python p2_infill_rule.py >> $K/$b/run.log 2>&1; } &&
    { [ -f $K/$b/dw_features.csv ] || python $K/scripts/logreg_p3_fast.py dw >> $K/$b/run.log 2>&1; } &&
    python $PL/karan_score.py >> $K/$b/run.log 2>&1 ) &&
    echo "$(date +%H:%M) $b DONE [$PROJ] $(python -c "import json;print(len(json.load(open('$b/dw_patches.geojson'))['features']),'A-patches',len(json.load(open('$b/infill_patches.geojson'))['features']),'infill')")" ||
    echo "$(date +%H:%M) $b FAILED [$PROJ]"
  rmdir $b.lock
done
echo "$(date +%H:%M) ALL FINISHED [$PROJ]"
