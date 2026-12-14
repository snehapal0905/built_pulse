#!/bin/sh
# NO-DOWNLOAD version of run_batch.sh: everything is computed on GEE; only patch lists/numbers come back.
# usage: run_batch_gee.sh <batch_dir> codes...      (checked = same patches/flags as run_batch.sh on 3 villages)
set -e
S=/c/Users/Sneha/Downloads/wayanad_final/kerala_all/scripts; B=$1; shift
python -I $S/make_batch.py $B "$@" > /dev/null
cd $B
python -I $S/cand_gee.py > cand.log 2>&1
python -I $S/ts_hilly.py . > ts.log 2>&1
python -I $S/score_v3.py . > score.log 2>&1
python -I $S/village_stats_gee.py . > stats.log 2>&1
echo BATCH DONE $B
