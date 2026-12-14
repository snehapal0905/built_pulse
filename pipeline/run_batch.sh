#!/bin/sh
# usage: run_batch.sh <batch_dir> codes...
set -e
S=/c/Users/Sneha/Downloads/wayanad_final/kerala_all/scripts; B=$1; shift
python -I $S/make_batch.py $B "$@"
cd $B
python -I $S/extract_tiles.py > extract.log 2>&1
python -I $S/candidates.py > cand.log 2>&1
python -I $S/ts_hilly.py . > ts.log 2>&1
python -I $S/score_v3.py . > score.log 2>&1
python -I $S/village_stats.py . > stats.log 2>&1
echo BATCH DONE $B
