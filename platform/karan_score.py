"""Karan Branch A scoring block (same as run_plain_model.sh). Run with cwd = karan pipeline dir, OUT_DIR set."""
import os, json, sys, pandas as pd
sys.path.insert(0, '.'); from l1_model import prep, score, load
O = os.environ['OUT_DIR']
pa = pd.DataFrame([f['properties'] for f in json.load(open(f'{O}/dw_patches.geojson'))['features']])
x = prep(pd.read_csv(f'{O}/dw_features.csv').merge(pa[['id', 'area_m2']], on='id'))
x['score'] = score(x, load()); x[['id', 'area_m2', 'score']].round(3).to_csv(f'{O}/scores_A.csv', index=False)
print('Branch A scored', len(x))
