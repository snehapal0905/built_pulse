"""Uniform count: every flagged patch converted to 300 m2 units (unit count = patch area / 300 m2).
Adds new_built_300 / cleared_300 to data/village_results.csv. Same patches, flags and types as build_summary.py."""
import os, sys, glob, json, pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(sys.path[0])
import app
from shapely.geometry import shape
from shapely.ops import transform
from pyproj import Transformer
fw = Transformer.from_crs('EPSG:4326', 'EPSG:32643', always_xy=True).transform
R = pd.read_csv('data/village_results.csv', dtype={'code': str})
# Logistic regression: same dir precedence as build_summary
IK = {}
for d in [app.K + '/slope8_karan/'] + sorted(glob.glob(app.K + '/karan_kA*/')) + glob.glob(app.RUNS + '/karan/*/'):
    if os.path.exists(d + 'dw_patches.geojson') and os.path.exists(d + 'scores_A.csv'):
        for f in json.load(open(d + 'dw_patches.geojson'))['features']: IK.setdefault(str(f['properties']['village_code']), d)
        if os.path.exists(d + 'infill_patches.geojson'):
            for f in json.load(open(d + 'infill_patches.geojson'))['features']: IK.setdefault(str(f['properties'].get('village_code')), d)
NB, CL = {}, {}
for d in set(IK.values()):
    A = pd.read_csv(d + 'scores_A.csv').set_index('id').score
    for f in json.load(open(d + 'dw_patches.geojson'))['features']:
        q = f['properties']; c = str(q['village_code'])
        if IK.get(c) != d or not (float(A.get(q['id'], np.nan)) >= 0.5): continue
        a = transform(fw, shape(f['geometry'])).area
        if q.get('now_after', 1) < 0.35: CL[c] = CL.get(c, 0) + a
        else: NB[c] = NB.get(c, 0) + a
    if os.path.exists(d + 'infill_patches.geojson'):
        for f in json.load(open(d + 'infill_patches.geojson'))['features']:
            c = str(f['properties'].get('village_code'))
            if IK.get(c) == d: NB[c] = NB.get(c, 0) + transform(fw, shape(f['geometry'])).area
lr = R.model == 'Logistic regression'; rf = R.model == 'Random Forest ensemble v3'
R.loc[lr, 'new_built_300'] = R.loc[lr, 'code'].map(lambda c: round(NB.get(c, 0) / 300))
R.loc[lr, 'cleared_300'] = R.loc[lr, 'code'].map(lambda c: round(CL.get(c, 0) / 300))
R.loc[rf, 'new_built_300'] = (R.loc[rf, 'new_built_ha'].fillna(0) * 1e4 / 300).round()
R.loc[rf, 'cleared_300'] = (R.loc[rf, 'cleared_ha'].fillna(0) * 1e4 / 300).round()
m = R.model.notna(); R.loc[m, 'growth_300_pct'] = (100 * R.loc[m, 'new_built_300'] / R.loc[m, 'total_grids']).round(4)
R.to_csv('data/village_results.csv', index=False)
x = R[m]; print(x.groupby('model')[['new_built', 'new_built_300', 'cleared', 'cleared_300']].sum())
print('units < patches (should be 0):', int((x.new_built_300 < x.new_built).sum()), int((x.cleared_300 < x.cleared).sum()))
print('growth_300 max', x.growth_300_pct.max())
