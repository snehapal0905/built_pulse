"""Per village result summary for the platform -> data/village_results.csv
Group B -> my model (v3, cut-off 0.41); Group A -> Karan's model (Branch A score>=0.5 + Branch B infill).
total_grids = village area / 300 m2 ; growth_pct = new-built patches / total_grids x 100 (as asked)."""
import sys, os, json, glob, pandas as pd, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(sys.path[0])
import app
from shapely.geometry import shape
from shapely.ops import transform
from pyproj import Transformer
fw = Transformer.from_crs('EPSG:4326', 'EPSG:32643', always_xy=True).transform
V = pd.read_csv('data/villages.csv', dtype={'code': str})
area = {str(f['properties']['code']): transform(fw, shape(f['geometry'])).area for f in json.load(open('data/villages.geojson'))['features']}
# fast index code -> v3 dir / karan dir
IV = {}
for d in app.v3_dirs():
    for c in pd.read_csv(d + 'outputs/scores_v3.csv', usecols=['id']).id.str[1:7].unique(): IV.setdefault(c, d)
IK = {}
for d in [app.K + '/slope8_karan/'] + sorted(glob.glob(app.K + '/karan_kA*/')) + glob.glob(app.RUNS + '/karan/*/'):
    if os.path.exists(d + 'dw_patches.geojson') and os.path.exists(d + 'scores_A.csv'):
        for f in json.load(open(d + 'dw_patches.geojson'))['features']: IK.setdefault(str(f['properties']['village_code']), d)
app.find_v3 = lambda c: IV.get(c); app.find_karan = lambda c: IK.get(c)
rows = []
for v in V.itertuples():
    tg = int(round(area[v.code] / 300)); r = dict(code=v.code, total_grids=tg, area_ha=round(area[v.code] / 1e4, 1))
    model = 'v3' if v.group in ('B', 'H') else 'karan'
    if model == 'v3' and v.code in IV:
        F, G = app.load_v3(v.code); f = F[F.flag == 1]
        types = f.pred_type; ha = f.ha if 'ha' in f else f.px * 0.01
        r.update(model='My model (v3)', candidates=len(F), flagged=len(f), new_built=int(types.isin(['new_built', 'barren_to_built']).sum()),
                 cleared=int((types == 'cleared').sum()), new_built_ha=round(float(ha[types != 'cleared'].sum()), 2), cleared_ha=round(float(ha[types == 'cleared'].sum()), 2))
    elif model == 'karan' and v.code in IK:
        P = app.load_karan(v.code); f = [p for p in P if p['flag'] == 1]
        r.update(model="Karan's model", candidates=len(P), flagged=len(f), new_built=sum(p['pred_type'] != 'cleared' for p in f),
                 cleared=sum(p['pred_type'] == 'cleared' for p in f), infill=sum(p['branch'].startswith('B') for p in f))
    else:
        r.update(model=None)
    if r.get('model'): r['growth_pct'] = round(100 * r['new_built'] / tg, 3)
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv('data/village_results.csv', index=False)
print(R.model.value_counts(dropna=False)); print(R.dropna(subset=['model']).describe().round(2).to_string())
