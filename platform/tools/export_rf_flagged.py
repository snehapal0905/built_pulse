"""Export Random Forest ensemble v3 flagged patches WITH change type, one geojson per batch, for built_pulse/results.
Group B: gB01..gB12 (runplan lists) + groupB_other (B villages run outside those batches). Hilly: hilly_flagged.geojson.
Same patches, flags and types as data/village_results.csv (app.load_v3)."""
import os, sys, glob, json, pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(sys.path[0])
import app
from shapely.geometry import shape
from shapely.ops import transform
from pyproj import Transformer
fw = Transformer.from_crs('EPSG:4326', 'EPSG:32643', always_xy=True).transform
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
RUN = 'C:/Users/Sneha/Downloads/wayanad_final/kerala_all/runplan'
V = pd.read_csv('data/villages.csv', dtype={'code': str}).set_index('code')
R = pd.read_csv('data/village_results.csv', dtype={'code': str}).set_index('code')
done = set(R[R.model == 'Random Forest ensemble v3'].index)
# fast index (same as build_summary)
IV = {}
for d in app.v3_dirs():
    for c in pd.read_csv(d + 'outputs/scores_v3.csv', usecols=['id']).id.str[1:7].unique(): IV.setdefault(c, d)
app.find_v3 = lambda c: IV.get(c)
groups = {}
for f in sorted(glob.glob(RUN + '/gB*.txt')):
    groups[os.path.basename(f)[:-4]] = [c for c in open(f).read().split() if c in done]
inb = {c for v in groups.values() for c in v}
groups['groupB_other'] = sorted(c for c in done if V.loc[c, 'group'] == 'B' and c not in inb)
groups['hilly'] = sorted(c for c in done if V.loc[c, 'group'] == 'H')
TYPE = {'new_built': 'new_built', 'barren_to_built': 'new_built', 'cleared': 'cleared'}
tot = {}
for name, codes in groups.items():
    feats = []
    for c in codes:
        if c not in IV: continue
        F, G = app.load_v3(c); f = F[F.flag == 1]
        for r in f.itertuples():
            g = G.get(r.id)
            if g is None: continue
            feats.append(dict(type='Feature', geometry=g, properties=dict(
                id=r.id, village_code=c, village=V.loc[c, 'name'], district=V.loc[c, 'district'], group=V.loc[c, 'group'],
                model='Random Forest ensemble v3', score=round(float(r.score), 4), rf5=round(float(r.rf5), 4), ts=round(float(r.ts), 4),
                et32=round(float(r.et32), 4), change_type=TYPE.get(r.pred_type, r.pred_type), model_type=r.pred_type,
                area_m2=round(transform(fw, shape(g)).area, 1), lon=round(float(r.lon), 6), lat=round(float(r.lat), 6))))
    fn = 'hilly_flagged.geojson' if name == 'hilly' else f'{name}_flagged.geojson'
    sub = os.path.join(OUT, 'hilly_rf_ensemble_v3' if name == 'hilly' else 'groupB_rf_ensemble_v3'); os.makedirs(sub, exist_ok=True)
    json.dump(dict(type='FeatureCollection', features=feats), open(os.path.join(sub, fn), 'w'))
    n = pd.Series([x['properties']['change_type'] for x in feats]).value_counts().to_dict()
    tot[name] = (len(codes), len(feats), n); print(name, len(codes), 'villages', len(feats), 'patches', n)
# check against village_results
x = R.loc[sorted(done)]
print('CHECK results csv: new_built', int(x.new_built.sum()), 'cleared', int(x.cleared.sum()), 'villages', len(x))
print('CHECK exported   : new_built', sum(v[2].get('new_built', 0) for v in tot.values()), 'cleared', sum(v[2].get('cleared', 0) for v in tot.values()), 'villages', sum(v[0] for v in tot.values()))
