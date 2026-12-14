"""Compare GEE candidates vs local candidates for the same villages. usage: cmp_gee.py <local_dir> <gee_dir>"""
import sys, json, pandas as pd, numpy as np
from shapely.geometry import shape
L0 = pd.read_csv(sys.argv[1] + '/outputs/cands.csv'); G = pd.read_csv(sys.argv[2] + '/outputs/cands.csv')
L = L0[L0.village.isin(G.village)]
gl = {f['properties']['id']: shape(f['geometry']) for f in json.load(open(sys.argv[1] + '/outputs/cands.geojson'))['features']}
gg = {f['properties']['id']: shape(f['geometry']) for f in json.load(open(sys.argv[2] + '/outputs/cands.geojson'))['features']}
from shapely.strtree import STRtree
ids = list(gg); tree = STRtree([gg[i] for i in ids]); m = []
for r in L.itertuples():
    a = gl[r.id]; best, bi = 0, None
    for j in tree.query(a):
        b = gg[ids[j]]; iou = a.intersection(b).area / a.union(b).area
        if iou > best: best, bi = iou, ids[j]
    m.append((r.id, bi, best))
M = pd.DataFrame(m, columns=['lid', 'gid', 'iou'])
print('villages', sorted(G.village.unique())); print('patches  local', len(L), ' gee', len(G))
print('same shape (IoU>0.99):', (M.iou > .99).sum(), '| overlap but different:', ((M.iou > 0) & (M.iou <= .99)).sum(), '| local-only:', (M.iou == 0).sum())
X = M[M.iou > .99].merge(L, left_on='lid', right_on='id').merge(G, left_on='gid', right_on='id', suffixes=('_l', '_g'))
print('px equal:', (X.px_l == X.px_g).mean().round(3))
F = [c for c in G.columns if c not in ('id', 'village', 'lon', 'lat', 'px', 'drift')]
print('max abs difference per feature (matched patches):')
print(pd.Series({c: float(np.nanmax(np.abs(X[c + '_l'] - X[c + '_g']))) for c in F}).round(4).to_string())
M.to_csv(sys.argv[2] + '/outputs/match.csv', index=False)
