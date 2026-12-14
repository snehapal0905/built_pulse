"""Monthly time-series features for NEW villages (same method as v4/ts/ts_extract.py + ts_features.py).
usage: python ts_for_new.py <folder>   where <folder>/outputs/cands.csv and cands.geojson come from the usual pipeline
(make_villages.py -> extract.py -> candidates.py, e.g. copy the v4/thr5 scripts).
-> <folder>/outputs/ts_raw.csv and ts_features.csv (key = id)"""
import os, sys, json, ee, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
ee.Initialize(project='dynamic-baseline')
O = os.path.join(sys.argv[1], 'outputs'); PT = os.path.join(O, 'ts_parts'); os.makedirs(PT, exist_ok=True)
A = pd.read_csv(os.path.join(O, 'cands.csv')); A['key'] = A.id
G = {f['properties']['id']: f['geometry'] for f in json.load(open(os.path.join(O, 'cands.geojson')))['features']}
MONTHS = [f'{y}-{m:02d}' for y, m in [(2024, 10), (2024, 11), (2024, 12)] + [(2025, m) for m in range(1, 13)] + [(2026, m) for m in range(1, 6)]]
CS = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
def month_img(mo, region):
    s = ee.Date(mo + '-01'); e = s.advance(1, 'month')
    s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region).filterDate(s, e).linkCollection(CS, ['cs_cdf']) \
        .map(lambda im: im.updateMask(im.select('cs_cdf').gte(0.6)).select(['B2', 'B3', 'B4', 'B8', 'B11']).divide(10000))
    m = s2.median()
    ndvi = m.normalizedDifference(['B8', 'B4']).rename('ndvi')
    bsi = m.expression('((b11+b4)-(b8+b2))/((b11+b4)+(b8+b2))', {'b11': m.select('B11'), 'b4': m.select('B4'), 'b8': m.select('B8'), 'b2': m.select('B2')}).rename('bsi')
    br = m.select(['B2', 'B3', 'B4']).reduce(ee.Reducer.mean()).rename('bright')
    clear = m.select('B4').mask().rename('clear').unmask(0)
    s1 = ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(region).filterDate(s, e).filter(ee.Filter.eq('instrumentMode', 'IW')) \
        .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH')).select(['VV', 'VH'])
    s1m = ee.Image(ee.Algorithms.If(s1.size().gt(0), s1.median(), ee.Image.constant([0, 0]).rename(['VV', 'VH']).updateMask(0)))
    return ee.Image.cat([ndvi, bsi, br, clear, s1m.select('VV').rename('vv'), s1m.select('VH').rename('vh')])
def job(args):
    vil, ch, mo = args; out = os.path.join(PT, f'{vil}_{ch:03d}_{mo}.csv')
    if os.path.exists(out): return
    sub = A[A.village == vil].iloc[ch*250:(ch+1)*250]; feats = []
    for r in sub.itertuples():
        g = ee.Geometry(G[r.id]); feats.append(ee.Feature(g, {'key': r.key, 'region': 'patch'}))
        feats.append(ee.Feature(g.buffer(80).difference(g.buffer(20), 1), {'key': r.key, 'region': 'ring'}))
    fc = ee.FeatureCollection(feats)
    for t in range(6):
        try:
            res = month_img(mo, fc.geometry().bounds()).reduceRegions(fc, ee.Reducer.mean(), 10, tileScale=4).getInfo()
            pd.DataFrame([dict(f['properties'], month=mo) for f in res['features']]).to_csv(out, index=False); return
        except Exception as ex: print('retry', vil, mo, str(ex)[:120], flush=True)
N = A.village.value_counts()
jobs = [(v, c, m) for v in sorted(N.index) for c in range((N[v] + 249) // 250) for m in MONTHS]
print('ts jobs', len(jobs), flush=True)
with ThreadPoolExecutor(40) as ex: list(ex.map(job, jobs))
P = pd.concat([pd.read_csv(os.path.join(PT, f)) for f in os.listdir(PT)], ignore_index=True); P.to_csv(os.path.join(O, 'ts_raw.csv'), index=False)
W = P.pivot_table(index=['key', 'month'], columns='region', values=['ndvi', 'bsi', 'bright', 'clear', 'vv', 'vh'])
W.columns = [f'{a}_{b}' for a, b in W.columns]; W = W.reset_index()
for b in ('ndvi', 'bsi', 'bright', 'vv', 'vh'): W['c_' + b] = W[b + '_patch'] - W[b + '_ring']
s2ok = W.clear_patch >= .6
for b in ('ndvi', 'bsi', 'bright'): W.loc[~s2ok, 'c_' + b] = np.nan
W['before'] = W.month <= '2025-03'; W['after'] = W.month >= '2025-04'; W['end'] = W.month >= '2025-11'
rows = []
for k, d in W.groupby('key'):
    b, a, e = d[d.before], d[d.after], d[d.end]; r = {'key': k}
    def base(c): return b[c].median()
    nd0, bs0, br0, vv0, vh0 = base('c_ndvi'), base('c_bsi'), base('c_bright'), base('c_vv'), base('c_vh')
    drop = nd0 - a.c_ndvi; bsj = a.c_bsi - bs0; brj = a.c_bright - br0
    r['ts_ndvi_drop'] = drop.max()                     # biggest fall in greenery in any month after Mar 2025
    r['ts_ndvi_drop2'] = drop.nlargest(2).iloc[-1] if drop.notna().sum() >= 2 else np.nan   # 2nd biggest (robust to one bad month)
    r['ts_bsi_jump'] = bsj.max()                       # biggest jump in bare soil
    r['ts_bright_jump'] = brj.max()                    # biggest jump in brightness
    r['ts_n_bare'] = int((drop > .10).sum())           # months with greenery down by > 0.10
    r['ts_end_drop'] = nd0 - e.c_ndvi.median()         # still less green at the end? (vs recovered)
    r['ts_recover'] = r['ts_ndvi_drop'] - r['ts_end_drop']
    r['ts_vv_jump'] = (a.c_vv - vv0).max(); r['ts_vh_jump'] = (a.c_vh - vh0).max()
    r['ts_vv_end'] = e.c_vv.median() - vv0; r['ts_vh_end'] = e.c_vh.median() - vh0
    r['ts_n_clear'] = int(a.c_ndvi.notna().sum())
    rows.append(r)
F = pd.DataFrame(rows); F.to_csv(os.path.join(O, 'ts_features.csv'), index=False); print('ts features', len(F))
