"""Loose candidate gate + per-patch features.  -> outputs/cands.csv, outputs/cands.geojson"""
import os, json, numpy as np, pandas as pd, rasterio
from rasterio import features as rf
from scipy import ndimage as ndi
from shapely.geometry import shape, mapping
from shapely.ops import transform, unary_union
from pyproj import Transformer
H = os.getcwd(); D = os.path.join(H, 'data'); O = os.path.join(H, 'outputs'); os.makedirs(O, exist_ok=True)
BN = json.load(open(os.path.join(D, 'bands.json'))); V = json.load(open(os.path.join(D, 'villages.geojson')))
M = ['11', '12', '01', '02', '03']; inv = Transformer.from_crs('EPSG:32643', 'EPSG:4326', always_xy=True).transform
rows, geo = [], []; CNT = {}
PFX = {f['properties']['name']: 'K' + f['properties']['code'] for f in V['features']}
for f in V['features']:
    v = f['properties']['name']
    if not all(os.path.exists(os.path.join(D, f'{v}_{k}.tif')) for k in ('P0','P1','static')): print('skip (no data)', v); continue
    A = {k: rasterio.open(os.path.join(D, f'{v}_{k}.tif')) for k in ('P0', 'P1', 'static')}
    R = {k: A[k].read().astype(np.float32) for k in A}; tr = A['P0'].transform
    g = lambda k, b: R[k][BN[k].index(b)]
    inside = rf.geometry_mask([transform(Transformer.from_crs('EPSG:4326', 'EPSG:32643', always_xy=True).transform, shape(f['geometry']))], R['P0'].shape[1:], tr, invert=True)
    b0 = np.stack([g('P0', 'b_' + m) for m in M]); b1 = np.stack([g('P1', 'b_' + m) for m in M])
    t0 = np.stack([g('P0', 't_' + m) for m in M]); t1 = np.stack([g('P1', 't_' + m) for m in M])
    ok = (b0 < 255) & (b1 < 255); b0 = np.where(b0 < 255, b0 / 250, np.nan); b1 = np.where(b1 < 255, b1 / 250, np.nan)
    t0 = np.where(t0 < 255, t0 / 250, np.nan); t1 = np.where(t1 < 255, t1 / 250, np.nan)
    rise = np.where(ok, b1 - b0, np.nan)
    with np.errstate(all='ignore'):
        base = np.nanmedian(b0, 0); now = np.nanmedian(b1, 0); mr = np.nanmedian(rise, 0)
        drift = np.nanmedian(mr[inside]); drise = mr - drift
        nrise = np.nansum(rise - drift >= .15, 0); nval = ok.sum(0)
        feb = rise[3] - drift; dtr = np.nanmedian(np.where(ok, t1 - t0, np.nan), 0)
        jfm_n = np.nansum(rise[2:] - drift >= .15, 0); r4 = rise[1:5] - drift; dm_mean = np.nanmean(r4, 0); dm_n = np.nansum(r4 >= .15, 0); dm_ok = ok[1:5].sum(0)
    def s2(k):
        B = {b: g(k, b) / 1e4 for b in ('B2', 'B3', 'B4', 'B8', 'B11', 'B12')}
        e = 1e-6
        return dict(ndvi=(B['B8'] - B['B4']) / (B['B8'] + B['B4'] + e), ndbi=(B['B11'] - B['B8']) / (B['B11'] + B['B8'] + e),
                    bsi=((B['B11'] + B['B4']) - (B['B8'] + B['B2'])) / ((B['B11'] + B['B4']) + (B['B8'] + B['B2']) + e), bright=(B['B2'] + B['B3'] + B['B4']) / 3)
    S0, S1 = s2('P0'), s2('P1')
    vv0, vv1 = (g('P0', 'VV') - 300) / 10, (g('P1', 'VV') - 300) / 10; vh0, vh1 = (g('P0', 'VH') - 300) / 10, (g('P1', 'VH') - 300) / 10
    old = np.maximum(g('static', 'ob_v3'), g('static', 'obp_2023') / 250 >= .5); slope = g('static', 'slope_x10') / 10
    # old-building density in 50 m window
    oldd = ndi.uniform_filter(old.astype(np.float32), 11)
    gate = inside & (base < .35) & (drise >= .10) & (nval >= 2)
    lab, n = ndi.label(gate, np.ones((3, 3)))
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        m = lab[sl] == i; px = int(m.sum())
        if px < 3: continue
        P = lambda a: float(np.nanmean(a[sl][m]))
        CNT[v] = CNT.get(v, 0) + 1; pid = f"{PFX[v]}-{CNT[v]:05d}"
        shp = [shape(s) for s, val in rf.shapes((lab == i).astype(np.uint8)[sl], mask=m, transform=tr * tr.translation(sl[1].start, sl[0].start)) if val == 1]
        poly = transform(inv, unary_union(shp))
        c = poly.centroid
        rows.append(dict(id=pid, village=v, lon=round(c.x, 6), lat=round(c.y, 6), px=px, base=P(base), now=P(now), drise=P(drise), nrise=P(nrise), jfm_n=P(jfm_n), feb=P(feb), dm_mean=P(dm_mean), dm_n=P(dm_n), dm_ok=P(dm_ok),
                         dtrees=P(dtr), d_ndvi=P(S1['ndvi'] - S0['ndvi']), d_ndbi=P(S1['ndbi'] - S0['ndbi']), d_bsi=P(S1['bsi'] - S0['bsi']), d_bright=P(S1['bright'] - S0['bright']),
                         ndvi1=P(S1['ndvi']), bsi1=P(S1['bsi']), d_vv=P(vv1 - vv0), d_vh=P(vh1 - vh0), vv1=P(vv1), old_in=P(old), old_near=P(oldd), slope=P(slope), drift=float(drift)))
        geo.append({'type': 'Feature', 'geometry': mapping(poly), 'properties': {'id': pid}})
    print(v, 'drift %.3f' % drift, 'patches', sum(r['village'] == v for r in rows), flush=True)
C = pd.DataFrame(rows).round(4); C.to_csv(os.path.join(O, 'cands.csv'), index=False)
json.dump({'type': 'FeatureCollection', 'features': geo}, open(os.path.join(O, 'cands.geojson'), 'w'))
r3 = (C.base < .30) & (C.drise >= .15) & (C.feb >= .15) & (C.jfm_n >= 2) & (C.dtrees < 0) & (C.px >= 4)
print('total', len(C), 'R3 pass', r3.sum()); print(C.groupby('village').px.describe()[['count', '50%', 'max']])
