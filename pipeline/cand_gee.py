"""GEE (no download) version of candidates.py: same gate + same per-patch features, computed on Google's servers.
Run inside a batch folder that has data/villages.geojson (from make_batch.py).  -> outputs/cands.csv, outputs/cands.geojson
usage: python cand_gee.py [code ...]   (default: all villages in the folder)"""
import os, sys, json, numpy as np, pandas as pd, ee
from concurrent.futures import ThreadPoolExecutor
from shapely.geometry import shape, mapping, box
from shapely.ops import unary_union
import math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ee.Initialize(project='dynamic-baseline')
from gee_imgs import period, static
H = os.getcwd(); D = os.path.join(H, 'data'); O = os.path.join(H, 'outputs'); os.makedirs(O, exist_ok=True)
V = json.load(open(os.path.join(D, 'villages.geojson')))['features'] if os.path.exists(os.path.join(D, 'villages.geojson')) else []
if __name__ == '__main__' and len(sys.argv) > 1: V = [f for f in V if f['properties']['code'] in sys.argv[1:]]
M = ['11', '12', '01', '02', '03']; CRS = 'EPSG:32643'; CT = [10, 0, 0, 0, -10, 0]
# laptop (numpy 2) compares float32 arrays with the threshold cast to float32, so use the same float32 thresholds
T35, T10, T15 = (float(np.float32(x)) for x in (.35, .10, .15))
FEATS = ['base', 'now', 'drise', 'nrise', 'jfm_n', 'feb', 'dm_mean', 'dm_n', 'dm_ok', 'dtrees', 'd_ndvi', 'd_ndbi', 'd_bsi', 'd_bright',
         'ndvi1', 'bsi1', 'd_vv', 'd_vh', 'vv1', 'old_in', 'old_near', 'slope']

def coll(lst): return ee.ImageCollection([i.rename('v') for i in lst])

def layers(f):
    g = ee.Geometry(f['geometry'])
    P0, P1, ST = period('P0', g), period('P1', g), static(g)
    F32 = lambda x: x.toFloat()                                            # keep float32 at every step, like numpy on the laptop
    q = lambda img, b: F32(img.select(b).updateMask(img.select(b).lt(255)).toFloat().divide(ee.Image.constant(250).toFloat()))
    b0 = [q(P0, 'b_' + m) for m in M]; b1 = [q(P1, 'b_' + m) for m in M]
    t0 = [q(P0, 't_' + m) for m in M]; t1 = [q(P1, 't_' + m) for m in M]
    rise = [F32(b1[i].subtract(b0[i])) for i in range(5)]                      # masked unless both months valid (= ok)
    okm = [r.mask().gt(0).unmask(0) for r in rise]
    mr = F32(coll(rise).median())
    # drift = exact median of mr inside the village (values are multiples of 0.002 -> integer histogram)
    h = mr.reduceRegion(ee.Reducer.frequencyHistogram(), g, crs=CRS, crsTransform=CT, maxPixels=1e10, tileScale=4).getInfo()['v']
    vals = np.repeat(np.array([float(k) for k in h], dtype=np.float32), [int(c) for c in h.values()]); drift = np.median(vals)  # float32, same as laptop
    dr = ee.Image.constant(float(drift)).toFloat(); drift = float(drift)
    base = F32(coll(b0).median()); now = F32(coll(b1).median()); drise = F32(mr.subtract(dr))
    over = lambda idx: ee.ImageCollection([F32(rise[i].subtract(dr)).gte(T15).unmask(0).rename('v') for i in idx]).sum()
    nrise = over(range(5)); jfm_n = over([2, 3, 4]); dm_n = over([1, 2, 3, 4])
    nval = ee.ImageCollection([o.rename('v') for o in okm]).sum(); dm_ok = ee.ImageCollection([okm[i].rename('v') for i in (1, 2, 3, 4)]).sum()
    feb = F32(rise[3].subtract(dr)); dm_mean = coll([F32(rise[i].subtract(dr)) for i in (1, 2, 3, 4)]).mean()
    dtr = coll([t1[i].subtract(t0[i]).updateMask(rise[i].mask()) for i in range(5)]).median()
    def s2(img):
        B = {b: img.select(b).toFloat().divide(1e4) for b in ('B2', 'B3', 'B4', 'B8', 'B11', 'B12')}; e = 1e-6
        return dict(ndvi=B['B8'].subtract(B['B4']).divide(B['B8'].add(B['B4']).add(e)),
                    ndbi=B['B11'].subtract(B['B8']).divide(B['B11'].add(B['B8']).add(e)),
                    bsi=B['B11'].add(B['B4']).subtract(B['B8'].add(B['B2'])).divide(B['B11'].add(B['B4']).add(B['B8'].add(B['B2'])).add(e)),
                    bright=B['B2'].add(B['B3']).add(B['B4']).divide(3))
    S0, S1 = s2(P0), s2(P1)
    sar = lambda img, b: img.select(b).toFloat().subtract(300).divide(10)
    old = ST.select('ob_v3').max(ST.select('obp_2023').toFloat().divide(250).gte(.5)).toFloat()
    # laptop data stops at the download tiles (village bbox cut in 0.045 deg tiles, each buffered 0.0003 deg) -> same cut here
    x0, y0, x1, y1 = shape(f['geometry']).bounds; sg = shape(f['geometry'])
    tl = [box(x, y, min(x + .045, x1), min(y + .045, y1)) for x in [x0 + i * .045 for i in range(math.ceil((x1 - x0) / .045))]
          for y in [y0 + j * .045 for j in range(math.ceil((y1 - y0) / .045))]]
    env = ee.Geometry(mapping(unary_union([t.intersection(sg).buffer(0.0003).envelope for t in tl if t.intersects(sg)])))
    oldd = old.clip(env).unmask(0).reduceNeighborhood(ee.Reducer.mean(), ee.Kernel.square(5, 'pixels'))
    F = dict(base=base, now=now, drise=drise, nrise=nrise, jfm_n=jfm_n, feb=feb, dm_mean=dm_mean, dm_n=dm_n, dm_ok=dm_ok, dtrees=dtr,
             d_ndvi=S1['ndvi'].subtract(S0['ndvi']), d_ndbi=S1['ndbi'].subtract(S0['ndbi']), d_bsi=S1['bsi'].subtract(S0['bsi']),
             d_bright=S1['bright'].subtract(S0['bright']), ndvi1=S1['ndvi'], bsi1=S1['bsi'],
             d_vv=sar(P1, 'VV').subtract(sar(P0, 'VV')), d_vh=sar(P1, 'VH').subtract(sar(P0, 'VH')), vv1=sar(P1, 'VV'),
             old_in=old, old_near=oldd, slope=ST.select('slope_x10').toFloat().divide(10))
    gate = base.lt(T35).And(drise.gte(T10)).And(nval.gte(2))
    area = ee.Image.cat([ee.Image(1).rename('a'), ST.select('ob_v3').gt(0).Or(ST.select('obp_2023').toFloat().divide(250).gte(.5)).rename('b')]) \
        .reduceRegion(ee.Reducer.sum().unweighted(), g, crs=CRS, crsTransform=CT, maxPixels=1e10, tileScale=4)
    return gate, F, drift, area

def village(f):
    name = f['properties']['name']; g = ee.Geometry(f['geometry'])
    gate, F, drift, area = layers(f)
    img = ee.Image.cat([gate.selfMask().toInt().rename('g'), ee.Image(1).rename('px')] + [F[k].toFloat().rename(k) for k in FEATS])
    fc = img.reduceToVectors(geometry=g, crs=CRS, crsTransform=CT, geometryType='polygon', eightConnected=True, labelProperty='g',
                             reducer=ee.Reducer.mean().combine(ee.Reducer.count(), None, True), maxPixels=1e10, tileScale=4)
    out = []
    for i in range(0, 100000, 400):                                         # page through (getInfo size limit)
        part = fc.toList(400, i).getInfo()
        out += part
        if len(part) < 400: break
    ar = area.getInfo()
    return name, f['properties']['code'], drift, out, ar

def main():
    rows, geo = [], []
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(village, V))
    AR = []
    for name, code, drift, feats, ar in res:
        AR.append(dict(village=name, code=code, inside_px=ar['a'], old_px=ar['b']))
        P = []
        for q in feats:
            p = q['properties']; px = int(p.get('px_count', 0))
            if px < 3: continue
            poly = shape(q['geometry']); c = poly.centroid; x0, y0, x1, y1 = poly.bounds
            r = dict(village=name, lon=round(c.x, 6), lat=round(c.y, 6), px=px, **{k: p.get(k + '_mean') for k in FEATS}, drift=drift)
            P.append(((-round(y1, 5), x0), r, poly))                            # top-left order, like ndi.label
        P.sort(key=lambda t: t[0])
        for n, (_, r, poly) in enumerate(P, 1):
            r['id'] = f'K{code}-{n:05d}'; rows.append(r); geo.append({'type': 'Feature', 'geometry': mapping(poly), 'properties': {'id': r['id']}})
        print(name, 'drift %.3f' % drift, 'patches', len(P), flush=True)
    cols = ['id', 'village', 'lon', 'lat', 'px'] + FEATS + ['drift']
    pd.DataFrame(rows, columns=cols).round(4).to_csv(os.path.join(O, 'cands.csv'), index=False)
    json.dump({'type': 'FeatureCollection', 'features': geo}, open(os.path.join(O, 'cands.geojson'), 'w'))
    pd.DataFrame(AR).to_csv(os.path.join(O, 'village_area.csv'), index=False)
    print('total', len(rows))

if __name__ == '__main__': main()
