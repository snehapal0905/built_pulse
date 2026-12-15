"""Parallel copy of the Logistic regression pipeline's p3_features.py (same image, reducer and output; original file untouched).
Sends 60-patch chunks 8 at a time instead of one by one.  Run with cwd = karan pipeline dir, OUT_DIR set.
usage: python logreg_p3_fast.py dw [out_csv] [limit]"""
import sys, os, csv, time
sys.argv = sys.argv[:2] if len(sys.argv) > 1 else ['x', 'dw']
ARGS = sys.argv
sys.path.insert(0, os.getcwd())   # Logistic regression pipeline dir (cwd)
from concurrent.futures import ThreadPoolExecutor
import ee
ee.Initialize(project=os.environ.get('GEE_PROJECT', 'dynamic-baseline')); ee.data.setDeadline(300000)   # a hung request fails after 5 min and is retried
ARGV_FULL = os.environ.get('P3_ARGS', '').split()
OUTCSV = ARGV_FULL[0] if ARGV_FULL else None
LIMIT = int(ARGV_FULL[1]) if len(ARGV_FULL) > 1 else 0
from p3_features import *
ee.data.setDeadline(300000)
which = ARGS[1]; SRC = {'dw': 'dw_patches.geojson', 'infill': 'infill_patches.geojson'}[which]
if OUTCSV is None: OUTCSV = f'{OUT}/{which}_features.csv'
if True:
    feats = read_geojson(f'{OUT}/{SRC}')
    b0 = ee.ImageCollection([mm(Y0, m) for m in MONTHS]).median()
    b1 = ee.ImageCollection([mm(Y1, m) for m in MONTHS]).median()
    ctx = DW.filter(win(Y0)).select('built').mean().gte(0.5).focal_mean(1000, 'circle', 'meters').rename('ctx_built_2km')
    img = ee.Image.cat([b0.rename([f'{c}_25' for c in CL]), b1.rename([f'{c}_26' for c in CL]),
                        mm(Y0, 2).select(['built', 'crops', 'trees']).rename(['built_f25', 'crops_f25', 'trees_f25']),
                        mm(Y1, 2).select(['built', 'crops', 'trees']).rename(['built_f26', 'crops_f26', 'trees_f26']),
                        dwfreq(Y0, 25), dwfreq(Y1, 26), s2(Y0, 25), s2(Y1, 26), s1(Y0, 25), s1(Y1, 26), ctx])
    red = ee.Reducer.mean().combine(ee.Reducer.max().unweighted(), '', True)
    if LIMIT: feats = feats[:LIMIT]
    def job(i):
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry(f['geometry']), {'id': f['properties']['id']}) for f in feats[i:i + 60]])
        for t in range(6):
            try: return img.reduceRegions(fc, red, 10, crs=CRS, tileScale=4).getInfo()['features']
            except Exception as e: print('retry', i, str(e)[:120], flush=True); time.sleep(10 * (t + 1))
        raise RuntimeError(f'chunk {i} failed')
    res = []
    with ThreadPoolExecutor(8) as ex:
        for n, part in enumerate(ex.map(job, range(0, len(feats), 60))):
            res += part
            if n % 5 == 0: print('features', n * 60, '/', len(feats), time.strftime('%H:%M'), flush=True)
    short = ('built_freq', 'trees_freq', 'bare_freq', 'crops_freq', 'ndvi', 'ndbi', 'bsi', 'bright', 'swir', 'vv', 'vh', 'ctx')
    rows = []
    for f in res:
        p = f['properties']; r = {'id': p['id']}
        for k, v in p.items():
            if k == 'id':
                continue
            k2 = k.replace('_mean', '') if k.startswith(short) else k
            if k2.endswith('_max') and k2 != 'built_26_max':
                continue
            r[k2] = round(v, 4) if isinstance(v, (int, float)) else v
        rows.append(r)
    keys = ['id'] + sorted({k for r in rows for k in r} - {'id'})
    w = csv.DictWriter(open(OUTCSV, 'w', newline=''), fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(which, 'patches', len(feats), 'feature rows', len(rows))
