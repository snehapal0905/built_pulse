"""Kerala Change Platform – local web app.
Run:  python app.py   then open http://127.0.0.1:5050
Map + district/village picker (686 rolling villages, Group A 5-7.5 deg, Group B 7.5-10 deg),
run a model on any village, before/after slider, label every patch, retrain."""
import os, json, glob, threading, subprocess, datetime, csv, time, io
import pandas as pd, numpy as np
from flask import Flask, jsonify, request, send_from_directory, send_file

HERE = os.path.dirname(os.path.abspath(__file__))
K = 'C:/Users/Sneha/Downloads/wayanad_final/kerala_all'
KR = 'C:/Users/Sneha/Downloads/karan_repo/kb'
RUNS = os.path.join(HERE, 'runs'); CACHE = os.path.join(HERE, 'cache'); DATA = os.path.join(HERE, 'data')
LABELS = os.path.join(DATA, 'labels.csv')
LABEL_COLS = ['time', 'code', 'village', 'group', 'model', 'pid', 'lon', 'lat', 'label', 'note', 'score', 'pred_type']
for d in (RUNS, CACHE): os.makedirs(d, exist_ok=True)
if not os.path.exists(LABELS):
    with open(LABELS, 'w', newline='') as f: csv.writer(f).writerow(LABEL_COLS)

VIL = pd.read_csv(os.path.join(DATA, 'villages.csv'), dtype={'code': str})
VIL['name'] = VIL['name'].fillna('Town ' + VIL['code']); VIL['taluk'] = VIL['taluk'].fillna('')
VGEO = {f['properties']['code']: f for f in json.load(open(os.path.join(DATA, 'villages.geojson')))['features']}
app = Flask(__name__, static_folder='static')
JOBS = {}
LOCK = threading.Lock()

MODELS = [
    dict(id='v3', name='Random Forest ensemble v3 (cut-off 0.41)'),
    dict(id='v3_recall', name='Random Forest ensemble v3 – high recall (cut-off 0.30)'),
    dict(id='v3_tuned', name='Random Forest ensemble v3 – tuned on my labels (after Retrain)'),
    dict(id='karan', name="Logistic regression (Branch A score>=0.50 + Branch B infill)"),
    dict(id='union', name='Random Forest ensemble v3 + Logistic regression together (either one flags)'),
]

# ---------------------------------------------------------------- v3 results
def v3_dirs():
    return [d for d in glob.glob(K + '/*/') + [K.replace('kerala_all', 'kerala_hilly') + '/'] + glob.glob(RUNS + '/v3/*/') if os.path.exists(d + 'outputs/scores_v3.csv')]

HILLY = set(VIL[VIL.group == 'H'].code)
def pfx(code): return 'H' if code in HILLY else 'K'   # hilly-232 run used H-ids
_V3C = {}
def find_v3(code):
    if code in _V3C: return _V3C[code]
    d = _find_v3(code)
    if d: _V3C[code] = d
    return d

def _find_v3(code):
    for d in v3_dirs():
        try:
            ids = pd.read_csv(d + 'outputs/scores_v3.csv', usecols=['id']).id
        except Exception:
            continue
        if ids.str.startswith(pfx(code) + code + '-').any(): return d
    return None

def v3_type(r):
    """Model's guess of change type from satellite features (rule; replaced by learnt classifier after Retrain)."""
    ndvi0 = r.ndvi1 - r.d_ndvi if pd.notna(r.ndvi1) and pd.notna(r.d_ndvi) else np.nan
    if pd.notna(r.now) and r.now < 0.35 and ((pd.notna(r.d_bsi) and r.d_bsi > 0.02) or (pd.notna(r.ndvi1) and r.ndvi1 < 0.4)):
        return 'cleared'
    if pd.notna(ndvi0) and ndvi0 < 0.35: return 'barren_to_built'
    return 'new_built'

def load_v3(code):
    d = find_v3(code)
    if not d: return None
    S = pd.read_csv(d + 'outputs/scores_v3.csv'); S = S[S.id.str.startswith(pfx(code) + code + '-')]
    C = pd.read_csv(d + 'outputs/cands.csv'); C = C[C.id.str.startswith(pfx(code) + code + '-')]
    F = S.merge(C.drop(columns=['village', 'lon', 'lat', 'px', 'dm_mean', 'd_bright'], errors='ignore'), on='id', how='left')
    G = {f['properties']['id']: f['geometry'] for f in json.load(open(d + 'outputs/cands.geojson'))['features'] if f['properties']['id'].startswith(pfx(code) + code + '-')}
    F['pred_type'] = [v3_type(r) for r in F.itertuples()]
    tuned = load_tuned()
    if tuned is not None:
        F['tuned'] = tuned_score(tuned, F, code)
        if tuned.get('type_model'):
            F['pred_type'] = tuned_type(tuned, F, F['pred_type'])
    return F, G

# ---------------------------------------------------------------- Logistic regression results
def find_karan(code):
    for d in [K + '/slope8_karan/'] + sorted(glob.glob(K + '/karan_kA*/')) + glob.glob(RUNS + '/karan/*/'):
        if os.path.exists(d + 'dw_patches.geojson'):   # scores_A.csv may still be pending (run in progress)
            if any(str(f['properties']['village_code']) == code for f in json.load(open(d + 'dw_patches.geojson'))['features']):
                return d
            if os.path.exists(d + 'infill_patches.geojson') and any(str(f['properties'].get('village_code')) == code for f in json.load(open(d + 'infill_patches.geojson'))['features']):
                return d
    return None

def load_karan(code):
    d = find_karan(code)
    if not d: return None
    A = pd.read_csv(d + 'scores_A.csv').set_index('id') if os.path.exists(d + 'scores_A.csv') else pd.DataFrame(columns=['score'])
    out = []
    for f in json.load(open(d + 'dw_patches.geojson'))['features']:
        q = f['properties']
        if str(q['village_code']) != code: continue
        s = float(A.score.get(q['id'], np.nan))
        t = 'cleared' if q.get('now_after', 1) < 0.35 else ('new_built' if q.get('trees_before', 0) > 0.4 else 'barren_to_built')
        out.append(dict(pid=q['id'], geom=f['geometry'], score=s, flag=int(s >= 0.5), pred_type=t, branch='A' if s == s else 'A (score pending)'))
    if os.path.exists(d + 'infill_patches.geojson'):
        for f in json.load(open(d + 'infill_patches.geojson'))['features']:
            q = f['properties']
            if str(q.get('village_code')) != code: continue
            out.append(dict(pid=q['id'], geom=f['geometry'], score=None, flag=1, pred_type='new_built', branch='B (infill)'))
    return out

# ---------------------------------------------------------------- tuned model
TUNED_PATH = os.path.join(DATA, 'v3_tuned.json')
def load_tuned():
    return json.load(open(TUNED_PATH)) if os.path.exists(TUNED_PATH) else None

def tuned_X(F, feats, code):
    F = F.copy(); F['log_px'] = np.log(F['px'].clip(lower=1))
    X = F.reindex(columns=feats).copy()
    if 'grpB' in feats:
        g = VIL.set_index('code').group.get(code, 'A'); X['grpB'] = 1.0 if g == 'B' else 0.0
    return X.astype(float).fillna(pd.Series(dict(zip(feats, [0] * len(feats)))))

def tuned_score(T, F, code):
    X = tuned_X(F, T['features'], code).values
    z = (X - np.array(T['mean'])) / np.array(T['scale'])
    return 1 / (1 + np.exp(-(z @ np.array(T['coef']) + T['intercept'])))

def tuned_type(T, F, default):
    import joblib
    p = os.path.join(DATA, 'type_model.joblib')
    if not os.path.exists(p): return default
    m = joblib.load(p); X = F.reindex(columns=m['features']).astype(float).fillna(0).values
    return list(m['clf'].predict(X))

# ---------------------------------------------------------------- API
@app.route('/')
def index(): return send_from_directory(os.path.join(HERE, 'static'), 'index.html')

@app.route('/api/villages')
def villages():
    labelled = pd.read_csv(LABELS, dtype={'code': str})
    lc = labelled.groupby('code').size().to_dict()
    rows = []
    RES, NTL = side_table('village_results.csv'), side_table('ntl.csv')
    for r in VIL.itertuples():
        rows.append(dict(code=r.code, name=r.name, district=r.district, taluk=r.taluk, slope=r.slope, group=r.group,
                         coastal=r.coastal_class, area_km2=r.area_km2, labels=int(lc.get(r.code, 0)),
                         res=RES.get(r.code), ntl=NTL.get(r.code)))
    return jsonify(dict(villages=rows, models=MODELS))

def side_table(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p): return {}
    T = pd.read_csv(p, dtype={'code': str})
    T = T.astype(object).where(T.notna(), None)
    return {r['code']: r for r in T.to_dict('records')}

@app.route('/api/villages_geo')
def villages_geo(): return send_file(os.path.join(DATA, 'villages.geojson'), mimetype='application/json')

SUMJOB = {}
@app.route('/api/refresh_summary', methods=['POST'])
def refresh_summary():
    if SUMJOB.get('state') == 'running': return jsonify(SUMJOB)
    def go():
        SUMJOB.update(state='running')
        r = subprocess.run(['python', '-I', os.path.join(HERE, 'tools', 'build_summary.py')], capture_output=True, text=True)
        SUMJOB.update(state='done' if r.returncode == 0 else 'error', log=r.stderr[-300:])
    threading.Thread(target=go, daemon=True).start(); return jsonify(dict(state='running'))

@app.route('/api/refresh_summary')
def refresh_state(): return jsonify(SUMJOB)

@app.route('/api/status/<code>')
def status(code):
    return jsonify(dict(v3=find_v3(code) is not None, karan=find_karan(code) is not None,
                        tuned=load_tuned() is not None,
                        jobs={m: JOBS.get((code, m)) for m in ('v3', 'karan')}))

@app.route('/api/outline/<code>')
def outline(code): return jsonify(VGEO[code])

@app.route('/api/run', methods=['POST'])
def run():
    j = request.json; code = j['code']; model = j['model']
    need = {'v3': ['v3'], 'v3_recall': ['v3'], 'v3_tuned': ['v3'], 'karan': ['karan'], 'union': ['v3', 'karan']}[model]
    started = []
    for m in need:
        have = find_v3(code) if m == 'v3' else find_karan(code)
        if have: continue
        if JOBS.get((code, m), {}).get('state') == 'running': started.append(m); continue
        threading.Thread(target=run_job, args=(code, m), daemon=True).start(); started.append(m)
    return jsonify(dict(started=started))

def run_job(code, m):
    JOBS[(code, m)] = dict(state='running', start=time.time(), step='starting')
    try:
        if m == 'v3':
            d = os.path.join(RUNS, 'v3', code).replace('\\', '/'); os.makedirs(d + '/outputs', exist_ok=True)
            steps = [('village outline', ['python', '-I', K + '/scripts/make_batch.py', d, code], K),
                     ('download satellite data (GEE)', ['python', '-I', K + '/scripts/extract_tiles.py'], d),
                     ('find candidate patches', ['python', '-I', K + '/scripts/candidates.py'], d),
                     ('time-series features (GEE)', ['python', '-I', K + '/scripts/ts_hilly.py', '.'], d),
                     ('score with Ensemble v3', ['python', '-I', K + '/scripts/score_v3.py', '.'], d)]
        else:
            d = os.path.join(RUNS, 'karan', code).replace('\\', '/'); os.makedirs(d, exist_ok=True)
            P = KR + '/pipeline/'
            steps = [('Branch A rule (GEE)', ['python', P + 'p1_dw_rule.py'], P), ('Branch B infill (GEE)', ['python', P + 'p2_infill_rule.py'], P),
                     ('features (GEE)', ['python', P + 'p3_features.py', 'dw'], P),
                     ('score L1', ['python', os.path.join(HERE, 'karan_score.py')], P)]
        env = dict(os.environ, GEE_PROJECT='dynamic-baseline', VILLAGES=code, OUT_DIR=d, DW_MIN_PX='3')
        log = open(d + '/platform_run.log', 'a')
        for name, cmd, cwd in steps:
            JOBS[(code, m)]['step'] = name
            r = subprocess.run(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
            if r.returncode: raise RuntimeError(f'{name} failed (see {d}/platform_run.log)')
        JOBS[(code, m)].update(state='done', step='done')
    except Exception as e:
        JOBS[(code, m)].update(state='error', step=str(e))

@app.route('/api/result/<code>/<model>')
def result(code, model):
    show_all = request.args.get('all') == '1'
    L = pd.read_csv(LABELS, dtype={'code': str}); L = L[L.code == code].drop_duplicates(['model', 'pid'], keep='last')
    lab = {(r.model, r.pid): r.label for r in L.itertuples()}
    feats = []
    def add(pid, geom, score, flag, ptype, src, extra=None):
        if not flag and not show_all: return
        p = dict(pid=pid, score=None if score is None or pd.isna(score) else round(float(score), 3), flag=int(flag), pred_type=ptype, src=src,
                 label=lab.get((src, pid)))
        if extra: p.update(extra)
        feats.append(dict(type='Feature', geometry=geom, properties=p))
    if model in ('v3', 'v3_recall', 'v3_tuned', 'union'):
        r = load_v3(code)
        if r is None: return jsonify(dict(error='not_run'))
        F, G = r
        T = load_tuned()
        for x in F.itertuples():
            if model == 'v3_tuned':
                if T is None: return jsonify(dict(error='not_tuned'))
                thr = T['thr'].get(VIL.set_index('code').group.get(code, 'A'), 0.5)
                s, fl = x.tuned, x.tuned >= thr
            elif model == 'v3_recall': s, fl = x.score, x.score >= 0.30
            else: s, fl = x.score, x.flag == 1
            add(x.id, G.get(x.id), s, fl, x.pred_type, 'v3', dict(area_m2=int(x.px * 100), v3_score=round(x.score, 3)))
    if model in ('karan', 'union'):
        kk = load_karan(code)
        if kk is None:
            if model == 'karan': return jsonify(dict(error='not_run'))
        else:
            for p in kk: add(p['pid'], p['geom'], p['score'], p['flag'], p['pred_type'], 'karan', dict(branch=p['branch']))
    # user "missed change" points
    for r in L[L.label == 'missed'].itertuples():
        feats.append(dict(type='Feature', geometry=dict(type='Point', coordinates=[r.lon, r.lat]), properties=dict(pid=r.pid, src='missed', label='missed', note=r.note)))
    return jsonify(dict(type='FeatureCollection', features=feats))

@app.route('/api/label', methods=['POST'])
def label():
    j = request.json; g = VIL.set_index('code').group.get(j['code'], '')
    row = [datetime.datetime.now().isoformat(timespec='seconds'), j['code'], j.get('village', ''), g, j.get('src', ''), j['pid'],
           j.get('lon', ''), j.get('lat', ''), j['label'], j.get('note', ''), j.get('score', ''), j.get('pred_type', '')]
    with LOCK, open(LABELS, 'a', newline='') as f: csv.writer(f).writerow(row)
    return jsonify(dict(ok=True))

@app.route('/api/stats')
def stats():
    import retrain
    return jsonify(retrain.stats())

@app.route('/api/retrain', methods=['POST'])
def do_retrain():
    import importlib, retrain; importlib.reload(retrain)
    return jsonify(retrain.retrain())

# ---------------------------------------------------------------- imagery
@app.route('/api/s2/<code>/<period>')
def s2(code, period):
    """Sentinel-2 true colour composite (same months the model uses). Available everywhere, no Wayback needed."""
    p = os.path.join(CACHE, f's2_{code}_{period}.png'); pj = p + '.json'
    if not os.path.exists(p):
        import ee, requests
        from shapely.geometry import shape
        ee.Initialize(project='dynamic-baseline')
        b = shape(VGEO[code]['geometry']).buffer(0.005).bounds
        region = ee.Geometry.Rectangle(list(b))
        s, e = {'before': ('2024-11-01', '2025-04-01'), 'after': ('2025-11-01', '2026-04-01')}[period]
        col = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region).filterDate(s, e)
               .linkCollection(ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED'), ['cs_cdf'])
               .map(lambda i: i.updateMask(i.select('cs_cdf').gte(0.6))))
        img = col.median().select(['B4', 'B3', 'B2']).visualize(min=0, max=1800, gamma=1.3)
        url = img.getThumbURL(dict(region=region, dimensions=2048, format='png', crs='EPSG:4326'))
        open(p, 'wb').write(requests.get(url, timeout=300).content)
        json.dump(dict(bounds=[[b[1], b[0]], [b[3], b[2]]]), open(pj, 'w'))
    return jsonify(dict(url=f'/cache/s2_{code}_{period}.png', **json.load(open(pj))))

S2SEASONS = {'2023': ('2022-11-01', '2023-04-01'), '2024': ('2023-11-01', '2024-04-01'), '2025': ('2024-11-01', '2025-04-01'), '2026': ('2025-11-01', '2026-04-01')}
_S2T = {}
@app.route('/api/s2tiles/<season>')
def s2tiles(season):
    """Sentinel-2 Nov-Mar median, served as live GEE map tiles (sharp at every zoom). 2025 = model BEFORE, 2026 = model AFTER."""
    t = _S2T.get(season)
    if not t or time.time() - t[1] > 4 * 3600:
        import ee
        ee.Initialize(project='dynamic-baseline')
        s, e = S2SEASONS[season]; ker = ee.Geometry.Rectangle([74.8, 8.1, 77.5, 12.9])
        col = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(ker).filterDate(s, e)
               .linkCollection(ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED'), ['cs_cdf'])
               .map(lambda i: i.updateMask(i.select('cs_cdf').gte(0.6))))
        m = col.median().select(['B4', 'B3', 'B2']).getMapId(dict(min=0, max=1800, gamma=1.3))
        t = _S2T[season] = (m['tile_fetcher'].url_format, time.time())
    return jsonify(dict(url=t[0]))

_WBC = {}
@app.route('/api/photodate')
def photodate():
    """Capture date of the Esri photo at a point for a Wayback release ('esri' = latest release)."""
    import requests, datetime as dt
    rel, lon, lat = request.args['rel'], float(request.args['lon']), float(request.args['lat'])
    if 'cfg' not in _WBC:
        _WBC['cfg'] = requests.get('https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json', timeout=60).json()
    C = _WBC['cfg']
    if rel == 'esri': rel = max(C, key=lambda k: C[k]['itemTitle'][-11:-1])
    url = C[rel]['metadataLayerUrl']; key = (rel, round(lon, 3), round(lat, 3))
    if key in _WBC: return jsonify(dict(date=_WBC[key]))
    def ask(lyr):
        try:
            q = requests.get(f'{url}/{lyr}/query', params=dict(geometry=f'{lon},{lat}', geometryType='esriGeometryPoint', inSR=4326, spatialRel='esriSpatialRelIntersects',
                             outFields='SRC_DATE2', returnGeometry='false', f='json'), timeout=8).json()
            v = q['features'][0]['attributes'].get('SRC_DATE2') if q.get('features') else None
            return dt.datetime.fromtimestamp(v / 1000, dt.timezone.utc).strftime('%Y-%m-%d') if v else None
        except Exception: return None
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(13) as ex: res = list(ex.map(ask, range(13)))
    d = next((x for x in res if x), None)          # lowest layer that has a photo = the one shown
    _WBC[key] = d
    return jsonify(dict(date=d))

@app.route('/cache/<path:f>')
def cache(f): return send_from_directory(CACHE, f)

@app.route('/api/wayback')
def wayback():
    p = os.path.join(CACHE, 'wayback.json')
    if not os.path.exists(p) or time.time() - os.path.getmtime(p) > 86400:
        import requests
        C = requests.get('https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json', timeout=60).json()
        R = sorted([dict(date=v['itemTitle'][-11:-1], id=k) for k, v in C.items()], key=lambda x: x['date'])
        json.dump(R, open(p, 'w'))
    return jsonify(json.load(open(p)))

@app.route('/api/why/<code>')
def why_missed(code):
    import why
    d = find_v3(code)
    if not d: return jsonify(dict(text='Random Forest ensemble v3 has not been run on this village yet.'))
    return jsonify(why.why(d, code, float(request.args['lon']), float(request.args['lat'])))

@app.route('/api/labels.csv')
def labels_csv(): return send_file(LABELS, as_attachment=True)

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5050, debug=False, threaded=True)
