"""Watch Group A (Logistic regression) batches. When a batch finishes: refresh the website summary, export its flagged patches,
commit + push to github.com/snehapal0905/built_pulse. Runs until all kA batches are synced.  usage: python sync_watch.py"""
import os, shutil, json, glob, time, subprocess, datetime, pandas as pd
K = 'C:/Users/Sneha/Downloads/wayanad_final/kerala_all'; PL = 'C:/Users/Sneha/OneDrive/Desktop/Kerala_Change_Platform'
REPO = 'C:/Users/Sneha/OneDrive/Desktop/built_pulse'; DONEF = K + '/runplan/synced.txt'
log = lambda *a: print(datetime.datetime.now().strftime('%H:%M'), *a, flush=True)
def sh(cmd, cwd): return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
def export(b):
    d = f'{K}/{b}/'; A = pd.read_csv(d + 'scores_A.csv').set_index('id'); F = []
    for f in json.load(open(d + 'dw_patches.geojson'))['features']:
        q = f['properties']; s = float(A.score.get(q['id'], -1))
        if s < 0.5: continue
        t = 'cleared' if q.get('now_after', 1) < 0.35 else ('new_built' if q.get('trees_before', 0) > 0.4 else 'barren_to_built')
        F.append(dict(type='Feature', geometry=f['geometry'], properties=dict(id=q['id'], village_code=str(q['village_code']), branch='A', score=round(s, 3), type=t)))
    for f in json.load(open(d + 'infill_patches.geojson'))['features']:
        q = f['properties']; F.append(dict(type='Feature', geometry=f['geometry'], properties=dict(id=q['id'], village_code=str(q.get('village_code')), branch='B infill', score=None, type='new_built')))
    os.makedirs(f'{REPO}/results/groupA_logistic_regression', exist_ok=True)
    json.dump(dict(type='FeatureCollection', features=F), open(f'{REPO}/results/groupA_logistic_regression/{b.replace("karan_", "")}_flagged.geojson', 'w'))
    return len(F)
done = set(open(DONEF).read().split()) if os.path.exists(DONEF) else set()
def plan(): return sorted(os.path.basename(f)[:-4] for f in glob.glob(K + '/runplan/kA*.txt') + glob.glob(K + '/runplan/gB12.txt'))
def finished(p): return os.path.exists(f'{K}/karan_{p}/scores_A.csv') if p.startswith('kA') else os.path.exists(f'{K}/{p}/outputs/village_stats.csv')
def export_v3(p):
    S = pd.read_csv(f'{K}/{p}/outputs/scores_v3.csv'); S = S[S.flag == 1].set_index('id')
    G = [f for f in json.load(open(f'{K}/{p}/outputs/cands.geojson'))['features'] if f['properties']['id'] in S.index]
    for f in G: f['properties'].update(village_code=f['properties']['id'][1:7], score=float(S.score[f['properties']['id']]))
    os.makedirs(f'{REPO}/results/groupB_rf_ensemble_v3', exist_ok=True)
    json.dump(dict(type='FeatureCollection', features=G), open(f'{REPO}/results/groupB_rf_ensemble_v3/{p}_flagged.geojson', 'w')); return len(G)
while True:
    new = [p for p in plan() if p not in done and finished(p)]
    if new:
        r = sh(['python', '-I', 'tools/build_summary.py'], PL); log('website summary', 'ok' if r.returncode == 0 else 'ERROR ' + r.stderr[-200:])
        shutil.copy(f'{PL}/data/village_results.csv', f'{REPO}/platform/data/')
        n = {p: export('karan_' + p) if p.startswith('kA') else export_v3(p) for p in new}
        R = pd.read_csv(f'{PL}/data/village_results.csv'); ga = (R.model == "Logistic regression").sum()
        msg = f"{'Group A (Logistic regression)' if new[0].startswith('kA') else 'Coastal-belt Group B (Random Forest ensemble v3)'}: {', '.join(new)} done - {sum(n.values())} flagged patches; {ga} Group A villages on website"
        sh(['git', 'add', '-A'], REPO); c = sh(['git', 'commit', '-q', '-m', msg], REPO)
        p = sh(['git', 'push', '-q', 'origin', 'main'], REPO)
        log('PUSHED' if p.returncode == 0 else 'PUSH FAILED ' + p.stderr[-200:], msg)
        if p.returncode == 0:
            done |= set(new); open(DONEF, 'w').write(' '.join(sorted(done)))
    if all(p in done for p in plan()): log('ALL BATCHES SYNCED'); break
    time.sleep(60)
