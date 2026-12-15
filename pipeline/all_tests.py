"""Every v3 photo-check test so far, one table per village -> Desktop/Kerala_v3_All_Tests.csv (+ summary csv).
Sources:
  A  batches 1-2 (kerala_all)                    : v3 frozen, 60 random patches/village, Claude labels
  B  kerala_rolling2 (new rolling 10)            : v3 frozen, 60 random/village
  C  v4/decmar rolling10_scores (Logistic regression units)  : v3 score s, labels from best5 (mine) / fresh5 (checked)
  D  v4/thr5 Thrissur                            : v3 frozen scored here (dm_mean computed here), old labels
  E  training villages (in the 1,905 labels)     : leave-one-village-out v3 (RF5 + ET32 retrained without the village, TS lovo)
  G  kerala_hilly 19 steep villages             : v3 frozen
  F  fresh_test (Malayattoor, Chengalai, Keezharoor): v3 scored, NOT photo-checked
"""
import json, warnings; warnings.filterwarnings('ignore')
import joblib, numpy as np, pandas as pd, rasterio
from rasterio import features as rf
from shapely.geometry import shape
from shapely.ops import transform
from pyproj import Transformer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

W = 'C:/Users/Sneha/Downloads/wayanad_final/'; K = W + 'kerala_all/'
M = joblib.load(W + 'final_model_v3/models.joblib'); RF5 = joblib.load(W + 'final_model_v3/rf5.joblib')
MED = pd.Series(M['med']); THR = 0.41
P = pd.read_csv(K + 'batch_plan.csv', dtype={'code': str})
ML = pd.read_csv(K + 'master_list.csv', dtype={'code': str}).set_index('code')
import csv, sys; csv.field_size_limit(sys.maxsize if sys.maxsize < 2**31 else 2**31 - 1)
CEN = {r['VILLAGE_CODE']: (r['DISTRICT_NAME'], r['SUB_DISTRICT_NAME'], r['VILLAGE_NAME']) for r in csv.DictReader(open('C:/Users/Sneha/Downloads/Census Village Boundary.csv', encoding='utf-8-sig')) if r['STATE_NAME'].upper() == 'KERALA'}
for c, (dd, tt, nn) in CEN.items():
    if c not in ML.index:
        ML.loc[c, ['district', 'taluk', 'name']] = [dd, tt, nn]

def v3score(C):
    T = C[M['TSF']].fillna(MED).values
    C['rf5'] = np.mean([m.predict_proba(C[M['F5']].fillna(0).values)[:, 1] for m in RF5], 0)
    C['ts'] = M['ts'].predict_proba(T)[:, 1]
    C['et32'] = M['e33'].predict_proba(np.c_[C[M['F21']].fillna(0).values, T])[:, 1]
    C['score'] = (np.sqrt(C.rf5 * C.ts) + C.et32) / 2
    return C

rows = []  # one row per labelled patch: source, village, code, real(bool/None), score
def add(src, village, code, real, score):
    rows.append(dict(source=src, village=village, code=str(code), real=real, score=score))

# ---- A: batches 1-2
for b in ['batch01', 'batch02']:
    L = pd.read_csv(K + b + '/lab/labels60.csv')
    L = L[L.label != 'U']
    for r in L.itertuples():
        add('A batch ' + b[-1], r.village.rsplit('-', 1)[0], r.village.rsplit('-', 1)[1], r.label in ('N', 'C'), r.score)

# ---- B: rolling2
L = pd.read_csv(W + 'kerala_rolling2/lab/labels60.csv'); L = L[L.label != 'U']
for r in L.itertuples():
    add('B rolling-10 (Dec)', r.village.rsplit('-', 1)[0], r.village.rsplit('-', 1)[1], r.label in ('N', 'C'), r.score)

# ---- C: Logistic regression units (v3 score already in s)
L = pd.read_csv(W + 'v4/decmar/rolling10_scores.csv')
for r in L.itertuples():
    add('C rolling-10 (Logistic regression units)', r.village.rsplit('-', 1)[0], r.village.rsplit('-', 1)[1], bool(r.y), r.s)

# ---- D: Thrissur thr5 -> compute dm features, score v3
d = W + 'v4/thr5/'; BN = json.load(open(d + 'data/bands.json')); V = json.load(open(d + 'data/villages.geojson'))
C = pd.read_csv(d + 'outputs/cands.csv')
G = {f['properties']['id']: shape(f['geometry']) for f in json.load(open(d + 'outputs/cands.geojson'))['features']}
fwd = Transformer.from_crs('EPSG:4326', 'EPSG:32643', always_xy=True).transform
MO = ['11', '12', '01', '02', '03']; extra = []
for f in V['features']:
    v = f['properties']['name']; n = v.replace(' ', '_')
    A = {k: rasterio.open(d + f'data/{n}_{k}.tif') for k in ('P0', 'P1')}; R = {k: A[k].read().astype(np.float32) for k in A}; tr = A['P0'].transform
    g = lambda k, bb: R[k][BN[k].index(bb)]
    inside = rf.geometry_mask([transform(fwd, shape(f['geometry']))], R['P0'].shape[1:], tr, invert=True)
    b0 = np.stack([g('P0', 'b_' + m) for m in MO]); b1 = np.stack([g('P1', 'b_' + m) for m in MO]); ok = (b0 < 255) & (b1 < 255)
    rise = np.where(ok, (b1 - b0) / 250, np.nan)
    with np.errstate(all='ignore'):
        drift = np.nanmedian(np.nanmedian(rise, 0)[inside]); r_ = rise[1:5] - drift
        dm_mean = np.nanmean(r_, 0); dm_n = np.nansum(r_ >= .15, 0)
    for pid in C[C.village == v].id:
        m = rf.geometry_mask([transform(fwd, G[pid])], inside.shape, tr, invert=True)
        extra.append(dict(id=pid, dm_mean=float(np.nanmean(dm_mean[m])) if m.any() else np.nan, dm_n=float(np.nanmean(dm_n[m])) if m.any() else np.nan))
C = C.merge(pd.DataFrame(extra), on='id').merge(pd.read_csv(d + 'outputs/ts_features.csv').rename(columns={'key': 'id'}), on='id', how='left')
C = v3score(C); C['flag'] = (C.score >= THR).astype(int)
THR5 = C
L = pd.read_csv(d + 'outputs/labels.csv').merge(C[['id', 'score']], on='id'); L = L[L.label != 'UNSURE']
for r in L.itertuples():
    if r.village == 'Pilakkad':
        continue  # Pilakkad is a training village -> handled in E
    add('D Thrissur-5 (Nov)', r.village, {'Arangottukara': '627717', 'Pallur': '627718', 'Thalassery': '627719', 'Varavoor': '627721'}[r.village], r.label in ('NEW', 'CLEARED'), r.score)

# ---- G: 19 hilly villages (kerala_hilly), v3 frozen
for f in ['labels_hilly10_final.csv', 'labels18.csv']:
    L = pd.read_csv(W + 'kerala_hilly/lab/' + f); L = L[L.lab != 'U']
    for r in L.itertuples():
        add('G hilly-19 (steep, Dec)', r.village.rsplit('-', 1)[0], r.village.rsplit('-', 1)[1], r.lab in ('N', 'C'), r.score)

# ---- E: training villages, leave-one-village-out
DS = {'T1': 'v3', 'T2': 'v3b', 'T3': 'v3c', 'HILL': 'v4/hill', 'NEW': 'v4/new5'}
D = pd.read_csv(W + 'v4/p70/oof2.csv'); D['ds'] = D.key.str.split(':').str[0].map(DS)
D = D.merge(pd.read_csv(W + 'v4/decmar/decmar_feats.csv'), on=['id', 'ds'], how='left')
X = np.c_[D[M['F21']].fillna(0).values, D[M['TSF']].fillna(MED).values]
TR, TRDS = {}, {}
for k, dsd in DS.items():
    for f in json.load(open(W + dsd + '/data/villages.geojson'))['features']:
        TR[f['properties']['name']] = f['properties']['code']; TRDS[f['properties']['name']] = k
for v, code in TR.items():
    te = D.village == v; t1 = D.key.str.startswith('T1:') & ~te
    if D[te].key.str.startswith('T1:').any():
        rfs = [RandomForestClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=s, n_jobs=-1).fit(D.loc[t1, M['F5']].fillna(0).values, D.y[t1]) for s in range(5)]
    else:
        rfs = RF5
    rf5 = np.mean([m.predict_proba(D.loc[te, M['F5']].fillna(0).values)[:, 1] for m in rfs], 0)
    et = ExtraTreesClassifier(500, min_samples_leaf=3, max_features='sqrt', class_weight='balanced', random_state=0, n_jobs=-1).fit(X[~te], D.y[~te])
    s = (np.sqrt(rf5 * D.ts_lovo[te].values) + et.predict_proba(X[te])[:, 1]) / 2
    for yy, ss in zip(D.y[te], s):
        add('E training village (LOVO)', v, code, bool(yy), ss)

R = pd.DataFrame(rows)
R['flag'] = R.score >= THR
R['TP'] = R.real & R.flag; R['FP'] = ~R.real & R.flag; R['FN'] = R.real & ~R.flag; R['TN'] = ~R.real & ~R.flag
R.to_csv(K + 'all_tests_patches.csv', index=False)
pd.DataFrame([dict(village=v, code=c, set=TRDS[v], labelled=int((D.village == v).sum()), real=int(D.y[D.village == v].sum())) for v, c in TR.items()]).to_csv(K + 'training_villages.csv', index=False)
R = R[~R.source.str[0].isin(['C', 'G'])]  # user: drop Logistic regression units and hilly

def summ(g):
    tp, fp, fn, tn = (int(g[k].sum()) for k in ('TP', 'FP', 'FN', 'TN'))
    return pd.Series(dict(checked=len(g), real=tp + fn, TP=tp, TN=tn, FP=fp, FN=fn,
        precision_pct=round(100 * tp / (tp + fp)) if tp + fp else None, recall_pct=round(100 * tp / (tp + fn)) if tp + fn else None,
        F1_pct=round(200 * tp / (2 * tp + fp + fn)) if tp else None, accuracy_pct=round(100 * (tp + tn) / len(g))))

VV = R.groupby(['source', 'code', 'village']).apply(summ).reset_index()
VV['district'] = VV.code.map(lambda c: ML.district.get(c)); VV['taluk'] = VV.code.map(lambda c: ML.taluk.get(c))
VV['slope_deg'] = VV.code.map(lambda c: ML.slope.get(c)); VV['dist_coast_km'] = VV.code.map(lambda c: ML.dist.get(c))
VV['in_user_list'] = VV.code.isin(P.code)

# whole-village model output where a full v3 run exists
full = []
for b in ['batch01', 'batch02', 'batch03']:
    S = pd.read_csv(K + b + '/outputs/village_stats.csv', dtype={'code': str})
    for r in S.itertuples():
        full.append(dict(code=r.code, area_ha=r.area_ha, existing_built_ha=r.existing_built_ha, existing_built_pct=r.existing_built_pct,
                         cand_patches=r.cand_patches, flagged_patches=r.flagged_patches, flagged_ha=r.flagged_ha, raw_growth_pct=r.growth_pct_of_built, run=b))
for path, tag in [(W + 'kerala_rolling2/outputs/scores_v3.csv', 'rolling2')]:
    S = pd.read_csv(path)
    for v, g in S.groupby('village'):
        full.append(dict(code=v.rsplit('-', 1)[1], cand_patches=len(g), flagged_patches=int(g.flag.sum()), flagged_ha=round(g[g.flag == 1].ha.sum(), 2), run=tag))
for v, g in THR5.groupby('village'):
    code = {'Arangottukara': '627717', 'Pallur': '627718', 'Thalassery': '627719', 'Varavoor': '627721', 'Pilakkad': '627720'}[v]
    full.append(dict(code=code, cand_patches=len(g), flagged_patches=int(g.flag.sum()), flagged_ha=round(g[g.flag == 1].px.sum() / 100, 2), run='thr5'))
FT = v3score(pd.read_csv(W + 'fresh_test/outputs/cands.csv').merge(pd.read_csv(W + 'fresh_test/outputs/ts_features.csv').rename(columns={'key': 'id'}), on='id', how='left'))
FT['flag'] = FT.score >= THR
for v, g in FT.groupby('village'):
    full.append(dict(code=v.rsplit('-', 1)[1], cand_patches=len(g), flagged_patches=int(g.flag.sum()), flagged_ha=round(g[g.flag].px.sum() / 100, 2), run='fresh_test'))
FU = pd.DataFrame(full).drop_duplicates('code', keep='first').set_index('code'); FU.to_csv(K + 'all_tests_fullrun.csv')

# final per-village table: every tested village + every model-run village of the user's list
codes = list(dict.fromkeys(list(VV.code) + list(FU.index)))
out = []
for c in codes:
    a = VV[VV.code == c]
    base = dict(code=c, village=(a.village.iloc[0] if len(a) else (ML.name.get(c) if isinstance(ML.name.get(c), str) else f'Town {c}')),
                district=ML.district.get(c), taluk=ML.taluk.get(c), slope_deg=ML.slope.get(c), dist_coast_km=ML.dist.get(c),
                in_user_list=c in set(P.code), user_list_batch=(int(P.set_index('code').batch.get(c)) if c in set(P.code) else None))
    base.update({k: FU.loc[c, k] if c in FU.index and k in FU.columns else None for k in
                 ('area_ha', 'existing_built_ha', 'existing_built_pct', 'cand_patches', 'flagged_patches', 'flagged_ha', 'raw_growth_pct')})
    if len(a):
        for r in a.itertuples():
            out.append({**base, 'test_source': r.source, 'photo_checked': 'yes', **{k: getattr(r, k) for k in ('checked', 'real', 'TP', 'TN', 'FP', 'FN', 'precision_pct', 'recall_pct', 'F1_pct', 'accuracy_pct')}})
    else:
        out.append({**base, 'test_source': 'model run only (' + str(FU.loc[c, 'run']) + ')', 'photo_checked': 'no'})
O = pd.DataFrame(out)
O['village'] = np.where(O.village == 'Town', 'Town ' + O.code, O.village.str.replace('_', ' '))
O = O.sort_values(['photo_checked', 'test_source', 'district', 'village'], ascending=[False, True, True, True])
for c in ('cand_patches', 'flagged_patches', 'user_list_batch', 'checked', 'real', 'TP', 'TN', 'FP', 'FN'):
    O[c] = O[c].astype('Int64')
DESK = 'C:/Users/Sneha/OneDrive/Desktop/'
O.to_csv(DESK + 'Kerala_v3_All_Tests_by_village_v3.csv', index=False)

# summaries
S1 = R.groupby('source').apply(summ); S1.loc['ALL tests'] = summ(R)
R['district'] = R.code.map(lambda c: ML.district.get(c))
S2 = R.groupby('district').apply(summ)
fair = R[~R.source.str.startswith('E')]
S1.loc['ALL excluding training villages'] = summ(fair)
S = pd.concat([S1.assign(group_by='test set'), S2.assign(group_by='district')]).reset_index().rename(columns={'index': 'group'})
S.to_csv(DESK + 'Kerala_v3_All_Tests_summary_v3.csv', index=False)
print(S.to_string()); print('villages rows', len(O), 'photo-checked villages', O[O.photo_checked == 'yes'].code.nunique(), 'patches', len(R))
print('33 done covered:', P[P.batch == 0].code.isin(O.code).sum(), '/ 33; photo-checked among them', P[P.batch == 0].code.isin(VV.code).sum())
