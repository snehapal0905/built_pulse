"""Learn from labels: tune Random Forest ensemble v3 per slope group, learn change type, report per-group accuracy.
Training data = your platform labels (weight 3) + earlier Claude photo checks (batch 1, batch 2, Logistic regression test villages; weight 1)."""
import os, glob, json, joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = HERE + '/data'
K = 'C:/Users/Sneha/Downloads/wayanad_final/kerala_all'
VIL = pd.read_csv(DATA + '/villages.csv', dtype={'code': str}).set_index('code')
FEATS = ['rf5', 'ts', 'et32', 'd_bright', 'dm_mean', 'd_vv', 'd_vh', 'd_ndvi', 'd_bsi', 'now', 'base', 'drise', 'nrise', 'old_near', 'slope', 'log_px', 'grpB']
POS = {'barren_to_built', 'new_built', 'cleared', 'shifted'}   # shifted = real change right next to the patch (counts as correct)
NEG = {'no_change'}

def master_slope(code):
    return VIL.slope.get(code, np.nan)

def feature_table():
    rows = []
    for d in glob.glob(K + '/*/') + glob.glob(HERE + '/runs/v3/*/'):
        if not os.path.exists(d + 'outputs/scores_v3.csv'): continue
        S = pd.read_csv(d + 'outputs/scores_v3.csv'); C = pd.read_csv(d + 'outputs/cands.csv')
        rows.append(S.merge(C.drop(columns=['village', 'lon', 'lat', 'px', 'dm_mean', 'd_bright'], errors='ignore'), on='id', how='left'))
    F = pd.concat(rows).drop_duplicates('id', keep='last')
    F['code'] = F.id.str[1:7]; F['log_px'] = np.log(F.px.clip(lower=1))
    F['group'] = [VIL.group.get(c, 'A' if (s if pd.notna(s) else 5) < 7.5 else 'B') for c, s in zip(F.code, F.slope)]
    F['grpB'] = (F.group == 'B').astype(float)
    return F

def labels():
    out = []
    U = pd.read_csv(DATA + '/labels.csv', dtype={'code': str})
    U = U[(U.model == 'v3') & U.label.isin(POS | NEG)].drop_duplicates('pid', keep='last')
    out.append(pd.DataFrame(dict(id=U.pid, y=U.label.isin(POS).astype(int), type=U.label, w=3.0, who='you')))
    for b in ['batch01', 'batch02', 'karan11']:
        p = f'{K}/{b}/lab/labels60.csv'
        if os.path.exists(p):
            L = pd.read_csv(p); L = L[L.label.isin(['N', 'C', 'O'])]
            out.append(pd.DataFrame(dict(id=L.id, y=L.label.isin(['N', 'C']).astype(int),
                                         type=L.label.map({'N': 'new_built', 'C': 'cleared', 'O': 'no_change'}), w=1.0, who='claude')))
    p = f'{K}/slope8cmp/lab/labels_sites.csv'     # 8-10 deg comparison test: site labels -> each of Random Forest ensemble v3's patches in the site
    if os.path.exists(p):
        S = pd.read_csv(p); S = S[S.label.isin(['N', 'C', 'O']) & S.ours_ids.notna()]
        S = S.assign(id=S.ours_ids.str.split(';')).explode('id')
        out.append(pd.DataFrame(dict(id=S.id, y=S.label.isin(['N', 'C']).astype(int),
                                     type=S.label.map({'N': 'new_built', 'C': 'cleared', 'O': 'no_change'}), w=1.0, who='claude')))
    L = pd.concat(out).drop_duplicates('id', keep='first')   # your label wins
    return L

def pr(y, f):
    tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum()); fn = int((~f & (y == 1)).sum())
    return dict(TP=tp, FP=fp, FN=fn, P=round(100 * tp / max(tp + fp, 1)), R=round(100 * tp / max(tp + fn, 1)),
                F1=round(200 * tp / max(2 * tp + fp + fn, 1)))

def retrain():
    F = feature_table(); L = labels().merge(F, on='id', how='inner')
    if len(L) < 50: return dict(error=f'only {len(L)} labelled patches with features; need 50+')
    X = L[FEATS].astype(float).fillna(0).values; y = L.y.values; w = L.w.values; g = L.code.values
    mu, sd = X.mean(0), X.std(0) + 1e-9
    oof = np.zeros(len(L)); gk = GroupKFold(n_splits=min(10, len(set(g))))
    for tr, te in gk.split(X, y, g):
        m = LogisticRegression(C=0.5, max_iter=2000).fit((X[tr] - mu) / sd, y[tr], sample_weight=w[tr]); oof[te] = m.predict_proba((X[te] - mu) / sd)[:, 1]
    thr = {}; report = {}
    for grp in ['A', 'B']:
        k = (L.group == grp).values
        if k.sum() < 10: thr[grp] = 0.5; continue
        best = max(np.arange(0.2, 0.8, 0.01), key=lambda t: pr(y[k], oof[k] >= t)['F1'])
        thr[grp] = round(float(best), 2)
        report[grp] = dict(labelled=int(k.sum()), villages=int(L[k].code.nunique()),
                           my_model_v3=pr(y[k], L.score.values[k] >= 0.41),
                           v3_best_cutoff=dict(cut=round(float(max(np.arange(0.2, 0.7, 0.01), key=lambda t: pr(y[k], L.score.values[k] >= t)['F1'])), 2)),
                           tuned=pr(y[k], oof[k] >= thr[grp]), tuned_cutoff=thr[grp])
        c = report[grp]['v3_best_cutoff']['cut']; report[grp]['v3_best_cutoff'].update(pr(y[k], L.score.values[k] >= c))
    m = LogisticRegression(C=0.5, max_iter=2000).fit((X - mu) / sd, y, sample_weight=w)
    T = dict(features=FEATS, mean=mu.tolist(), scale=sd.tolist(), coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]), thr=thr,
             trained_on=dict(total=int(len(L)), yours=int((L.who == 'you').sum()), claude=int((L.who == 'claude').sum())))
    # change-type classifier (only from positives with a type)
    P = L[L.y == 1]; typed = P[P.type.isin(POS - {'shifted'})]
    if len(typed) >= 30 and typed.type.nunique() >= 2:
        clf = RandomForestClassifier(300, min_samples_leaf=3, random_state=0).fit(typed[FEATS].astype(float).fillna(0).values, typed.type)
        joblib.dump(dict(clf=clf, features=FEATS), DATA + '/type_model.joblib'); T['type_model'] = True
    json.dump(T, open(DATA + '/v3_tuned.json', 'w'))
    imp = sorted(zip(FEATS, m.coef_[0]), key=lambda x: -abs(x[1]))[:6]
    tips = advice(report, L, oof, thr)
    out = dict(ok=True, report=report, trained_on=T['trained_on'], top_features=[(f, round(c, 2)) for f, c in imp], tips=tips)
    json.dump(out, open(DATA + '/retrain_report.json', 'w'), indent=1)
    return out

def advice(report, L, oof, thr):
    tips = []
    for grp, r in report.items():
        a, t, b = r['my_model_v3'], r['tuned'], r['v3_best_cutoff']
        tips.append(f"Group {grp}: Random Forest ensemble v3 now P{a['P']} R{a['R']} (F1 {a['F1']}). Best simple cut-off {b['cut']} gives P{b['P']} R{b['R']}. "
                    f"Tuned model (cut-off {r['tuned_cutoff']}) gives P{t['P']} R{t['R']} (F1 {t['F1']}, tested on villages it did not see).")
        if t['F1'] >= a['F1'] + 3: tips.append(f"  -> Group {grp}: use the tuned model, it is clearly better here.")
        elif b['F1'] >= a['F1'] + 3: tips.append(f"  -> Group {grp}: keep Random Forest ensemble v3 but change cut-off 0.41 -> {b['cut']}.")
        else: tips.append(f"  -> Group {grp}: Random Forest ensemble v3 is already about as good as it gets with these features; more labels needed.")
    fn = L[(L.y == 1) & (L.score < 0.41)]; tp = L[(L.y == 1) & (L.score >= 0.41)]
    if len(fn) > 10:
        tips.append(f"Missed changes (FN, {len(fn)}): radar change d_vv {fn.d_vv.median():.2f} vs {tp.d_vv.median():.2f} for caught ones, "
                    f"brightness change {fn.d_bright.median():.3f} vs {tp.d_bright.median():.3f}, size {int(fn.px.median()*100)} m2 vs {int(tp.px.median()*100)} m2. "
                    "Weak signals = small houses under trees; a new branch using higher-resolution imagery would be needed to catch them.")
    return tips

def stats():
    U = pd.read_csv(DATA + '/labels.csv', dtype={'code': str})
    U = U.drop_duplicates(['model', 'pid'], keep='last')
    out = {}
    for grp in ['A', 'B']:
        G = U[U.group == grp]; missed = int((G.label == 'missed').sum()); r = {}
        for m, cut in [('v3', 0.41), ('karan', 0.5)]:
            d = G[(G.model == m) & G.label.isin(POS | NEG)]
            if not len(d): continue
            sc = pd.to_numeric(d.score, errors='coerce'); f = (sc >= cut) | sc.isna() if m == 'karan' else sc >= cut
            y = d.label.isin(POS).values; res = pr(y.astype(int), f.values); res['FN'] += missed
            res['R'] = round(100 * res['TP'] / max(res['TP'] + res['FN'], 1)); res['labelled'] = len(d); r[m] = res
        out[grp] = dict(models=r, missed_points=missed, labels=int(len(G)))
    rep = json.load(open(DATA + '/retrain_report.json')) if os.path.exists(DATA + '/retrain_report.json') else None
    return dict(your_labels=out, total=int(len(U)), last_retrain=rep,
                earlier_checks={'A': dict(P=56, R=54, villages=14), 'B': dict(P=70, R=64, villages=13),
                                'note': 'Claude photo checks on villages the model never trained on (batch 1, 2, rolling-10, Thrissur)'})

if __name__ == '__main__':
    print(json.dumps(retrain(), indent=1))
