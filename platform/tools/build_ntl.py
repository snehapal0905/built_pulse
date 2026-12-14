"""Join the user's NTL file (Kerala_NTL_Yearly_v2) to the 686 platform villages.
1) name match (district+village), 2) exact match of the 4 yearly NTL values from GEE (same method, checked identical on 504),
3) else compute the same measures from GEE values and rank them against the file.  -> data/ntl.csv"""
import csv, re, numpy as np, pandas as pd
N = pd.read_excel('C:/Users/Sneha/Downloads/Kerala_NTL_Yearly_v2_2023_2026.xlsx', 'Yearly')
G = pd.read_csv('data/ntl_gee.csv', dtype={'code': str})
C = pd.DataFrame([{k: v for k, v in r.items() if k != 'WKT'} for r in csv.DictReader(open('C:/Users/Sneha/Downloads/Census Village Boundary.csv', encoding='utf-8-sig')) if 'KERALA' in r['STATE_NAME'].upper()])
nz = lambda s: re.sub(r'[^a-z0-9]', '', str(s).lower())
C['k'] = C.DISTRICT_NAME.map(nz) + '|' + C.VILLAGE_NAME.map(nz); N['k'] = N.DISTRICT_NAME.map(nz) + '|' + N.VILLAGE_NAME.map(nz)
Y = [f'ntl_{y}' for y in (2023, 2024, 2025, 2026)]
N['vk'] = N[Y].round(3).astype(str).agg('|'.join, axis=1); G['vk'] = G[Y].round(3).astype(str).agg('|'.join, axis=1)
G = G.merge(C[['VILLAGE_CODE', 'k']], left_on='code', right_on='VILLAGE_CODE', how='left')
KEEP = ['MASTER_ID', 'VILLAGE_NAME'] + Y + ['cagr_23_26_pct', 'trend_slope_score', 'score', 'rank_cagr', 'rank_slope', 'rank_score', 'score_bucket', 'cagr_bucket', 'slope_bucket', 'spike_flag']
byk = N.set_index('k'); byv = N.drop_duplicates('vk', keep=False).set_index('vk')
rows = []
n = len(N); c_lo, c_hi = N.cagr_23_26_pct.min(), N.cagr_23_26_pct.max(); s_lo, s_hi = N.trend_slope_score.min(), N.trend_slope_score.max()
def bucket(r): return 'Very High' if r <= .1 * n else 'High' if r <= .3 * n else 'Medium' if r <= .55 * n else 'Low' if r <= .8 * n else 'Very Low'
for g in G.itertuples():
    if isinstance(g.k, str) and g.k in byk.index: r = byk.loc[g.k, KEEP].to_dict(); src = 'your file (name)'
    elif g.vk in byv.index: r = byv.loc[g.vk, KEEP].to_dict(); src = 'your file (same NTL values)'
    else:
        v = np.maximum([getattr(g, y) for y in Y], 1e-9); cagr = ((v[3] / v[0]) ** (1 / 3) - 1) * 100
        slope = (np.exp(np.polyfit([2023, 2024, 2025, 2026], np.log(v), 1)[0]) - 1) * 100
        sc = .5 * (slope - s_lo) / (s_hi - s_lo) + .5 * (cagr - c_lo) / (c_hi - c_lo)
        rk = int((N.score > sc).sum() + 1)
        r = dict(MASTER_ID=None, VILLAGE_NAME=None, **{y: getattr(g, y) for y in Y}, cagr_23_26_pct=round(cagr, 2), trend_slope_score=round(slope, 2), score=round(sc, 4),
                 rank_cagr=int((N.cagr_23_26_pct > cagr).sum() + 1), rank_slope=int((N.trend_slope_score > slope).sum() + 1), rank_score=rk, score_bucket=bucket(rk),
                 cagr_bucket=None, slope_bucket=None, spike_flag=None); src = 'computed (same method, GEE)'
    r['code'] = g.code; r['ntl_source'] = src; rows.append(r)
R = pd.DataFrame(rows); R.to_csv('data/ntl.csv', index=False)
print(R.ntl_source.value_counts()); print(R.score_bucket.value_counts())
