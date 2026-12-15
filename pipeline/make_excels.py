"""Two Excel files for the user (run all_tests.py first):
  Desktop/Kerala_v3_60_Villages_Results.xlsx      - batches 1-3, every village
  Desktop/Kerala_v3_Earlier_Train_Test_Villages.xlsx - every village used before for training or testing"""
import csv, glob, os, numpy as np, pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment

K = 'C:/Users/Sneha/Downloads/wayanad_final/kerala_all/'; DESK = 'C:/Users/Sneha/OneDrive/Desktop/'
ML = pd.read_csv(K + 'master_list.csv', dtype={'code': str}).set_index('code')
csv.field_size_limit(2**31 - 1)
CEN = {r['VILLAGE_CODE']: (r['DISTRICT_NAME'], r['SUB_DISTRICT_NAME'], r['VILLAGE_NAME']) for r in csv.DictReader(open('C:/Users/Sneha/Downloads/Census Village Boundary.csv', encoding='utf-8-sig')) if r['STATE_NAME'].upper() == 'KERALA'}
dist_of = lambda c: CEN.get(str(c), ('', '', ''))[0]; tal_of = lambda c: CEN.get(str(c), ('', '', ''))[1]
WB = pd.read_csv(K + 'wayback_check.csv', dtype={'code': str}).set_index('code')
R = pd.read_csv(K + 'all_tests_patches.csv', dtype={'code': str})
R['district'] = R.code.map(dist_of)
FAIR = R[~R.source.str[0].isin(['C', 'G'])]          # user asked: Logistic regression units + hilly not in totals

def acc(g):
    tp, fp, fn, tn = (int(g[k].sum()) for k in ('TP', 'FP', 'FN', 'TN'))
    return pd.Series({'Patches checked': len(g), 'Real changes': tp + fn, 'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn,
                      'Precision %': round(100 * tp / (tp + fp)) if tp + fp else np.nan, 'Recall %': round(100 * tp / (tp + fn)) if tp + fn else np.nan})

DIST = FAIR.groupby('district').apply(acc); ALL = acc(FAIR)

def verdict(p, r):
    if pd.isna(p): return 'not photo-checked'
    s = []
    s.append('precision good' if p >= 65 else 'precision OK' if p >= 55 else 'precision low (many false alarms)')
    s.append('recall good' if r >= 65 else 'recall OK' if r >= 55 else 'recall low (misses many)')
    return ', '.join(s)

def style(w):
    hdr = PatternFill('solid', fgColor='1F3A55')
    for ws in w.book.worksheets:
        for c in ws[1]:
            c.font = Font(bold=True, color='FFFFFF'); c.fill = hdr; c.alignment = Alignment(wrap_text=True, vertical='top')
        ws.row_dimensions[1].height = 45
        for col in ws.columns:
            L = max(len(str(c.value or '')) for c in col[1:]) if len(col) > 1 else 10
            ws.column_dimensions[col[0].column_letter].width = 100 if ws.title.startswith('Read') else max(9, min(34, max(L, 8) + 2))
        if ws.title.startswith('Read'):
            for row in ws.iter_rows(min_row=2):
                for c in row: c.alignment = Alignment(wrap_text=True, vertical='top')
        ws.freeze_panes = 'A2'

def readme(lines):
    return pd.DataFrame({'Explanation (simple)': lines})

# ====================== EXCEL 1: 60 villages ======================
ST, LB = [], []
for b in sorted(glob.glob(K + 'batch0[1-3]')):
    n = os.path.basename(os.path.normpath(b))
    ST.append(pd.read_csv(b + '/outputs/village_stats.csv', dtype={'code': str}).assign(batch=n))
    if os.path.exists(b + '/lab/labels60.csv'): LB.append(pd.read_csv(b + '/lab/labels60.csv'))
S = pd.concat(ST, ignore_index=True)
L = pd.concat(LB, ignore_index=True); L = L[L.label != 'U']; L['y'] = L.label.isin(['N', 'C'])
L['TP'] = L.y & (L.flag == 1); L['FP'] = ~L.y & (L.flag == 1); L['FN'] = L.y & (L.flag == 0); L['TN'] = ~L.y & (L.flag == 0)
A = L.groupby('village').apply(lambda g: pd.concat([acc(g), pd.Series({'New building (N)': int((g.label == 'N').sum()), 'Cleared (C)': int((g.label == 'C').sum())})]))
S = S.join(A, on='village')
S['Village'] = S.village.str.rsplit('-', n=1).str[0].str.replace('_', ' '); S.loc[S.Village == 'Town', 'Village'] = 'Town ' + S.code + ' (census town)'
S['Taluk'] = S.code.map(lambda c: ML.taluk.get(c)); S['Slope'] = S.code.map(lambda c: ML.slope.get(c)); S['Coast km'] = S.code.map(lambda c: ML.dist.get(c))
S['Photo-checked'] = np.where(S['Precision %'].notna(), 'YES', 'no')
own = S['Precision %'].notna()
S['P used %'] = np.where(own, S['Precision %'], S.district.map(DIST['Precision %']).fillna(ALL['Precision %']))
S['R used %'] = np.where(own, S['Recall %'], S.district.map(DIST['Recall %']).fillna(ALL['Recall %']))
S['P/R from'] = np.where(own, 'own photo-check', np.where(S.district.isin(DIST.index), 'district average (' + S.district.astype(str) + ')', 'Kerala average'))
f = S['P used %'] / S['R used %']
S['Est. real new sites'] = (S.flagged_patches * f).round(0).astype(int)
S['Est. real change ha'] = (S.flagged_ha * f).round(2)
S['Est. growth % of built'] = (100 * S['Est. real change ha'] / S.existing_built_ha).round(1)
S['New sites per 100 ha'] = (100 * S['Est. real new sites'] / S.area_ha).round(1)
S['Wayback after-photo points (of 6)'] = S.code.map(WB.new_photo_pts); S['Newest Wayback photo'] = S.code.map(WB.newest)
S['Verdict'] = [verdict(p, r) for p, r in zip(S['Precision %'], S['Recall %'])]
S = S.rename(columns={'batch': 'Batch', 'district': 'District', 'code': 'Code', 'area_ha': 'Area ha', 'existing_built_ha': 'Existing built ha', 'existing_built_pct': 'Existing built %',
    'cand_patches': 'Candidate patches (>=300 m2)', 'cand_ha': 'Candidate ha', 'flagged_patches': 'Flagged sites (v3)', 'flagged_ha': 'Flagged ha',
    'patch_300_499m2': 'Flagged 300-499 m2', 'patch_500_999m2': 'Flagged 500-999 m2', 'patch_1000_4999m2': 'Flagged 1000-4999 m2', 'patch_5000m2_plus': 'Flagged >=5000 m2',
    'growth_pct_of_built': 'Raw growth % (flagged ha / built ha)'})
cols = ['Batch', 'District', 'Taluk', 'Code', 'Village', 'Area ha', 'Slope', 'Coast km', 'Existing built ha', 'Existing built %',
        'Candidate patches (>=300 m2)', 'Candidate ha', 'Flagged sites (v3)', 'Flagged ha', 'Flagged 300-499 m2', 'Flagged 500-999 m2', 'Flagged 1000-4999 m2', 'Flagged >=5000 m2',
        'Raw growth % (flagged ha / built ha)', 'Photo-checked', 'Patches checked', 'Real changes', 'New building (N)', 'Cleared (C)', 'TP', 'TN', 'FP', 'FN', 'Precision %', 'Recall %', 'Verdict',
        'P used %', 'R used %', 'P/R from', 'Est. real new sites', 'Est. real change ha', 'Est. growth % of built', 'New sites per 100 ha', 'Wayback after-photo points (of 6)', 'Newest Wayback photo']
S = S[cols].sort_values(['Batch', 'District', 'Village'])
for c in ('Patches checked', 'Real changes', 'New building (N)', 'Cleared (C)', 'TP', 'TN', 'FP', 'FN'):
    S[c] = S[c].astype('Int64')

DS1 = S.groupby('District').agg(**{'Villages': ('Code', 'count'), 'Photo-checked villages': ('Photo-checked', lambda x: (x == 'YES').sum()),
    'Area ha': ('Area ha', 'sum'), 'Existing built ha': ('Existing built ha', 'sum'), 'Flagged sites (v3)': ('Flagged sites (v3)', 'sum'), 'Flagged ha': ('Flagged ha', 'sum'),
    'Est. real new sites': ('Est. real new sites', 'sum'), 'Est. real change ha': ('Est. real change ha', 'sum')}).round(1)
DS1['Est. growth % of built'] = (100 * DS1['Est. real change ha'] / DS1['Existing built ha']).round(1)
DS1['District precision % (all fair tests)'] = DS1.index.map(DIST['Precision %']); DS1['District recall % (all fair tests)'] = DS1.index.map(DIST['Recall %'])
DS1.loc['ALL 60 villages'] = DS1.sum(numeric_only=True); DS1.loc['ALL 60 villages', 'Est. growth % of built'] = round(100 * DS1.loc['ALL 60 villages', 'Est. real change ha'] / DS1.loc['ALL 60 villages', 'Existing built ha'], 1)
DS1.loc['ALL 60 villages', ['District precision % (all fair tests)', 'District recall % (all fair tests)']] = [ALL['Precision %'], ALL['Recall %']]
ACC1 = L.assign(Batch=L.village.map(dict(zip(pd.concat(ST).village, pd.concat(ST).batch)))).groupby('Batch').apply(acc)
ACC1.loc['Batch 1 + 2 (10 villages)'] = acc(L)

R1 = readme([
 'WHAT IS THIS FILE: Ensemble v3 model result for the 60 villages of your list run so far (batch 1, 2, 3 = 20 villages each). Coastal villages (<=10 km from sea) are not here.',
 'PERIOD: "before" = Nov 2024 - Mar 2025, "after" = Nov 2025 - Mar 2026. Satellite: Sentinel-2 + Sentinel-1 + Dynamic World, 10 m pixels.',
 'PATCH: a group of 10 m pixels where "built" went up. Smallest patch = 3 pixels = 300 m2 (about one big house with its plot).',
 'CANDIDATE PATCH: passed the first filter (gate). FLAGGED SITE: candidate whose v3 score >= 0.41, i.e. model says "new construction here". Example: 127 candidates, 43 flagged.',
 'EXISTING BUILT: building area already there (Google Open Buildings). Existing built % = built ha / village area. Example: 63 ha built in 1,166 ha = 5.4%.',
 'RAW GROWTH % = flagged ha / existing built ha. This is TOO HIGH, because a patch also contains the cleared land around a house, and some flagged sites are false alarms. Do not quote it as growth.',
 'PHOTO-CHECK: in 5 villages per batch I took 60 random candidate patches and compared Esri Wayback before/after photos without seeing the score. Batch 3 is not photo-checked (you said stop).',
 'Labels: N = new building / extension, C = land cleared for construction, O = no change (repaint, crop/rubber replant, dry grass, road work), U = cannot tell (left out).',
 'TP = model said change and photo shows change (correct). FP = model said change, photo shows nothing (false alarm). FN = model said nothing, photo shows change (missed). TN = both say nothing (correct).',
 'PRECISION = TP / (TP + FP) = out of 100 red sites, how many are real. RECALL = TP / (TP + FN) = out of 100 real changes, how many the model caught. Example Muvattupuzha: TP 14, FP 4, FN 12 -> P 14/18 = 78%, R 14/26 = 54%.',
 'P USED / R USED: own photo-check if the village was checked, otherwise the district average from all fair tests (sheet "District summary"), otherwise the Kerala average.',
 'EST. REAL NEW SITES = flagged sites x P / R. Example: 43 flagged, P 78%, R 54% -> 43 x 0.78 / 0.54 = 62 real change sites (remove false alarms, add the ones missed). This is the best number for "how much is the village growing".',
 'EST. GROWTH % OF BUILT = est. real change ha / existing built ha. Still a bit high (patch area > house area). NEW SITES PER 100 HA lets you compare villages of different size.',
 'VERDICT: precision / recall >= 65 good, 55-64 OK, below 55 low.',
 'LIMITS: (1) labels were put by Claude from photos, not checked by you; (2) recall counts only patches that passed the gate - about 18% of real changes never become patches; (3) for unchecked villages the district average is a guess, villages in one district varied from P 41% to 91%.'])
with pd.ExcelWriter(DESK + 'Kerala_v3_60_Villages_Results.xlsx', engine='openpyxl') as w:
    R1.to_excel(w, index=False, sheet_name='Read me')
    S.to_excel(w, index=False, sheet_name='60 villages')
    DS1.reset_index().to_excel(w, index=False, sheet_name='District summary')
    ACC1.reset_index().to_excel(w, index=False, sheet_name='Photo-check accuracy')
    style(w)

# ====================== EXCEL 2: earlier train/test villages ======================
TV = pd.read_csv(K + 'training_villages.csv', dtype={'code': str})
SETN = {'T1': 'Test 1 set (Dec, first labels)', 'T2': 'Test 2 set', 'T3': 'Test 3 set', 'HILL': '"Hill" set (actually rolling 3-8 deg)', 'NEW': 'New-5 set'}
E = R[R.source.str.startswith('E')].groupby('code').apply(acc)
TV = TV.join(E, on='code')
TV['District'] = TV.code.map(dist_of); TV['Taluk'] = TV.code.map(tal_of)
TV['Label set'] = TV.set.map(SETN)
TV['Used to train'] = np.where(TV.set == 'T1', 'RF5 + ET32 (+TS)', 'ET32 (+TS)')
TV['No change in labels'] = TV.labelled - TV.real
TV['In your 686 list'] = TV.code.isin(ML.index)
TV['Verdict'] = [verdict(p, r) for p, r in zip(TV['Precision %'], TV['Recall %'])]
TV = TV.rename(columns={'village': 'Village', 'code': 'Code', 'labelled': 'Labelled patches', 'real': 'Real (N+C)'})
TV = TV[['District', 'Taluk', 'Code', 'Village', 'Label set', 'Used to train', 'In your 686 list', 'Labelled patches', 'Real (N+C)', 'No change in labels',
         'TP', 'TN', 'FP', 'FN', 'Precision %', 'Recall %', 'Verdict']].sort_values(['District', 'Village'])

FUR = pd.read_csv(K + 'all_tests_fullrun.csv', dtype={'code': str}).set_index('code')
def tests(prefix, note):
    g = R[R.source.str.startswith(prefix)]
    T = g.groupby(['code', 'village']).apply(acc).reset_index()
    T['District'] = T.code.map(dist_of); T['Taluk'] = T.code.map(tal_of); T['Test'] = note
    T['Candidate patches'] = T.code.map(FUR.cand_patches) if 'cand_patches' in FUR else np.nan
    T['Flagged sites (v3)'] = T.code.map(FUR.flagged_patches); T['Flagged ha'] = T.code.map(FUR.flagged_ha)
    T['In your 686 list'] = T.code.isin(ML.index)
    T['Verdict'] = [verdict(p, r) for p, r in zip(T['Precision %'], T['Recall %'])]
    return T.rename(columns={'code': 'Code', 'village': 'Village'})
TT = pd.concat([tests('B', 'Rolling-10 (Dec 2026), 60 random patches/village'), tests('D', 'Thrissur-4 (Nov 2026)')])
FTR = FUR[FUR.run == 'fresh_test'].reset_index()
FTR = pd.DataFrame({'Code': FTR.code, 'Village': FTR.code.map(lambda c: CEN.get(c, ('', '', c))[2]), 'District': FTR.code.map(dist_of), 'Taluk': FTR.code.map(tal_of),
                    'Test': 'Model run only (Dec v4 trial) - never photo-checked', 'Candidate patches': FTR.cand_patches, 'Flagged sites (v3)': FTR.flagged_patches, 'Flagged ha': FTR.flagged_ha,
                    'In your 686 list': FTR.code.isin(ML.index), 'Verdict': 'not photo-checked'})
TT = pd.concat([TT, FTR], ignore_index=True)
TT = TT[['Test', 'District', 'Taluk', 'Code', 'Village', 'In your 686 list', 'Candidate patches', 'Flagged sites (v3)', 'Flagged ha', 'Patches checked', 'Real changes', 'TP', 'TN', 'FP', 'FN', 'Precision %', 'Recall %', 'Verdict']]
HK = pd.concat([tests('G', 'Hilly-19 (steep)'), tests('C', 'Rolling-10 (Logistic regression units)')])
HK = HK[['Test', 'District', 'Taluk', 'Code', 'Village', 'In your 686 list', 'Patches checked', 'Real changes', 'TP', 'TN', 'FP', 'FN', 'Precision %', 'Recall %', 'Verdict']]

SUM = []
for name, pre, inc in [('Training villages, fair test (leave-one-village-out)', 'E', 'yes'), ('Rolling-10 (Dec)', 'B', 'yes'), ('Thrissur-4 (Nov)', 'D', 'yes'),
                       ('New: batch 1 (this week)', 'A batch 1', 'yes'), ('New: batch 2 (this week)', 'A batch 2', 'yes'),
                       ('Hilly-19 (steep)', 'G', 'NO - you asked to leave out'), ('Rolling-10 Logistic regression units', 'C', 'NO - you asked to leave out')]:
    SUM.append(pd.concat([pd.Series({'Test': name, 'Villages': R[R.source.str.startswith(pre)].code.nunique(), 'In grand total': inc}), acc(R[R.source.str.startswith(pre)])]))
SUM.append(pd.concat([pd.Series({'Test': 'GRAND TOTAL (all "yes" rows)', 'Villages': FAIR.code.nunique(), 'In grand total': ''}), acc(FAIR)]))
NT = FAIR[~FAIR.source.str.startswith('E')]
SUM.append(pd.concat([pd.Series({'Test': 'GRAND TOTAL without training villages (fairest number)', 'Villages': NT.code.nunique(), 'In grand total': ''}), acc(NT)]))
SUM = pd.DataFrame(SUM)

R2 = readme([
 'WHAT IS THIS FILE: every village that was used BEFORE this week, either to TRAIN the v3 model or to TEST it. The 60 new villages are in the other file.',
 'TRAINING VILLAGES (25): their photo-labelled patches (1,905 patches, 465 real) were used to teach the model. RF5 learned only from the "Test 1" set (234 patches), ET32 learned from all 1,905, TS (month-by-month model) came from v2.',
 'Testing a model on the same village it learned from is cheating (it has already seen the answers). So for each training village I removed that village, re-trained RF5 + ET32 on the other 24, and then scored it. This is called "leave-one-village-out". Those are the TP/FP/FN/TN in sheet "Training villages".',
 'Note: training patches were not always picked at random (some sets added extra real patches), so training-village P/R is a bit optimistic.',
 'TEST VILLAGES: never used for training. Rolling-10 = 10 inland rolling villages (Kannur, Thiruvananthapuram), 60 random patches each. Thrissur-4 = Arangottukara, Pallur, Thalassery, Varavoor. Malayattoor, Chengalai, Keezharoor were only run, never photo-checked.',
 'HILLY-19 and KARAN UNITS: tested earlier with v3 too, but you asked to keep them out of the total. They are in their own sheet only for record.',
 'TP / FP / FN / TN, PRECISION, RECALL: same meaning as in the 60-village file. Precision = out of 100 red sites how many are real. Recall = out of 100 real changes how many were caught.',
 'Example (Nellanad, rolling-10): if TP 12, FP 5, FN 6 -> P = 12/17 = 71%, R = 12/18 = 67%.',
 'SUMMARY sheet: one row per test, then GRAND TOTAL. "Without training villages" is the fairest single number to quote.',
 'All labels are by Claude from Esri Wayback photos, not checked by you.'])
with pd.ExcelWriter(DESK + 'Kerala_v3_Earlier_Train_Test_Villages.xlsx', engine='openpyxl') as w:
    R2.to_excel(w, index=False, sheet_name='Read me')
    SUM.to_excel(w, index=False, sheet_name='Summary')
    TV.to_excel(w, index=False, sheet_name='Training villages (25)')
    TT.to_excel(w, index=False, sheet_name='Test villages')
    HK.to_excel(w, index=False, sheet_name='Hilly + LogReg (not in total)')
    style(w)

print(SUM.to_string()); print(DS1.to_string()); print(ACC1.to_string())
print(TV[['Village', 'District', 'Label set', 'Labelled patches', 'Real (N+C)', 'TP', 'FP', 'FN', 'TN', 'Precision %', 'Recall %']].to_string())
print(TT[['Test', 'Village', 'Flagged sites (v3)', 'TP', 'FP', 'FN', 'TN', 'Precision %', 'Recall %']].to_string())
