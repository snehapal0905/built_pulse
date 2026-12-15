"""Final Kerala results Excel -> Desktop/Kerala_Built_300m2.xlsx (columns in the order the user asked)."""
import os, sys, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.comments import Comment

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(HERE)
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), 'Kerala_Built_300m2.xlsx')
V = pd.read_csv('data/villages.csv', dtype={'code': str})
R = pd.read_csv('data/village_results.csv', dtype={'code': str})
N = pd.read_csv('data/ntl.csv', dtype={'code': str})
X = V.merge(R, on='code', how='left').merge(N.drop(columns=['VILLAGE_NAME', 'MASTER_ID']), on='code', how='left')
X['coastal5'] = X.coastal_class.str.contains('coastline|near coast', na=False)
TERRAIN = {'A': 'Rolling', 'B': 'Rolling', 'H': 'Hilly'}
MODEL = {'v3': 'Random Forest ensemble v3', 'karan': 'Logistic regression'}
X['terrain'] = X.group.map(TERRAIN)
X['model_used'] = X.group.map(lambda g: MODEL['karan'] if g == 'A' else MODEL['v3'])
X = X.sort_values(['district', 'taluk', 'name']).reset_index(drop=True)

F = 'Arial'
HFILL = PatternFill('solid', start_color='1F4E78'); HFONT = Font(name=F, bold=True, color='FFFFFF', size=10)
BODY = Font(name=F, size=10); BOLD = Font(name=F, size=10, bold=True)
thin = Side(style='thin', color='BFBFBF'); BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
NTLFILL = PatternFill('solid', start_color='2E75B6'); MFILL = PatternFill('solid', start_color='548235')

def header(ws, cols, fills=None):
    for j, (h, w) in enumerate(cols, 1):
        c = ws.cell(row=1, column=j, value=h); c.font = HFONT; c.fill = (fills or {}).get(j, HFILL)
        c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='center'); c.border = BOX
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[1].height = 48; ws.freeze_panes = 'F2'

# ----------------------------------------------------------------- main sheet
wb = Workbook(); ws = wb.active; ws.title = 'All villages'
cols = [('State', 9), ('District', 14), ('Sub-district', 16), ('Village name', 24), ('Village code', 10), ('Slope (°)', 8),
        ('Terrain', 9), ('Model used', 34), ('Total no. of 300 m² grids (whole village)', 13),
        ('No. of new built (1 patch = 300 m²)', 13), ('No. of cleared (1 patch = 300 m²)', 13),
        ('Model score of predicted new built (average)', 13), ('Model score of predicted new built (highest)', 13),
        ('Night lights 2023', 10), ('Night lights 2024', 10), ('Night lights 2025', 10), ('Night lights 2026', 10),
        ('Night lights CAGR 2023–26 (%)', 11), ('Night lights slope (trend)', 11),
        ('Night lights village built score', 11), ('Night lights ranking (1 = highest)', 11),
        ('% growth of village (new built ÷ total grids)', 13)]
header(ws, cols, {**{j: NTLFILL for j in range(14, 22)}, **{j: MFILL for j in range(9, 14)}, 22: MFILL})
ws.cell(row=1, column=12).comment = Comment("Average of the model's score over this village's flagged NEW BUILT patches. "
    "Random Forest ensemble v3: ensemble score 0-1, flagged at >= 0.41. Logistic regression: logistic score 0-1, flagged at >= 0.5; "
    "infill (Branch B) patches have no score and are left out of this average.", 'Sneha')
ws.cell(row=1, column=21).comment = Comment('Rank of the night-lights built score among all 1,352 villages in the night-lights file (1 = highest).', 'Sneha')
ws.cell(row=1, column=22).comment = Comment('Formula: new built (300 m² patches) ÷ total 300 m² grids of the village.', 'Sneha')

RUN = X[~X.coastal5]
def blank(r):   # why a village has no new-built score
    return None   # left blank as asked (no new built, or infill-only patches which have no score)
for i, r in enumerate(RUN.itertuples(), 2):
    vals = ['Kerala', r.district, r.taluk, r.name, int(r.code), round(r.slope, 2), r.terrain, r.model_used,
            int(r.total_grids), int(r.new_built_300), int(r.cleared_300),
            blank(r) if pd.isna(r.nb_score_mean) else r.nb_score_mean, blank(r) if pd.isna(r.nb_score_max) else r.nb_score_max,
            r.ntl_2023, r.ntl_2024, r.ntl_2025, r.ntl_2026, r.cagr_23_26_pct, r.trend_slope_score, r.score, int(r.rank_score),
            f'=IF(I{i}>0,J{i}/I{i},0)']
    for j, v in enumerate(vals, 1):
        c = ws.cell(row=i, column=j, value=v); c.font = BODY; c.border = BOX
    ws.cell(row=i, column=6).number_format = '0.00'
    for j in (9, 10, 11, 21): ws.cell(row=i, column=j).number_format = '#,##0'
    for j in (12, 13, 20): ws.cell(row=i, column=j).number_format = '0.000'
    for j in (14, 15, 16, 17, 19): ws.cell(row=i, column=j).number_format = '0.0000'
    ws.cell(row=i, column=18).number_format = '0.00'
    ws.cell(row=i, column=22).number_format = '0.000%'
last = len(RUN) + 1
ws.auto_filter.ref = f'A1:{get_column_letter(len(cols))}{last}'

# ----------------------------------------------------------------- summary sheet (formulas on the main sheet)
sm = wb.create_sheet('Summary', 0)
sm['A1'] = 'Kerala – new construction results (Nov 2024–Mar 2025 vs Nov 2025–Mar 2026)'; sm['A1'].font = Font(name=F, bold=True, size=13)
hdr = ['Terrain', 'Slope', 'Model used', 'Villages run', 'Total 300 m² grids', 'New built (300 m² patches)', 'Cleared (300 m² patches)', '% growth (new built ÷ grids)', 'Coastal villages not run (<5 km of sea)']
for j, h in enumerate(hdr, 1):
    c = sm.cell(row=3, column=j, value=h); c.font = HFONT; c.fill = HFILL; c.border = BOX; c.alignment = Alignment(wrap_text=True, horizontal='center', vertical='center')
sm.row_dimensions[3].height = 45
A = "'All villages'!"
spec = [('Rolling', '5 – 7.5°', MODEL['karan'], 'A'), ('Rolling', '7.5 – 10°', MODEL['v3'], 'B'), ('Hilly', '≥ 10°', MODEL['v3'], 'H')]
for k, (t, sl, m, g) in enumerate(spec, 4):
    row = [t, sl, m, f'=COUNTIFS({A}$G$2:$G${last},A{k},{A}$H$2:$H${last},C{k})', f'=SUMIFS({A}$I$2:$I${last},{A}$G$2:$G${last},A{k},{A}$H$2:$H${last},C{k})',
           f'=SUMIFS({A}$J$2:$J${last},{A}$G$2:$G${last},A{k},{A}$H$2:$H${last},C{k})', f'=SUMIFS({A}$K$2:$K${last},{A}$G$2:$G${last},A{k},{A}$H$2:$H${last},C{k})',
           f'=IF(E{k}>0,F{k}/E{k},0)', int((X.coastal5 & (X.group == g)).sum())]
    for j, v in enumerate(row, 1):
        c = sm.cell(row=k, column=j, value=v); c.font = BODY; c.border = BOX
row = ['Total', '', '', '=SUM(D4:D6)', '=SUM(E4:E6)', '=SUM(F4:F6)', '=SUM(G4:G6)', '=IF(E7>0,F7/E7,0)', '=SUM(I4:I6)']
for j, v in enumerate(row, 1):
    c = sm.cell(row=7, column=j, value=v); c.font = BOLD; c.border = BOX
for k in range(4, 8):
    for j in (4, 5, 6, 7, 9): sm.cell(row=k, column=j).number_format = '#,##0'
    sm.cell(row=k, column=8).number_format = '0.000%'
for j, w in enumerate([10, 11, 36, 10, 14, 12, 12, 14, 16], 1): sm.column_dimensions[get_column_letter(j)].width = w

notes = ['How to read this file',
 '• Sheet "All villages": one row per village/town that was run (coastal villages left out). Columns are in the order asked.',
 '• Sheet "Coastal – not run": villages within 5 km of the sea, skipped as decided.',
 '• Terrain: Rolling = slope 5–10°, Hilly = ≥ 10° (mean village slope, Copernicus DEM). Plain (< 5°) villages were not part of this run.',
 "• Model used: Rolling 5–7.5° → Logistic regression (flagged at score ≥ 0.5, plus infill rule). Rolling 7.5–10° and Hilly → Random Forest ensemble v3 (flagged at ≥ 0.41).",
 '• Total grids = village area ÷ 300 m².  New built / cleared counted in uniform 300 m² patches: flagged area ÷ 300 m² (a 3,000 m² flagged area = 10). % growth = new built ÷ total grids (formula in the sheet).',
 '• Model score of new built = average (and highest) model score of the flagged new-built patches. Logistic regression infill patches have no score, so they are counted but not in the average.',
 '• Night lights = VIIRS monthly avg radiance, mean over village, Jan+Feb of each year. CAGR, slope, built score and ranking come from the night-lights file '
 '(Kerala_NTL_Yearly_v2_2023_2026.xlsx); for villages not in that file they were computed the same way and ranked against its 1,352 villages.',
 '• All counts are model output. They have not been checked by eye on imagery.']
for k, t in enumerate(notes, 10):
    c = sm.cell(row=k, column=1, value=t); c.font = BOLD if k == 10 else BODY

# ----------------------------------------------------------------- coastal sheet
cs = wb.create_sheet('Coastal – not run')
ccols = [('State', 9), ('District', 14), ('Sub-district', 16), ('Village name', 24), ('Village code', 10), ('Slope (°)', 8), ('Terrain', 9), ('Coastal class', 22), ('Reason', 40)]
header(cs, ccols)
for i, r in enumerate(X[X.coastal5].itertuples(), 2):
    for j, v in enumerate(['Kerala', r.district, r.taluk, r.name, int(r.code), round(r.slope, 2), r.terrain, r.coastal_class,
                           'Within 5 km of the sea – skipped'], 1):
        c = cs.cell(row=i, column=j, value=v); c.font = BODY; c.border = BOX
cs.auto_filter.ref = f'A1:I{int(X.coastal5.sum()) + 1}'
wb.save(OUT); print(OUT, 'rows', len(RUN), 'coastal', int(X.coastal5.sum()))
