"""Build the offline village viewer website from all processed batches.
-> Desktop/Kerala_Village_Viewer/ (index.html + data/*.js + kml/*.kml)
Run again after every batch; it rebuilds everything."""
import glob, json, os, shutil, numpy as np, pandas as pd
from shapely.geometry import shape, mapping
from xml.sax.saxutils import escape

K = 'C:/Users/Sneha/Downloads/wayanad_final/kerala_all/'
OUT = 'C:/Users/Sneha/OneDrive/Desktop/Kerala_Village_Viewer/'
for d in ('data', 'data/v', 'kml'):
    os.makedirs(OUT + d, exist_ok=True)
shutil.copy(K + 'scripts/site_index.html', OUT + 'index.html')

M = pd.read_csv(K + 'master_list.csv', dtype={'code': str}).set_index('code')
REL = json.load(open(K + 'wb_releases.json'))
REL = [r for r in REL if r[0] >= '2022-01-01']

def rnd(geom, nd=6):
    g = mapping(shape(geom).simplify(0.00003, preserve_topology=True))
    def r(c):
        return [r(x) for x in c] if isinstance(c[0], (list, tuple)) else [round(c[0], nd), round(c[1], nd)]
    g['coordinates'] = r(g['coordinates'])
    return g

def num(x, nd=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)

villages, outlines, all_lab = [], [], []
for b in sorted(glob.glob(K + 'batch*/')):
    bn = os.path.basename(os.path.normpath(b))
    if not os.path.exists(b + 'outputs/village_stats.csv'):
        continue
    ST = pd.read_csv(b + 'outputs/village_stats.csv', dtype={'code': str})
    SC = pd.read_csv(b + 'outputs/scores_v3.csv')
    G = {f['properties']['id']: f['geometry'] for f in json.load(open(b + 'outputs/cands.geojson'))['features']}
    VG = {f['properties']['name']: f for f in json.load(open(b + 'data/villages.geojson'))['features']}
    LB = pd.read_csv(b + 'lab/labels60.csv') if os.path.exists(b + 'lab/labels60.csv') else pd.DataFrame(columns=['id', 'label'])
    LBL = dict(zip(LB.id, LB.label))
    SMP = pd.read_csv(b + 'lab/sample60.csv', dtype={'b': str, 'a': str}) if os.path.exists(b + 'lab/sample60.csv') else pd.DataFrame(columns=['village', 'b', 'bdate', 'a', 'adate'])
    # monthly time-series (patch minus ring)
    TR = pd.read_csv(b + 'outputs/ts_raw.csv')
    W = TR.pivot_table(index=['key', 'month'], columns='region', values=['ndvi', 'bright', 'vh', 'clear'])
    W.columns = [f'{a}_{c}' for a, c in W.columns]
    W = W.reset_index()
    ok = W.clear_patch >= .6
    W['ndvi'] = np.where(ok, W.ndvi_patch - W.ndvi_ring, np.nan)
    W['bright'] = np.where(ok, W.bright_patch - W.bright_ring, np.nan)
    W['vh'] = W.vh_patch - W.vh_ring
    months = sorted(W.month.unique())
    TS = {}
    for k, d in W.groupby('key'):
        d = d.set_index('month').reindex(months)
        TS[k] = [[num(v, 3) for v in d.ndvi], [num(v, 4) for v in d.bright], [num(v, 2) for v in d.vh]]
    acc = pd.read_csv(b + 'outputs/village_accuracy.csv').set_index('village') if os.path.exists(b + 'outputs/village_accuracy.csv') else pd.DataFrame()
    for r in ST.itertuples():
        v, code = r.village, r.code
        feats = []
        for p in SC[SC.village == v].itertuples():
            lab = LBL.get(p.id)
            feats.append({'type': 'Feature', 'geometry': rnd(G[p.id]), 'properties': dict(
                id=p.id, px=int(p.px), s=num(p.score), rf=num(p.rf5), ts=num(p.ts), et=num(p.et32), f=int(p.flag), l=lab if isinstance(lab, str) else None)})
            if isinstance(lab, str):
                all_lab.append((v, lab, int(p.flag)))
        tsv = {p: TS[p] for p in SC[SC.village == v].id if p in TS}
        js = f"window.VDATA=window.VDATA||{{}};window.VDATA['{code}']={json.dumps({'patches': {'type': 'FeatureCollection', 'features': feats}, 'ts': tsv, 'months': months}, separators=(',', ':'))};"
        open(OUT + f'data/v/{code}.js', 'w', encoding='utf-8').write(js)
        vg = VG[v]
        outlines.append({'type': 'Feature', 'geometry': rnd(vg['geometry'], 5), 'properties': {'code': code}})
        sm = SMP[SMP.village == v]
        bdate = sm.bdate.dropna().iloc[0] if len(sm.bdate.dropna()) else None
        a = acc.loc[v] if v in acc.index else None
        mrow = M.loc[code] if code in M.index else None
        nm = v.rsplit('-', 1)[0].replace('_', ' ')
        if nm == 'Town':
            nm = f'Town {code}'
        x0, y0, x1, y1 = shape(vg['geometry']).bounds
        villages.append(dict(code=code, name=nm, district=r.district, taluk=None if mrow is None else mrow.taluk, batch=bn,
            bbox=[round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)], area_ha=r.area_ha, built_ha=r.existing_built_ha, built_pct=r.existing_built_pct,
            cand=r.cand_patches, cand_ha=r.cand_ha, flag=r.flagged_patches, flag_ha=r.flagged_ha,
            sizes=[r.patch_300_499m2, r.patch_500_999m2, r.patch_1000_4999m2, r.patch_5000m2_plus], raw_growth=num(r.growth_pct_of_built, 1),
            slope=None if mrow is None else num(mrow.slope, 2), coast=None if mrow is None else num(mrow.dist, 1), bdate=bdate,
            acc=None if a is None else {k: int(a[k]) for k in ('labelled', 'real', 'N', 'C', 'TP', 'TN', 'FP', 'FN', 'P', 'R')}))
        # KML for Google Earth Pro
        def ring(g):
            polys = [g['coordinates']] if g['type'] == 'Polygon' else g['coordinates']
            return ''.join('<Polygon><outerBoundaryIs><LinearRing><coordinates>' + ' '.join(f'{x},{y},0' for x, y in p[0]) +
                           '</coordinates></LinearRing></outerBoundaryIs></Polygon>' for p in polys)
        pm = []
        for f in feats:
            pr = f['properties']
            st = '#lab' if pr['l'] in ('N', 'C') and pr['f'] else '#flag' if pr['f'] else '#cand'
            desc = f"Area {pr['px']*100} m2&lt;br&gt;Score {pr['s']} (RF5 {pr['rf']}, TS {pr['ts']}, ET32 {pr['et']})&lt;br&gt;Flag {'CHANGE' if pr['f'] else 'no change'}" + (f"&lt;br&gt;Photo label {pr['l']}" if pr['l'] else '')
            pm.append(f"<Placemark><name>{pr['id']}</name><styleUrl>{st}</styleUrl><description>{desc}</description><MultiGeometry>{ring(f['geometry'])}</MultiGeometry></Placemark>")
        kml = f"""<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>{escape(nm)} ({code})</name>
<Style id="vil"><LineStyle><color>ff00ffff</color><width>3</width></LineStyle><PolyStyle><fill>0</fill></PolyStyle></Style>
<Style id="flag"><LineStyle><color>ff0000ff</color><width>2</width></LineStyle><PolyStyle><color>550000ff</color></PolyStyle></Style>
<Style id="lab"><LineStyle><color>ff00ff00</color><width>2</width></LineStyle><PolyStyle><color>5500ff00</color></PolyStyle></Style>
<Style id="cand"><LineStyle><color>ff00ccff</color><width>1</width></LineStyle><PolyStyle><color>2200ccff</color></PolyStyle></Style>
<Placemark><name>Village boundary</name><styleUrl>#vil</styleUrl><MultiGeometry>{ring(vg['geometry'])}</MultiGeometry></Placemark>
<Folder><name>Patches flagged CHANGE ({r.flagged_patches})</name>{''.join(p for p, f in zip(pm, feats) if f['properties']['f'])}</Folder>
<Folder><name>Patches not flagged ({r.cand_patches - r.flagged_patches})</name><visibility>0</visibility>{''.join(p for p, f in zip(pm, feats) if not f['properties']['f'])}</Folder>
</Document></kml>"""
        open(OUT + f'kml/{code}_{nm.replace(" ", "_")}.kml', 'w', encoding='utf-8').write(kml)

for v in villages:
    v['kml'] = f"kml/{v['code']}_{v['name'].replace(' ', '_')}.kml"
L = pd.DataFrame(all_lab, columns=['village', 'label', 'flag'])
L = L[L.label != 'U']
y = L.label.isin(['N', 'C'])
tot = dict(TP=int((y & (L.flag == 1)).sum()), FP=int((~y & (L.flag == 1)).sum()), FN=int((y & (L.flag == 0)).sum()), TN=int((~y & (L.flag == 0)).sum()))
open(OUT + 'data/index.js', 'w', encoding='utf-8').write(
    'window.VILLAGES=' + json.dumps(villages) + ';\nwindow.OUTLINES=' + json.dumps({'type': 'FeatureCollection', 'features': outlines}, separators=(',', ':')) +
    ';\nwindow.RELEASES=' + json.dumps(REL) + ';\nwindow.TOTAL_ACC=' + json.dumps(tot) + ';\nwindow.BUILT="' + pd.Timestamp.now().strftime('%d %b %Y %H:%M') + '";')
print('villages', len(villages), 'labelled', len(L), tot)
