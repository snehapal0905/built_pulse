"""Night lights for the 686 platform villages, same method as Kerala_NTL_Yearly_v2 (VIIRS VCMCFG avg_rad, village mean, Jan+Feb avg per year).
-> data/ntl_gee.csv"""
import ee, json, pandas as pd
ee.Initialize(project='dynamic-baseline')
V = json.load(open('data/villages.geojson'))['features']
fc = ee.FeatureCollection([ee.Feature(ee.Geometry(f['geometry']), {'code': str(f['properties']['code'])}) for f in V])
col = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG').select('avg_rad')
imgs = []
for y in (2023, 2024, 2025, 2026):
    for m in (1, 2):
        im = col.filterDate(f'{y}-{m:02d}-01', ee.Date(f'{y}-{m:02d}-01').advance(1, 'month')).first()
        imgs.append(ee.Image(im).rename(f'm{y}_{m}'))
img = ee.Image.cat(imgs)
proj = ee.Image(col.first()).projection()
out = []
for i in range(0, len(V), 200):
    out += img.reduceRegions(ee.FeatureCollection(fc.toList(200, i)), ee.Reducer.mean(), crs=proj).getInfo()['features']
R = pd.DataFrame([f['properties'] for f in out])
for y in (2023, 2024, 2025, 2026): R[f'ntl_{y}'] = (R[f'm{y}_1'] + R[f'm{y}_2']) / 2
R[['code'] + [f'ntl_{y}' for y in (2023, 2024, 2025, 2026)]].round(4).to_csv('data/ntl_gee.csv', index=False)
print(len(R)); print(R.describe().round(3).to_string())
