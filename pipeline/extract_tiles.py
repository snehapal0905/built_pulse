import sys
"""Same images as v4/best5/extract.py, downloaded in ~5 km tiles (parallel) and merged per village.
-> data/<name>_P0.tif, _P1.tif, _static.tif"""
import ee, json, os, math, requests, time, rasterio
from rasterio.merge import merge
from concurrent.futures import ThreadPoolExecutor
from shapely.geometry import shape, box, mapping
ee.Initialize(project='dynamic-baseline')
D='data'; T='tiles'; os.makedirs(T,exist_ok=True)
V=json.load(open(D+'/villages.geojson'))
S2=ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED'); CS=ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
MONTHS={'P0':[(2024,11),(2024,12),(2025,1),(2025,2),(2025,3)],'P1':[(2025,11),(2025,12),(2026,1),(2026,2),(2026,3)]}
def period(p,region):
    ms=MONTHS[p]; s=ee.Date.fromYMD(*ms[0],1); e=ee.Date.fromYMD(*ms[-1],1).advance(1,'month')
    s2c=S2.filterBounds(region)
    ids=s2c.filterDate(s,e).filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE',35)).aggregate_array('system:index')
    dw=ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(region).filterDate(s,e).filter(ee.Filter.inList('system:index',ids))
    bands=[]
    for y,m in ms:
        a=ee.Date.fromYMD(y,m,1); mm=dw.filterDate(a,a.advance(1,'month')).select(['built','trees']).merge(ee.ImageCollection([ee.Image.constant([0,0]).rename(['built','trees']).toFloat().updateMask(0)])).mean()
        bands+=[mm.select('built').multiply(250).round().unmask(255).rename('b_%02d'%m),mm.select('trees').multiply(250).round().unmask(255).rename('t_%02d'%m)]
    s2=s2c.filterDate(s,e).linkCollection(CS,['cs_cdf']).map(lambda im: im.updateMask(im.select('cs_cdf').gte(0.6)))
    refl=s2.select(['B2','B3','B4','B8','B11','B12']).merge(ee.ImageCollection([ee.Image.constant([0]*6).rename(['B2','B3','B4','B8','B11','B12']).toUint16().updateMask(0)])).median().unmask(0)
    s1=ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(region).filterDate(s,e).filter(ee.Filter.eq('instrumentMode','IW')).select(['VV','VH']).merge(ee.ImageCollection([ee.Image.constant([0,0]).rename(['VV','VH']).toFloat().updateMask(0)])).median().multiply(10).add(300).unmask(0)
    return ee.Image.cat(bands+[refl,s1]).toUint16()
def static(region):
    dem=ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(region).select('DEM').mosaic().setDefaultProjection('EPSG:4326',None,30)
    ob3=ee.FeatureCollection('GOOGLE/Research/open-buildings/v3/polygons').filterBounds(region).filter(ee.Filter.gte('confidence',0.65))
    obt=ee.ImageCollection('GOOGLE/Research/open-buildings-temporal/v1').filterBounds(region).filterDate('2023-01-01','2024-01-01').select('building_presence').mosaic().unmask(0)
    return ee.Image.cat([ee.Terrain.slope(dem).multiply(10).round().rename('slope_x10'),ee.Image(0).paint(ob3,1).rename('ob_v3'),obt.multiply(250).round().rename('obp_2023')]).toUint16()
STEP=0.045
jobs=[]
for f in V['features']:
    n=f['properties']['name']; g=shape(f['geometry']); x0,y0,x1,y1=g.bounds
    tiles=[box(x,y,min(x+STEP,x1),min(y+STEP,y1)) for x in [x0+i*STEP for i in range(math.ceil((x1-x0)/STEP))] for y in [y0+j*STEP for j in range(math.ceil((y1-y0)/STEP))]]
    tiles=[t for t in tiles if t.intersects(g)]
    for i,t in enumerate(tiles):
        for k in ('P0','P1','static'): jobs.append((n,i,k,t.intersection(g).buffer(0.0003).envelope,len(tiles)))
json.dump({'P0':period('P0',ee.Geometry.Point(76.5,10)).bandNames().getInfo(),'P1':period('P1',ee.Geometry.Point(76.5,10)).bandNames().getInfo(),'static':static(ee.Geometry.Point(76.5,10)).bandNames().getInfo()},open(D+'/bands.json','w'))
print('tiles jobs',len(jobs),flush=True)
def job(a):
    n,i,k,t,nt=a; out=f'{T}/{n}_{k}_{i:03d}.tif'
    if os.path.exists(out): return
    g=ee.Geometry(mapping(t)); img=period(k,g) if k!='static' else static(g)
    for tr in range(5):
        try:
            url=img.getDownloadURL({'region':g,'scale':10,'crs':'EPSG:32643','format':'GEO_TIFF','filePerBand':False})
            r=requests.get(url,timeout=900); r.raise_for_status(); open(out+'.part','wb').write(r.content); os.replace(out+'.part',out); return
        except Exception as ex: print('retry',n,k,i,str(ex)[:150],flush=True); time.sleep(5*(tr+1))
    print('FAILED',n,k,i,flush=True); BAD.add(n)
BAD=set()
done=0
with ThreadPoolExecutor(40) as ex:
    for _ in ex.map(job,jobs):
        done+=1
        if done%200==0: print('done',done,'/',len(jobs),time.strftime('%H:%M'),flush=True)
# merge per village
for f in V['features']:
    n=f['properties']['name']
    if n in BAD: print('skip merge (missing tiles)',n,flush=True); continue
    for k in ('P0','P1','static'):
        out=f'{D}/{n}_{k}.tif'
        if os.path.exists(out): continue
        fs=sorted(x for x in os.listdir(T) if x.startswith(n+'_'+k+'_') and x.endswith('.tif'))
        src=[rasterio.open(f'{T}/{x}') for x in fs]; arr,tr=merge(src,method='first'); prof=src[0].profile; prof.update(height=arr.shape[1],width=arr.shape[2],transform=tr,compress='deflate')
        with rasterio.open(out,'w',**prof) as dst: dst.write(arr)
        for s in src: s.close()
    print('merged',n,flush=True)
if BAD: print('INCOMPLETE - rerun to fetch missing tiles:',sorted(BAD),flush=True); sys.exit(1)
print('ALL DONE',flush=True)
