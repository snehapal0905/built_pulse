"""Same images as extract_tiles.py (copied verbatim), for the no-download GEE pipeline."""
import ee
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
