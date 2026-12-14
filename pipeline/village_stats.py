"""Per village: area, existing built (Open Buildings v3 conf>=0.65 OR temporal 2023 presence>=0.5), candidate patches, flagged patches/ha, growth %.
usage: python village_stats.py <batch_dir> -> outputs/village_stats.csv"""
import os, sys, json, numpy as np, pandas as pd, rasterio
from rasterio import features as rf
from shapely.geometry import shape
from shapely.ops import transform
from pyproj import Transformer
B=sys.argv[1]; D=B+'/data'; BN=json.load(open(D+'/bands.json')); V=json.load(open(D+'/villages.geojson'))
S=pd.read_csv(B+'/outputs/scores_v3.csv'); fw=Transformer.from_crs('EPSG:4326','EPSG:32643',always_xy=True).transform
rows=[]
for f in V['features']:
    v=f['properties']['name']; p=D+f'/{v}_static.tif'
    if not os.path.exists(p): continue
    with rasterio.open(p) as A: R=A.read(); tr=A.transform
    ins=rf.geometry_mask([transform(fw,shape(f['geometry']))],R.shape[1:],tr,invert=True)
    old=(R[BN['static'].index('ob_v3')]>0)|(R[BN['static'].index('obp_2023')]/250>=.5)
    d=S[S.village==v]; fl=d[d.flag==1]
    built=float((old&ins).sum())/100
    rows.append(dict(village=v,code=f['properties']['code'],district=f['properties']['district'],area_ha=round(ins.sum()/100,1),existing_built_ha=round(built,2),
        existing_built_pct=round(100*built/max(ins.sum()/100,1e-9),2),cand_patches=len(d),cand_ha=round(d.ha.sum(),2),
        flagged_patches=len(fl),flagged_ha=round(fl.ha.sum(),2),patch_300_499m2=int((fl.px<5).sum()),patch_500_999m2=int(((fl.px>=5)&(fl.px<10)).sum()),
        patch_1000_4999m2=int(((fl.px>=10)&(fl.px<50)).sum()),patch_5000m2_plus=int((fl.px>=50).sum()),
        growth_pct_of_built=round(100*fl.ha.sum()/built,2) if built>0 else np.nan))
pd.DataFrame(rows).to_csv(B+'/outputs/village_stats.csv',index=False); print(pd.DataFrame(rows).to_string())
