"""Fresh 5 test: 60 RANDOM patches per village (blind: no score used), Wayback before/after chips, sheets.
-> lab/sample60.csv, lab/chips, lab/sheets60"""
import os, io, json, math, datetime, random, requests, numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
from concurrent.futures import ThreadPoolExecutor
L='lab'; CH=L+'/chips'; SH=L+'/sheets60'; TD='C:/Users/Sneha/Downloads/wayanad_final/v4/hill/outputs/tiles'
for d in (CH,SH,TD): os.makedirs(d,exist_ok=True)
G={f['properties']['id']:f['geometry'] for f in json.load(open('outputs/cands.geojson'))['features']}
ses=requests.Session(); ses.headers['User-Agent']='geo-research-client'
if not os.path.exists(L+'/sample60.csv'):
    C=ses.get('https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json',timeout=60).json()
    REL=sorted([(v['itemTitle'][-11:-1],k,v['metadataLayerUrl']) for k,v in C.items() if v['itemTitle'][-11:-1]>='2024-09-01']); LAST=REL[-1]
    def cap(url,lon,lat):
        for lyr in range(0,13):
            for t in range(3):
                try:
                    q=ses.get(f'{url}/{lyr}/query',params=dict(geometry=f'{lon},{lat}',geometryType='esriGeometryPoint',inSR=4326,spatialRel='esriSpatialRelIntersects',outFields='SRC_DATE2',returnGeometry='false',f='json'),timeout=30).json(); break
                except Exception: q={}
            if q.get('features'):
                d=q['features'][0]['attributes'].get('SRC_DATE2'); return datetime.datetime.utcfromtimestamp(d/1000).strftime('%Y-%m-%d') if d else '?'
        return '?'
    S=pd.read_csv('outputs/sites.csv')[['id','village','lon','lat','px','stratum']]
    with ThreadPoolExecutor(32) as ex: S['adate']=list(ex.map(lambda p:cap(LAST[2],*p),zip(S.lon,S.lat)))
    S=S[S.adate>='2025-12-01'].copy(); S['a']=LAST[1]; print('kept',len(S),S.groupby('village').size().to_dict(),flush=True)
    S=pd.concat([d.sample(min(8,len(d)),random_state=0) for _,d in S.groupby(['village','stratum'])]); S=S.sample(frac=1,random_state=1)
    def bef(p):
        ds=[(rid,cap(u,*p)) for d,rid,u in REL if d<='2025-12-31']
        b=[x for x in ds if '2024-06-01'<=x[1]<='2025-03-31']; return max(b,key=lambda x:x[1]) if b else ('','')
    VC=S.groupby('village')[['lon','lat']].median()
    with ThreadPoolExecutor(8) as ex: B=list(ex.map(bef,zip(VC.lon,VC.lat)))
    VC['b'],VC['bdate']=zip(*B); print(VC.to_string(),flush=True)
    S=S.merge(VC[['b','bdate']],left_on='village',right_index=True).sort_values(['village'],kind='stable'); S.to_csv(L+'/sample60.csv',index=False)
X=pd.read_csv(L+'/sample60.csv',dtype={'b':str,'a':str})
print('sample',len(X),'no pair',((X.b.isna())|(X.a.isna())).sum(),flush=True)
Z=18; ses=requests.Session(); ses.headers['User-Agent']='geo-research-client'
def wxy(la,lo): n=2**Z*256; return (lo+180)/360*n,(1-math.asinh(math.tan(math.radians(la)))/math.pi)/2*n
def tile(rid,x,y):
    p=os.path.join(TD,f'{rid}_{x}_{y}.jpg')
    if os.path.exists(p):
        try: return Image.open(p).convert('RGB')
        except Exception:
            try: os.remove(p)
            except Exception: pass
    for _ in range(6):
        try:
            q=ses.get(f'https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/{rid}/{Z}/{y}/{x}',timeout=30)
            if q.ok and q.content[:2] in (b'\xff\xd8',b'\x89P'):
                im=Image.open(io.BytesIO(q.content)).convert('RGB')
                try: im.save(p,quality=92)
                except Exception: pass
                return im
        except Exception: pass
    return Image.new('RGB',(256,256),(60,60,60))
def rings(g): return g['coordinates'] if g['type']=='Polygon' else [r for p in g['coordinates'] for r in p]
def chip(cid,rid,tag):
    out=f'{CH}/{cid}_{tag}.jpg'
    if os.path.exists(out) or not isinstance(rid,str) or not rid: return
    R=rings(G[cid]); lo=[p[0] for r in R for p in r]; la=[p[1] for r in R for p in r]
    cx,cy=(min(lo)+max(lo))/2,(min(la)+max(la))/2; half=max(70,(max(lo)-min(lo))*109500/2+35,(max(la)-min(la))*110600/2+35)
    x0,y0=wxy(cy+half/110600,cx-half/109500); x1,y1=wxy(cy-half/110600,cx+half/109500)
    tx0,ty0,tx1,ty1=int(x0//256),int(y0//256),int(x1//256),int(y1//256)
    m=Image.new('RGB',(256*(tx1-tx0+1),256*(ty1-ty0+1)))
    for tx in range(tx0,tx1+1):
        for ty in range(ty0,ty1+1): m.paste(tile(rid,tx,ty),((tx-tx0)*256,(ty-ty0)*256))
    d=ImageDraw.Draw(m)
    for r in R:
        pts=[(wxy(a,o)[0]-tx0*256,wxy(a,o)[1]-ty0*256) for o,a in r]; d.line(pts+[pts[0]],fill=(255,235,0),width=2)
    m.crop((int(x0-tx0*256),int(y0-ty0*256),int(x1-tx0*256),int(y1-ty0*256))).resize((300,300),Image.LANCZOS).save(out,quality=88)
jobs=[(r.id,r.b,'b') for r in X.itertuples()]+[(r.id,r.a,'a') for r in X.itertuples()]
done=0
with ThreadPoolExecutor(24) as ex:
    for _ in ex.map(lambda j: chip(*j),jobs):
        done+=1
        if done%500==0: print('chips',done,'/',len(jobs),flush=True)
fnt=ImageFont.truetype('arial.ttf',15)
k=0
for vn,dv in X.groupby('village',sort=False):
  dv=dv.reset_index(drop=True)
  for k0 in range(0,len(dv),16):
    d=dv.iloc[k0:k0+16].reset_index(drop=True); v=f's{k:03d}'; k+=1; rows=(len(d)+1)//2
    sh=Image.new('RGB',(2*610+10,rows*325+30),'white'); dr=ImageDraw.Draw(sh); dr.text((6,6),f'{v} {vn}  before {d.bdate.iloc[0]}  after {d.adate.iloc[0]}',fill='black',font=fnt)
    for j,r in d.iterrows():
        x=(j%2)*615; y=30+(j//2)*325; dr.text((x+4,y+2),f'#{k0+j}  {r.id}  after {r.adate}',fill='black',font=fnt)
        for t,dx in (('b',0),('a',305)):
            p=f'{CH}/{r.id}_{t}.jpg'; im=Image.open(p) if os.path.exists(p) else Image.new('RGB',(300,300),(200,200,200))
            sh.paste(im,(x+dx,y+20))
    sh.save(f'{SH}/{v}.jpg',quality=85)
print('SHEETS DONE',k,flush=True)
