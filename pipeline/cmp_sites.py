"""Pool RF ensemble v3 patches + Logistic regression Branch A/B patches, merge overlapping ones into sites, stratify by who flagged it.
-> slope8cmp/outputs/cands.geojson, scores_v3.csv (id,village,lon,lat,px,stratum...)"""
import json, pandas as pd, numpy as np
from shapely.geometry import shape, mapping
from shapely.ops import unary_union
from shapely.strtree import STRtree
K='C:/Users/Sneha/Downloads/wayanad_final/kerala_all'; O=K+'/slope8cmp/outputs'
S=pd.read_csv(K+'/slope8/outputs/scores_v3.csv').set_index('id')
P=[]
for f in json.load(open(K+'/slope8/outputs/cands.geojson'))['features']:
    i=f['properties']['id']; P.append(dict(src='ours',pid=i,code=i[1:7],g=shape(f['geometry']),ours=int(S.loc[i,'flag']),karan=0,oscore=S.loc[i,'score']))
A=pd.read_csv(K+'/slope8_karan/scores_A.csv').set_index('id')
for f in json.load(open(K+'/slope8_karan/dw_patches.geojson'))['features']:
    q=f['properties']; sc=A.score.get(q['id'],np.nan)
    P.append(dict(src='karanA',pid=q['id'],code=str(q['village_code']),g=shape(f['geometry']).buffer(0),ours=0,karan=int(sc>=0.5),kscore=sc))
for f in json.load(open(K+'/slope8_karan/infill_patches.geojson'))['features']:
    q=f['properties']; P.append(dict(src='karanB',pid=q['id'],code=str(q['village_code']),g=shape(f['geometry']).buffer(0),ours=0,karan=1))
print(pd.Series([p['src'] for p in P]).value_counts().to_dict(), 'karanA flagged', sum(p['karan'] for p in P if p['src']=='karanA'))
G=[p['g'] for p in P]; T=STRtree(G); par=list(range(len(P)))
def fd(i):
    while par[i]!=i: par[i]=par[par[i]]; i=par[i]
    return i
for i,g in enumerate(G):
    for j in T.query(g,predicate='intersects'):
        if j!=i and P[i]['code']==P[j]['code']: par[fd(i)]=fd(j)
grp={}
for i in range(len(P)): grp.setdefault(fd(i),[]).append(i)
V={f['properties']['code']:f['properties']['name'] for f in json.load(open(K+'/slope8/data/villages.geojson'))['features']}
feats=[];rows=[]
for n,(r,ix) in enumerate(sorted(grp.items())):
    g=unary_union([G[i] for i in ix]); code=P[ix[0]]['code']; sid=f'S{code}-{n:05d}'
    ours=max(P[i]['ours'] for i in ix); kar=max(P[i]['karan'] for i in ix)
    srcs='+'.join(sorted({P[i]['src'] for i in ix}))
    c=g.centroid; area=g.area*109500*110600
    feats.append({'type':'Feature','geometry':mapping(g),'properties':{'id':sid}})
    rows.append(dict(id=sid,village=V[code],lon=round(c.x,5),lat=round(c.y,5),px=int(round(area/100)),ours=ours,karan=kar,srcs=srcs,
        n_patches=len(ix),ours_ids=';'.join(P[i]['pid'] for i in ix if P[i]['src']=='ours'),karan_ids=';'.join(P[i]['pid'] for i in ix if P[i]['src']!='ours'),
        ours_score=max([P[i]['oscore'] for i in ix if 'oscore' in P[i]] or [np.nan]),karan_scoreA=max([P[i]['kscore'] for i in ix if 'kscore' in P[i]] or [np.nan])))
json.dump({'type':'FeatureCollection','features':feats},open(O+'/cands.geojson','w'))
D=pd.DataFrame(rows); D['stratum']=D.ours.map({1:'O',0:'-'})+D.karan.map({1:'K',0:'-'})
D.to_csv(O+'/sites.csv',index=False)
print(len(D),'sites'); print(pd.crosstab(D.village,D.stratum,margins=True))
