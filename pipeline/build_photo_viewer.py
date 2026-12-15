"""Photo Check Viewer: every labelled patch, before/after, model vs Claude label."""
import os, json, shutil, pandas as pd
K='C:/Users/Sneha/Downloads/wayanad_final/kerala_all'; OUT='C:/Users/Sneha/OneDrive/Desktop/Kerala_Photo_Check_Viewer'
os.makedirs(OUT+'/chips',exist_ok=True)
GROUP={'batch01':'Batch 1','batch02':'Batch 2','karan11':"Logistic regression test villages"}
rows=[]
for b,g in GROUP.items():
    L=pd.read_csv(f'{K}/{b}/lab/labels60.csv'); S=pd.read_csv(f'{K}/{b}/lab/sample60.csv',dtype=str)
    L=L.merge(S[['id','lon','lat','bdate','adate']],on='id',how='left')
    for r in L.itertuples():
        ca,cb=f'{K}/{b}/lab/chips/{r.id}_a.jpg',f'{K}/{b}/lab/chips/{r.id}_b.jpg'
        if not os.path.exists(ca): continue
        shutil.copy(ca,f'{OUT}/chips/{r.id}_a.jpg')
        hb=os.path.exists(cb)
        if hb: shutil.copy(cb,f'{OUT}/chips/{r.id}_b.jpg')
        y=None if r.label=='U' else int(r.label in 'NC'); f=int(r.flag)
        res='UNSURE' if y is None else {(1,1):'TP',(1,0):'FP',(0,1):'FN',(0,0):'TN'}[(f,y)]
        rows.append(dict(id=r.id,g=g,v=r.village.rsplit('-',1)[0],lab=r.label,s=round(float(r.score),3),f=f,res=res,
            px=int(r.px),ha=round(int(r.px)*0.01,2),bd=str(r.bdate) if str(r.bdate)!='nan' else '',ad=str(r.adate),
            lon=r.lon,lat=r.lat,hb=hb))
json.dump(rows,open(OUT+'/data.js','w'),separators=(',',':'))
open(OUT+'/data.js','r+').write  # noop
s=open(OUT+'/data.js').read(); open(OUT+'/data.js','w').write('const D='+s+';')
shutil.copy(K+'/scripts/photo_viewer.html',OUT+'/index.html')
df=pd.DataFrame(rows); print(len(df)); print(df.groupby(['g','res']).size().unstack(fill_value=0))
