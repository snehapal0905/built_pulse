import pandas as pd, numpy as np
X=pd.read_csv('lab/sample60.csv'); S=pd.read_csv('outputs/sites.csv')
sheets={};k=0
for v,d in X.groupby('village',sort=False):
    ids=d.id.tolist()
    for i in range(0,len(ids),16): sheets[f's{k:03d}']=ids[i:i+16]; k+=1
rows=[]
for line in open('lab/labels.txt'):
    s,lab=line.split(); assert len(sheets[s])==len(lab),s; rows+=list(zip(sheets[s],lab))
L=pd.DataFrame(rows,columns=['id','label']).merge(S,on='id'); L.to_csv('lab/labels_sites.csv',index=False)
N=S.groupby(['village','stratum']).size().rename('N')
L=L[L.label!='U'].copy(); L['y']=L.label.isin(['N','C']).astype(int)
n=L.groupby(['village','stratum']).size().rename('n'); L=L.join((N/n).rename('w'),on=['village','stratum'])
def met(d):
    out={}
    for m in ['ours','karan']:
        h=d[m]==1; tp=(d.w*d.y*h).sum(); fp=(d.w*(1-d.y)*h).sum(); fn=(d.w*d.y*(~h)).sum()
        out[m+'_P']=round(100*tp/max(tp+fp,1e-9)); out[m+'_R']=round(100*tp/max(tp+fn,1e-9))
        out[m+'_flagged']=int(S[S.village.isin(d.village.unique())][m].sum())
    out['est_real_sites']=int(round((d.w*d.y).sum())); out['checked']=len(d)
    both=(d.w*d.y*((d.ours==1)|(d.karan==1))).sum(); out['union_R']=round(100*both/max((d.w*d.y).sum(),1e-9))
    tpu=(d.w*d.y*((d.ours==1)|(d.karan==1))).sum(); fpu=(d.w*(1-d.y)*((d.ours==1)|(d.karan==1))).sum(); out['union_P']=round(100*tpu/max(tpu+fpu,1e-9))
    return pd.Series(out)
R=pd.DataFrame({v:met(d) for v,d in L.groupby('village')}).T; R.loc['ALL 10']=met(L)
pd.set_option('display.width',200); print(R.to_string())
print('\nraw counts by stratum (checked, real):'); print(L.groupby('stratum').agg(n=('y','size'),real=('y','sum'),N=('w','first')).to_string())
# real changes by type and who caught
L['caught']=np.select([(L.ours==1)&(L.karan==1),L.ours==1,L.karan==1],['both','ours only','karan only'],'neither')
print(pd.crosstab(L[L.y==1].label,L[L.y==1].caught,values=L[L.y==1].w,aggfunc='sum').round(0))
R.to_csv('outputs/compare_result.csv')
