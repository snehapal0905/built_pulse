"""labels.txt (sheet + letters) -> lab/labels60.csv; per-village TP/TN/FP/FN at 0.41. usage: python apply_labels.py <batch_dir>"""
import sys, pandas as pd
B=sys.argv[1]; X=pd.read_csv(B+'/lab/sample60.csv',dtype={'b':str,'a':str}); S=pd.read_csv(B+'/outputs/scores_v3.csv')
sheets={}; k=0
for v,d in X.groupby('village',sort=False):
    ids=d.id.tolist()
    for i in range(0,len(ids),16): sheets[f's{k:03d}']=ids[i:i+16]; k+=1
rows=[]
for line in open(B+'/lab/labels.txt'):
    s,lab=line.split(); ids=sheets[s]; assert len(ids)==len(lab),(s,len(ids),len(lab))
    rows+=list(zip(ids,lab))
L=pd.DataFrame(rows,columns=['id','label']).merge(S[['id','village','px','score','flag']],on='id')
L.to_csv(B+'/lab/labels60.csv',index=False)
L=L[L.label!='U']; L['y']=L.label.isin(['N','C']).astype(int)
def m(d):
    tp=((d.flag==1)&(d.y==1)).sum(); fp=((d.flag==1)&(d.y==0)).sum(); fn=((d.flag==0)&(d.y==1)).sum(); tn=((d.flag==0)&(d.y==0)).sum()
    return pd.Series(dict(labelled=len(d),real=int(d.y.sum()),N=int((d.label=='N').sum()),C=int((d.label=='C').sum()),TP=tp,TN=tn,FP=fp,FN=fn,
        P=round(100*tp/max(tp+fp,1)),R=round(100*tp/max(tp+fn,1))))
R=L.groupby('village').apply(m); R.loc['ALL']=m(L); R.to_csv(B+'/outputs/village_accuracy.csv'); print(R.to_string())
