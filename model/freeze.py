"""Ensemble v3 = v2 with 'feb' replaced by Dec-Mar mean DW built rise (dm_mean) and jfm_n by dm_n. Threshold 0.41."""
import warnings; warnings.filterwarnings('ignore')
import json, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
W='C:/Users/Sneha/Downloads/wayanad_final/'; OUT=W+'final_model_v3/'
F=pd.read_csv(W+'v4/decmar/decmar_feats.csv'); M=joblib.load(W+'final_model_v2/models.joblib')
DS={'T1':'v3','T2':'v3b','T3':'v3c','HILL':'v4/hill','NEW':'v4/new5'}
D=pd.read_csv(W+'v4/p70/oof2.csv'); D['ds']=D.key.str.split(':').str[0].map(DS); D=D.merge(F,on=['id','ds'],how='left')
F5=['d_bright','dm_mean','base','old_in','d_vv']; FE=[c if c!='feb' else 'dm_mean' for c in M['F21'] if c!='jfm_n']+['dm_n']
TSF,med=M['TSF'],pd.Series(M['med']); T1=D[D.key.str.startswith('T1:')]
rf5=[RandomForestClassifier(500,min_samples_leaf=3,max_features='sqrt',class_weight='balanced',random_state=s,n_jobs=-1).fit(T1[F5].fillna(0).values,T1.y.values) for s in range(5)]
et=ExtraTreesClassifier(500,min_samples_leaf=3,max_features='sqrt',class_weight='balanced',random_state=0,n_jobs=-1).fit(np.c_[D[FE].fillna(0).values,D[TSF].fillna(med).values],D.y.values)
joblib.dump(dict(ts=M['ts'],e33=et,med=M['med'],F21=FE,TSF=TSF,F5=F5,thr=0.41),OUT+'models.joblib'); joblib.dump(rf5,OUT+'rf5.joblib')
json.dump(dict(name='Ensemble v3',date='2026-12-11',formula='score = ( sqrt(RF5 * TS) + ET32 ) / 2',threshold=0.41,change='feb -> dm_mean (mean of Dec, Jan, Feb, Mar DW built rise, village drift removed); jfm_n -> dm_n',
  labels=len(D),real=int(D.y.sum()),unseen=dict(fresh5='TP 43 FP 14 FN 22 TN 220, P 75 R 66',best5='TP 111 FP 83 FN 122 TN 754, P 57 R 48 (unreviewed labels)')),open(OUT+'config.json','w'),indent=2)
print('saved',OUT)
