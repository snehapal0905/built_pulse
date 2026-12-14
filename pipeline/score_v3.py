"""Frozen Ensemble v3 (threshold 0.41). usage: python score_v3.py <batch_dir> -> outputs/scores_v3.csv"""
import sys, warnings; warnings.filterwarnings('ignore')
import joblib, numpy as np, pandas as pd
W='C:/Users/Sneha/Downloads/wayanad_final/final_model_v3/'; B=sys.argv[1]
M=joblib.load(W+'models.joblib'); rf5=joblib.load(W+'rf5.joblib')
C=pd.read_csv(B+'/outputs/cands.csv').merge(pd.read_csv(B+'/outputs/ts_features.csv').rename(columns={'key':'id'}),on='id',how='left')
T=C[M['TSF']].fillna(pd.Series(M['med'])).values
C['rf5']=np.mean([m.predict_proba(C[M['F5']].fillna(0).values)[:,1] for m in rf5],0)
C['ts']=M['ts'].predict_proba(T)[:,1]
C['et32']=M['e33'].predict_proba(np.c_[C[M['F21']].fillna(0).values,T])[:,1]
C['score']=(np.sqrt(C.rf5*C.ts)+C.et32)/2; C['flag']=(C.score>=M['thr']).astype(int); C['ha']=C.px/100
C[['id','village','lon','lat','px','ha','dm_mean','d_bright','rf5','ts','et32','score','flag']].round(4).to_csv(B+'/outputs/scores_v3.csv',index=False)
print('scored',len(C),'flagged',int(C.flag.sum()))
