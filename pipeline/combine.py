"""Combine all batches -> Desktop/Kerala_v3_Village_Growth.xlsx"""
import glob, os, pandas as pd, numpy as np
K='C:/Users/Sneha/Downloads/wayanad_final/kerala_all/'
M=pd.read_csv(K+'master_list.csv',dtype={'code':str}); W=pd.read_csv(K+'wayback_check.csv',dtype={'code':str})
ST=[];AC=[];LB=[]
for b in sorted(glob.glob(K+'batch*/')):
    n=os.path.basename(b.rstrip('/'))
    if os.path.exists(b+'outputs/village_stats.csv'): ST.append(pd.read_csv(b+'outputs/village_stats.csv',dtype={'code':str}).assign(batch=n))
    if os.path.exists(b+'lab/labels60.csv'): LB.append(pd.read_csv(b+'lab/labels60.csv').assign(batch=n))
S=pd.concat(ST,ignore_index=True)
L=pd.concat(LB,ignore_index=True) if LB else pd.DataFrame(columns=['id','label','village','px','score','flag'])
L=L[L.label!='U'].copy(); L['y']=L.label.isin(['N','C']).astype(int)
def m(d):
    tp=int(((d.flag==1)&(d.y==1)).sum()); fp=int(((d.flag==1)&(d.y==0)).sum()); fn=int(((d.flag==0)&(d.y==1)).sum()); tn=int(((d.flag==0)&(d.y==0)).sum())
    return pd.Series(dict(labelled=len(d),real=tp+fn,new_bldg_N=int((d.label=='N').sum()),cleared_C=int((d.label=='C').sum()),TP=tp,TN=tn,FP=fp,FN=fn,
        P=round(100*tp/(tp+fp)) if tp+fp else np.nan,R=round(100*tp/(tp+fn)) if tp+fn else np.nan))
A=L.groupby('village').apply(m).reset_index() if len(L) else pd.DataFrame()
L['district']=L.village.str[-6:].map(M.set_index('code').district)
D=L.groupby('district').apply(m)
S=S.merge(M[['code','taluk','slope','dist']],on='code',how='left').merge(W,on='code',how='left')
S=S.merge(A,on='village',how='left')
S['PR_source']=np.where(S.P.notna(),'own labels','district average')
S['P_used']=S.P.fillna(S.district.map(D.P)); S['R_used']=S.R.fillna(S.district.map(D.R))
f=S.P_used/S.R_used
S['est_real_sites']=(S.flagged_patches*f).round(0); S['est_real_ha']=(S.flagged_ha*f).round(2)
S['est_growth_pct']=(100*S.est_real_ha/S.existing_built_ha).round(1)
S['name']=S.village.str.rsplit('-',n=1).str[0].str.replace('_',' '); S.loc[S.name=='Town','name']='Town (census/statutory)'
cols=['batch','district','taluk','code','name','area_ha','slope','dist','existing_built_ha','existing_built_pct','cand_patches','cand_ha',
 'flagged_patches','flagged_ha','patch_300_499m2','patch_500_999m2','patch_1000_4999m2','patch_5000m2_plus','growth_pct_of_built',
 'labelled','real','new_bldg_N','cleared_C','TP','TN','FP','FN','P','R','PR_source','P_used','R_used','est_real_sites','est_real_ha','est_growth_pct','new_photo_pts','newest']
S=S[cols].sort_values(['batch','district','name'])
S.columns=['Batch','District','Taluk','Code','Village','Area ha','Median slope','Dist to coast km','Existing built ha','Existing built %','Candidate patches (>=300 m2)','Candidate ha',
 'Flagged patches (v3 >=0.41)','Flagged ha','Flagged 300-499 m2','Flagged 500-999 m2','Flagged 1000-4999 m2','Flagged >=5000 m2','Raw growth % (flagged ha / built ha)',
 'Labelled patches','Real changes in sample','New building (N)','Cleared (C)','TP','TN','FP','FN','Precision %','Recall %','P/R source','P used %','R used %',
 'Est. real change sites','Est. real change ha','Est. growth %','Wayback new-photo pts (of 6)','Newest photo']
out='C:/Users/Sneha/OneDrive/Desktop/Kerala_v3_Village_Growth.xlsx'
notes=pd.DataFrame({'Note':[
 'Model: Ensemble v3 (frozen), threshold 0.41. Before = Nov 2024-Mar 2025, After = Nov 2025-Mar 2026.',
 'Coastal units (<=10 km from sea) are NOT processed: see Kerala_Coastal_Villages_Skipped.xlsx.',
 'Patch = group of 10 m pixels that passed the gate; minimum 3 pixels = 300 m2.',
 'Existing built = Google Open Buildings v3 (conf >= 0.65) OR Open Buildings temporal 2023 presence >= 0.5, inside the village boundary.',
 'Raw growth % = flagged patch area / existing built area. Overstates growth: patch area includes cleared land around a house, and FP are included.',
 'Est. real change = flagged x P / R (P/R from the village own labels if labelled, else the district average of labelled villages).',
 'Labels: 60 random patches per labelled village, Esri Wayback before/after photos, labelled blind (score not shown). N = new building/extension, C = cleared for construction, O = no change, U = unsure (excluded).',
 'Recall counts only patches that passed the gate; ~18% of real changes are missed by the gate, so true recall is lower.',
 'Labels are by Claude, not user-checked.']})
with pd.ExcelWriter(out,engine='openpyxl') as w:
    S.to_excel(w,index=False,sheet_name='Village results')
    D.reset_index().to_excel(w,index=False,sheet_name='Accuracy by district')
    m(L).to_frame('All labelled').T.to_excel(w,sheet_name='Accuracy overall')
    notes.to_excel(w,index=False,sheet_name='Notes')
    for ws in w.book.worksheets:
        for col in ws.columns: ws.column_dimensions[col[0].column_letter].width=max(10,min(60 if ws.title=='Notes' else 22,max(len(str(c.value or '')) for c in col)+2))
        ws.freeze_panes='A2'
print(S.iloc[:,[1,4,9,12,13,18,27,28,30,31,33,34]].to_string()); print(D.to_string())
