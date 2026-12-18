#!/usr/bin/env python3
"""Descriptive assessment after the all-region prediction freeze; never fits a model."""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
import argparse,hashlib,json,math,datetime
from pathlib import Path
import numpy as np
import pandas as pd

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def dump(x,p): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def ci(x): return np.quantile(x,[.025,.975]).tolist()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--labels',type=Path,default=Path(__file__).resolve().parent/'evaluation_labels.csv.gz')
    p.add_argument('--frozen',type=Path,default=Path(__file__).resolve().parents[2]/'figure_sources/statistics/data/frozen_evaluation.csv.gz')
    a=p.parse_args();out=a.out;fr=json.loads((out/'prediction_freeze.json').read_text());assert fr['complete']
    assert fr['sha256']==sha(out/'predictions_fixed.csv.gz')
    P=pd.read_csv(out/'predictions_fixed.csv.gz',dtype={'o2region':str})
    F=pd.read_csv(a.frozen,dtype={'o2region':str})
    assert set(P.rgi_id)==set(F.rgi_id)
    P=P.merge(F[['rgi_id','o2region','p10_B1','p10_B2','p10_FULL']],on=['rgi_id','o2region'],suffixes=('_heldout','_frozen'),validate='one_to_one')
    models=['B1_heldout','B2_heldout','FULL_heldout','B1_frozen','B2_frozen','FULL_frozen'];budgets=[.01,.05,.1,.2]
    # Persist score-only ranks before attaching evaluation outcomes.
    for m in models:
        order=P.sort_values(['o2region','p10_'+m,'rgi_id'],ascending=[True,False,True]).index
        ranks=P.loc[order].groupby('o2region').cumcount()+1
        P.loc[order,'rank_'+m]=ranks.values
        P['pct_strict_'+m]=P.groupby('o2region')['p10_'+m].rank(method='min').sub(1)/P.groupby('o2region').rgi_id.transform('size')
        P['norm_'+m]=P['p10_'+m]/P.groupby('o2region')['p10_'+m].transform('sum')
    P.to_csv(out/'rankings_fixed.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    L=pd.read_csv(a.labels,usecols=['rgi_id','o2region','y_TE','year_TE','type_TE','name_TE'],dtype={'o2region':str})
    T=L[L.y_TE.notna()];assert set(T.rgi_id)==set(P.rgi_id)
    P=P.merge(T,on=['rgi_id','o2region'],validate='one_to_one');assert int(P.y_TE.sum())==28
    rows=[]
    for reg,D in P.groupby('o2region',sort=True):
        n=len(D);ev=D.y_TE==1;ne=int(ev.sum());r=dict(region=reg,n_glaciers=n,n_events=ne)
        for f in budgets:
            k=math.ceil(f*n);r['selected_'+str(f)]=k
            for m in models:r[m+'_captured_'+str(f)]=int((ev&(D['rank_'+m]<=k)).sum())
        for m in models:r[m+'_strict90']=int((ev&(D['pct_strict_'+m]>=.9)).sum())
        for name,m1,m0 in [('heldout_B2_vs_B1','B2_heldout','B1_heldout'),('heldout_FULL_vs_B2','FULL_heldout','B2_heldout'),('frozen_B2_vs_B1','B2_frozen','B1_frozen'),('frozen_FULL_vs_B2','FULL_frozen','B2_frozen'),('heldout_B2_vs_frozen_B2','B2_heldout','B2_frozen')]:
            r['sum_G_'+name]=float(np.log(D.loc[ev,'norm_'+m1]/D.loc[ev,'norm_'+m0]).sum())
        rows.append(r)
    R=pd.DataFrame(rows);R.to_csv(out/'regional_summary.csv',index=False)
    E=P[P.y_TE==1].copy();E.to_csv(out/'test_event_predictions.csv',index=False)
    RE=R[R.n_events>0].copy();assert len(RE)==14
    rng=np.random.default_rng(20261103);draw=rng.integers(0,len(RE),size=(20000,len(RE)))
    denom=RE.n_events.values[draw].sum(axis=1);N=int(RE.n_events.sum());summary=[];boot={}
    for m in models:
        for f in budgets:
            key=m+'_captured_'+str(f);samples=RE[key].values[draw].sum(axis=1)/denom;boot[key]=samples
            summary.append(dict(model=m,budget=f,n_selected=int(R['selected_'+str(f)].sum()),n_glaciers=len(P),n_events=N,
               captured=int(R[key].sum()),capture_fraction=float(R[key].sum()/N),cluster_ci_low=ci(samples)[0],cluster_ci_high=ci(samples)[1]))
    S=pd.DataFrame(summary);S.to_csv(out/'capture_summary.csv',index=False)
    comps=[]
    for f in budgets:
        for name,m1,m0 in [('heldout_B2_vs_B1','B2_heldout','B1_heldout'),('heldout_FULL_vs_B2','FULL_heldout','B2_heldout'),('heldout_B2_vs_frozen_B2','B2_heldout','B2_frozen')]:
            k1=m1+'_captured_'+str(f);k0=m0+'_captured_'+str(f);s=boot[k1]-boot[k0]
            comps.append(dict(comparison=name,budget=f,capture_difference=float((R[k1].sum()-R[k0].sum())/N),cluster_ci_low=ci(s)[0],cluster_ci_high=ci(s)[1]))
    pd.DataFrame(comps).to_csv(out/'paired_capture_differences.csv',index=False)
    gs={}
    for c in R.columns:
        if c.startswith('sum_G_'):
            name=c[6:];samples=RE[c].values[draw].sum(axis=1)/denom;boot['G_'+name]=samples
            gs[name]=dict(G=float(R[c].sum()/N),cluster_percentile_95_ci=ci(samples))
    np.savez_compressed(out/'conditional_cluster_bootstrap.npz',region_order=RE.region.values.astype('U'),draw_indices=draw,**boot)
    manifests=json.loads((out/'fold_manifest.json').read_text())
    meta=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),prediction_freeze_sha256=sha(out/'prediction_freeze.json'),
       inputs_sha256={str(a.labels):sha(a.labels),str(a.frozen):sha(a.frozen)},n_regions=len(R),n_event_regions=len(RE),n_glaciers=len(P),n_events=N,
       outer_folds_success=sum(x['status']=='success' for x in manifests),inner_folds_used={m:sorted(set(x['models'][m]['folds_used'] for x in manifests)) for m in ['B1','B2','FULL']},
       selected_C_counts={m:pd.Series([x['models'][m]['C'] for x in manifests]).value_counts().to_dict() for m in ['B1','B2','FULL']},
       all_heldout_region_coefficients_zero=all(x['models'][m]['heldout_region_coefficient']==0 for x in manifests for m in ['B1','B2','FULL']),
       capture=summary,paired_capture_differences=comps,G=gs,strict90_counts={m:int(R[m+'_strict90'].sum()) for m in models},
       uncertainty='20000 paired fixed-prediction resamples of the 14 event-containing second-order regions; seed20261103; conditional/descriptive, no retraining and not covering missing catalogue events.',
       interpretation='Post hoc temporal-regional check on a reused historical catalogue, not independent external or prospective validation; within-region ranking and normalized scores do not demonstrate probability calibration or causality.')
    dump(meta,out/'aggregate.json')
    print(S.to_string(index=False));print(json.dumps(gs,indent=2))
if __name__=='__main__':main()
