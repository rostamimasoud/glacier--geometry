#!/usr/bin/env python3
"""Post hoc temporal AND regional validation; all original inputs remain read-only.
Run prepare before any fit. See analysis_plan.json for prespecified decisions.
"""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
import argparse, datetime, hashlib, importlib.util, json, sys, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def stamp(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(obj,p):
    Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def load_model(source,data):
    os.environ['GLACIER_DATA_ROOT']=str(data)
    spec=importlib.util.spec_from_file_location('model_v2',source/'WP7/model_v2.py')
    M=importlib.util.module_from_spec(spec);sys.modules['model_v2']=M;spec.loader.exec_module(M)
    return M

def prepare(a):
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'analysis_plan.json').exists(): raise RuntimeError('Existing plan is immutable; use another output directory')
    plan=dict(created_utc=stamp(),status='post hoc analysis, decisions recorded before fitting',
      models=['B1','B2','FULL'],outer_folds='All RGI second-order regions in the original study unit table, irrespective of events',
      training='2000–2015; remove every training row from the held-out region; preserve original first-event risk sets',
      prediction='2016–2025 risk-set glaciers in held-out region only; p10 transformation identical to source',
      preprocessing='training rows only, rebuilt in every inner fold; held-out missing covariates use training-global medians',
      penalty='original CS=10**arange(-3,2.5,0.5); GroupKFold(5) reconstructed after outer removal; original sum Bernoulli log likelihood; ties choose smallest C',
      region_effect='held-out penalized region coefficient is zero; assert exact zero',
      zero_event_windows='original fit_cv rule; skip ineligible inner folds, report count; W3 with zero events is a failed outer fold with no replacement',
      primary='Exact within-region top 10%: ceil(0.10*N_region), descending p10 then ascending rgi_id tie break',
      secondary='Exact within-region top 1%, 5%, 20%; strict-less-than percentile >= 0.90 compatibility',
      comparisons='Within-region event capture and normalized conditional log-score G; no pooled probability calibration interpretation',
      bootstrap='20000 resamples of event-containing regions with replacement, paired fixed predictions, seed 20261103; percentile 95% CI; descriptive, no retraining',
      reporting='All 39 regions if data confirms 39; coverage and failures explicit; conditional event-region uncertainty is not complete geography uncertainty',
      limitation='Same historical catalogue reused after model development; NOT independent external or prospective validation',
      source_root=str(a.source),data_root=str(a.data),script_sha256=sha(__file__))
    files=[a.source/'WP7/model_v2.py',a.source/'WP6/wp6_perm.py',a.source/'WP6/model_wp6.py',
      a.data/'WP6/units.csv',a.data/'WP7/catalog_v2/labels_v2.csv',a.data/'WP7/cov/cov_windows_v2.csv']
    files += [a.data/'WP6/cov'/f for f in ['climate_pop_dhdt.csv','chelsa_tterm.csv','iceboost_stats.csv','iceboost_scale.csv']]
    dump({str(p):sha(p) for p in files},a.out/'input_sha256.json')
    dump(plan,a.out/'analysis_plan.json')
    (a.out/'analysis_plan.sha256').write_text(sha(a.out/'analysis_plan.json')+'  analysis_plan.json\n')
    print('PLAN RECORDED',stamp(),flush=True)

def context(a):
    assert (a.out/'analysis_plan.sha256').read_text().split()[0]==sha(a.out/'analysis_plan.json')
    M=load_model(a.source,a.data);U=M.load_units();B=M.Base(U)
    L=pd.read_csv(a.data/'WP7/catalog_v2/labels_v2.csv',dtype={'o2region':str})
    assert np.array_equal(L.rgi_id.values,U.rgi_id.values)
    assert np.array_equal(L.o2region.values,U.o2region.values)
    Y={w:L['y_'+w].values for w in M.WIN}
    return M,U,B,L,Y

def fold(a,region):
    t=time.time();M,U,B,L,Y=context(a)
    d=a.out/'folds'/region;d.mkdir(parents=True,exist_ok=True)
    if (d/'complete.json').exists(): return json.loads((d/'complete.json').read_text())
    pan=M.Panel(B,Y,drop_train=(U.o2region==region).values)
    code=int(np.where(B.regions==region)[0][0]);held=pan.rc_te==code
    train_ids=set(B.U.iloc[pan.tr_u].rgi_id);test_ids=set(B.U.iloc[pan.te_u[held]].rgi_id)
    assert not train_ids.intersection(test_ids)
    assert (pan.rc_tr!=code).all()
    assert set(B.U.loc[B.U.o2region==region,'rgi_id']).isdisjoint(train_ids)
    wins=pan.win_events(np.ones(pan.ntr,bool),np.ones(pan.ntr)).astype(int)
    inner=[]
    for i,(fit,val) in enumerate(pan.folds):
        fr=set(pan.rc_tr[fit]);vr=set(pan.rc_tr[val]);assert fr.isdisjoint(vr) and code not in fr|vr
        counts=pan.win_events(fit,np.ones(pan.ntr)).astype(int)
        inner.append(dict(fold=i+1,fit_regions=B.regions[sorted(fr)].tolist(),validation_regions=B.regions[sorted(vr)].tolist(),fit_rows=int(fit.sum()),validation_rows=int(val.sum()),fit_events_by_window=counts.tolist()))
    rec=dict(region=region,started_utc=stamp(),n_train_rows=pan.ntr,n_train_glaciers=len(train_ids),train_events_by_window=wins.tolist(),
       n_test_glaciers=int(held.sum()),inner_folds=inner,glacier_disjoint=True,models={})
    dump(rec,d/'started.json')
    # Outcomes are never passed to fitting or ranking outside original training Y.
    P=B.U.iloc[pan.te_u[held]][['rgi_id','o2region']].copy()
    try:
        for name in ['B1','B2','FULL']:
            t0=time.time();r=pan.fit_cv(M.SPECS[name],return_theta=True)
            zero=float(r['theta'][1+len(r['names'])+code]);assert zero==0.0
            prob=r['p10'][held];assert np.isfinite(prob).all() and (prob>0).all()
            P['p10_'+name]=prob
            rec['models'][name]=dict(C=r['C'],folds_used=r['folds_used'],windows_estimable=r['windows_estimable'],heldout_region_coefficient=zero,
              seconds=time.time()-t0,coef=r['coef'],inner_cv_loglik=r['lls'].tolist(),all_newton_calls_converged=True)
            print(stamp(),region,name,'C',r['C'],'folds',r['folds_used'],'sec',round(time.time()-t0,2),flush=True)
        # Freeze predictions before any held-out label attachment/aggregation.
        P.to_csv(d/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        rec.update(completed_utc=stamp(),seconds=time.time()-t,predictions_sha256=sha(d/'predictions.csv.gz'),status='success')
        dump(rec,d/'complete.json');return rec
    except Exception as ex:
        rec.update(status='failed',error=repr(ex),traceback=traceback.format_exc(),seconds=time.time()-t)
        dump(rec,d/'failed.json');print(rec['traceback'],flush=True);raise

def run(a):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    M,U,B,L,Y=context(a)
    regions=B.regions.tolist() if a.regions=='all' else a.regions.split(',')
    assert set(regions).issubset(set(B.regions))
    print('RUN',stamp(),'regions',regions,'workers',a.jobs,flush=True)
    if a.jobs==1:
        for r in regions: fold(a,r)
    else:
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            fs={ex.submit(fold,a,r):r for r in regions}
            for f in as_completed(fs):
                try: f.result()
                except Exception: print('FAILED',fs[f],flush=True)
    manifests=[]
    for r in regions:
        d=a.out/'folds'/r
        p=d/'complete.json' if (d/'complete.json').exists() else d/'failed.json'
        if p.exists(): manifests.append(json.loads(p.read_text()))
    dump(manifests,a.out/'fold_manifest.json')
    good=[r for r in B.regions if (a.out/'folds'/r/'complete.json').exists()]
    P=pd.concat([pd.read_csv(a.out/'folds'/r/'predictions.csv.gz',dtype={'o2region':str}) for r in good],ignore_index=True)
    assert not P.rgi_id.duplicated().any()
    P.to_csv(a.out/'predictions_fixed.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    dump(dict(created_utc=stamp(),regions=good,rows=len(P),sha256=sha(a.out/'predictions_fixed.csv.gz'),complete=(len(good)==B.R)),a.out/'prediction_freeze.json')
    print('FROZEN',len(good),'regions',len(P),'glaciers',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);p.add_argument('--source',type=Path,default=Path(os.environ.get('GLACIER_CODE_ROOT', str(Path(__file__).resolve().parents[2]))));p.add_argument('--data',type=Path,default=None);p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--regions',default='all');p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args();a.source=a.source.resolve();a.data=Path(a.data or os.environ.get('GLACIER_DATA_ROOT', str(a.source/'data'))).resolve();a.out=a.out.resolve()
    {'prepare':prepare,'run':run}[a.mode](a)
if __name__=='__main__': main()
