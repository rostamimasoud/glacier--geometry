#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Post hoc descriptive extension (2026-11-09 figure update) of the stored glacier-level Poisson bootstrap.
Uses the frozen model code (model_v2.py, run_v2.py; SHA checked below) and exactly the same 200 Poisson(1) weight vectors as
run_v2.mode_boot (seed [20261014, 7, r]). For every replicate it refits B0, B1, B2 and FULL (penalty reselected) and stores
  - G for B1 vs B0, B2 vs B1, B2 vs B0, FULL vs B2, FULL vs B0 (event weights = multiplicities; regional sums unweighted)
  - multiplicity-weighted top-10% and top-1% event capture for each model (within-region strict-lower percentiles)
  - standardized coefficients of B2 and FULL.
Check: FULL vs B2 must reproduce the stored bootstrap.json values. No outcome-based test is run.
Output: results/bootstrap_ladder.json
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, json, time, hashlib
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from pathlib import Path
SS = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SS / 'WP7')); sys.path.insert(0, str(SS / 'WP6'))
FROZEN = {'model_v2.py': '64eae29dc6c139ffb346a50867c1e69a650ce3c7f2cdda3483222bb9fd6871a5',
          'run_v2.py': 'c2c34cbeb81c917bb10d1a4a74a040715586f2f5de77ae2ecbbca4f2f2bfafb2'}
for f, h in FROZEN.items():
    assert hashlib.sha256((SS / 'WP7' / f).read_bytes()).hexdigest() == h, f'{f} differs from the portable release copy'
import model_v2 as M
import run_v2 as R

OUT = os.environ.get('FIGURE_OUTPUT', str(Path.cwd() / 'figure_bootstrap_output'))
STORED = SS / 'figure_sources' / 'statistics' / 'data' / 'bootstrap.json'
MODELS = ('B0', 'B1', 'B2', 'FULL')
PAIRS = (('B1', 'B0'), ('B2', 'B1'), ('B2', 'B0'), ('FULL', 'B2'), ('FULL', 'B0'))


def pct_within(rc, p):
    """strict-lower within-region fraction, identical to the frozen percentile definition"""
    s = pd.Series(p)
    return (s.groupby(rc).rank(method='min').values - 1) / np.bincount(rc)[rc]


def one(pan, r):
    w = np.random.default_rng([R.SEED, 7, r]).poisson(1.0, pan.B.n).astype(float)
    s = w[pan.tr_u]; wt = w[pan.te_u]
    rec = dict(rep=r)
    if np.sum(s * pan.ytr) == 0 or np.sum(wt * pan.yte) == 0:
        return dict(rec, valid=False)
    fits = {}
    for k in MODELS:
        try:
            fits[k] = pan.fit_cv(M.SPECS[k], s=s, return_theta=k in ('B2', 'FULL'))
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
            fits[k] = None; rec[f'error_{k}'] = f'{type(e).__name__}: {e}'
    rec['valid'] = True
    rec['G'] = {f'{a}_vs_{b}': (M.G_pair(pan, fits[a]['p10'], fits[b]['p10'], wt=wt) if fits[a] and fits[b] else None) for a, b in PAIRS}
    ev = pan.yte == 1
    rec['capture10'], rec['capture1'] = {}, {}
    for k in MODELS:
        if fits[k] is None:
            continue
        pc = pct_within(pan.rc_te, fits[k]['p10'])
        rec['capture10'][k] = float(np.sum(wt[ev] * (pc[ev] >= .9)) / np.sum(wt[ev]))
        rec['capture1'][k] = float(np.sum(wt[ev] * (pc[ev] >= .99)) / np.sum(wt[ev]))
        rec[f'C_{k}'] = fits[k]['C']
    for k in ('B2', 'FULL'):
        if fits[k] is not None:
            rec[f'coef_{k}'] = fits[k]['coef']
    return rec


def main(nrep=200):
    t0 = time.time()
    B, L, Y = R.real(); pan = M.Panel(B, Y)
    # observed (all weights 1)
    obs = {}
    P = {k: pan.fit_cv(M.SPECS[k], return_theta=k in ('B2', 'FULL')) for k in MODELS}
    obs['G'] = {f'{a}_vs_{b}': M.G_pair(pan, P[a]['p10'], P[b]['p10']) for a, b in PAIRS}
    ev = pan.yte == 1
    obs['capture10'] = {k: float(np.mean(pct_within(pan.rc_te, P[k]['p10'])[ev] >= .9)) for k in MODELS}
    obs['capture1'] = {k: float(np.mean(pct_within(pan.rc_te, P[k]['p10'])[ev] >= .99)) for k in MODELS}
    obs['coef_B2'] = P['B2']['coef']; obs['coef_FULL'] = P['FULL']['coef']; obs['C'] = {k: P[k]['C'] for k in MODELS}
    M.log('observed', json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in obs['G'].items()}))
    reps = Parallel(n_jobs=R.NJ)(delayed(one)(pan, r) for r in range(nrep))
    stored = json.load(open(STORED))['G']

    def _same(a, b):
        fa = a is not None and np.isfinite(a); fb = b is not None and np.isfinite(b)
        return (not fa and not fb) or (fa and fb and abs(a - b) <= 1e-10)
    mism = [r['rep'] for r in reps if not _same(r['G']['FULL_vs_B2'] if r.get('valid') else None, stored[r['rep']])]
    M.log(f'reproduction of stored FULL-vs-B2 bootstrap: {nrep - len(mism)}/{nrep} replicates identical (|diff| <= 1e-10); mismatches {mism[:10]}')

    def q(vals):
        v = np.array([x for x in vals if x is not None and np.isfinite(x)])
        return dict(n=int(v.size), q025=float(np.quantile(v, .025)), median=float(np.median(v)), q975=float(np.quantile(v, .975)),
                    frac_gt0=float(np.mean(v > 0)))
    summ = dict(G={k: q([r['G'][k] for r in reps if r.get('valid')]) for k in obs['G']},
                capture10={k: q([r['capture10'].get(k) for r in reps if r.get('valid')]) for k in MODELS},
                capture1={k: q([r['capture1'].get(k) for r in reps if r.get('valid')]) for k in MODELS},
                coef_FULL={n: q([r.get('coef_FULL', {}).get(n) for r in reps if r.get('valid')]) for n in obs['coef_FULL']},
                coef_B2={n: q([r.get('coef_B2', {}).get(n) for r in reps if r.get('valid')]) for n in obs['coef_B2']})
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(description=__doc__, seeds='[20261014, 7, r], r = 0..199 (as run_v2.mode_boot)', observed=obs, summary=summ,
                   reproduction_mismatches=mism, n_valid=int(sum(r.get('valid', False) for r in reps)), replicates=reps,
                   frozen_sha256=FROZEN, seconds=time.time() - t0),
              open(f'{OUT}/bootstrap_ladder.json', 'w'), indent=1, default=float)
    M.log('ladder 95%:', {k: (round(v['q025'], 3), round(v['q975'], 3)) for k, v in summ['G'].items()})
    M.log('capture10 95%:', {k: (round(v['q025'], 3), round(v['q975'], 3)) for k, v in summ['capture10'].items()})
    M.log(f'done in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
