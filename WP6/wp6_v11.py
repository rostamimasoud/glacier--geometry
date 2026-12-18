#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP6 预注册 v1.1 (二次分析) 执行脚本. 基准 Mg = 二级区 + log_pop50 + log_area + relief; 检验块见预注册第 3 节.
用法: python -u wp6_v11.py run B | synthetic B OUT
"""

# Portable release adaptation (2026-11-02): path configuration only.
from pathlib import Path as _Path
import os as _os
_CODE_ROOT = _Path(__file__).resolve().parents[1]
_DATA_ROOT = _Path(_os.environ.get('GLACIER_DATA_ROOT', str(_CODE_ROOT / 'data'))).expanduser().resolve()
def _data_path(relative=''):
    return str(_DATA_ROOT / relative)
def _code_path(relative=''):
    return str(_CODE_ROOT / relative)

import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, _code_path('WP6'))
import model_wp6 as MW, wp6_perm as WP, wp6_run as WR

SEED = 20261014
BASE = ['log_pop50', 'log_area', 'relief']
BLOCKS = {'H_W2_all': MW.CONT['climate'] + MW.CONT['bed'] + MW.CONT['ablation'],
          'H_W2a_climate': MW.CONT['climate'], 'H_W2b_bed': MW.CONT['bed'], 'H_W2c_ablation': MW.CONT['ablation']}
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj


def main(mode, B, out):
    os.makedirs(out, exist_ok=True)
    U = MW.load()
    ytr, yte, fy, ft, seen = WR.real_labels(U) if mode == 'run' else WR.synthetic_labels(U)
    te = ~np.isnan(yte); y = yte[te]
    masks = {'all': np.ones(te.sum(), bool), 'S4_unseen': ~((y == 1) & seen[te]), 'S5_2020_2025': ~((y == 1) & (fy[te] < 2020))}
    res = dict(mode=mode, B=B, base=BASE)
    for j, (name, cols) in enumerate(BLOCKS.items()):
        log(name, cols)
        r = WP.perm_test(U, ytr, yte, BASE, cols, B, SEED + j, masks if j == 0 else {'all': masks['all']})
        res[name] = {k: v for k, v in r.items() if k not in ('p_full', 'p_base', 'Gperm')}
        if j == 0:
            pf, pb = r['p_full'], r['p_base']
    sub = ['H_W2a_climate', 'H_W2b_bed', 'H_W2c_ablation']
    adj = holm(np.array([res[k]['tests']['all']['p'] for k in sub]))
    res['holm_adjusted'] = dict(zip(sub, adj.tolist()))
    # 按面积三分位的区内技能 (描述)
    area = U.area_km2.values[te]; q = pd.qcut(pd.Series(area), 3, labels=False).values
    res['ASS_by_area_tercile'] = {f'T{k + 1}': dict(Mfull=WR.molchan(pf[te][q == k], y[q == k], U.o2region.values[te][q == k])['ASS_weighted'],
                                                   Mg=WR.molchan(pb[te][q == k], y[q == k], U.o2region.values[te][q == k])['ASS_weighted'],
                                                   events=int(y[q == k].sum())) for k in range(3)}
    # 系数的 bootstrap 区间 (冰川层面有放回, 200 次, 固定 C = 全样本选定值)
    Xb, nb = MW.design(U, BASE); Xk, nk = MW.design(U, BLOCKS['H_W2_all'])
    keep = [k for k, n in enumerate(nk) if not n.startswith('o2_')]
    X = np.hstack([Xk[:, keep], Xb]); names = [nk[k] for k in keep] + nb
    tr = ~np.isnan(ytr); C = res['H_W2_all']['C_full']
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(SEED + 9); idx_tr = np.where(tr)[0]; boots = []
    for b in range(200):
        s = rng.choice(idx_tr, idx_tr.size, replace=True)
        if ytr[s].sum() < 3:
            continue
        boots.append(LogisticRegression(C=C, max_iter=4000).fit(X[s], ytr[s]).coef_[0])
    Bc = np.array(boots)
    res['coef_bootstrap'] = {n: dict(est=res['H_W2_all']['coef_full'].get(n), lo=float(np.percentile(Bc[:, i], 2.5)), hi=float(np.percentile(Bc[:, i], 97.5)))
                             for i, n in enumerate(names) if not n.startswith('o2_')}
    res['n_boot'] = int(len(Bc))
    json.dump(res, open(f'{out}/results_wp6_v11.json', 'w'), indent=1, default=float)
    log('DONE')
    print(json.dumps({k: (v['tests'] if isinstance(v, dict) and 'tests' in v else v) for k, v in res.items() if k.startswith('H_W2') or k == 'holm_adjusted'},
                     indent=1, default=float))


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] in ('run', 'synthetic'):
        main(sys.argv[1], int(sys.argv[2]), MW.W if sys.argv[1] == 'run' else (sys.argv[3] if len(sys.argv) > 3 else '/tmp/wp6_v11_dry'))
    else:
        print(__doc__)
