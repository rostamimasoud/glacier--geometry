#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP6 正式检验 (预注册 v1.0, preregistration_WP6_v1.0.md). 用 model_wp6.py 的设计矩阵与拟合, wp6_perm.perm_test 的区内置换检验.
用法:
  python -u wp6_run.py run B            真实结局 (冻结后; 需先运行 cov_history.py 不带 --no-outcome 生成 cov/history_outcome.csv)
  python -u wp6_run.py synthetic B OUT  合成结局与合成事件属性 (冻结前的流程演练; 不读事件表)
检验 (预注册 §5):
  主检验 H-W1: M1 对 M0, 置换 B 次 (seed 20261013); 同一组重拟合另在两个评估子集上算 G:
     S4 去掉已看过的检验事件冰川; S5 去掉首次失稳在 2016-2019 年的冰川 (只评估 2020-2025)
  S1 区内 Molchan 面积技能分数 (M1, M0); S2 M3 对 M2 (置换冰川状态, seed +1); S3 M2 对 M0 (置换历史活动, seed +2);
  S6 冰床坡度改用原生网格 (seed +3); S7 低坡度脱离描述; 参数 T 检验 (只作参考).
描述 (§5.4): 系数, 全部单元 10 年期概率, 按 O1 区与按消融加速五分位的预期与实际.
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
import model_wp6 as MW
import wp6_perm as WP

W = MW.W
SEED = 20261013
SEEN = {'RGI2000-v7.0-G-13-59664', 'RGI2000-v7.0-G-13-59658', 'RGI2000-v7.0-G-13-19343', 'RGI2000-v7.0-G-13-19418', 'RGI2000-v7.0-G-13-71687',
        'RGI2000-v7.0-G-13-52167', 'RGI2000-v7.0-G-13-75558', 'RGI2000-v7.0-G-13-52164', 'RGI2000-v7.0-G-12-01626', 'RGI2000-v7.0-G-12-01636',
        'RGI2000-v7.0-G-10-03559', 'RGI2000-v7.0-G-01-14140', 'RGI2000-v7.0-G-17-25208', 'RGI2000-v7.0-G-17-24834'}
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def molchan(p, y, groups):
    """区内 Molchan: 每个二级区按 p 降序, 预警比例 tau (单元数) 对漏报率 nu; ASS = 1 - AUC(nu, tau); 按事件数加权平均"""
    out = {}
    for g in np.unique(groups):
        s = groups == g; n_ev = int(y[s].sum())
        if n_ev == 0:
            continue
        o = np.argsort(-p[s]); yy = y[s][o]
        tau = np.r_[0, np.arange(1, yy.size + 1) / yy.size]; nu = np.r_[1, 1 - np.cumsum(yy) / n_ev]
        out[str(g)] = dict(n_events=n_ev, n_units=int(s.sum()), ASS=float(1 - np.trapz(nu, tau)))
    w = np.array([v['n_events'] for v in out.values()]); a = np.array([v['ASS'] for v in out.values()])
    return dict(per_region=out, ASS_weighted=float((w * a).sum() / w.sum()) if w.sum() else np.nan)


def real_labels(U):
    H = pd.read_csv(f'{W}/cov/history_outcome.csv')
    assert (H.rgi_id.values == U.rgi_id.values).all()
    x = pd.ExcelFile(_data_path('data_open/bashkova2026/glacier_breakoff_database.xlsx'))
    Bk = pd.concat([x.parse(s) for s in x.sheet_names if s != 'References'], ignore_index=True)
    Bk['year'] = pd.to_numeric(Bk.year, errors='coerce')
    Bk['type'] = Bk.hazard_type.astype(str).str.strip().str.lower()
    tst = Bk[Bk.year.between(2016, 2025)].sort_values('year').drop_duplicates('rgi_v7_id').set_index('rgi_v7_id')
    fy = np.array([tst.year.get(i, np.nan) for i in U.rgi_id]); ft = np.array([tst.type.get(i, '') for i in U.rgi_id])
    seen = U.rgi_id.isin(SEEN).values
    return H.y_train.values.astype(float), H.y_test.values.astype(float), fy, ft, seen


def synthetic_labels(U, seed=7):
    """合成结局 (与协变量无关) 与合成事件属性; 只用于流程演练"""
    rng = np.random.default_rng(seed)
    own = U.own_hist.values == 1
    ytr = np.where(own, np.nan, (rng.random(len(U)) < 55 / 132218).astype(float))
    yte = np.where(own | (ytr == 1), np.nan, (rng.random(len(U)) < 29 / 132218).astype(float))
    pos = np.where(yte == 1)[0]
    fy = np.full(len(U), np.nan); fy[pos] = rng.integers(2016, 2026, pos.size)
    ft = np.full(len(U), '', dtype=object); ft[pos] = rng.choice(['ice avalanche', 'glacier detachment', 'rock-ice avalanche'], pos.size)
    seen = np.zeros(len(U), bool); seen[rng.choice(pos, min(5, pos.size), replace=False)] = True
    return ytr, yte, fy, ft, seen


def main(mode, B, out):
    os.makedirs(out, exist_ok=True)
    U = MW.load()
    ytr, yte, fy, ft, seen = real_labels(U) if mode == 'run' else synthetic_labels(U)
    te = ~np.isnan(yte); y = yte[te]
    o1, o2 = U.o1region.values[te], U.o2region.values[te]
    masks = {'all': np.ones(te.sum(), bool),
             'S4_unseen': ~((y == 1) & seen[te]),
             'S5_2020_2025': ~((y == 1) & (fy[te] < 2020))}
    res = dict(mode=mode, B=B, n_train=int((~np.isnan(ytr)).sum()), n_train_pos=int(np.nansum(ytr)), n_test=int(te.sum()), n_test_pos=int(y.sum()))
    log('labels', {k: v for k, v in res.items() if k.startswith('n_')})
    log('main test M1 vs M0 (+ S4, S5 subsets)')
    main_t = WP.perm_test(U, ytr, yte, ['log_pop50'], MW.STATE, B, SEED, masks)
    log('S2 M3 vs M2')
    s2 = WP.perm_test(U, ytr, yte, ['log_pop50', 'log_hist_kernel'], MW.STATE, B, SEED + 1, {'all': masks['all']})
    log('S3 M2 vs M0')
    s3 = WP.perm_test(U, ytr, yte, ['log_pop50'], ['log_hist_kernel'], B, SEED + 2, {'all': masks['all']})
    log('S6 native-grid bed slope')
    native = [c.replace('bed_slope100_', 'bed_slope_') for c in MW.STATE]
    s6 = WP.perm_test(U, ytr, yte, ['log_pop50'], native, B, SEED + 3, {'all': masks['all']})
    P = {'M0': main_t['p_base'], 'M1': main_t['p_full'], 'M2': s2['p_base'], 'M3': s2['p_full']}
    strip = lambda d: {k: v for k, v in d.items() if k not in ('p_full', 'p_base', 'Gperm')}
    res.update(H_W1_main=strip(main_t), S2_M3_vs_M2=strip(s2), S3_M2_vs_M0=strip(s3), S6_native_bed_slope=strip(s6))
    res['S1_molchan'] = dict(M1=molchan(P['M1'][te], y, o2), M0=molchan(P['M0'][te], y, o2))
    res['reference_parametric_T_M1_vs_M0'] = MW.t_test(P['M1'][te], P['M0'][te], y)
    ids = U.rgi_id.values[te]
    det = np.where((y == 1) & (ft[te] == 'glacier detachment'))[0]
    res['S7_detachments'] = [dict(rgi_id=ids[k], year=int(fy[te][k]), ratio_M1_M0=float(P['M1'][te][k] / P['M0'][te][k]),
                                  pct_M1_within_o2=float((P['M1'][te][o2 == o2[k]] < P['M1'][te][k]).mean())) for k in det]
    res['by_O1'] = {r: dict(units=int((o1 == r).sum()), expected_M1=float(P['M1'][te][o1 == r].sum()), expected_M0=float(P['M0'][te][o1 == r].sum()),
                            observed=int(y[o1 == r].sum())) for r in sorted(set(o1))}
    acc = U.dhdt_accel.values[te]
    q = pd.qcut(pd.Series(acc), 5, labels=False).values
    res['by_accel_quintile'] = {('missing' if np.isnan(k) else f'Q{int(k) + 1}'): dict(
        units=int(s.sum()), accel_median=float(np.nanmedian(acc[s])) if np.isfinite(acc[s]).any() else None,
        expected_M1=float(P['M1'][te][s].sum()), observed=int(y[s].sum()))
        for k in [0, 1, 2, 3, 4, np.nan] for s in [(q == k) if not np.isnan(k) else np.isnan(acc)]}
    json.dump(res, open(f'{out}/results_wp6_v1.json', 'w'), indent=1, default=float)
    np.savez_compressed(f'{out}/perm_null_v1.npz', main=main_t['Gperm'], s2=s2['Gperm'], s3=s3['Gperm'], s6=s6['Gperm'])
    pd.DataFrame({'rgi_id': ids, 'o2region': o2, 'y_test': y, 'first_year': fy[te], 'first_type': ft[te], 'seen': seen[te],
                  **{k: v[te] for k, v in P.items()}}).to_csv(f'{out}/pred_test_v1.csv', index=False)
    pd.DataFrame({'rgi_id': U.rgi_id, 'o1region': U.o1region, 'o2region': U.o2region, 'cenlon': U.cenlon, 'cenlat': U.cenlat,
                  **{f'p10_{k}': v for k, v in P.items()}}).to_csv(f'{out}/prob_all_v1.csv', index=False)
    log('DONE')
    print(json.dumps({k: (v['tests'] if isinstance(v, dict) and 'tests' in v else v) for k, v in res.items()
                      if k in ('H_W1_main', 'S2_M3_vs_M2', 'S3_M2_vs_M0', 'S6_native_bed_slope')}, indent=1, default=float))


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] in ('run', 'synthetic'):
        main(sys.argv[1], int(sys.argv[2]), W if sys.argv[1] == 'run' else (sys.argv[3] if len(sys.argv) > 3 else '/tmp/wp6_dry'))
    else:
        print(__doc__)
