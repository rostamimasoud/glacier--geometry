#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2026 年独立事件检验 (预注册第 15 节). 只调用冻结的 model_v2.py / run_v2.py.
  dry B           合成的 2026 年事件 (风险集内随机 5 条) 演练全部代码路径; 不读真实对应结果
  run B           读冻结的 prospective/events_2026_mapped.csv (SHA 与 prospective/freeze_events_2026.txt 核对)
主检验: 2026 年首次报告事件 >= 3 条时, 几何基线 B2 对人口基线 B0, 几何四变量区内整行置换并重拟合, B 次, 种子 [20261014, 60], 单侧.
  风险集 = 2016 年前与 2016-2025 年都无事件的研究单元 (区内归一化只用这些单元).
描述: 每条事件在本区风险集内的百分位 (B0, B1, B2, FULL); 前 10% / 前 1% 事件数; G (B1 对 B0, B2 对 B0, FULL 对 B2);
  拟合的检验期概率与 12:34 冻结的预测逐位核对; 不确定事件逐个候选报告百分位; 非首次事件只列出.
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
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, hashlib
import numpy as np, pandas as pd
sys.path.insert(0, _code_path('WP7')); sys.path.insert(0, _code_path('WP6'))
import model_v2 as M
import run_v2 as R

P = f'{M.W7}/prospective'
SPECS = ('B0', 'B1', 'B2', 'FULL')


def sha(f):
    return hashlib.sha256(open(f, 'rb').read()).hexdigest()


def frozen_ok(f, record):
    """record 文件中出现该文件的 SHA (最后一次记录为准)"""
    lines = [l for l in open(record) if l.strip().endswith(os.path.basename(f))]
    return bool(lines) and lines[-1].split()[0] == sha(f)


def main(Bp, real):
    B, L, Y = R.real()
    te = L.y_TE.values
    risk26 = ~np.isnan(te) & (te == 0)                                  # 2016 年前与 2016-2025 年都无事件
    if real:
        mf = f'{P}/events_2026_mapped.csv'
        assert frozen_ok(mf, f'{P}/freeze_events_2026.txt'), 'mapping file not frozen or changed'
        Mp = pd.read_csv(mf, dtype={'rgi_id': str})
    else:
        rng = np.random.default_rng([R.SEED, 61])
        g = rng.choice(L.rgi_id.values[risk26], 5, replace=False)
        Mp = pd.DataFrame({'event_id': [f'synthetic_{k}' for k in range(5)], 'rgi_id': g, 'decision': 'contains', 'first_reported': True,
                           'candidates_within_1km': g})
    first = Mp[Mp.first_reported.astype(bool)]
    ids = set(first.rgi_id)
    assert ids <= set(L.rgi_id.values[risk26]), 'a first-reported glacier is not in the 2026 risk set'
    Y2 = dict(Y); Y2['TE'] = np.where(risk26, L.rgi_id.isin(ids).astype(float), np.nan)
    pan = M.Panel(B, Y2)
    out = dict(mode='run' if real else 'dry', n_first_reported=int(pan.yte.sum()), n_risk_units=int(pan.nte))
    Pr = {k: pan.fit_cv(M.SPECS[k])['p10'] for k in SPECS}
    # 与冻结预测逐位核对
    F = pd.read_csv(f'{P}/pred_frozen_v2.csv').set_index('rgi_id')
    gid = L.rgi_id.values[B.order[pan.te_u]]
    out['max_abs_diff_vs_frozen'] = {k: float(np.max(np.abs(Pr[k] - F.loc[gid, f'p10_{k}'].values))) for k in SPECS}
    ev, _ = M.contrib(pan, Pr['B2'], Pr['B0'])
    pct = {k: M.pct_within(pan, Pr[k], ev) for k in SPECS}
    evid = dict(zip(first.rgi_id, first.event_id))
    out['events'] = [dict(event_id=evid[gid[i]], rgi_id=gid[i], o2region=str(B.regions[pan.rc_te[i]]),
                          **{f'pct_{k}': float(pct[k][j]) for k in SPECS}) for j, i in enumerate(ev)]
    out['top10'] = {k: int((pct[k] >= 0.9).sum()) for k in SPECS}; out['top1'] = {k: int((pct[k] >= 0.99).sum()) for k in SPECS}
    if len(ev):
        out['G_descriptive'] = {f'{a}_vs_{b}': M.G_pair(pan, Pr[a], Pr[b]) for a, b in (('B1', 'B0'), ('B2', 'B0'), ('FULL', 'B2'))}
    # 不确定事件: 每个候选冰川在风险集内的百分位 (描述)
    amb = Mp[Mp.decision.astype(str).str.startswith('ambiguous')]
    rank = {k: pd.Series(Pr[k]).groupby(pan.rc_te).rank(method='min').sub(1).values / np.bincount(pan.rc_te)[pan.rc_te] for k in ('B0', 'B2')}
    pos = {g: i for i, g in enumerate(gid)}
    out['ambiguous'] = [dict(event_id=r.event_id, candidates={c: ({k: float(rank[k][pos[c]]) for k in rank} if c in pos else 'not in 2026 risk set')
                                                              for c in str(r.candidates_within_1km).split(';') if c and c != 'nan'})
                        for _, r in amb.iterrows()]
    out['not_first_reported'] = Mp[~Mp.first_reported.astype(bool) & ~Mp.decision.astype(str).str.startswith('ambiguous')][
        [c for c in ('event_id', 'rgi_id', 'decision', 'in_units', 'prior_events') if c in Mp]].fillna('').to_dict('records')
    if out['n_first_reported'] >= 3:
        out['test_B2_vs_B0'] = R.perm_test(pan, 'B0', 'B2', M.GEOM, Bp, [R.SEED, 60], {'all': np.ones(pan.nte, bool)})[0]
    else:
        out['test_B2_vs_B0'] = 'fewer than 3 first-reported events: descriptive only (preregistration section 15)'
    R.save('prospective_2026' if real else 'prospective_2026_dry', out)
    R.log('events:', pd.DataFrame(out['events']).round(3).to_string(index=False) if out['events'] else 'none')
    R.log('top10', out['top10'], 'top1', out['top1'], 'G', {k: round(v, 3) for k, v in out.get('G_descriptive', {}).items()},
          'max |diff| vs frozen', out['max_abs_diff_vs_frozen'])


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) != 2 or a[0] not in ('dry', 'run'):
        print(__doc__); sys.exit()
    R.log(f'start eval_2026 {a[0]} {a[1]}')
    main(int(a[1]), a[0] == 'run')
    R.log('done eval_2026', a[0])
