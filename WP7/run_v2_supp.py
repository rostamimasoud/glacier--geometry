#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP7 补充检验 v2.4 (预注册第 14 节; 用户 2026-10-15 确认; 全部为看过 v2.3 结果之后的事后分析).
只调用冻结的 model_v2.py / run_v2.py; 二次几何项只在运行时加入 B.raw 与 SPECS, 不改两个冻结文件.
  dry B   合成结局 N1 演练 (不读真实结局), 写 results_v2/supp_v24_dry.json
  run B   S1 几何 B2 vs B0 (行置换); S2 冰床 vs 二次几何基线 B2Q (行置换); S3 冰床 vs B2 (条件置换);
          描述 (不检验): 二次基线阶梯; 去掉训练冰川 Cuoga 后 G 随所选 C 的变化. 写 results_v2/supp_v24.json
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
import sys, itertools
import numpy as np
sys.path.insert(0, _code_path('WP7')); sys.path.insert(0, _code_path('WP6'))
import model_v2 as M
import run_v2 as R

PAIRS = list(itertools.combinations_with_replacement(M.GEOM, 2))     # 4 个平方 + 6 个两两乘积
QCOLS = [f'q_{a}_x_{b}' for a, b in PAIRS]
CUOGA = 'RGI2000-v7.0-G-13-70869'
RULE = ('S2 与 S3 都 p < 0.05 才写"冰床组在几何 (含二次项) 之外有增量"; 任一 p >= 0.05 写"冰床组的增量无法与几何区分". '
        'S1 只确认几何基线相对人口基线的增益 (v1 事后已见 G = 1.18), 不作独立证据.')


def add_quadratic(pan):
    """几何四变量按训练行 (pan.tr_u, 冰川-窗口行) 的均值与标准差 (ddof=1) 标准化, 取平方与两两乘积, 作为静态变量写入 pan.B.raw"""
    z = {}
    for g in M.GEOM:
        x = pan.B.raw[g]; t = x[pan.tr_u]
        z[g] = (x - t.mean()) / t.std(ddof=1)
    for (a, b), name in zip(PAIRS, QCOLS):
        pan.B.raw[name] = z[a] * z[b]
    M.SPECS['B2Q'] = M.SPECS['B2'] + QCOLS
    M.SPECS['B2Q_BED'] = M.SPECS['B2Q'] + M.BED
    M.SPECS['FULLQ'] = M.SPECS['B2Q'] + M.BED + M.CLIM + M.DHDT


def ladder_q(pan, masks):
    P = {k: pan.fit_cv(M.SPECS[k])['p10'] for k in ('B2', 'B2Q', 'B2_BED', 'B2Q_BED', 'FULL', 'FULLQ')}
    pairs = [('B2Q', 'B2'), ('B2_BED', 'B2'), ('B2Q_BED', 'B2Q'), ('FULL', 'B2'), ('FULLQ', 'B2Q')]
    return {f'{a}_vs_{b}': M.G_pair(pan, P[a], P[b], masks) for a, b in pairs}


def cuoga(B, L, Y):
    """描述: 去掉 Cuoga (2009 年训练事件) 后, G (FULL vs B2) 在交叉验证选 C 与固定为全数据所选 C 两种情况下的值"""
    pan0 = M.Panel(B, Y)
    rb0, rf0 = pan0.fit_cv(M.SPECS['B2']), pan0.fit_cv(M.SPECS['FULL'])
    pan = M.Panel(B, Y, drop_all=L.rgi_id.values == CUOGA)
    rb, rf = pan.fit_cv(M.SPECS['B2']), pan.fit_cv(M.SPECS['FULL'])
    CS0 = M.CS
    try:                                                              # 单值网格 = 固定 C (fit_cv 运行时读取模块变量 CS)
        M.CS = np.array([rb0['C']]); pb = pan.fit_cv(M.SPECS['B2'])['p10']
        M.CS = np.array([rf0['C']]); pf = pan.fit_cv(M.SPECS['FULL'])['p10']
    finally:
        M.CS = CS0
    out = dict(all_data=dict(C_B2=rb0['C'], C_FULL=rf0['C'], G=M.G_pair(pan0, rf0['p10'], rb0['p10'])),
               drop_cuoga_cv=dict(C_B2=rb['C'], C_FULL=rf['C'], G=M.G_pair(pan, rf['p10'], rb['p10'])),
               drop_cuoga_fixed_C=dict(C_B2=rb0['C'], C_FULL=rf0['C'], G=M.G_pair(pan, pf, pb)))
    R.log('Cuoga check:', {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in out.items()})
    return out


def main(Bp, real):
    if real:
        B, L, Y = R.real()
    else:                                                             # 演练: 合成结局; L 只含编号 (供 Cuoga 代码路径)
        U = M.load_units(); B = M.Base(U); L = U[['rgi_id']]
        Y = M.synth_labels(B, 'N1', np.random.default_rng([R.SEED, 97]), R.at_risk_w1())
    name = 'supp_v24' if real else 'supp_v24_dry'
    pan = M.Panel(B, Y); add_quadratic(pan)
    all_ = {'all': np.ones(pan.nte, bool)}
    masks4 = R.masks_of(pan, L) if real else all_
    R.log(f'panel: train rows {pan.ntr} ({int(pan.ytr.sum())} events), test rows {pan.nte} ({int(pan.yte.sum())} events); quadratic terms {len(QCOLS)}')
    out = dict(rule=RULE, quadratic_terms=QCOLS, B=Bp, completed=[])

    def step(key, value):                                             # 每步完成即保存, 后面的步骤失败不丢前面的结果
        out[key] = value; out['completed'].append(key); R.save(name, out)
    step('S1_geometry_B2_vs_B0', R.perm_test(pan, 'B0', 'B2', M.GEOM, Bp, [R.SEED, 50], masks4)[0])
    step('S2_bed_vs_B2Q_row', R.perm_test(pan, 'B2Q', 'B2Q_BED', M.BED, Bp, [R.SEED, 51], all_)[0])
    step('S3_bed_vs_B2_cond', R.perm_test(pan, 'B2', 'B2_BED', M.BED, Bp, [R.SEED, 52], all_, 'cond')[0])
    lq = ladder_q(pan, all_)
    R.log('quadratic ladder (all):', {k: round(v['all'], 3) for k, v in lq.items()})
    step('ladder_quadratic', lq)
    step('cuoga', cuoga(B, L, Y))


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) != 2 or a[0] not in ('dry', 'run'):
        print(__doc__); sys.exit()
    R.log(f'start supp {a[0]} {a[1]} (jobs {R.NJ})')
    main(int(a[1]), a[0] == 'run')
    R.log('done supp', a[0])
