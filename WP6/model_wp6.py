#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP6 模型与检验 (预注册 v1.0; 冻结后才以 'run' 模式运行). 'power' 模式只用合成结局, 不读真实事件标签.
- 设计矩阵: 标准化连续协变量 + 缺失指示 (缺失值用同二级区中位数插补) + 二级区固定效应 (独热).
  M0 = 二级区 + log_pop50
  M1 = M0 + 几何 (log 面积, RGI7 平均坡度, 高差, 最高海拔) + 冰床 (bed_slope_mean, bed_slope_lower, H_max) + 消融 (dhdt_0015, dhdt_accel)
        + 气温 (T_term, warm_trend)
  M2 = M0 + log_hist_kernel
  M3 = M1 + log_hist_kernel
- 拟合: L2 正则逻辑回归 (sklearn, lbfgs). 正则强度 C 在训练集内按二级区分组 5 折交叉验证选 (候选 10^-3..10^2), 准则为对数似然.
  二级区固定效应也受同一 L2 惩罚 (等价于向全区均值收缩; 训练期无事件的二级区因此不会得到 -inf).
- 训练: 结局 y_train (2000 年前无事件的冰川中, 2000-2015 至少一次). 检验: 结局 y_test (2016 年前无事件的冰川中, 2016-2025 至少一次).
  检验集上的预测用训练期拟合的模型, 不再调参. 预测概率换算为 10 年期 (训练期 16 年): p10 = 1 - (1 - p16)^(10/16).
- 主检验 (H-W1): Rhoades et al. 2011 T 检验 (伯努利版): 逐个检验期首次失稳冰川 i, X_i = ln(p1_i / p0_i);
  校正项 (N1 - N0) / N, 其中 N1, N0 为两模型在检验集上的期望事件数, N 为实际事件数; I_N = mean(X_i) - (N1 - N0) / N;
  T = I_N / (s / sqrt(N)), 自由度 N - 1, 单侧. 另报伯努利对数似然差 (全检验集) 与配对符号检验.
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

import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

W = _data_path('WP6')
CONT = {'geom': ['log_area', 'slope_deg', 'relief', 'zmax_m'], 'bed': ['bed_slope100_mean', 'bed_slope100_lower', 'H_max'],
        'ablation': ['dhdt_0015', 'dhdt_accel'], 'climate': ['T_term', 'warm_trend']}
# 冰床坡度用约 100 m 尺度版本 (fetch_iceboost_scale.py); 原生网格版本 bed_slope_mean/_lower 只作敏感性 (功效模拟 power_sim_1.csv 用的是原生版本)
STATE = sum(CONT.values(), [])
CS = 10.0 ** np.arange(-3, 2.5, 0.5)


def load():
    U = pd.read_csv(f'{W}/units.csv', dtype={'o1region': str, 'o2region': str})
    for f in ('climate_pop_dhdt', 'chelsa_tterm', 'iceboost_stats', 'history'):
        U = U.merge(pd.read_csv(f'{W}/cov/{f}.csv'), on='rgi_id', how='left')
    if os.path.exists(f'{W}/cov/iceboost_scale.csv'):
        S = pd.read_csv(f'{W}/cov/iceboost_scale.csv')[['rgi_id', 'bed_slope100_mean', 'bed_slope100_lower', 'n100']]
        U = U.merge(S.drop_duplicates('rgi_id'), on='rgi_id', how='left')
    U['log_area'] = np.log(U.area_km2); U['relief'] = U.zmax_m - U.zmin_m
    return U


def design(U, cols):
    X, names = [], []
    for c in cols:
        v = U[c].astype(float)
        miss = v.isna()
        v = v.fillna(U.groupby('o2region')[c].transform('median')).fillna(v.median())
        X.append(((v - v.mean()) / v.std()).values); names.append(c)
        if miss.any():
            X.append(miss.astype(float).values); names.append(f'{c}_missing')
    D = pd.get_dummies(U.o2region, prefix='o2', dtype=float)
    return np.column_stack(X + [D.values]), names + list(D.columns)


def fit(X, y, groups, seed=0):
    best, bestC = -np.inf, None
    gkf = GroupKFold(5)
    for C in CS:
        ll = 0.0
        for tr, va in gkf.split(X, y, groups):
            if y[tr].sum() == 0:
                continue
            m = LogisticRegression(C=C, max_iter=2000).fit(X[tr], y[tr])
            p = np.clip(m.predict_proba(X[va])[:, 1], 1e-12, 1 - 1e-12)
            ll += np.sum(y[va] * np.log(p) + (1 - y[va]) * np.log(1 - p))
        if ll > best:
            best, bestC = ll, C
    return LogisticRegression(C=bestC, max_iter=4000).fit(X, y), bestC


def t_test(p1, p0, y):
    """Rhoades et al. 2011 T 检验 (单侧 H1: 模型 1 优于模型 0)"""
    ev = y == 1; N = int(ev.sum())
    X = np.log(p1[ev] / p0[ev])
    IN = X.mean() - (p1.sum() - p0.sum()) / N
    s = X.std(ddof=1)
    T = IN / (s / np.sqrt(N))
    ll = lambda p: float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return dict(N=N, I_N=float(IN), T=float(T), p_one_sided=float(1 - stats.t.cdf(T, N - 1)), N1=float(p1.sum()), N0=float(p0.sum()),
                dLL=ll(p1) - ll(p0), n_improved=int((X > 0).sum()))


def run_models(U, ytr, yte):
    tr, te = ytr.notna().values, yte.notna().values
    out, preds = {}, {}
    specs = {'M0': ['log_pop50'], 'M1': ['log_pop50'] + STATE, 'M2': ['log_pop50', 'log_hist_kernel'], 'M3': ['log_pop50'] + STATE + ['log_hist_kernel']}
    for name, cols in specs.items():
        X, names = design(U, cols)
        m, C = fit(X[tr], ytr.values[tr], U.o2region.values[tr])
        p16 = np.clip(m.predict_proba(X[te])[:, 1], 1e-12, 1 - 1e-12)
        preds[name] = np.clip(1 - (1 - p16) ** (10 / 16), 1e-12, 1 - 1e-12)
        out[name] = dict(C=C, coef={n: float(c) for n, c in zip(names, m.coef_[0]) if not n.startswith('o2_')})
    return out, preds, te


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    U = load()
    if mode == 'power':
        # 合成结局: 用 M1 结构生成, 状态效应大小 beta (每 SD 的对数比值比) 取若干值; 区域效应与人口效应按设定; 不读真实事件
        rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
        X, names = design(U, STATE)
        Xp, _ = design(U, ['log_pop50'])
        reg = pd.get_dummies(U.o2region, dtype=float).values @ rng.normal(0, 1.0, U.o2region.nunique())
        own = U.own_hist.values == 1
        res = []
        for beta in (0.0, 0.3, 0.5, 0.8):
            b = np.zeros(X.shape[1]); idx = [names.index(c) for c in ('slope_deg', 'dhdt_accel', 'T_term', 'log_area')]
            b[idx] = beta * np.array([1, -1, 1, 1]) / np.sqrt(len(idx))
            for rep in range(int(sys.argv[3]) if len(sys.argv) > 3 else 20):
                eta = X @ b + 0.5 * Xp[:, 0] + reg
                a = np.log(55 / 132218) - np.log(np.mean(np.exp(eta)))           # 训练期约 55 条首次失稳
                ptr = 1 / (1 + np.exp(-(a + eta)))
                ytr = pd.Series(np.where(own, np.nan, rng.random(len(U)) < ptr).astype(float))
                pte = 1 - (1 - ptr) ** (29 / 55)                                   # 检验期约 29 条
                yte = pd.Series(np.where(own | (ytr.values == 1), np.nan, rng.random(len(U)) < pte).astype(float))
                if np.nansum(yte) < 5 or np.nansum(ytr) < 5:
                    continue
                o, P, te = run_models(U, ytr, yte)
                t = t_test(P['M1'], P['M0'], yte.values[te])
                res.append(dict(beta=beta, rep=rep, N_test=t['N'], N_train=int(np.nansum(ytr)), T=t['T'], p=t['p_one_sided'], I_N=t['I_N']))
                print(json.dumps(res[-1]), flush=True)
        R = pd.DataFrame(res)
        R.to_csv(f'{W}/power_sim_{sys.argv[2] if len(sys.argv) > 2 else 1}.csv', index=False)
        print(R.groupby('beta').agg(n=('p', 'size'), power=('p', lambda p: float((p < 0.05).mean())), mean_IN=('I_N', 'mean')).to_string())
    elif mode == 'run':
        print('正式检验改由 wp6_run.py run 执行 (含全部次要检验与描述性产出).')
    else:
        print(__doc__)
