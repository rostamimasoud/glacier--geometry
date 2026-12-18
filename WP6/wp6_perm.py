#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP6 主检验的置换版本 (取代参数 T 检验作为主推断; 原因: 纯随机零假设下参数 T 检验拒绝率 22/40, 见 null_calib_random.csv).
统计量 G (条件于各二级区的检验期事件数, 类比 CSEP S 检验; 只比较区内的空间分布, 不比较总率):
    G = (1/N) * sum_{检验事件 i} [ ln(p1_i / S1_{r(i)}) - ln(p0_i / S0_{r(i)}) ],  S_r = 区 r 内全部检验单元的预测概率之和
    p1 = M1 (M0 + 冰川状态) 的 10 年期概率, p0 = M0 (二级区 + 人口).
零分布: 冰川状态协变量 (整行, 含缺失指示) 在二级区内随机置换 (训练与检验单元一起), 每次按与真实分析相同的流程重拟合 M1
(含按二级区分组的 5 折交叉验证选 C), 计算 G. p = (1 + #{G_perm >= G_obs}) / (1 + B).
模式: calib K B   — 纯随机结局 K 组, 每组 B 次置换 (检查流程与校准)
      power beta R B — 合成结局 (与 model_wp6 power 相同的生成模型), 效应 beta, R 组, 每组 B 次置换
      run B         — 真实结局 (预注册冻结后)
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

import os, sys, json, time
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, _code_path('WP6'))
import model_wp6 as MW

W = MW.W
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
NJ = int(os.environ.get('WP6_JOBS', '8'))


def blocks(U):
    X0, n0 = MW.design(U, ['log_pop50'])                         # 人口 + 二级区哑变量
    Xs, ns = MW.design(U, MW.STATE)
    keep = [k for k, n in enumerate(ns) if not n.startswith('o2_')]
    return X0, Xs[:, keep], [ns[k] for k in keep]


def p10_from(m, X):
    p16 = np.clip(m.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    return np.clip(1 - (1 - p16) ** (10 / 16), 1e-12, 1 - 1e-12)


def G_stat(p1, p0, y, reg):
    ev = y == 1
    if ev.sum() == 0:
        return np.nan
    df = pd.DataFrame({'r': reg, 'p1': p1, 'p0': p0})
    S = df.groupby('r')[['p1', 'p0']].transform('sum').values
    return float(np.mean(np.log(p1[ev] / S[ev, 0]) - np.log(p0[ev] / S[ev, 1])))


def perm_index(reg, rng):
    idx = np.arange(reg.size)
    for r in np.unique(reg):
        s = np.where(reg == r)[0]
        idx[s] = s[rng.permutation(s.size)]
    return idx


def one_M1(Xs, X0, ytr, tr, te, groups, perm=None):
    Xm = np.hstack([Xs if perm is None else Xs[perm], X0])
    m, C = MW.fit(Xm[tr], ytr[tr], groups[tr])
    return p10_from(m, Xm[te]), C


def test(U, ytr, yte, B, seed, n_jobs=NJ):
    """返回 G_obs, 置换零分布, p 值, 以及 M1/M0 的 C. ytr, yte: numpy (NaN = 不在集合内)"""
    tr, te = ~np.isnan(ytr), ~np.isnan(yte)
    X0, Xs, _ = blocks(U)
    reg, groups = U.o2region.values, U.o2region.values
    m0, C0 = MW.fit(X0[tr], ytr[tr], groups[tr]); p0 = p10_from(m0, X0[te])
    p1, C1 = one_M1(Xs, X0, ytr, tr, te, groups)
    y = yte[te]; rte = reg[te]
    G = G_stat(p1, p0, y, rte)
    rng = np.random.default_rng(seed)
    perms = [perm_index(reg, rng) for _ in range(B)]
    out = Parallel(n_jobs=n_jobs)(delayed(one_M1)(Xs, X0, ytr, tr, te, groups, pm) for pm in perms)
    Gp = np.array([G_stat(pp, p0, y, rte) for pp, _ in out])
    p = (1 + np.sum(Gp >= G)) / (1 + B)
    return dict(G=G, p=float(p), Gperm_mean=float(np.mean(Gp)), Gperm_sd=float(np.std(Gp)), C1=C1, C0=C0, N=int(np.nansum(y)),
                Cperm_median=float(np.median([c for _, c in out])))


def G_codes(p1, p0, y, rc, nreg):
    """与 G_stat 相同的统计量, 用整数区号与 bincount 计算 (供并行进程内使用)"""
    ev = y == 1
    if not ev.any():
        return np.nan
    S1 = np.bincount(rc, weights=p1, minlength=nreg); S0 = np.bincount(rc, weights=p0, minlength=nreg)
    return float(np.mean(np.log(p1[ev] / S1[rc[ev]]) - np.log(p0[ev] / S0[rc[ev]])))


def _refit_G(Xk, Xb, ytr, tr, te, groups, perm, pb_te, y_te, rc_te, nreg, M):
    Xm = np.hstack([Xk if perm is None else Xk[perm], Xb])
    m, C = MW.fit(Xm[tr], ytr[tr], groups[tr])
    pf = p10_from(m, Xm[te])
    return [G_codes(pf[mk], pb_te[mk], y_te[mk], rc_te[mk], nreg) for mk in M], C


def perm_test(U, ytr, yte, base_cols, block_cols, B, seed, masks, n_jobs=NJ):
    """通用区内置换检验 (预注册 v1.0 §5.1, §5.3): 基准模型 = base_cols + 二级区; 完整模型 = 基准 + block_cols.
    零分布: block_cols 的整行 (含缺失指示) 在二级区内置换 (训练与检验单元一起), 按同一流程重拟合完整模型.
    masks: {名称: 检验单元上的布尔数组} — 同一组重拟合在不同评估子集上各算一次 G (S4/S5 只改评估集, 训练不变).
    block_cols = STATE, base_cols = ['log_pop50'], 同一 seed 时与 test() 逐位相同 (冻结前已核对)."""
    tr, te = ~np.isnan(ytr), ~np.isnan(yte)
    groups = U.o2region.values
    Xb, nb = MW.design(U, base_cols)
    Xk, nk = MW.design(U, block_cols)
    keep = [k for k, n in enumerate(nk) if not n.startswith('o2_')]
    Xk, nk = Xk[:, keep], [nk[k] for k in keep]
    mb, Cb = MW.fit(Xb[tr], ytr[tr], groups[tr]); pb = p10_from(mb, Xb)
    Xf = np.hstack([Xk, Xb]); mf, Cf = MW.fit(Xf[tr], ytr[tr], groups[tr]); pf = p10_from(mf, Xf)
    codes, uniq = pd.factorize(groups[te]); nreg = len(uniq)
    y = yte[te]; keys = list(masks); M = [np.asarray(masks[k], bool) for k in keys]
    G = [G_codes(pf[te][m], pb[te][m], y[m], codes[m], nreg) for m in M]
    rng = np.random.default_rng(seed)
    perms = [perm_index(groups, rng) for _ in range(B)]
    out = Parallel(n_jobs=n_jobs)(delayed(_refit_G)(Xk, Xb, ytr, tr, te, groups, pm, pb[te], y, codes, nreg, M) for pm in perms)
    Gp = np.array([g for g, _ in out])
    tests = {k: dict(G=G[j], p=float((1 + np.sum(Gp[:, j] >= G[j])) / (1 + B)), Gperm_mean=float(np.mean(Gp[:, j])),
                     Gperm_sd=float(np.std(Gp[:, j])), Gperm_q95=float(np.quantile(Gp[:, j], 0.95)), N=int(y[M[j]].sum()), n_units=int(M[j].sum()))
             for j, k in enumerate(keys)}
    return dict(tests=tests, B=B, seed=seed, C_full=Cf, C_base=Cb, Cperm_median=float(np.median([c for _, c in out])),
                coef_full={n: float(c) for n, c in zip(nk + nb, mf.coef_[0]) if not n.startswith('o2_')},
                coef_base={n: float(c) for n, c in zip(nb, mb.coef_[0]) if not n.startswith('o2_')},
                p_full=pf, p_base=pb, Gperm=Gp)


def load_sim():
    U = MW.load()
    for a, b in (('bed_slope100_mean', 'bed_slope_mean'), ('bed_slope100_lower', 'bed_slope_lower')):
        if a not in U:
            U[a] = U[b]
        elif U[a].isna().mean() > 0.01:                            # 100 m 补算未完成时, 模拟用原生网格值填补 (只用于合成结局)
            U[a] = U[a].fillna(U[b])
    return U


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'calib':
        K, B = int(sys.argv[2]), int(sys.argv[3])
        U = load_sim(); own = U.own_hist.values == 1; res = []
        for k in range(K):
            rng = np.random.default_rng(2000 + k)
            ytr = np.where(own, np.nan, (rng.random(len(U)) < 55 / 132218).astype(float))
            yte = np.where(own | (ytr == 1), np.nan, (rng.random(len(U)) < 29 / 132218).astype(float))
            r = test(U, ytr, yte, B, seed=3000 + k); r['k'] = k; res.append(r); log(json.dumps(r))
        pd.DataFrame(res).to_csv(f'{W}/perm_calib.csv', index=False)
        R = pd.DataFrame(res); log(f'CALIB DONE: rejection rate {float((R.p <= 0.05).mean()):.2f} ({int((R.p <= 0.05).sum())}/{len(R)})')
    elif mode == 'power':
        beta, R_, B = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        U = load_sim(); own = U.own_hist.values == 1
        X, names = MW.design(U, MW.STATE); Xp, _ = MW.design(U, ['log_pop50'])
        res = []
        for rep in range(R_):
            rng = np.random.default_rng(int(1e4 * beta) + rep)
            reg = pd.get_dummies(U.o2region, dtype=float).values @ rng.normal(0, 1.0, U.o2region.nunique())
            b = np.zeros(X.shape[1]); idx = [names.index(c) for c in ('slope_deg', 'dhdt_accel', 'T_term', 'log_area')]
            b[idx] = beta * np.array([1, -1, 1, 1]) / np.sqrt(len(idx))
            eta = X @ b + 0.5 * Xp[:, 0] + reg
            a = np.log(55 / 132218) - np.log(np.mean(np.exp(eta)))
            ptr = 1 / (1 + np.exp(-(a + eta)))
            ytr = np.where(own, np.nan, (rng.random(len(U)) < ptr).astype(float))
            pte = 1 - (1 - ptr) ** (29 / 55)
            yte = np.where(own | (ytr == 1), np.nan, (rng.random(len(U)) < pte).astype(float))
            r = test(U, ytr, yte, B, seed=5000 + rep); r.update(beta=beta, rep=rep); res.append(r); log(json.dumps(r))
        pd.DataFrame(res).to_csv(f'{W}/perm_power_beta{beta}.csv', index=False)
        R = pd.DataFrame(res); log(f'POWER beta={beta}: {float((R.p <= 0.05).mean()):.2f} ({int((R.p <= 0.05).sum())}/{len(R)})')
    elif mode == 'run':
        print('真实检验在冻结后由 wp6_run.py 调用 test(); 本脚本此模式不读事件标签.')
