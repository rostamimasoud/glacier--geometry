#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP7 v2.0 模型核心 (预注册 v2.0 第 4-6 节). 本模块只提供数据面板、预处理、拟合、置换与检验统计量; 不读任何结果文件.
用法: python -u model_v2.py selftest    (只用合成结局: 与 sklearn 核对解, 核对 G 与 v1 实现一致, 核对置换, 计时)
设计:
- 离散时间风险 (冰川-窗口行): 训练窗 W1 2000-04, W2 2005-09, W3 2010-15; 检验窗 TE 2016-25. 风险集与结局见 catalog_correction_v2.py.
- 协变量: 静态 = 人口 (log 50 km 人口), 几何 (log 面积, 高差, 平均坡度, 最高海拔), 冰床 (100 m 冰床平均坡度, 冰舌冰床坡度, 最大冰厚), 末端气温;
  逐窗 = dh/dt 水平 (窗口前最近的 5 年期), dh/dt 变化 (最近两个 5 年期之差), 前 20 年夏季增温, 其他冰川历史 (cov_v2.py).
  设计性缺失: W1 无 dh/dt 水平, W1/W2 无 dh/dt 变化 -> 标准化值记 0, 不加指示 (由不受惩罚的窗口哑变量吸收).
- 预处理只用拟合所用的训练行 (交叉验证时只用该折的训练行; 检验行从不参与):
  真缺失 -> 同二级区中位数 (拟合行; 该区无拟合行时用全局中位数) 并加缺失指示; 然后按拟合行的均值与标准差 (ddof=1) 标准化.
- 拟合: L2 正则逻辑回归, 目标 sum_i s_i * logloss_i + (1 / 2C) * ||w||^2 (与 sklearn LogisticRegression 相同),
  截距与窗口哑变量 (W2, W3; 检验行记作 W3) 不受惩罚, 二级区效应与协变量受惩罚; 牛顿法 + 回溯线搜索, 收敛到 牛顿减量^2 / 2 < 1e-9.
  C 按二级区分组 5 折交叉验证选 (候选 10^-3..10^2, 步长 0.5, 准则为验证折伯努利对数似然之和, 并列取最小 C); 每个 C 从上一个 C 的解热启动.
- 检验期概率: 用 W3 的窗口水平, 按 10/6 年换算为 10 年期: p10 = 1 - (1 - p)^(10/6). G 统计量对此换算不敏感 (区内归一化).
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
import sys, time
import numpy as np, pandas as pd
import scipy.sparse as sp
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.model_selection import GroupKFold

W6 = _data_path('WP6'); W7 = _data_path('WP7')
sys.path.insert(0, _code_path('WP6'))
import wp6_perm as WP                                              # v1 的 G_codes 与 perm_index (冻结版, 只调用不修改)

WIN = ['W1', 'W2', 'W3', 'TE']
CS = 10.0 ** np.arange(-3, 2.5, 0.5)
TOL = 1e-9
BLOCK_KM = 50.0
GEOM = ['log_area', 'relief', 'slope_deg', 'zmax_m']
BED = ['bed_slope100_mean', 'bed_slope100_lower', 'H_max']
CLIM = ['T_term', 'warm20']
DHDT = ['dhdt_lvl', 'dhdt_chg']
HIST = ['log_hist']
SPECS = {'B0': ['log_pop50'], 'B1': ['log_pop50', 'log_area'], 'B2': ['log_pop50'] + GEOM, 'B3': ['log_pop50'] + GEOM + HIST,
         'FULL': ['log_pop50'] + GEOM + BED + CLIM + DHDT, 'FULLH': ['log_pop50'] + GEOM + HIST + BED + CLIM + DHDT,
         'B2_BED': ['log_pop50'] + GEOM + BED, 'B2_CLIM': ['log_pop50'] + GEOM + CLIM, 'B2_DHDT': ['log_pop50'] + GEOM + DHDT,
         'FULL_noIB': ['log_pop50'] + GEOM + CLIM + DHDT}
STATIC = ['log_pop50'] + GEOM + BED + ['T_term']
TV = ['warm20', 'dhdt_lvl', 'dhdt_chg', 'log_hist']
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


class Fold:
    """一组训练行的二级区编号; 区内求和用稀疏指示矩阵 (R x n)"""
    def __init__(self, rc, R):
        self.rc, self.R = rc, R
        self.D = sp.csr_matrix((np.ones(rc.size), (rc, np.arange(rc.size))), shape=(R, rc.size))

    def rsum(self, A):
        return self.D @ A


def newton(Z, fold, y, s, pz, lam_r, th0=None, tol=TOL, maxit=200):
    """theta = [截距, Z 列系数 (k), 二级区效应 (R)]; pz: Z 各列的惩罚系数, lam_r: 二级区效应的惩罚系数 (截距不受惩罚).
    目标 sum s*logloss + 0.5 * sum(pen * theta^2). 返回 (theta, 迭代次数)"""
    n, k = Z.shape; R = fold.R
    pv = np.r_[0.0, pz, np.full(R, lam_r)]
    if th0 is None:
        th = np.zeros(1 + k + R); yb = np.sum(s * y) / np.sum(s); th[0] = np.log(yb / (1 - yb))
    else:
        th = th0.copy()
    eta_of = lambda t: t[0] + Z @ t[1:1 + k] + t[1 + k:][fold.rc]
    obj = lambda t, e: float(np.sum(s * (np.logaddexp(0.0, e) - y * e)) + 0.5 * np.sum(pv * t * t))
    eta = eta_of(th); f = obj(th, eta)
    for it in range(maxit):
        p = expit(eta); r = s * (p - y); h = s * p * (1.0 - p)
        g = np.empty_like(th)
        g[0] = r.sum(); g[1:1 + k] = Z.T @ r; g[1 + k:] = fold.rsum(r)
        g += pv * th
        hZ = Z * h[:, None]; hr = fold.rsum(h); Hza = fold.rsum(hZ)
        H = np.zeros((1 + k + R, 1 + k + R))
        H[0, 0] = h.sum(); H[0, 1:1 + k] = H[1:1 + k, 0] = hZ.sum(axis=0)
        H[0, 1 + k:] = H[1 + k:, 0] = hr
        H[1:1 + k, 1:1 + k] = Z.T @ hZ
        H[1 + k:, 1:1 + k] = Hza; H[1:1 + k, 1 + k:] = Hza.T
        H[np.arange(1 + k, 1 + k + R), np.arange(1 + k, 1 + k + R)] = hr
        H[np.diag_indices_from(H)] += pv
        d = -np.linalg.solve(H, g)
        gd = float(g @ d)
        if -gd / 2 < tol:
            return th, it
        t = 1.0
        while True:
            tn = th + t * d; en = eta_of(tn); fn = obj(tn, en)
            if fn <= f + 1e-4 * t * gd or t < 1e-12:
                break
            t *= 0.5
        th, eta, f = tn, en, fn
    raise RuntimeError(f'newton did not converge in {maxit} iterations (decrement {-gd / 2:.3e})')


def G_w(p1, p0, y, rc, nreg, wt=None):
    """v1 的 G (wp6_perm.G_codes); wt = 检验事件的重复次数 (bootstrap), S_r 仍用全部检验单元 (不加权)"""
    if wt is None:
        return WP.G_codes(p1, p0, y, rc, nreg)
    ev = (y == 1) & (wt > 0)
    if not ev.any():
        return np.nan
    S1 = np.bincount(rc, weights=p1, minlength=nreg); S0 = np.bincount(rc, weights=p0, minlength=nreg)
    d = np.log(p1[ev] / S1[rc[ev]]) - np.log(p0[ev] / S0[rc[ev]])
    return float(np.sum(wt[ev] * d) / np.sum(wt[ev]))


def load_units():
    """全部研究单元 (132 364 条) 与协变量; 不含结局"""
    U = pd.read_csv(f'{W6}/units.csv', dtype={'o1region': str, 'o2region': str})
    for f, cols in (('climate_pop_dhdt', ['log_pop50']), ('chelsa_tterm', ['T_term']), ('iceboost_stats', ['H_max']),
                    ('iceboost_scale', ['bed_slope100_mean', 'bed_slope100_lower'])):
        U = U.merge(pd.read_csv(f'{W6}/cov/{f}.csv', usecols=['rgi_id'] + cols).drop_duplicates('rgi_id'), on='rgi_id', how='left')
    C = pd.read_csv(f'{W7}/cov/cov_windows_v2.csv')
    assert (C.rgi_id.values == U.rgi_id.values).all()
    U = pd.concat([U, C.drop(columns='rgi_id')], axis=1)
    U['log_area'] = np.log(U.area_km2); U['relief'] = U.zmax_m - U.zmin_m
    return U


class Base:
    """与结局无关的部分: 单元按 (二级区, rgi_id) 排序; 原始协变量 (静态 n, 逐窗 4 x n), 设计性缺失, 二级区编号"""

    def __init__(self, U):
        o = np.lexsort((U.rgi_id.values, U.o2region.values))
        self.order = o                                               # 排序后第 j 个单元 = units.csv 第 order[j] 行
        self.U = U.iloc[o].reset_index(drop=True)
        self.n = len(self.U)
        self.regions, self.rc_u = np.unique(self.U.o2region.values, return_inverse=True)
        self.R = len(self.regions)
        self.raw, self.defined = {}, {}
        for v in STATIC:
            self.raw[v] = self.U[v].values.astype(float)
        for v in ('warm20', 'log_hist'):
            self.raw[v] = np.vstack([self.U[f'{v}_{w}'].values for w in WIN]).astype(float); self.defined[v] = np.ones(4, bool)
        P1, P2, P3 = (self.U[f'dhdt_P{k}'].values.astype(float) for k in (1, 2, 3))
        nan = np.full(self.n, np.nan)
        self.raw['dhdt_lvl'] = np.vstack([nan, P1, P2, P3]); self.defined['dhdt_lvl'] = np.array([False, True, True, True])
        self.raw['dhdt_chg'] = np.vstack([nan, nan, P2 - P1, P3 - P2]); self.defined['dhdt_chg'] = np.array([False, False, True, True])
        self._cells, self._resid = None, {}

    def sort(self, a):
        """units.csv 顺序 -> 本类排序"""
        return np.asarray(a)[self.order]

    def perm_rows(self, rng):
        """v1 的区内逐行置换 (wp6_perm.perm_index): 单元 j 取单元 perm[j] 的区块协变量"""
        return WP.perm_index(self.rc_u, rng)

    def perm_blocks(self, rng):
        """区内 50 km 分块整块置换: 各区单元按 (50 km 格子, 格内 Morton 序) 排成序列; 格子顺序随机打乱后逐位对应.
        格子大小不等时, 一个格子的单元取自打乱序列中连续的一段 (跨 1-3 个供体格子), 50 km 以内的空间结构基本保留."""
        if self._cells is None:
            self._cells = []
            lon, lat = self.U.cenlon.values, self.U.cenlat.values
            for r in range(self.R):
                u = np.flatnonzero(self.rc_u == r)
                lo0 = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(lon[u]))))); la0 = np.median(lat[u])
                x = 6371 * np.radians((lon[u] - lo0 + 180) % 360 - 180) * np.cos(np.radians(la0)); y = 6371 * np.radians(lat[u] - la0)
                x, y = x - x.min(), y - y.min()
                cell = np.floor(x / BLOCK_KM).astype(np.int64) * 100000 + np.floor(y / BLOCK_KM).astype(np.int64)
                xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
                mort = np.zeros(u.size, np.int64)
                for b in range(13):
                    mort |= (((xi >> b) & 1) << (2 * b)) | (((yi >> b) & 1) << (2 * b + 1))
                o = np.lexsort((u, mort, cell)); u, cell = u[o], cell[o]
                cuts = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1], True])
                self._cells.append([u[cuts[k]:cuts[k + 1]] for k in range(cuts.size - 1)])
        idx = np.arange(self.n)
        for cells in self._cells:
            idx[np.concatenate(cells)] = np.concatenate([cells[k] for k in rng.permutation(len(cells))])
        return idx

    def resid_model(self, block, base):
        """条件置换的 X|Z 模型 (单元层面, 全部单元, 不涉及结局): 每个区块变量 (逐窗口) 对基准变量的一次项与平方项及二级区哑变量做 OLS.
        返回 {v: (拟合值, 残差)}; 原值缺失处残差为 NaN (缺失随残差一起置换)."""
        key = (tuple(block), tuple(base))
        if key in self._resid:
            return self._resid[key]
        assert all(b in STATIC and not np.isnan(self.raw[b]).any() for b in base), 'X|Z 模型只接受无缺失的静态基准变量'
        Zs = []
        for b in base:
            x = self.raw[b]; x = (x - x.mean()) / x.std(); Zs += [x, x * x]
        D = np.zeros((self.n, self.R)); D[np.arange(self.n), self.rc_u] = 1.0
        X = np.column_stack(Zs + [D])

        def ols(a):
            ok = ~np.isnan(a)
            beta = np.linalg.lstsq(X[ok], a[ok], rcond=None)[0]
            F = X @ beta
            return F, np.where(ok, a - F, np.nan)
        out = {}
        for v in block:
            if v in STATIC:
                out[v] = ols(self.raw[v])
            else:
                F = np.full((4, self.n), np.nan); E = np.full((4, self.n), np.nan)
                for k in range(4):
                    if self.defined[v][k]:
                        F[k], E[k] = ols(self.raw[v][k])
                out[v] = (F, E)
        self._resid[key] = out
        return out

    def permuted_raw(self, block, perm, resid=None):
        """resid 为 None: 原值整行置换 (v1 方式); 否则条件置换: 拟合值不动, 残差 (含缺失) 整行置换"""
        if resid is None:
            return {v: self.raw[v][..., perm] for v in block}
        return {v: resid[v][0] + resid[v][1][..., perm] for v in block}


class Panel:
    """冰川-窗口面板 (依赖结局). Y: {窗口: units.csv 顺序的 0/1/NaN (NaN = 不在风险集)}.
    drop_all: 单元从全部集合移出 (敏感性); drop_train: 单元只从训练窗移出 (敏感性; 检验集不变)."""

    def __init__(self, B, Y, drop_all=None, drop_train=None):
        self.B, self.R = B, B.R
        Ys = {w: B.sort(np.asarray(Y[w], float)).copy() for w in WIN}
        for msk, ws in ((drop_all, WIN), (drop_train, WIN[:3])):
            if msk is not None:
                m = B.sort(np.asarray(msk, bool))
                for w in ws:
                    Ys[w][m] = np.nan
        self.Y = Ys
        tw = np.concatenate([np.full(int((~np.isnan(Ys[w])).sum()), k) for k, w in enumerate(WIN[:3])])
        tu = np.concatenate([np.flatnonzero(~np.isnan(Ys[w])) for w in WIN[:3]])
        s = np.lexsort((tu, tw, B.rc_u[tu]))
        self.tr_u, self.tr_w = tu[s], tw[s]
        Ytr = np.vstack([Ys[w] for w in WIN[:3]])
        self.ytr = Ytr[self.tr_w, self.tr_u]
        self.rc_tr = B.rc_u[self.tr_u]
        self.te_u = np.flatnonzero(~np.isnan(Ys['TE'])); self.yte = Ys['TE'][self.te_u]; self.rc_te = B.rc_u[self.te_u]
        self.ntr, self.nte = self.tr_u.size, self.te_u.size
        self.folds = []
        for a, _ in GroupKFold(5).split(self.tr_u, self.ytr, self.rc_tr):
            fit = np.zeros(self.ntr, bool); fit[a] = True
            self.folds.append((fit, ~fit))
        self._x, self._fold = {}, {}

    def gather(self, v, A=None):
        """原始值 -> (训练行, 检验行, 训练行是否有定义)"""
        if A is None and v in self._x:
            return self._x[v]
        A = self.B.raw[v] if A is None else A
        if A.ndim == 1:
            out = (A[self.tr_u], A[self.te_u], np.ones(self.ntr, bool))
        else:
            out = (A[self.tr_w, self.tr_u], A[3, self.te_u], self.B.defined[v][self.tr_w])
        if A is self.B.raw[v]:
            self._x[v] = out
        return out

    def fold_obj(self, use):
        key = use.tobytes() if use.sum() < self.ntr else 'all'
        if key not in self._fold:
            if len(self._fold) > 12:
                self._fold.clear()
            self._fold[key] = Fold(self.rc_tr[use], self.R)
        return self._fold[key]

    def design(self, cols, fit, raw=None, need_te=True):
        """fit: 训练行布尔掩码 (预处理参数只来自这些行). raw: 置换后的原始值 (只含被置换的变量). 返回 Ztr, Zte, names, pen"""
        raw = raw or {}
        Ztr, Zte, names, pen = [], [], [], []
        for v in cols:
            xtr, xte, dtr = self.gather(v, raw.get(v))
            mtr = dtr & np.isnan(xtr); mte = np.isnan(xte)
            has_m = bool(mtr[fit].any())
            if mtr.any() or mte.any():
                ok = fit & dtr & ~mtr
                med = pd.Series(xtr[ok]).groupby(self.rc_tr[ok]).median().reindex(range(self.R)).values
                med = np.where(np.isnan(med), np.median(xtr[ok]), med)
                xtr = np.where(mtr, med[self.rc_tr], xtr)
                if need_te:
                    xte = np.where(mte, med[self.rc_te], xte)
            s = fit & dtr
            mu, sd = xtr[s].mean(), xtr[s].std(ddof=1)
            Ztr.append(np.where(dtr, (xtr - mu) / sd, 0.0)); names.append(v); pen.append(True)
            if need_te:
                Zte.append((xte - mu) / sd)
            if has_m:
                Ztr.append(mtr.astype(float)); names.append(f'{v}_missing'); pen.append(True)
                if need_te:
                    Zte.append(mte.astype(float))
        Ztr += [(self.tr_w == 1).astype(float), (self.tr_w == 2).astype(float)]; names += ['win_W2', 'win_W3']; pen += [False, False]
        if need_te:
            Zte += [np.zeros(self.nte), np.ones(self.nte)]
        return np.column_stack(Ztr), (np.column_stack(Zte) if need_te else None), names, np.array(pen)

    def win_events(self, rows, s):
        """各训练窗在 rows 中的 (加权) 事件数"""
        return np.array([float(np.sum(self.ytr[rows & (self.tr_w == w)] * s[rows & (self.tr_w == w)])) for w in range(3)])

    def fit_cv(self, cols, raw=None, s=None, use=None, return_theta=False):
        """s: 训练行权重 (bootstrap 重复次数; 默认 1); use: 训练行筛选 (默认全部). 返回检验行 10 年期概率 p10 与所选 C.
        v2.3: 某训练窗在拟合集中无事件时, 其不受惩罚的窗口效应 MLE = -inf (牛顿矩阵奇异).
          交叉验证: 跳过这样的折 (推广 v1 '拟合集无事件的折跳过' 的规则).
          最终拟合: 取极限解 = 预处理不变 (仍用全部拟合行), 似然只用可估窗口的行, 去掉随之全零或与截距共线的窗口哑变量;
          W3 (检验行所用水平) 不可估时报错. 每折拟合集的每个训练窗都有事件时, 与 v2.0 冻结版逐位相同."""
        s = np.ones(self.ntr) if s is None else np.asarray(s, float)
        use = (s > 0) if use is None else (np.asarray(use, bool) & (s > 0))
        ok = self.win_events(use, s) > 0                              # 拟合集中有事件的训练窗
        if not ok[2]:
            raise ValueError('W3 has no events in the fit set: the test-window level is not estimable')
        lik = use & ok[self.tr_w]                                     # 似然所用的行 (极限解: 无事件窗口的行不进入似然)
        drop = ([] if ok[0] and ok[1] else ['win_W2']) + ([] if ok[0] or ok[1] else ['win_W3'])

        def dsg(rows_pre, need_te):
            Ztr, Zte, names, pen = self.design(cols, rows_pre, raw, need_te=need_te)
            if drop:
                keep = np.array([n not in drop for n in names])
                Ztr, pen, names = Ztr[:, keep], pen[keep], [n for n in names if n not in drop]
                Zte = Zte[:, keep] if need_te else None
            return Ztr, Zte, names, pen
        lls = np.zeros(len(CS)); used = 0
        for fit, val in self.folds:
            f, v = fit & lik, val & lik
            if not (self.win_events(f, s)[ok] > 0).all() or not v.any():
                continue
            used += 1
            Ztr, _, names, pen = dsg(fit & use, False)                # 预处理参数仍来自该折的全部拟合行
            k = Ztr.shape[1]
            Zf, yf, sf, fo = Ztr[f], self.ytr[f], s[f], self.fold_obj(f)
            Zv, yv, sv, rv = Ztr[v], self.ytr[v], s[v], self.rc_tr[v]
            del Ztr
            th = None
            for j, C in enumerate(CS):
                th, _ = newton(Zf, fo, yf, sf, pen / C, 1.0 / C, th)
                ev = th[0] + Zv @ th[1:1 + k] + th[1 + k:][rv]
                lls[j] += float(np.sum(sv * (yv * ev - np.logaddexp(0.0, ev))))
        if used == 0:
            raise ValueError('no cross-validation fold has events in every estimable training window')
        j = int(np.argmax(lls)); C = float(CS[j])
        Ztr, Zte, names, pen = dsg(use, True)
        k = Ztr.shape[1]
        th, _ = newton(Ztr[lik], self.fold_obj(lik), self.ytr[lik], s[lik], pen / C, 1.0 / C)
        p = expit(th[0] + Zte @ th[1:1 + k] + th[1 + k:][self.rc_te])
        out = dict(C=C, p10=np.clip(1.0 - (1.0 - p) ** (10.0 / 6.0), 1e-15, 1 - 1e-12), folds_used=used, windows_estimable=ok.tolist())
        if return_theta:
            out.update(theta=th, names=names, lls=lls, coef={n: float(c) for n, c in zip(names, th[1:1 + k])})
        return out


def G_pair(pan, p1, p0, masks=None, wt=None):
    """检验行上的 G (完整 p1 对 基准 p0); masks: {名称: 检验行布尔掩码}; wt: 检验事件重复次数 (bootstrap)"""
    if masks is None:
        return G_w(p1, p0, pan.yte, pan.rc_te, pan.R, wt)
    return {k: G_w(p1[m], p0[m], pan.yte[m], pan.rc_te[m], pan.R, None if wt is None else wt[m]) for k, m in masks.items()}


def contrib(pan, p1, p0, m=None):
    """逐事件贡献 d_i = ln(p1_i / S1_r) - ln(p0_i / S0_r) (G = d 的均值); 返回 (事件在检验行中的位置, d)"""
    m = np.ones(pan.nte, bool) if m is None else m
    rc = pan.rc_te
    S1 = np.bincount(rc[m], weights=p1[m], minlength=pan.R); S0 = np.bincount(rc[m], weights=p0[m], minlength=pan.R)
    ev = np.flatnonzero(m & (pan.yte == 1))
    return ev, np.log(p1[ev] / S1[rc[ev]]) - np.log(p0[ev] / S0[rc[ev]])


def pct_within(pan, p, ev):
    """检验事件在本二级区全部检验单元中的百分位 (严格小于的比例, 与 v1 S7 相同)"""
    return np.array([float((p[pan.rc_te == pan.rc_te[i]] < p[i]).mean()) for i in ev])


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj


def synth_labels(B, scenario, rng, at_risk_w1, targets=(19, 7, 14, 28)):
    """只用于流程演练与零分布诊断的合成结局 (不读任何真实结局; at_risk_w1 = 2000 年前无事件的单元, units.csv 顺序).
    N1: logit = a_w + 区效应 + 1.0 z(log 面积) + 0.5 z(log 人口)                 (只依赖基准变量; 修订计划第 4 节)
    N2: N1 + 0.4 z(log 面积)^2 + 0.3 z(高差) z(坡度)                            (基准为线性的几何非线性: 对基准误设的稳健性)
    N3: N1 + 1.5 f(位置), f = 与协变量无关的平稳高斯随机场 (相关长度约 50 km)      (空间聚集: 空间依赖下的校准)
    区效应 ~ N(0, 1); 每窗截距使期望事件数 = targets; 依次在风险集内抽样 (阳性冰川移出后续窗口). 返回 {窗口: units.csv 顺序}"""
    z = lambda v: (B.raw[v] - B.raw[v].mean()) / B.raw[v].std()
    eta = rng.normal(0, 1.0, B.R)[B.rc_u] + 1.0 * z('log_area') + 0.5 * z('log_pop50')
    if scenario == 'N2':
        eta = eta + 0.4 * z('log_area') ** 2 + 0.3 * z('relief') * z('slope_deg')
    if scenario == 'N3':
        lon, lat = np.radians(B.U.cenlon.values), np.radians(B.U.cenlat.values)
        P = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        M = 500; Wf = rng.normal(0, 6371.0 / 50.0, (3, M)); bph = rng.uniform(0, 2 * np.pi, M)
        f = np.sqrt(2.0 / M) * np.cos(P @ Wf + bph).sum(axis=1)
        eta = eta + 1.5 * (f - f.mean()) / f.std()
    risk = B.sort(np.asarray(at_risk_w1, bool)).copy()
    out = {}
    for w, tgt in zip(WIN, targets):
        e = eta[risk]
        # v2.3: 截距使期望事件数 sum expit(a + e) 恰为 tgt (v2.0 用 sum exp, 在 N2 的高概率尾部饱和, 实际事件数只有目标的 1/3-1/2)
        a = brentq(lambda a_: float(np.sum(expit(a_ + e))) - tgt, -80.0, 40.0, xtol=1e-12)
        y = np.full(B.n, np.nan); y[risk] = (rng.random(int(risk.sum())) < expit(a + e)).astype(float)
        out[w] = y; risk = risk & ~(y == 1)
    inv = np.empty(B.n, int); inv[B.order] = np.arange(B.n)
    return {w: out[w][inv] for w in WIN}


def eval_masks(pan, year_te, type_te, ids, seen):
    """检验行上的评估子集 (只改评估集, 训练与模型不变). year_te, type_te, ids: units.csv 顺序; seen: v1 已看过的冰川编号.
    all; unseen = 去掉 v1 已看过冰川的事件; y2020 = 只评估 2020-2025 年首次失稳; avalanche = 去掉检验期首次事件为低坡度脱离的冰川"""
    B = pan.B; ev = pan.yte == 1
    yr = B.sort(np.asarray(year_te, float))[pan.te_u]; ty = B.sort(np.asarray(type_te, object))[pan.te_u]
    gid = B.sort(np.asarray(ids, object))[pan.te_u]
    return {'all': np.ones(pan.nte, bool), 'unseen': ~(ev & np.isin(gid, list(seen))), 'y2020': ~(ev & (yr < 2020)),
            'avalanche': ~(ev & (ty == 'glacier detachment'))}


def selftest():
    import warnings
    from sklearn.linear_model import LogisticRegression
    warnings.filterwarnings('ignore')
    U = load_units(); B = Base(U)
    L = pd.read_csv(f'{W7}/catalog_v2/labels_v2.csv', usecols=['rgi_id', 'y_W1'])       # 只用 W1 风险集结构, 不用结局取值
    assert (L.rgi_id.values == U.rgi_id.values).all()
    rng = np.random.default_rng(11)
    pan = Panel(B, synth_labels(B, 'N1', rng, L.y_W1.notna().values))
    log(f'panel: training rows {pan.ntr}, test rows {pan.nte}; synthetic events train {int(pan.ytr.sum())}, test {int(pan.yte.sum())}')
    # 1) 牛顿解 vs sklearn (全部受惩罚, 不含窗口哑变量), 含权重
    Ztr, _, names, pen = pan.design(SPECS['FULL'], np.ones(pan.ntr, bool), need_te=False)
    Z = Ztr[:, pen]; D = np.zeros((pan.ntr, pan.R)); D[np.arange(pan.ntr), pan.rc_tr] = 1; X = np.hstack([Z, D])
    for C, wts in ((0.01, False), (1.0, False), (0.1, True)):
        s = rng.integers(0, 3, pan.ntr).astype(float) if wts else np.ones(pan.ntr); u = s > 0
        th, it = newton(Z[u], Fold(pan.rc_tr[u], pan.R), pan.ytr[u], s[u], np.full(Z.shape[1], 1 / C), 1 / C)
        m = LogisticRegression(C=C, solver='newton-cholesky', tol=1e-12, max_iter=1000).fit(X[u], pan.ytr[u], sample_weight=s[u])
        d = np.abs(np.r_[m.intercept_, m.coef_[0]] - th).max()
        log(f'newton vs sklearn C={C} weights={wts}: iterations {it}, max |theta diff| = {d:.2e}'); assert d < 1e-4
    del X, D, Z, Ztr
    # 2) G 与 v1 实现逐位相同
    p1 = rng.random(pan.nte) * 1e-3 + 1e-6; p0 = rng.random(pan.nte) * 1e-3 + 1e-6
    g0 = WP.G_codes(p1, p0, pan.yte, pan.rc_te, pan.R)
    assert abs(G_w(p1, p0, pan.yte, pan.rc_te, pan.R, np.ones(pan.nte)) - g0) < 1e-12 and abs(contrib(pan, p1, p0)[1].mean() - g0) < 1e-12
    # 3) 置换: 可复现, 区内双射; 块置换保留 50 km 内的结构
    for f in (B.perm_rows, B.perm_blocks):
        a, b = f(np.random.default_rng(5)), f(np.random.default_rng(5))
        assert (a == b).all() and np.array_equal(np.sort(a), np.arange(B.n)) and (B.rc_u[a] == B.rc_u).all()
    lon, lat = B.U.cenlon.values, B.U.cenlat.values
    dkm = lambda i, j: 6371 * np.hypot(np.radians(lat[i] - lat[j]), np.radians(lon[i] - lon[j]) * np.cos(np.radians(lat[i])))
    pr_ = np.array([(c[k], c[k + 1]) for cells in B._cells for c in cells if c.size > 1 for k in range(c.size - 1)])
    prw, pbl = B.perm_rows(np.random.default_rng(6)), B.perm_blocks(np.random.default_rng(6))
    log('median distance between the donors of within-cell neighbours (km): original %.1f, row perm %.1f, block perm %.1f'
        % tuple(np.median(dkm(q[pr_[:, 0]], q[pr_[:, 1]])) for q in (np.arange(B.n), prw, pbl)))
    # 4) 条件置换: 恒等置换复原原值 (含缺失); 保留区块变量与基准变量的相关
    Rm = B.resid_model(BED + CLIM + DHDT, SPECS['B2'])
    raw = B.permuted_raw(BED + CLIM + DHDT, np.arange(B.n), Rm)
    for v in BED + CLIM + DHDT:
        a, b = raw[v], B.raw[v]
        assert (np.isnan(a) == np.isnan(b)).all() and np.allclose(a[~np.isnan(b)], b[~np.isnan(b)]), v
    zr = B.raw['zmax_m']; tc = B.permuted_raw(['T_term'], prw, Rm)['T_term']; tr_ = B.permuted_raw(['T_term'], prw)['T_term']
    log('corr(T_term, zmax): original %.3f, conditional perm %.3f, row perm %.3f' % tuple(np.corrcoef(x, zr)[0, 1] for x in (B.raw['T_term'], tc, tr_)))
    # 5) 计时; 空间交叉预测时被去掉的区, 其区效应恒为 0
    for spec in ('B2', 'FULL'):
        t = time.time(); r = pan.fit_cv(SPECS[spec]); log(f'fit_cv {spec}: {time.time() - t:.1f}s, C={r["C"]}')
    r0 = pan.rc_te[np.flatnonzero(pan.yte == 1)[0]]
    r = pan.fit_cv(SPECS['B2'], use=pan.rc_tr != r0, return_theta=True)
    assert r['theta'][1 + len(r['names']) + r0] == 0.0
    log('selftest OK')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    else:
        print(__doc__)
