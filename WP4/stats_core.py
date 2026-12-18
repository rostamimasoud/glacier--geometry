#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP4: 统计核心函数 (base Python: /opt/anaconda3/bin/python3, scipy>=1.12)
- H1 富集检验: 单侧精确二项检验 + Clopper-Pearson CI + 精确功效
- H3 AUC: Hanley-McNeil (1982) SE + 单侧z检验功效
- 目录完整性: Chapman (1951) 双名单捕获-再捕获 + Seber 方差
  (前提: 两份名单独立且捕获概率同质; 不满足时只能视作下界或"不可识别")
- H2 探索性 Poisson 回归 (statsmodels GLM)
p0 一律作为参数传入, 不在此处硬编码 (原计划 p0=0.0249 无出处支持, 见审计日志)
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

import numpy as np
from scipy import stats


# ---------- H1: 精确二项富集检验 ----------
def binom_enrichment(k, n, p0, alpha=0.05):
    """单侧 H1: p > p0. 返回 p 值与 Clopper-Pearson 双侧 (1-alpha) CI
    注意: alternative='greater' 时 proportion_ci 可能返回单侧区间 [low, 1];
          此处单独调用双侧检验获取真正的双侧CI"""
    res_one = stats.binomtest(k, n, p0, alternative='greater')
    res_two = stats.binomtest(k, n, p0, alternative='two-sided')
    ci = res_two.proportion_ci(confidence_level=1 - alpha, method='exact')
    return {'k': k, 'n': n, 'p0': p0, 'p_hat': k / n, 'p_value': res_one.pvalue,
            'ci_lo': ci.low, 'ci_hi': ci.high}


def binom_critical_k(n, p0, alpha=0.05):
    """最小 k 使 P(X>=k | n,p0) <= alpha (单侧精确检验的拒绝域下界)"""
    for k in range(n + 1):
        if stats.binom.sf(k - 1, n, p0) <= alpha:
            return k
    return n + 1


def binom_power(n, p0, p1, alpha=0.05):
    """精确功效: P(X >= k_c | n, p1); 同时返回实际 size"""
    kc = binom_critical_k(n, p0, alpha)
    return {'n': n, 'p0': p0, 'p1': p1, 'k_crit': kc,
            'size': stats.binom.sf(kc - 1, n, p0), 'power': stats.binom.sf(kc - 1, n, p1)}


# ---------- H3: AUC (Hanley & McNeil 1982, Radiology 143:29) ----------
def hanley_mcneil_se(auc, n_pos, n_neg):
    q1 = auc / (2 - auc)
    q2 = 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2)
           + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return float(np.sqrt(var))


def auc_power(auc0, auc1, n_pos, n_neg, alpha=0.05):
    """单侧 H1: AUC > auc0, 真值 auc1. 原假设与备择下分别用各自的 SE"""
    se0 = hanley_mcneil_se(auc0, n_pos, n_neg)
    se1 = hanley_mcneil_se(auc1, n_pos, n_neg)
    z = stats.norm.ppf(1 - alpha)
    return {'auc0': auc0, 'auc1': auc1, 'n_pos': n_pos, 'n_neg': n_neg,
            'se0': se0, 'se1': se1,
            'power': float(stats.norm.cdf((auc1 - auc0 - z * se0) / se1))}


def auc_mann_whitney(score_pos, score_neg):
    """经验 AUC = P(score_pos > score_neg) + 0.5 P(tie)"""
    u = stats.mannwhitneyu(score_pos, score_neg, alternative='two-sided').statistic
    return float(u / (len(score_pos) * len(score_neg)))


# ---------- 目录完整性: Chapman 估计 ----------
def irwin_hall_cdf(s, n):
    """n 个独立 U(0,1) 之和的精确 CDF (Irwin-Hall); n<=20 时 float 精度足够"""
    from math import comb, factorial, floor
    if s <= 0: return 0.0
    if s >= n: return 1.0
    return sum((-1) ** k * comb(n, k) * (s - k) ** n for k in range(floor(s) + 1)) / factorial(n)


def mean_percentile_test(pcts):
    """H1 连续版: 每条 GD 冰川在其尺寸匹配背景群体中的百分位 u_i; H0: u_i ~ U(0,1) 独立.
    单侧 (偏向低百分位, 如"更冷") 精确 p 值 = P(sum U <= sum u)"""
    u = np.asarray(pcts, float)
    return {'n': len(u), 'mean_pct': float(u.mean()), 'p_value': irwin_hall_cdf(float(u.sum()), len(u))}


def mean_percentile_power(n, mean_alt, alpha=0.05, nsim=200000, seed=1):
    """备择: u_i ~ Beta(1, b), 均值 mean_alt (b = 1/mean_alt - 1). 临界值由 Irwin-Hall 精确求得"""
    from scipy.optimize import brentq
    crit = brentq(lambda s: irwin_hall_cdf(s, n) - alpha, 0.0, n / 2.0)
    rng = np.random.default_rng(seed)
    u = rng.beta(1.0, 1.0 / mean_alt - 1.0, size=(nsim, n))
    return {'n': n, 'mean_alt': mean_alt, 'crit_mean': crit / n, 'power': float((u.sum(1) <= crit).mean())}


def chapman(n1, n2, m):
    """n1, n2: 两份独立名单的事件数; m: 两者共有数. 返回 N_hat, SE, 近似95%CI"""
    n_hat = (n1 + 1) * (n2 + 1) / (m + 1) - 1
    var = (n1 + 1) * (n2 + 1) * (n1 - m) * (n2 - m) / ((m + 1) ** 2 * (m + 2))
    se = float(np.sqrt(var))
    n_obs = n1 + n2 - m                      # 下界不能低于已观测的并集
    return {'n1': n1, 'n2': n2, 'm': m, 'n_union': n_obs, 'N_hat': n_hat, 'SE': se,
            'CI95': (max(n_obs, n_hat - 1.96 * se), n_hat + 1.96 * se)}


# ---------- H2: 探索性 Poisson 回归 ----------
def poisson_trend(counts, covariate, exposure=None):
    """counts ~ Poisson(exp(b0 + b1*covariate)); 返回 b1, SE, p (Wald)"""
    import statsmodels.api as sm
    X = sm.add_constant(np.asarray(covariate, float))
    fit = sm.GLM(np.asarray(counts, float), X, family=sm.families.Poisson(),
                 exposure=exposure).fit()
    return {'b1': fit.params[1], 'se': fit.bse[1], 'p': fit.pvalues[1],
            'irr': float(np.exp(fit.params[1])), 'dispersion': fit.pearson_chi2 / fit.df_resid}


if __name__ == '__main__':
    # 自检1: 复核原计划的功效声明 (N=20, p0=0.0249, p1=0.15, alpha=0.05 单侧, 计划写 ~65%)
    print('H1 原计划设定复核:', binom_power(20, 0.0249, 0.15))
    # 自检2: Chapman 教科书算例 n1=n2=10, m=5 -> N_hat = 11*11/6 - 1 = 19.17
    print('Chapman 自检:', chapman(10, 10, 5))
    # 自检3: AUC=0.5 时 HM 方差应为 (n1+n2+1)/(12 n1 n2) 的近似 (Mann-Whitney 精确)
    se_hm = hanley_mcneil_se(0.5, 20, 200)
    se_mw = np.sqrt((20 + 200 + 1) / (12 * 20 * 200))
    print(f'AUC=0.5 SE: HM={se_hm:.4f}  MW精确={se_mw:.4f}')
    # 自检4: 经验 AUC
    rng = np.random.default_rng(0)
    print('经验AUC (应接近0.76):',
          round(auc_mann_whitney(rng.normal(1, 1, 4000), rng.normal(0, 1, 4000)), 3))
