#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP7 v2.1 执行脚本 (预注册 v2.0 + 修订 v2.1). 只调用 model_v2.py (冻结) 的接口; 已看过名单取自 v1 wp6_run.SEEN (冻结版).
置换的随机索引在主进程按种子预先生成, 并行进程数不影响结果. 每个命令写 results_v2/<命令>.json.
  dry B          合成结局 N1 演练 + 计时 (不读真实结局)
  null SC R B    零分布诊断: 场景 SC (N1/N3), R 组, 每组 B 次; 行置换与条件置换各一套
  main B         FULL vs B2 行置换; 同一组重拟合在 all/unseen/y2020/avalanche 上各算 G; 模型阶梯 (描述); 逐事件贡献与区内百分位
  groups B       B2+冰床 / B2+气候 / B2+高程变化 vs B2, 行置换, Holm
  spatial B      FULL vs B2: 50 km 分块置换, 条件置换
  noib B         FULL_noIB vs B2 (去掉 IceBoost), 行置换
  sens B         质量标记敏感性 (eq_first_train, outline_after_train: 只移出训练; loc_flag, noid_near: 移出全部)
  boot R         Poisson bootstrap (冰川层面权重, 含重拟合与重选 C)
  loo            留一: 逐训练事件冰川 (重拟合), 逐二级区 (重拟合), 逐检验事件 (检验事件不参与拟合, 无需重拟合)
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
import sys, json, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, _code_path('WP7')); sys.path.insert(0, _code_path('WP6'))
import model_v2 as M
import wp6_run as WR

OUT = f'{M.W7}/results_v2'; NJ = int(os.environ.get('WP7_JOBS', '9')); SEED = 20261014
BLOCK = M.BED + M.CLIM + M.DHDT
log = M.log


def _chunk(pan, full, block, seed, idx, kind, resid, pb, masks):
    """第 b 次置换的随机数流 = SeedSequence(seed + [b]): 与分块、并行进程数无关"""
    gen = pan.B.perm_blocks if kind == 'block' else pan.B.perm_rows
    out = []
    for b in idx:
        pm = gen(np.random.default_rng(list(seed) + [int(b)]))
        try:                                                          # v2.3: 失败的置换记 NaN, p 值中按 '不小于观测值' 计 (保守)
            out.append(M.G_pair(pan, pan.fit_cv(full, pan.B.permuted_raw(block, pm, resid))['p10'], pb, masks))
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            out.append({m: np.nan for m in masks})
    return out


def perm_test(pan, base, full, block, B, seed, masks, kind='row'):
    """kind: row (v1 区内逐行), block (区内 50 km 分块), cond (X|Z 残差逐行). 基准不含区块变量, 不随置换改变, 不重拟合.
    seed: 整数列表 [SEED, 检验编号]"""
    t0 = time.time()
    rb = pan.fit_cv(M.SPECS[base], return_theta=True); rf = pan.fit_cv(M.SPECS[full], return_theta=True)
    G = M.G_pair(pan, rf['p10'], rb['p10'], masks)
    if kind == 'block':
        pan.B.perm_blocks(np.random.default_rng(0))                  # 在主进程建好分块缓存
    resid = pan.B.resid_model(block, M.SPECS[base]) if kind == 'cond' else None
    parts = np.array_split(np.arange(B), min(B, NJ * 3))
    res = Parallel(n_jobs=NJ)(delayed(_chunk)(pan, M.SPECS[full], block, seed, ix, kind, resid, rb['p10'], masks) for ix in parts)
    Gp = {m: np.array([g[m] for part in res for g in part]) for m in masks}
    nfail = int(np.isnan(Gp[next(iter(masks))]).sum())
    p = {m: float((1 + np.sum((Gp[m] >= G[m]) | np.isnan(Gp[m]))) / (1 + B)) for m in masks}
    if nfail:
        log(f'WARNING: {nfail} of {B} permutation fits failed; counted as >= observed in p')
    log(f'{full} vs {base} [{kind}] B={B}: ' + ', '.join(f'{m} G={G[m]:.3f} p={p[m]:.3f}' for m in masks) + f' ({time.time() - t0:.0f}s)')
    out = dict(base=base, full=full, block=block, kind=kind, B=B, seed=seed, G=G, p=p, n_failed=nfail,
               Gperm_mean={m: float(np.nanmean(Gp[m])) for m in masks},
               Gperm_q95={m: float(np.nanquantile(Gp[m], 0.95)) for m in masks}, C_base=rb['C'], C_full=rf['C'],
               coef_base=rb['coef'], coef_full=rf['coef'], seconds=time.time() - t0)
    return out, rb, rf, Gp


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    json.dump(obj, open(f'{OUT}/{name}.json', 'w'), indent=1, ensure_ascii=False, default=float)


def real():
    U = M.load_units(); B = M.Base(U)
    L = pd.read_csv(f'{M.W7}/catalog_v2/labels_v2.csv', low_memory=False)
    assert (L.rgi_id.values == U.rgi_id.values).all()
    return B, L, {w: L[f'y_{w}'].values for w in M.WIN}


def masks_of(pan, L):
    return M.eval_masks(pan, L.year_TE.values, L.type_TE.fillna('').values, L.rgi_id.values, WR.SEEN)


def at_risk_w1():
    """零分布诊断只用 W1 风险集结构 (2000 年前无事件), 不读任何窗口的结局取值"""
    L = pd.read_csv(f'{M.W7}/catalog_v2/labels_v2.csv', usecols=['rgi_id', 'y_W1'])
    return L.y_W1.notna().values


def _null_rep(B, risk, sc, rep, Bp, kinds):
    """v2.3: 单组失败只记录错误, 不中断其余各组 (失败组在汇总中计数并报告)"""
    try:
        return _null_rep_inner(B, risk, sc, rep, Bp, kinds)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
        return dict(scenario=sc, rep=rep, error=f'{type(e).__name__}: {e}')


def _null_rep_inner(B, risk, sc, rep, Bp, kinds):
    k = ['N1', 'N2', 'N3'].index(sc)
    pan = M.Panel(B, M.synth_labels(B, sc, np.random.default_rng([SEED, k, rep]), risk))
    pb = pan.fit_cv(M.SPECS['B2'])['p10']; G = M.G_pair(pan, pan.fit_cv(M.SPECS['FULL'])['p10'], pb)
    out = dict(scenario=sc, rep=rep, n_train=int(pan.ytr.sum()), n_test=int(pan.yte.sum()), G=G)
    for j, kind in enumerate(kinds):
        rng = np.random.default_rng([SEED, k, rep, 1 + j])
        gen = B.perm_blocks if kind == 'block' else B.perm_rows
        resid = B.resid_model(BLOCK, M.SPECS['B2']) if kind == 'cond' else None
        Gp = np.array([M.G_pair(pan, pan.fit_cv(M.SPECS['FULL'], B.permuted_raw(BLOCK, gen(rng), resid))['p10'], pb) for _ in range(Bp)])
        out[f'p_{kind}'] = float((1 + np.sum(Gp >= G)) / (1 + Bp))
        out[f'z_{kind}'] = float((G - Gp.mean()) / Gp.std())             # 校准良好时各组 z 的均值约为 0
    return out


NULL_PLAN = [('N1', 10, ['row']), ('N2', 10, ['row', 'cond']), ('N3', 10, ['row', 'block'])]


def mode_null(Bp):
    U = M.load_units(); B = M.Base(U); risk = at_risk_w1(); t0 = time.time()
    tasks = [(sc, rep, kinds) for sc, R, kinds in NULL_PLAN for rep in range(R)]
    res = Parallel(n_jobs=NJ)(delayed(_null_rep)(B, risk, sc, rep, Bp, kinds) for sc, rep, kinds in tasks)
    summ = {}
    for sc, R, kinds in NULL_PLAN:
        failed = [r for r in res if r['scenario'] == sc and 'error' in r]
        rr = [r for r in res if r['scenario'] == sc and 'error' not in r]
        summ[f'{sc}_failed'] = len(failed)
        if not rr:
            continue
        for kind in kinds:
            ps = np.array([r[f'p_{kind}'] for r in rr]); zs = np.array([r[f'z_{kind}'] for r in rr])
            summ[f'{sc}_{kind}'] = dict(reject=int((ps <= 0.05).sum()), n=len(ps), p_median=float(np.median(ps)),
                                        z_mean=float(zs.mean()), z_se=float(zs.std(ddof=1) / np.sqrt(zs.size)))
    log('null diagnostics (alpha 0.05):', json.dumps(summ), f'({time.time() - t0:.0f}s)')
    save('null_diagnostics', dict(B_perm=Bp, plan=NULL_PLAN, summary=summ, reps=res, seconds=time.time() - t0))


def mode_dry(Bp):
    """合成结局演练与计时: 行/分块/条件置换各 Bp 次 (不读真实结局)"""
    U = M.load_units(); B = M.Base(U)
    pan = M.Panel(B, M.synth_labels(B, 'N1', np.random.default_rng([SEED, 99]), at_risk_w1()))
    masks = {'all': np.ones(pan.nte, bool)}
    sec = {}
    for kind in ('row', 'block', 'cond'):
        o, *_ = perm_test(pan, 'B2', 'FULL', BLOCK, Bp, [SEED, 99], masks, kind); sec[kind] = o['seconds'] / Bp
    o, *_ = perm_test(pan, 'B2', 'B2_BED', M.BED, Bp, [SEED, 98], masks); sec['group'] = o['seconds'] / Bp
    log('seconds per permutation (incl. observed fits):', {k: round(v, 2) for k, v in sec.items()})
    save('dry_run', dict(B=Bp, sec_per_perm=sec))


def ladder(pan, masks):
    """模型阶梯 B0 -> B1 -> B2 -> B3 / FULL / FULLH: 相邻模型的 G (描述, 不推断)"""
    P = {k: pan.fit_cv(M.SPECS[k])['p10'] for k in ('B0', 'B1', 'B2', 'B3', 'FULL', 'FULLH')}
    pairs = [('B1', 'B0'), ('B2', 'B1'), ('B2', 'B0'), ('B3', 'B2'), ('FULL', 'B2'), ('FULLH', 'B3'), ('FULL', 'B0')]
    return P, {f'{a}_vs_{b}': M.G_pair(pan, P[a], P[b], masks) for a, b in pairs}


def events_table(pan, L, P):
    """检验事件逐条: 名称, 年份, 类型, 二级区, FULL 与 B2 的区内百分位, 逐事件贡献 d_i (FULL vs B2)"""
    ev, d = M.contrib(pan, P['FULL'], P['B2'])
    u = pan.te_u[ev]; orig = pan.B.order[u]
    return pd.DataFrame({'rgi_id': L.rgi_id.values[orig], 'name': L.name_TE.values[orig], 'year': L.year_TE.values[orig],
                         'type': L.type_TE.values[orig], 'o2region': pan.B.regions[pan.rc_te[ev]],
                         'pct_FULL': M.pct_within(pan, P['FULL'], ev), 'pct_B2': M.pct_within(pan, P['B2'], ev),
                         'pct_B0': M.pct_within(pan, P['B0'], ev), 'd_FULL_vs_B2': d, 'seen_v1': np.isin(L.rgi_id.values[orig], list(WR.SEEN))})


def mode_main(Bp):
    B, L, Y = real(); pan = M.Panel(B, Y); masks = masks_of(pan, L)
    log(f'panel: train rows {pan.ntr} ({int(pan.ytr.sum())} events), test rows {pan.nte} ({int(pan.yte.sum())} events); '
        + ', '.join(f'{k}: {int((pan.yte[m] == 1).sum())} events' for k, m in masks.items()))
    out, rb, rf, Gp = perm_test(pan, 'B2', 'FULL', BLOCK, Bp, [SEED, 0], masks)
    P, lad = ladder(pan, masks)
    assert np.allclose(P['FULL'], rf['p10']) and np.allclose(P['B2'], rb['p10'])
    T = events_table(pan, L, P); T.to_csv(f'{OUT}/test_events_v2.csv', index=False)
    out.update(ladder=lad, n_train_events=int(pan.ytr.sum()), n_test_events=int(pan.yte.sum()),
               events_pct_ge90_FULL=int((T.pct_FULL >= 0.9).sum()), events_pct_ge90_B2=int((T.pct_B2 >= 0.9).sum()),
               frac_positive_contrib=float((T.d_FULL_vs_B2 > 0).mean()))
    save('main', out); np.savez_compressed(f'{OUT}/main_perm.npz', **Gp)
    log('ladder (all):', {k: round(v['all'], 3) for k, v in lad.items()})


def mode_groups(Bp):
    B, L, Y = real(); pan = M.Panel(B, Y); masks = {'all': np.ones(pan.nte, bool)}
    out = {}
    for j, (spec, blk) in enumerate((('B2_BED', M.BED), ('B2_CLIM', M.CLIM), ('B2_DHDT', M.DHDT))):
        out[spec], *_ = perm_test(pan, 'B2', spec, blk, Bp, [SEED, 1 + j], masks)
    adj = M.holm(np.array([out[k]['p']['all'] for k in out]))
    out['holm'] = dict(zip(list(out), adj.tolist())); save('groups', out); log('Holm:', out['holm'])


def mode_spatial(Bp):
    B, L, Y = real(); pan = M.Panel(B, Y); masks = {'all': np.ones(pan.nte, bool)}
    out = {}
    out['block'], *_ = perm_test(pan, 'B2', 'FULL', BLOCK, Bp, [SEED, 10], masks, 'block')
    out['cond'], *_ = perm_test(pan, 'B2', 'FULL', BLOCK, Bp, [SEED, 11], masks, 'cond')
    save('spatial', out)


def mode_noib(Bp):
    B, L, Y = real(); pan = M.Panel(B, Y); masks = masks_of(pan, L)
    out, *_ = perm_test(pan, 'B2', 'FULL_noIB', M.CLIM + M.DHDT, Bp, [SEED, 20], masks); save('noib', out)


def mode_sens(Bp):
    B, L, Y = real(); out = {}
    for j, (flag, where) in enumerate((('eq_first_train', 'train'), ('outline_after_train', 'train'), ('loc_flag', 'all'), ('noid_near', 'all'))):
        m = L[flag].values == 1
        pan = M.Panel(B, Y, drop_all=m if where == 'all' else None, drop_train=m if where == 'train' else None)
        o, *_ = perm_test(pan, 'B2', 'FULL', BLOCK, Bp, [SEED, 30 + j], {'all': np.ones(pan.nte, bool)})
        o.update(flag=flag, removed_from=where, units_flagged=int(m.sum()), n_train_events=int(pan.ytr.sum()), n_test_events=int(pan.yte.sum()))
        out[flag] = o
    save('sensitivity', out)


def _boot(pan, seed):
    """Poisson(1) 冰川层面权重: 训练行按冰川权重, 检验事件按冰川权重重复 (S_r 仍用全部检验单元); 两个模型都重拟合并重选 C"""
    w = np.random.default_rng(seed).poisson(1.0, pan.B.n).astype(float)
    s = w[pan.tr_u]; wt = w[pan.te_u]
    if np.sum(s * pan.ytr) == 0 or np.sum(wt * pan.yte) == 0:
        return np.nan
    try:                                                              # v2.3: 不可估的重抽样记为无效 (计入 valid 之外), 不中断
        pb = pan.fit_cv(M.SPECS['B2'], s=s)['p10']; pf = pan.fit_cv(M.SPECS['FULL'], s=s)['p10']
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        return np.nan
    return M.G_pair(pan, pf, pb, wt=wt)


def mode_boot(R):
    B, L, Y = real(); pan = M.Panel(B, Y); t0 = time.time()
    G = np.array(Parallel(n_jobs=NJ)(delayed(_boot)(pan, [SEED, 7, r]) for r in range(R)))
    ok = np.isfinite(G)
    q = np.quantile(G[ok], [0.025, 0.05, 0.5, 0.95, 0.975])
    log(f'bootstrap R={R} (valid {int(ok.sum())}): G median {q[2]:.3f}, 95% [{q[0]:.3f}, {q[4]:.3f}], frac > 0 {float((G[ok] > 0).mean()):.3f}')
    save('bootstrap', dict(R=R, valid=int(ok.sum()), q025=q[0], q05=q[1], median=q[2], q95=q[3], q975=q[4], frac_gt0=float((G[ok] > 0).mean()),
                           G=G.tolist(), seconds=time.time() - t0))


def _loo_fit(B, Y, drop):
    pan = M.Panel(B, Y, drop_all=drop)
    return M.G_pair(pan, pan.fit_cv(M.SPECS['FULL'])['p10'], pan.fit_cv(M.SPECS['B2'])['p10']), int(pan.yte.sum())


def mode_loo():
    B, L, Y = real(); pan = M.Panel(B, Y); t0 = time.time()
    pf, pb = pan.fit_cv(M.SPECS['FULL'])['p10'], pan.fit_cv(M.SPECS['B2'])['p10']
    ev, d = M.contrib(pan, pf, pb)
    loe = [float(M.G_pair(pan, pf, pb, {'x': pan.te_u != pan.te_u[e]})['x']) for e in ev]   # 检验事件不参与拟合: 去掉该单元, 不重拟合
    tr_ids = L.rgi_id.values[L[['y_W1', 'y_W2', 'y_W3']].eq(1).any(axis=1).values]
    jobs = [('train', g, L.rgi_id.values == g) for g in tr_ids]
    jobs += [('region', r, L.o2region.values == r) for r in sorted(set(B.regions[pan.rc_te[ev]]))]
    res = Parallel(n_jobs=NJ)(delayed(_loo_fit)(B, Y, m) for _, _, m in jobs)
    out = dict(G_full=float(d.mean()), leave_one_test_event=dict(min=min(loe), max=max(loe), values=loe),
               leave_one_train_glacier={k: g for (t, k, _), (g, n) in zip(jobs, res) if t == 'train'},
               leave_one_region={k: dict(G=g, n_test=n) for (t, k, _), (g, n) in zip(jobs, res) if t == 'region'}, seconds=time.time() - t0)
    lt = list(out['leave_one_train_glacier'].values()); lr = [v['G'] for v in out['leave_one_region'].values()]
    log(f'LOO: test event G {min(loe):.3f}-{max(loe):.3f}; train glacier (refit) {min(lt):.3f}-{max(lt):.3f}; region (refit) {min(lr):.3f}-{max(lr):.3f}')
    save('loo', out)


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a:
        print(__doc__); sys.exit()
    log(f'start {" ".join(a)} (jobs {NJ})')
    {'dry': lambda: mode_dry(int(a[1])), 'null': lambda: mode_null(int(a[1])), 'main': lambda: mode_main(int(a[1])),
     'groups': lambda: mode_groups(int(a[1])), 'spatial': lambda: mode_spatial(int(a[1])), 'noib': lambda: mode_noib(int(a[1])),
     'sens': lambda: mode_sens(int(a[1])), 'boot': lambda: mode_boot(int(a[1])), 'loo': mode_loo}[a[0]]()
    log('done', a[0])
