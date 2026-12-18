#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Post hoc descriptive analyses for the 9 November 2026 figure update. No outcome-based hypothesis test is run.

  python descriptive_analyses.py prepare   # needs the WP6/WP7 derived inputs; writes inputs/ (portable tables)
  python descriptive_analyses.py analyse   # reads only inputs/; writes results/

Analyses (all on the corrected v2 catalogue labels, the frozen 15 Oct 2026 predictions and the 3 Nov region-held-out predictions):
  1 event inventory and annual counts (training 2000-2015: 40 event glaciers; evaluation 2016-2025: 28) + the 2026 cases
  2 reported first-event rates per 1,000 glacier-decades in area and relief classes, exact Poisson 95% intervals
  3 log-linear (Poisson) rate models with second-order-region x window strata, fitted by the conditional (multinomial)
    likelihood, which removes every stratum effect exactly; profile-likelihood 95% intervals and 2,000 region-cluster
    bootstrap draws (seed 20261109)
  4 dependence of slope, relief and maximum elevation on glacier size; size-matched within-region percentiles of the
    28 evaluation events (primary: same region and within-region area quintile; alternatives: decile, regression residual)
  5 observed versus expected events by within-region decile of the frozen probabilities (B0, B1, B2, FULL);
    top-decile rate ratio with an exact conditional binomial interval
  6 event-level comparison of frozen and region-held-out percentiles
  7 geometry of the 2026 cases
"""
import os, sys, json, hashlib
import numpy as np, pandas as pd
from scipy.stats import chi2, beta, spearmanr
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
INP = os.environ.get('DESCRIPTIVE_INPUTS', os.path.join(HERE, '..', 'data'))
RES = os.environ.get('FIGURE_OUTPUT', os.path.join(os.getcwd(), 'descriptive_output'))
WIN = ['W1', 'W2', 'W3', 'TE']
YEARS = {'W1': 5, 'W2': 5, 'W3': 6, 'TE': 10}
SEED = 20261109
NBOOT = 2000


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


# ----------------------------------------------------------------------------------------------------------- prepare
def prepare():
    from pathlib import Path
    DR = os.environ['GLACIER_DATA_ROOT']; W6, W7 = f'{DR}/WP6', f'{DR}/WP7'
    ROOT = str(Path(HERE).resolve().parents[2])
    global INP
    INP = RES
    src = {'units': f'{W6}/units.csv', 'pop': f'{W6}/cov/climate_pop_dhdt.csv', 'labels': f'{W7}/catalog_v2/labels_v2.csv',
           'frozen': f'{W7}/prospective/pred_frozen_v2.csv', 'mapped_2026': f'{W7}/prospective/events_2026_mapped.csv',
           'prospective_2026': f'{W7}/results_v2/prospective_2026.json',
           'heldout_events': f'{ROOT}/additional_analyses/regional_validation/test_event_predictions.csv'}
    U = pd.read_csv(src['units'], dtype={'o1region': str, 'o2region': str})
    L = pd.read_csv(src['labels'], low_memory=False)
    assert (L.rgi_id.values == U.rgi_id.values).all()
    pop = pd.read_csv(src['pop'], usecols=['rgi_id', 'log_pop50']).drop_duplicates('rgi_id')
    G = U[['rgi_id', 'o1region', 'o2region', 'cenlon', 'cenlat', 'area_km2', 'zmin_m', 'zmax_m', 'slope_deg', 'lmax_m']].copy()
    G['outline_year'] = pd.to_datetime(U.src_date, errors='coerce').dt.year
    G = G.merge(pop, on='rgi_id', how='left')
    for w in WIN:
        for c in ('y', 'year', 'type', 'name'):
            G[f'{c}_{w}'] = L[f'{c}_{w}'].values
    for w in WIN:                                     # attributes only for event rows (keeps the table small)
        ev = G[f'y_{w}'] == 1
        for c in ('year', 'type', 'name'):
            G.loc[~ev, f'{c}_{w}'] = np.nan
    os.makedirs(INP, exist_ok=True)
    G.to_csv(f'{INP}/figure_glaciers.csv.gz', index=False)
    P = pd.read_csv(src['frozen'])
    P.to_csv(f'{INP}/frozen_predictions.csv.gz', index=False)
    pd.read_csv(src['heldout_events']).to_csv(f'{INP}/heldout_event_predictions.csv', index=False)
    pd.read_csv(src['mapped_2026']).to_csv(f'{INP}/events_2026_mapped.csv', index=False)
    json.dump(json.load(open(src['prospective_2026'])), open(f'{INP}/prospective_2026.json', 'w'), indent=1)
    json.dump({k: {'path': v, 'sha256': sha(v)} for k, v in src.items()}, open(f'{INP}/inputs_provenance.json', 'w'), indent=1)
    print('prepare: wrote', sorted(os.listdir(INP)))


# ----------------------------------------------------------------------------------------------------------- helpers
def pois_ci(k, a=0.05):
    k = np.asarray(k, float)
    lo = np.where(k > 0, chi2.ppf(a / 2, 2 * k) / 2, 0.0)
    hi = chi2.ppf(1 - a / 2, 2 * k + 2) / 2
    return lo, hi


def pct_strict(values, groups):
    """percentage (0-100) of units in the same group with a strictly lower value (Eq. geometry-percentile)"""
    s = pd.Series(values)
    r = s.groupby(groups).rank(method='min').values - 1
    n = pd.Series(groups).map(pd.Series(groups).value_counts()).values
    return 100.0 * r / n


def rows(G, windows):
    out = []
    for w in windows:
        m = G[f'y_{w}'].notna().values
        d = G.loc[m].copy(); d['y'] = d[f'y_{w}'].values; d['win'] = w; d['years'] = YEARS[w]
        out.append(d)
    D = pd.concat(out, ignore_index=True)
    D['logA'] = np.log(D.area_km2); D['relief'] = D.zmax_m - D.zmin_m; D['logR'] = np.log(D.relief)
    D['zmax_km'] = D.zmax_m / 1000.0; D['slope10'] = D.slope_deg / 10.0
    return D


class Cond:
    """Poisson rate model with region x window strata, conditional (multinomial) likelihood:
    P(event at row i | stratum totals) = exp(x_i b) / sum_{j in stratum} exp(x_j b). Exposure is constant within a stratum."""

    def __init__(self, D, cols):
        grp = pd.factorize(D.o2region.astype(str) + '_' + D.win.astype(str))[0]
        nev = np.bincount(grp, weights=D.y.values)
        keep = nev[grp] > 0
        self.X = D.loc[keep, cols].to_numpy(float); self.y = D.y.values[keep].astype(float)
        self.g = pd.factorize(grp[keep])[0]; self.ng = self.g.max() + 1
        self.n = np.bincount(self.g, weights=self.y, minlength=self.ng)
        reg = D.o2region.values[keep]
        self.greg = pd.Series(reg).groupby(self.g).first().values          # region of each stratum
        self.cols = cols

    def ll_grad_hess(self, b, wg=None):
        wg = np.ones(self.ng) if wg is None else wg
        e = self.X @ b; m = e.max(); ex = np.exp(e - m)
        S = np.bincount(self.g, weights=ex, minlength=self.ng)
        k = self.X.shape[1]
        Sx = np.column_stack([np.bincount(self.g, weights=ex * self.X[:, j], minlength=self.ng) for j in range(k)])
        mu = Sx / S[:, None]
        Sxx = np.empty((self.ng, k, k))
        for i in range(k):
            for j in range(i, k):
                Sxx[:, i, j] = Sxx[:, j, i] = np.bincount(self.g, weights=ex * self.X[:, i] * self.X[:, j], minlength=self.ng)
        wn = wg * self.n
        wy = wg[self.g] * self.y
        ll = float(np.sum(wy * e) - np.sum(wn * (np.log(S) + m)))
        grad = self.X.T @ wy - (wn[:, None] * mu).sum(0)
        cov = Sxx / S[:, None, None] - mu[:, :, None] * mu[:, None, :]
        H = -(wn[:, None, None] * cov).sum(0)
        return ll, grad, H

    def fit(self, wg=None, b0=None, fix=None):
        """Newton-Raphson with step halving; fix = (index, value) holds one coefficient fixed (profile likelihood)"""
        k = self.X.shape[1]; b = np.zeros(k) if b0 is None else np.array(b0, float)
        free = np.ones(k, bool)
        if fix is not None:
            free[fix[0]] = False; b[fix[0]] = fix[1]
        ll, g, H = self.ll_grad_hess(b, wg)
        for it in range(100):
            d = np.zeros(k)
            d[free] = np.linalg.solve(-H[np.ix_(free, free)], g[free])
            t = 1.0
            while True:
                bn = b + t * d; lln, gn, Hn = self.ll_grad_hess(bn, wg)
                if lln >= ll - 1e-12 or t < 1e-8:
                    break
                t /= 2
            conv = abs(lln - ll) < 1e-11
            b, ll, g, H = bn, lln, gn, Hn
            if conv:
                break
        return b, ll, H

    def profile_ci(self, b, ll, j, level=0.95):
        crit = chi2.ppf(level, 1) / 2
        se = np.sqrt(np.linalg.inv(-self.ll_grad_hess(b)[2])[j, j])
        f = lambda v: ll - self.fit(b0=b, fix=(j, v))[1] - crit
        lo = brentq(f, b[j] - 12 * se, b[j], xtol=1e-6); hi = brentq(f, b[j], b[j] + 12 * se, xtol=1e-6)
        return lo, hi, se


def fit_models(D, label, boot_rng):
    specs = {'area': ['logA'], 'relief': ['logR'], 'area+relief': ['logA', 'logR'],
             'area+relief+population': ['logA', 'logR', 'log_pop50'],
             'geometry+population': ['logA', 'logR', 'slope10', 'zmax_km', 'log_pop50']}
    out = {}
    regions = np.unique(D.o2region.values)
    draws = boot_rng.integers(0, regions.size, (NBOOT, regions.size))
    for name, cols in specs.items():
        C = Cond(D, cols)
        b, ll, H = C.fit()
        rec = {'columns': cols, 'n_rows_in_event_strata': int(C.X.shape[0]), 'n_event_strata': int(C.ng),
               'n_events': int(C.y.sum()), 'loglik': ll, 'coef': {}}
        for j, c in enumerate(cols):
            lo, hi, se = C.profile_ci(b, ll, j)
            rec['coef'][c] = {'estimate': float(b[j]), 'se_wald': float(se), 'profile_95': [float(lo), float(hi)]}
        if name in ('area', 'relief', 'area+relief'):
            # region-cluster bootstrap: resample the second-order regions (all, with or without events) with replacement
            reg_index = {r: i for i, r in enumerate(regions)}
            sreg = np.array([reg_index[r] for r in C.greg])
            B = []
            for dr in draws:
                m = np.bincount(dr, minlength=regions.size).astype(float)
                wg = m[sreg]
                if np.sum(wg * C.n) == 0:
                    B.append(np.full(len(cols), np.nan)); continue
                try:
                    bb, _, Hb = C.fit(wg=wg, b0=b)
                    ok = np.all(np.isfinite(bb)) and np.all(np.linalg.eigvalsh(-Hb) > 1e-8)
                except np.linalg.LinAlgError:
                    ok = False
                B.append(bb if ok else np.full(len(cols), np.nan))
            B = np.array(B)
            for j, c in enumerate(cols):
                v = B[:, j][np.isfinite(B[:, j])]
                rec['coef'][c]['region_bootstrap_95'] = [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
                rec['coef'][c]['region_bootstrap_valid'] = int(v.size)
        out[name] = rec
        print(f'{label} {name}: ' + ', '.join(f"{c} {rec['coef'][c]['estimate']:.3f} [{rec['coef'][c]['profile_95'][0]:.3f}, {rec['coef'][c]['profile_95'][1]:.3f}]"
                                            for c in cols))
    return out


def binned(D, col, edges, label):
    D = D.assign(b=pd.cut(D[col], edges, right=False))
    g = D.groupby('b', observed=False).agg(glacier_windows=('y', 'size'), events=('y', 'sum'), glacier_years=('years', 'sum'),
                                          median_value=(col, 'median'))
    lo, hi = pois_ci(g.events.values)
    g['rate_per_1000_glacier_decades'] = g.events / g.glacier_years * 1e4
    g['ci_low'] = lo / g.glacier_years * 1e4; g['ci_high'] = hi / g.glacier_years * 1e4
    g = g.reset_index().rename(columns={'b': 'class'})
    g['lower'] = edges[:-1]; g['upper'] = edges[1:]; g['variable'] = col; g['period'] = label
    g['class'] = g['class'].astype(str)
    return g


# ----------------------------------------------------------------------------------------------------------- analyse
def analyse():
    os.makedirs(RES, exist_ok=True)
    G = pd.read_csv(f'{INP}/figure_glaciers.csv.gz', dtype={'o1region': str, 'o2region': str}, low_memory=False)
    P = pd.read_csv(f'{INP}/frozen_predictions.csv.gz', dtype={'o2region': str})
    S = {'inputs_sha256': {f: sha(f'{INP}/{f}') for f in ('events_2026_mapped.csv', 'figure_glaciers.csv.gz', 'frozen_predictions.csv.gz',
                                                        'heldout_event_predictions.csv', 'prospective_2026.json')}}
    G['relief'] = G.zmax_m - G.zmin_m

    # 1 inventory -----------------------------------------------------------------------------------------------
    ev = []
    for w in WIN:
        m = G[f'y_{w}'] == 1
        d = G.loc[m, ['rgi_id', 'o1region', 'o2region', 'cenlon', 'cenlat', 'area_km2', 'relief', 'slope_deg', 'zmax_m', 'outline_year']].copy()
        d['window'] = w; d['period'] = 'evaluation' if w == 'TE' else 'training'
        d['year'] = G.loc[m, f'year_{w}'].values; d['type'] = G.loc[m, f'type_{w}'].values; d['name'] = G.loc[m, f'name_{w}'].values
        ev.append(d)
    EV = pd.concat(ev, ignore_index=True)
    assert (EV.period == 'training').sum() == 40 and (EV.period == 'evaluation').sum() == 28
    EV.to_csv(f'{RES}/event_inventory.csv', index=False)
    S['risk_set_sizes'] = {w: int(G[f'y_{w}'].notna().sum()) for w in WIN}
    S['events'] = {w: int((G[f'y_{w}'] == 1).sum()) for w in WIN}
    S['annual_counts'] = {int(k): int(v) for k, v in EV.year.value_counts().sort_index().items()}
    S['outline_year_quantiles'] = dict(zip(['q05', 'q25', 'q50', 'q75', 'q95'], G.outline_year.quantile([.05, .25, .5, .75, .95]).tolist()))
    S['n_study_glaciers'] = int(len(G)); S['n_regions'] = int(G.o2region.nunique())
    S['event_regions'] = {'training': int(EV[EV.period == 'training'].o2region.nunique()),
                          'evaluation': int(EV[EV.period == 'evaluation'].o2region.nunique())}
    S['median_attributes'] = {
        'all_study_glaciers': {'area_km2': float(G.area_km2.median()), 'relief_m': float(G.relief.median()), 'slope_deg': float(G.slope_deg.median())},
        'training_events': {k: float(EV[EV.period == 'training'][c].median()) for k, c in (('area_km2', 'area_km2'), ('relief_m', 'relief'), ('slope_deg', 'slope_deg'))},
        'evaluation_events': {k: float(EV[EV.period == 'evaluation'][c].median()) for k, c in (('area_km2', 'area_km2'), ('relief_m', 'relief'), ('slope_deg', 'slope_deg'))}}

    # 2-3 rates and rate models ------------------------------------------------------------------------------------
    TR, TE = rows(G, ['W1', 'W2', 'W3']), rows(G, ['TE'])
    assert len(TR) == 396660 and TR.y.sum() == 40 and len(TE) == 132195 and TE.y.sum() == 28
    bins = []
    for col, edges in (('area_km2', [0.1, 0.3, 1, 3, 10, 30, 1e5]), ('relief', [0, 250, 500, 1000, 1500, 2000, 1e5])):
        for lab, D in (('training', TR), ('evaluation', TE)):
            bins.append(binned(D, col, edges, lab))
    BN = pd.concat(bins, ignore_index=True); BN.to_csv(f'{RES}/rate_classes.csv', index=False)
    rng = np.random.default_rng(SEED)
    S['rate_models'] = {'training': fit_models(TR, 'training', rng), 'evaluation': fit_models(TE, 'evaluation', rng),
                        'note': 'log-linear rate models with region x window strata (conditional likelihood); logA = ln area (km2), logR = ln relief (m), '
                                'slope10 = mean slope / 10 degrees, zmax_km = maximum elevation (km), log_pop50 = ln(1 + population within 50 km)'}
    # display anchors: rate(x) = c * exp(b x) with c fixed by the total event count of each period
    anchors = {}
    for lab, D in (('training', TR), ('evaluation', TE)):
        for name, col in (('area', 'logA'), ('relief', 'logR')):
            b = S['rate_models'][lab][name]['coef'][col]['estimate']
            c = D.y.sum() / np.sum(D.years * np.exp(b * D[col]))
            anchors[f'{lab}_{name}'] = {'b': b, 'c_per_year': float(c)}
    S['display_anchors'] = anchors

    # 4 size dependence and size-matched percentiles -------------------------------------------------------------
    A = G[G.y_TE.notna()].copy().reset_index(drop=True)
    assert len(A) == 132195
    A['logA'] = np.log(A.area_km2)
    reg = A.o2region.values
    for c in ('area_km2', 'relief', 'slope_deg', 'zmax_m'):
        A[f'Q_{c}'] = pct_strict(A[c].values, reg)
    S['size_dependence'] = {}
    for c in ('relief', 'slope_deg', 'zmax_m'):
        r_within = float(np.corrcoef(A.Q_area_km2, A[f'Q_{c}'])[0, 1])
        r_log = float(np.corrcoef(A.logA, A[c])[0, 1])
        S['size_dependence'][c] = {'pooled_within_region_rank_correlation_with_area': r_within, 'pearson_with_log_area_all': r_log}
    # area classes within region
    for k, nm in ((5, 'quintile'), (10, 'decile')):
        A[f'cls_{nm}'] = np.minimum((A.Q_area_km2 / 100 * k).astype(int), k - 1)
    out = []
    E28 = A[A.y_TE == 1].copy()
    for c in ('relief', 'slope_deg', 'zmax_m'):
        for nm in ('quintile', 'decile'):
            key = A.o2region + '_' + A[f'cls_{nm}'].astype(str)
            A[f'M{nm}_{c}'] = pct_strict(A[c].values, key.values)
        # residual from within-region quadratic regression on log area
        res = np.empty(len(A))
        for r, idx in A.groupby('o2region').indices.items():
            x = A.logA.values[idx]; X = np.column_stack([np.ones(idx.size), x, x * x])
            beta_, *_ = np.linalg.lstsq(X, A[c].values[idx], rcond=None)
            res[idx] = A[c].values[idx] - X @ beta_
        A[f'Mresid_{c}'] = pct_strict(res, reg)
    E28 = A[A.y_TE == 1].copy()
    cols_out = ['rgi_id', 'o2region', 'area_km2', 'relief', 'slope_deg', 'zmax_m', 'Q_area_km2', 'Q_relief', 'Q_slope_deg', 'Q_zmax_m',
                'cls_quintile'] + [f'M{v}_{c}' for c in ('relief', 'slope_deg', 'zmax_m') for v in ('quintile', 'decile', 'resid')]
    E28[cols_out].to_csv(f'{RES}/evaluation_event_geometry_percentiles.csv', index=False)
    summ = {}
    for col in [c for c in cols_out if c.startswith(('Q_', 'M'))]:
        v = E28[col].values
        summ[col] = {'median': float(np.median(v)), 'q25': float(np.percentile(v, 25)), 'q75': float(np.percentile(v, 75)),
                     'n_ge_50': int((v >= 50).sum()), 'n_ge_90': int((v >= 90).sum())}
    S['event_percentiles'] = summ
    S['event_area_quintile_counts'] = {int(k): int(v) for k, v in E28.cls_quintile.value_counts().sort_index().items()}
    # hexbin background for the figure (physical units); written compactly
    A[['rgi_id', 'o2region', 'area_km2', 'relief', 'slope_deg', 'zmax_m', 'y_TE']].to_csv(f'{RES}/evaluation_geometry_background.csv.gz', index=False)
    # median relief and slope as functions of area (all evaluation glaciers; for display)
    eb = np.logspace(-1, 3.2, 22)
    cls = pd.cut(A.area_km2, eb)
    trend = A.groupby(cls, observed=True).agg(n=('relief', 'size'), area_med=('area_km2', 'median'),
                                              relief_q10=('relief', lambda s: s.quantile(.1)), relief_q50=('relief', 'median'), relief_q90=('relief', lambda s: s.quantile(.9)),
                                              slope_q10=('slope_deg', lambda s: s.quantile(.1)), slope_q50=('slope_deg', 'median'), slope_q90=('slope_deg', lambda s: s.quantile(.9))).reset_index(drop=True)
    trend[trend.n >= 30].to_csv(f'{RES}/geometry_size_trends.csv', index=False)

    # 5 reliability ----------------------------------------------------------------------------------------------
    P = P.merge(G[['rgi_id']], on='rgi_id', how='inner')
    assert len(P) == 132195 and P.had_event_2016_2025.sum() == 28
    rel = []
    S['top_decile_rate_ratio'] = {}
    for m in ('B0', 'B1', 'B2', 'FULL'):
        dec = np.minimum((P[f'pct_{m}'].values * 10).astype(int), 9)
        for k in range(10):
            q = dec == k
            o = int(P.had_event_2016_2025[q].sum()); e = float(P[f'p10_{m}'][q].sum())
            lo, hi = pois_ci(o)
            rel.append(dict(model=m, decile=k, glaciers=int(q.sum()), observed=o, expected=e, expected_uniform=28 * q.sum() / len(P),
                            obs_ci_low=float(lo), obs_ci_high=float(hi)))
        top = dec == 9
        a, b_ = int(P.had_event_2016_2025[top].sum()), int(P.had_event_2016_2025[~top].sum())
        n1, n0 = int(top.sum()), int((~top).sum()); N = a + b_
        rr = (a / n1) / (b_ / n0)
        plo = beta.ppf(.025, a, N - a + 1) if a > 0 else 0.0; phi = beta.ppf(.975, a + 1, N - a) if a < N else 1.0
        tr = lambda p: p * n0 / ((1 - p) * n1)
        S['top_decile_rate_ratio'][m] = {'events_top': a, 'glaciers_top': n1, 'events_rest': b_, 'glaciers_rest': n0, 'rate_ratio': rr,
                                         'exact_conditional_95': [float(tr(plo)), float(tr(phi))],
                                         'expected_top': float(P[f'p10_{m}'][top].sum()), 'expected_total': float(P[f'p10_{m}'].sum())}
    RL = pd.DataFrame(rel); RL.to_csv(f'{RES}/reliability_deciles.csv', index=False)
    S['expected_total_events'] = {m: float(P[f'p10_{m}'].sum()) for m in ('B0', 'B1', 'B2', 'FULL')}
    b2 = RL[RL.model == 'B2']
    S['B2_deciles'] = {'top_observed': int(b2.observed.iloc[9]), 'top_expected': float(b2.expected.iloc[9]),
                       'top_obs_over_exp': float(b2.observed.iloc[9] / b2.expected.iloc[9]),
                       'top_obs_over_exp_95': [float(b2.obs_ci_low.iloc[9] / b2.expected.iloc[9]), float(b2.obs_ci_high.iloc[9] / b2.expected.iloc[9])],
                       'lower_six_observed': int(b2.observed.iloc[:6].sum()), 'lower_six_expected': float(b2.expected.iloc[:6].sum())}

    # 6 held-out event level -------------------------------------------------------------------------------------
    H = pd.read_csv(f'{INP}/heldout_event_predictions.csv', dtype={'o2region': str})
    assert len(H) == 28
    f, h, h1 = H.pct_strict_B2_frozen * 100, H.pct_strict_B2_heldout * 100, H.pct_strict_B1_heldout * 100
    S['heldout_event_level'] = {
        'spearman_frozen_vs_heldout_B2': float(spearmanr(f, h).correlation),
        'median_abs_shift_pct_points': float(np.median(np.abs(h - f))), 'max_abs_shift_pct_points': float(np.max(np.abs(h - f))),
        'n_heldout_lower': int((h < f).sum()), 'n_heldout_higher': int((h > f).sum()),
        'n_ge90_frozen': int((f >= 90).sum()), 'n_ge90_heldout': int((h >= 90).sum()),
        'n_cross_90': int(((f >= 90) != (h >= 90)).sum()),
        'B2_minus_B1_heldout_median': float(np.median(h - h1)), 'n_B2_above_B1_heldout': int((h > h1).sum()),
        'n_ge90_B1_heldout': int((h1 >= 90).sum())}

    # 7 2026 cases -----------------------------------------------------------------------------------------------
    MP = pd.read_csv(f'{INP}/events_2026_mapped.csv')
    PR = json.load(open(f'{INP}/prospective_2026.json'))
    cases = {}
    B26 = A[A.y_TE == 0].copy()                                         # catalogue-based 2026 risk set (132,167)
    assert len(B26) == 132167
    for c in ('area_km2', 'relief', 'slope_deg', 'zmax_m'):
        B26[f'Q26_{c}'] = pct_strict(B26[c].values, B26.o2region.values)
    ids = {'A1_LangtangLirung': MP.set_index('event_id').loc['A1_LangtangLirung', 'rgi_id'],
           'A3_Suldenferner': MP.set_index('event_id').loc['A3_Suldenferner', 'rgi_id'],
           'A11_MuztaghAta2': MP.set_index('event_id').loc['A11_MuztaghAta2', 'rgi_id']}
    hum = [g for g, v in PR['ambiguous'][0]['candidates'].items() if isinstance(v, dict)]
    for k, g in list(ids.items()) + [(f'A9_Humantay_{g[-5:]}', g) for g in hum]:
        r = B26[B26.rgi_id == g].iloc[0]
        cases[k] = {'rgi_id': g, 'o2region': r.o2region, 'area_km2': float(r.area_km2), 'relief_m': float(r.relief), 'slope_deg': float(r.slope_deg),
                    'zmax_m': float(r.zmax_m), 'pct_area': float(r.Q26_area_km2), 'pct_relief': float(r.Q26_relief),
                    'pct_slope': float(r.Q26_slope_deg), 'pct_zmax': float(r.Q26_zmax_m), 'cenlon': float(r.get('cenlon', np.nan)) if 'cenlon' in r else None}
    gl = G.set_index('rgi_id')
    for k in cases:
        cases[k]['cenlon'] = float(gl.loc[cases[k]['rgi_id'], 'cenlon']); cases[k]['cenlat'] = float(gl.loc[cases[k]['rgi_id'], 'cenlat'])
    S['cases_2026'] = cases
    json.dump(S, open(f'{RES}/descriptive_analyses.json', 'w'), indent=1, default=float)
    print(json.dumps({k: S[k] for k in ('B2_deciles', 'top_decile_rate_ratio', 'heldout_event_level', 'size_dependence')}, indent=1, default=float))
    print(json.dumps(S['event_percentiles'], indent=0, default=float)[:3000])


if __name__ == '__main__':
    {'prepare': prepare, 'analyse': analyse}[sys.argv[1]]()
