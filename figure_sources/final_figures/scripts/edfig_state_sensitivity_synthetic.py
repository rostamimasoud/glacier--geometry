"""Extended Data Figs. 1-3 (stored results only; no model is fitted).
ED Fig. 1: the full-model increment over geometry in evaluation subsets (a) and after data-quality removals (b).
ED Fig. 2: glacier-state increments (a), their glacier-bootstrap distribution (b), leave-one-out diagnostics (c) and
penalized standardized coefficients of B2 and FULL with bootstrap intervals (d).
ED Fig. 3: permutation diagnostics on synthetic outcomes (standardized G, a; p-value distributions, b).
Inputs: main.json, sensitivity.json, supp_v24.json, spatial.json, noib.json, groups.json, bootstrap.json, loo.json,
bootstrap_ladder.json, null_diagnostics.json."""
from fig_common import *
from matplotlib.transforms import blended_transform_factory as btf

M = J('main.json'); SE = J('sensitivity.json'); ND = J('null_diagnostics.json')
SU = J('supp_v24.json'); SP = J('spatial.json'); NI = J('noib.json'); GR = J('groups.json'); BO = J('bootstrap.json'); LO = J('loo.json')
BL = J('bootstrap_ladder.json')
assert BL['reproduction_mismatches'] == [] and BL['n_valid'] == 200
PT = PURPLE         # observed statistic of the full model (FULL colour)
NULLC = '#C9CFD4'

# ---------------------------------------------------------------------------------------------- ED Fig. 1
fig = plt.figure(figsize=(W2, 92 * MM))
ax = fig.add_axes([.33, .62, .52, .34])
rows = [('all', 'all events (28)'), ('unseen', 'not examined before (24)'), ('y2020', '2020–2025 (11)'), ('avalanche', 'avalanches (23)')]
for y, (k, lab) in enumerate(rows):
    ax.plot([M['Gperm_mean'][k], M['Gperm_q95'][k]], [y, y], color=NULLC, lw=3.4, solid_capstyle='butt')
    ax.scatter(M['G'][k], y, marker='D', s=20, color=PT, edgecolor='white', lw=.4, zorder=3)
    ax.text(1.03, y, f"p = {M['p'][k]:.3f}", transform=btf(ax.transAxes, ax.transData), va='center', fontsize=6.0)
ax.axvline(0, ls=(0, (1, 1.6)), lw=.7, color='#8E959B')
ax.set(yticks=range(4), yticklabels=[r[1] for r in rows], ylim=(3.6, -.6), xlim=(-.06, .12), xlabel='Gain of FULL over B2 (nats per event)')
clean(ax, 'x'); letter(ax, 'a', fig_xy=(.006, .95))
ax = fig.add_axes([.33, .12, .52, .34])
lab = {'eq_first_train': 'earthquake-triggered training events removed', 'outline_after_train': 'outline year at or after event year removed',
       'loc_flag': 'location–identifier mismatch removed', 'noid_near': 'unmatched event within 5 km removed'}
for y, (k, v) in enumerate(SE.items()):
    ax.plot([v['Gperm_mean']['all'], v['Gperm_q95']['all']], [y, y], color=NULLC, lw=3.4, solid_capstyle='butt')
    ax.scatter(v['G']['all'], y, marker='D', s=20, color=PT, edgecolor='white', lw=.4, zorder=3)
    ax.text(1.03, y, f"p = {v['p']['all']:.3f}", transform=btf(ax.transAxes, ax.transData), va='center', fontsize=6.0)
ax.axvline(0, ls=(0, (1, 1.6)), lw=.7, color='#8E959B')
ax.set(yticks=range(len(SE)), yticklabels=[lab[k] for k in SE], ylim=(len(SE) - .4, -.6), xlim=(-.06, .26), xlabel='Gain of FULL over B2 (nats per event)')
clean(ax, 'x'); letter(ax, 'b', fig_xy=(.006, .47))
save(fig, 'ED_Fig1')

# ---------------------------------------------------------------------------------------------- ED Fig. 2
one = lambda r: (r['G']['all'], r['Gperm_mean']['all'], r['Gperm_q95']['all'], r['p']['all'])
rows = [('all state: within-region rows', one(M), None), ('all state: 50-km blocks', one(SP['block']), None), ('all state: conditional', one(SP['cond']), None),
        ('without IceBoost variables', one(NI), None), ('bed: within-region rows', one(GR['B2_BED']), GR['holm']['B2_BED']),
        ('bed: conditional', one(SU['S3_bed_vs_B2_cond']), None), ('bed: quadratic baseline', one(SU['S2_bed_vs_B2Q_row']), None),
        ('climate: within-region rows', one(GR['B2_CLIM']), GR['holm']['B2_CLIM']), ('elevation change: within-region rows', one(GR['B2_DHDT']), GR['holm']['B2_DHDT'])]
f = plt.figure(figsize=(W2, 196 * MM))
a = f.add_axes([.34, .705, .42, .265])
for y, (lab_, (g, mu, q, p), holm) in enumerate(rows):
    a.plot([mu, q], [y, y], color=NULLC, lw=3.2, solid_capstyle='butt'); a.scatter(g, y, s=20, color=PT, marker='D', edgecolor='white', lw=.4, zorder=3)
    a.text(1.04, y, f'{p:.3f}' + (f' / {holm:.3f}' if holm is not None else ''), transform=btf(a.transAxes, a.transData), va='center', fontsize=6.0)
for y in [3.5, 6.5, 7.5]:
    a.axhline(y, color=LIGHT, lw=.6)
a.axvline(0, ls=(0, (1, 1.6)), color='#8E959B', lw=.7)
a.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows], ylim=(len(rows) - .4, -.65), xlim=(-.15, .25), xticks=[-.1, 0, .1, .2],
      xlabel='Incremental gain over B2 (nats per event)')
a.text(1.04, -1.05, 'p / Holm-adjusted p', transform=btf(a.transAxes, a.transData), fontsize=6.0, va='center', color=MID)
clean(a, 'x'); letter(a, 'a', fig_xy=(.006, .975))
b = f.add_axes([.085, .445, .37, .17]); G = np.sort(np.array([g for g in BO['G'] if g is not None and np.isfinite(g)]))
b.axvspan(BO['q025'], BO['q975'], color='#EEF1F4', zorder=0)
b.step(G, np.arange(1, len(G) + 1) / len(G) * 100, where='post', color=PT, lw=1.3)
b.axvline(0, color='#8E959B', ls=(0, (1, 1.6)), lw=.7); b.axvline(M['G']['all'], color=DARK, lw=.9)
for q in [BO['q025'], BO['q975']]:
    b.axvline(q, color='#9AA1A8', ls=(0, (2, 1.5)), lw=.7)
b.set(xlim=(-.45, .5), ylim=(0, 103), xticks=[-.4, -.2, 0, .2, .4], yticks=[0, 25, 50, 75, 100], xlabel='Gain of FULL over B2 (nats per event)',
      ylabel='Cumulative resamples (%)')
b.text(.97, .06, f"95% interval\n{BO['q025']:.2f} to {BO['q975']:.2f}", transform=b.transAxes, fontsize=5.9, va='bottom', ha='right')
clean(b); letter(b, 'b', fig_xy=(.006, .625))
c = f.add_axes([.64, .445, .34, .17]); reg = sorted(LO['leave_one_region'].items(), key=lambda kv: kv[1]['G'])
tr = np.array(list(LO['leave_one_train_glacier'].values())); te = np.array(LO['leave_one_test_event']['values'])
c.scatter([v['G'] for _, v in reg], np.full(len(reg), 2), marker='D', s=14, color=PT, zorder=3)
c.scatter(tr, np.full(len(tr), 1) + np.linspace(-.15, .15, len(tr)), marker='o', s=9, color='#93A0A8', alpha=.85, zorder=3)
c.scatter(te, np.linspace(-.15, .15, len(te)), marker='s', s=8, color='#B3BAC0', alpha=.85, zorder=3)
c.axvline(M['G']['all'], color=DARK, lw=.9); c.axvline(0, color='#8E959B', ls=(0, (1, 1.6)), lw=.7)
c.set(yticks=[0, 1, 2], yticklabels=['test event\n(28)', 'training glacier\n(40)', 'region\n(14)'], ylim=(-.5, 2.5), xlim=(-.15, .15), xticks=[-.1, 0, .1],
      xlabel='Gain after leaving one out (nats per event)')
c.text(.02, 1.0, f"{sum(v['G'] < 0 for _, v in reg)} of 14 region omissions give a negative gain", transform=c.transAxes, fontsize=5.9, va='bottom')
clean(c, 'x'); letter(c, 'c', fig_xy=(.52, .625))
names = [('log_pop50', 'population, 50 km (log)'), ('log_area', 'log area'), ('relief', 'relief'), ('slope_deg', 'mean slope'),
         ('zmax_m', 'maximum elevation'), ('bed_slope100_mean', 'mean bed slope'), ('bed_slope100_lower', 'lower-third bed slope'),
         ('H_max', 'maximum thickness'), ('T_term', 'terminus temperature'), ('warm20', '20-year warming trend'),
         ('dhdt_lvl', 'elevation-change rate'), ('dhdt_chg', 'change in that rate')]
groups = [(0, 0, 'Population'), (1, 4, 'Geometry'), (5, 7, 'Bed (IceBoost)'), (8, 9, 'Climate'), (10, 11, 'Elevation change')]
d = f.add_axes([.34, .05, .42, .3])
for i, (k, lab_) in enumerate(names):
    for mdl, off, colr, mk in (('B2', -.17, BLUE, 'D'), ('FULL', .17, PURPLE, '^')):
        if k not in BL['observed'][f'coef_{mdl}']:
            continue
        q = BL['summary'][f'coef_{mdl}'][k]; est = BL['observed'][f'coef_{mdl}'][k]
        d.plot([q['q025'], q['q975']], [i + off] * 2, color=colr, lw=1.0, alpha=.75)
        d.scatter(est, i + off, s=15, marker=mk, color=colr, zorder=3)
    q = BL['summary']['coef_FULL'][k]; est = BL['observed']['coef_FULL'][k]
    d.text(1.03, i, f"{est:+.2f} ({q['q025']:+.2f}, {q['q975']:+.2f})", transform=btf(d.transAxes, d.transData), va='center', fontsize=5.9,
           color=DARK if (q['q025'] > 0 or q['q975'] < 0) else '#8A939B')
for g0, g1, lab_ in groups:
    d.text(.012, (g0 + g1) / 2, lab_, transform=btf(f.transFigure, d.transData), va='center', ha='left', fontsize=6.2, color=MID, fontstyle='italic')
    if g0 > 0:
        d.axhline(g0 - .5, color=LIGHT, lw=.6)
d.axvline(0, ls=(0, (1, 1.6)), color='#8E959B', lw=.7)
d.set(yticks=range(len(names)), yticklabels=[n[1] for n in names], ylim=(len(names) - .45, -1.25), xlim=(-.55, 1.2), xticks=[-.5, 0, .5, 1],
      xlabel='Standardized coefficient (log-odds per training s.d.; penalized)')
d.text(1.03, -.85, 'FULL (95% interval)', transform=btf(d.transAxes, d.transData), va='center', fontsize=5.9, color=MID)
d.legend(handles=[Line2D([], [], marker='D', ls='-', lw=1.0, ms=3.4, color=BLUE, label='B2'),
                  Line2D([], [], marker='^', ls='-', lw=1.0, ms=3.6, color=PURPLE, label='FULL')], loc='lower right', fontsize=6.0, handlelength=1.6)
clean(d, 'x'); letter(d, 'd', fig_xy=(.006, .36))
save(f, 'ED_Fig2')

# ---------------------------------------------------------------------------------------------- ED Fig. 3
fig = plt.figure(figsize=(W2, 72 * MM))
ax = fig.add_axes([.15, .18, .45, .75])
setups = [('N1', 'row', 'N1, rows'), ('N2', 'row', 'N2, rows'), ('N2', 'cond', 'N2, conditional'), ('N3', 'row', 'N3, rows'), ('N3', 'block', 'N3, 50-km blocks')]
for y, (sc, kind, lb) in enumerate(setups):
    z = np.array([r[f'z_{kind}'] for r in ND['reps'] if r['scenario'] == sc and f'z_{kind}' in r])
    ax.scatter(z, np.full(z.size, y) + np.linspace(-.15, .15, z.size), s=9, color=SKY, edgecolor=BLUE, lw=.3, alpha=.85, zorder=3)
    s_ = ND['summary'][f'{sc}_{kind}']
    ax.errorbar(s_['z_mean'], y, xerr=2 * s_['z_se'], fmt='D', ms=3.6, color=DARK, capsize=2.0, lw=.9, zorder=4)
    ax.text(1.02, y, f"{s_['reject']}/{s_['n']}", transform=btf(ax.transAxes, ax.transData), va='center', fontsize=6.0)
ax.axvline(0, ls=(0, (1, 1.6)), lw=.7, color='#8E959B')
ax.set(yticks=range(len(setups)), yticklabels=[s[2] for s in setups], ylim=(len(setups) - .4, -.75), xlabel='Standardized gain, (G − null mean) / null s.d.')
ax.text(1.02, -.75, 'p ≤ 0.05', transform=btf(ax.transAxes, ax.transData), fontsize=5.9, va='center', color=MID)
clean(ax, 'x'); letter(ax, 'a', fig_xy=(.006, .93))
ax = fig.add_axes([.74, .18, .245, .75])
for sc, kind, colr, ls_ in [('N1', 'row', BLUE, '-'), ('N2', 'row', GREEN, (0, (4, 1.5))), ('N2', 'cond', ORANGE, '-'), ('N3', 'block', '#7D858C', (0, (1.2, 1.2)))]:
    p = np.sort([r[f'p_{kind}'] for r in ND['reps'] if r['scenario'] == sc])
    ax.step(np.r_[0, p, 1], np.r_[0, np.arange(1, p.size + 1) / p.size, 1], where='post', color=colr, lw=1.1, ls=ls_, label=f'{sc}, {kind}')
ax.plot([0, 1], [0, 1], color='#ADB7BE', lw=.7, ls=(0, (3, 2)))
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Permutation p value', ylabel='Cumulative share of replicates')
ax.legend(fontsize=5.8, loc='lower right', handlelength=2.0); clean(ax); letter(ax, 'b', fig_xy=(.668, .93))
save(fig, 'ED_Fig3')
print('ED_Fig1, ED_Fig2, ED_Fig3 written')
