"""Fig. 2: a geometry ranking concentrates the reported failures of 2016-2025 in the top of each region.
a, capture curves (share of the 28 evaluation events among the highest-ranked glaciers of each region) with
glacier-bootstrap intervals at the 1% and 10% budgets; b, the 28 events by rank class for each model; c, information
gain of the nested models; d, observed and expected events by within-region decile of B2 with the top-decile rate ratio;
e, the geometry gain in evaluation subsets with permutation nulls.
Inputs: frozen predictions, main.json, supp_v24.json, bootstrap_ladder.json, reliability_deciles.csv,
descriptive_analyses.json. No model is fitted by this script."""
from fig_common import *
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.ticker import FixedLocator, NullFormatter

U = pd.read_csv(DATA / 'frozen_predictions.csv.gz', dtype={'o2region': str})
E = U[U.had_event_2016_2025.eq(1)]
assert len(U) == 132195 and len(E) == 28
M = J('main.json'); SU = J('supp_v24.json'); BL = J('bootstrap_ladder.json'); S = J('descriptive_analyses.json')
RL = pd.read_csv(DATA / 'reliability_deciles.csv')
L = {k: v['all'] for k, v in M['ladder'].items()}
assert abs(BL['observed']['G']['B2_vs_B0'] - L['B2_vs_B0']) < 1e-9 and BL['n_valid'] == 200 and BL['reproduction_mismatches'] == []
GS, CS10, CS1 = BL['summary']['G'], BL['summary']['capture10'], BL['summary']['capture1']
R = {k: np.sort(rank_from_top(E[f'pct_{k}'])) for k in MODELS}
cap10 = {k: int((E[f'pct_{k}'] >= .9).sum()) for k in MODELS}; cap1 = {k: int((E[f'pct_{k}'] >= .99).sum()) for k in MODELS}
assert cap10 == {'B0': 5, 'B1': 14, 'B2': 18, 'FULL': 18} and cap1['B2'] == 7 and cap1['B0'] == 0

fig = plt.figure(figsize=(W2, 126 * MM))
# ------------------------------------------------------------------------------------------- a: capture curves
a = fig.add_axes([.072, .55, .505, .41])
fx = np.logspace(np.log10(.02), 2, 600)
a.fill_between([7.0, 14.0], 0, 100, color='#FDE6D8', lw=0, zorder=0)
a.plot(fx, fx, color='#8E959B', lw=.7, ls=(0, (1, 1.6)), zorder=2)
a.text(55, 38, 'random\nranking', color='#7E868C', fontsize=5.6, ha='left', va='center', linespacing=1.0, path_effects=halo(w=2))
for k in ['B0', 'B1', 'FULL', 'B2']:
    x = np.r_[.02, R[k], 100]; y = np.r_[0, np.arange(1, 29) / 28 * 100, 100]
    a.step(x, y, where='post', color=COL[k], ls=LS[k], lw={'B2': 2.0, 'FULL': 1.0}.get(k, 1.1), zorder={'B2': 6}.get(k, 4))
for xv, lab in ((1, 'top 1%'), (10, 'top 10%')):
    a.axvline(xv, color='#BCC3C9', lw=.55, zorder=1)
    a.text(xv, 101.5, lab, ha='center', va='bottom', fontsize=5.9, color=MID)
for f, q, cap, models in ((10, CS10, cap10, ('B0', 'B2')), (1, CS1, cap1, ('B2',))):
    for k in models:
        xk = f / 1.13 if k == 'B0' else f
        a.plot([xk] * 2, [q[k]['q025'] * 100, q[k]['q975'] * 100], color=COL[k], lw=2.8, alpha=.28, solid_capstyle='butt', zorder=5)
        a.scatter(xk, cap[k] / 28 * 100, s={'B2': 34}.get(k, 18), marker=MARK[k], color=COL[k], edgecolor='white', lw=.6, zorder=8)
a.text(.035, .925, '18 of 28', transform=a.transAxes, fontsize=12, fontweight='bold', color=HOT1, va='center', ha='left')
a.text(.035, .815, 'reported failures of 2016–2025 were in the\ntop 10% of their region under B2; 7 in the top 1%', transform=a.transAxes,
       fontsize=6.2, color=DARK, va='center', ha='left', linespacing=1.15)
a.text(.035, .71, 'random ranking 2.8;  population baseline B0 5', transform=a.transAxes, fontsize=5.8, color=MID, va='center')
a.annotate('', xy=(9.3, 64.3), xytext=(2.6, 79.5), arrowprops=dict(arrowstyle='-|>', mutation_scale=6, lw=.6, color=HOT1,
                                                                    shrinkA=0, shrinkB=2, connectionstyle='arc3,rad=-.2'), zorder=9)
a.set_xscale('log')
a.xaxis.set_major_locator(FixedLocator([.1, 1, 10, 100])); a.set_xticklabels(['0.1', '1', '10', '100'])
a.xaxis.set_minor_locator(FixedLocator([v * 10 ** e for e in (-2, -1, 0, 1) for v in range(2, 10)])); a.xaxis.set_minor_formatter(NullFormatter())
a.set(xlim=(.02, 100), ylim=(0, 100), yticks=[0, 25, 50, 75, 100],
      xlabel='Glaciers selected from the top of each region (%)', ylabel='Reported failures captured (%)')
clean(a, 'y')
hl = [Line2D([], [], color=COL[k], ls=LS[k], lw={'B2': 2.0}.get(k, 1.1), label=NAME[k]) for k in MODELS]
a.legend(handles=hl, loc='upper left', bbox_to_anchor=(.025, .655), fontsize=5.8, handlelength=2.6, labelspacing=.3)
letter(a, 'a', fig_xy=(.006, .962))

# ------------------------------------------------------------------------------------------- b: events by rank class
b = fig.add_axes([.615, .55, .375, .41]); b.set(xlim=(0, 1), ylim=(0, 1)); b.axis('off')
C1, C10, CN = HOT1, HOT10, COOLN
ncol, nrow, sq, gap = 4, 7, .046, .010
hgt = sq * 1.55
x_start = [.035, .282, .529, .776]
y_base = .235
for j, k in enumerate(MODELS):
    n1, n10 = cap1[k], cap10[k] - cap1[k]
    cls = [C1] * n1 + [C10] * n10 + [CN] * (28 - n1 - n10)
    x0 = x_start[j]
    for i, cc in enumerate(cls):
        r, c = divmod(i, ncol)
        b.add_patch(FancyBboxPatch((x0 + c * (sq + gap), y_base + r * (hgt + gap)), sq, hgt,
                                   boxstyle='round,pad=0,rounding_size=0.007', fc=cc, ec='#C3C9CE' if cc == CN else 'none', lw=.35))
    top = y_base + nrow * (hgt + gap)
    w = ncol * sq + (ncol - 1) * gap
    hi = k == 'B2'
    b.text(x0 + w / 2, top + .075, k, ha='center', va='bottom', fontsize=7 if hi else 6.4, fontweight='bold', color=COL[k] if k != 'B0' else DARK)
    b.text(x0 + w / 2, top + .012, f'{cap10[k]}  |  {cap1[k]}', ha='center', va='bottom', fontsize=6.2 if hi else 6.0,
           color=HOT1 if hi else MID, fontweight='bold' if hi else 'normal')
    if hi:
        b.add_patch(FancyBboxPatch((x0 - .02, y_base - .022), w + .04, top + .16 - y_base, boxstyle='round,pad=0,rounding_size=0.016',
                                   fc='#FFF4EC', ec=HOT1, lw=.9, zorder=0))
for xx, cc, lab in ((.035, C1, 'top 1%'), (.27, C10, 'top 1–10%'), (.535, CN, 'below the top 10%')):
    b.add_patch(Rectangle((xx, .135), .032, .042, fc=cc, ec='#C3C9CE' if cc == CN else 'none', lw=.35))
    b.text(xx + .045, .156, lab, va='center', fontsize=5.8)
b.text(.035, .005, 'One square per reported failure (n = 28)\nNumbers: failures in the top 10%  |  top 1% (random ranking: 2.8  |  0.3)',
       fontsize=5.5, color=MID, va='bottom', linespacing=1.25)
letter(b, 'b', fig_xy=(.60, .962))

# ------------------------------------------------------------------------------------------- c: ladder of G
c = fig.add_axes([.072, .095, .215, .33])
cum = {'B0': (0, None), 'B1': (L['B1_vs_B0'], GS['B1_vs_B0']), 'B2': (L['B2_vs_B0'], GS['B2_vs_B0']), 'FULL': (L['FULL_vs_B0'], GS['FULL_vs_B0'])}
step = {'B1': 'B1_vs_B0', 'B2': 'B2_vs_B1', 'FULL': 'FULL_vs_B2'}
for i, k in enumerate(MODELS):
    g, ci = cum[k]
    if ci:
        c.plot([ci['q025'], ci['q975']], [i, i], color=COL[k], lw=2.6, alpha=.3, solid_capstyle='butt')
    c.scatter(g, i, s=32 if k == 'B2' else 20, marker=MARK[k], color=COL[k], edgecolor='white', lw=.5, zorder=3)
    if k in step:
        v = L[step[k]]; q = GS[step[k]]
        c.text(1.93, i, f'{v:+.2f}\n({q["q025"]:.2f} to {q["q975"]:.2f})', va='center', ha='left', fontsize=5.5, linespacing=1.05,
               color=BLUE if k == 'B2' else MID, fontweight='bold' if k == 'B2' else 'normal')
c.text(1.93, -.82, 'step gain', va='center', ha='left', fontsize=5.5, color=MID)
c.set(yticks=range(4), yticklabels=MODELS, ylim=(3.55, -1.05), xlim=(-.1, 1.9), xticks=[0, .5, 1, 1.5])
c.set_xticklabels(['0', '0.5', '1', '1.5'])
c.set_xlabel('Information gain over B0 (nats per event)')
c.spines['left'].set_bounds(-.35, 3.35)
clean(c, 'x')
letter(c, 'c', fig_xy=(.006, .452))

# ------------------------------------------------------------------------------------------- d: deciles
d = fig.add_axes([.47, .095, .235, .33]); r = RL[RL.model == 'B2'].reset_index(drop=True)
x = np.arange(1, 11)
d.axhline(2.8, color='#8E959B', ls=(0, (1, 1.6)), lw=.7, zorder=1)
d.text(1.0, 3.5, 'random 2.8', fontsize=5.5, color=MID, va='bottom')
DC = plt.get_cmap('YlOrRd')(np.linspace(.25, .95, 10))
for xi, lo_, hi_, cc in zip(x, r.obs_ci_low, r.obs_ci_high, DC):
    d.plot([xi, xi], [lo_, hi_], color=cc, lw=2.6, alpha=.45, solid_capstyle='butt', zorder=2)
d.plot(x, r.expected, '-', color=DARK, lw=.7, zorder=3)
d.scatter(x, r.expected, s=11, marker='o', facecolor='white', edgecolor=DARK, lw=.6, zorder=5)
d.scatter(x, r.observed, s=[18] * 9 + [40], marker='o', c=DC, edgecolor='#6B1E12', lw=.4, zorder=6)
bd = S['B2_deciles']; RR = S['top_decile_rate_ratio']['B2']
d.text(9.45, bd['top_observed'], f"{bd['top_observed']}", ha='right', va='center', fontsize=8, fontweight='bold', color=HOT1)
d.text(.04, .97, f"top decile: {bd['top_observed']} observed, {bd['top_expected']:.1f} expected\n"
                 f"rate ratio {RR['rate_ratio']:.1f} ({RR['exact_conditional_95'][0]:.1f}–{RR['exact_conditional_95'][1]:.1f})",
       transform=d.transAxes, va='top', fontsize=5.6, linespacing=1.2)
d.set(xticks=x, xlim=(.4, 10.6), ylim=(0, 31), yticks=[0, 10, 20, 30],
      xlabel='Within-region decile of B2 (10 = highest)', ylabel='Reported failures, 2016–2025')
d.legend(handles=[Line2D([], [], marker='o', ls='', color=HOT10, mec='#6B1E12', mew=.4, ms=3.8, label='observed (95% CI)'),
                  Line2D([], [], marker='o', ls='-', color=DARK, mfc='white', ms=3, lw=.7, label='expected from B2')],
         loc='upper left', bbox_to_anchor=(0, .80), fontsize=5.6, handlelength=1.6, labelspacing=.25)
clean(d, 'y')
letter(d, 'd', fig_xy=(.385, .452))

# ------------------------------------------------------------------------------------------- e: subsets
e = fig.add_axes([.83, .095, .16, .33]); SS = SU['S1_geometry_B2_vs_B0']
subs = [('all', 'all events\n(28)'), ('unseen', 'not examined\nbefore (24)'), ('y2020', '2020–2025\n(11)'), ('avalanche', 'avalanches\n(23)')]
for i, (k, label) in enumerate(subs):
    e.plot([SS['Gperm_mean'][k], SS['Gperm_q95'][k]], [i, i], color='#B9C0C6', lw=3.0, solid_capstyle='butt')
    e.scatter(SS['G'][k], i, s=26, color=BLUE, marker='D', edgecolor='white', lw=.5, zorder=3)
    e.text(SS['G'][k], i - .3, f"{SS['G'][k]:.2f}", ha='center', va='bottom', fontsize=5.6, color=BLUE)
e.axvline(0, color='#8E959B', ls=(0, (1, 1.6)), lw=.7)
e.set(yticks=range(4), yticklabels=[s_[1] for s_ in subs], ylim=(3.55, -.8), xlim=(-.2, 1.65), xticks=[0, .5, 1, 1.5])
e.set_xticklabels(['0', '0.5', '1', '1.5'])
e.set_xlabel('Gain of B2 over B0\n(nats per event)')
clean(e, 'x')
letter(e, 'e', fig_xy=(.735, .452))
save(fig, 'Fig2')
print('Fig2 written', {k: (cap10[k], cap1[k]) for k in MODELS})
