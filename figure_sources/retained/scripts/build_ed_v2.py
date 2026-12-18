"""Extended Data source panels. Export map: ed2_events=ED Fig. 1, ed3_robustness=ED Fig. 2, ed1_nulls=ED Fig. 3."""
from v2_common import *
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

caps = {}
ND = J('null_diagnostics.json'); M = J('main.json'); SE = J('sensitivity.json'); SU = J('supp_v24.json'); T = test_events()

# ---------- ED1: calibration of the permutation tests on synthetic outcomes ----------
fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), gridspec_kw=dict(width_ratios=[1.35, 1]))
fig.subplots_adjust(left=.2, right=.98, bottom=.2, top=.83, wspace=.45)
ax = axes[0]
setups = [('N1', 'row', 'N1 · rows'), ('N2', 'row', 'N2 · rows'), ('N2', 'cond', 'N2 · conditional'), ('N3', 'row', 'N3 · rows'), ('N3', 'block', 'N3 · 50-km blocks')]
for y, (sc, kind, lab) in enumerate(setups):
    z = np.array([r[f'z_{kind}'] for r in ND['reps'] if r['scenario'] == sc and f'z_{kind}' in r])
    ax.scatter(z, np.full(z.size, y) + np.linspace(-.15, .15, z.size), s=12, color=BLUE, alpha=.75, zorder=3)
    s = ND['summary'][f'{sc}_{kind}']
    ax.errorbar(s['z_mean'], y, xerr=2 * s['z_se'], fmt='D', ms=4.5, color=ORANGE, capsize=2.5, lw=1.1, zorder=4)
    ax.text(1.02, y, f"{s['reject']}/{s['n']}", transform=blended_transform_factory(ax.transAxes, ax.transData), va='center', fontsize=7.6)
ax.axvline(0, ls='--', lw=.8, color=GRAY)
ax.set(yticks=range(len(setups)), yticklabels=[s[2] for s in setups], ylim=(len(setups) - .4, -.6), xlabel='z = (G − null mean) / null s.d.')
ax.text(1.02, 1.03, 'p ≤ 0.05', transform=ax.transAxes, fontsize=7.4, va='bottom')
clean(ax, 'x'); panel(ax, 'a', 'Standardized G')
ax = axes[1]
for sc, kind, col in [('N1', 'row', BLUE), ('N2', 'row', TEAL), ('N2', 'cond', ORANGE), ('N3', 'block', '#8C99A3')]:
    p = np.sort([r[f'p_{kind}'] for r in ND['reps'] if r['scenario'] == sc])
    ax.step(np.r_[0, p, 1], np.r_[0, np.arange(1, p.size + 1) / p.size, 1], where='post', color=col, lw=1.4, label=f'{sc} · {kind}')
ax.plot([0, 1], [0, 1], '--', color='#ADB7BE', lw=.9)
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Permutation p value', ylabel='Cumulative share of replicates')
ax.legend(frameon=False, fontsize=7, loc='lower right'); clean(ax); panel(ax, 'b', 'p-value distributions')
fig.text(.2, .015, '10 replicates per setting; limited precision for assessing calibration.', fontsize=7.1, color='#566673')
save(fig, 'ed1_nulls')
caption(caps, 'ed1_nulls', 'Calibration checks for the permutation tests using synthetic outcomes.',
        "Synthetic first-event outcomes were generated on the real covariates and risk sets, with expected event numbers matching the real windows "
        "(19, 7, 14 and 28), and analysed with the same pipeline as the real data (FULL versus B2, 99 permutations each). N1: outcome depends only on log area and "
        "population (the null hypothesis holds exactly for the tested block); N2: N1 plus a squared area term and a relief-by-slope interaction, which the "
        "linear baseline cannot represent; N3: N1 plus a spatially correlated random field (correlation length about 50 km) unrelated to any covariate. "
        "(a) Standardized observed G of each replicate (dots), mean ± 2 s.e. (diamonds) and the number of replicates with p ≤ 0.05. (b) Empirical distributions "
        "of p values; the diagonal is the uniform expectation. N1 row permutations rejected 1 of 10 replicates; N3 row and block permutations each rejected "
        "0 of 10. Under the misspecified baseline N2, row permutations rejected 1 of 10 and conditional permutations 3 of 10. These small samples do not "
        "establish calibration; the higher conditional rejection count under N2 suggests sensitivity to baseline misspecification.")

# ---------- ED2: all held-out events ----------
fig, ax = plt.subplots(figsize=(7.1, 5.8)); fig.subplots_adjust(left=.36, right=.8, bottom=.09, top=.9)
T = T.sort_values('pct_B2').reset_index(drop=True)
for y, r in T.iterrows():
    ax.plot([r.pct_B0 * 100, r.pct_B2 * 100], [y, y], color='#CCD5DC', lw=1.2, zorder=1)
    ax.scatter(r.pct_B0 * 100, y, s=16, color=MODEL_COLOR['B0'], zorder=2)
    ax.scatter(r.pct_B2 * 100, y, s=22, marker='D', color=MODEL_COLOR['B2'], zorder=3)
    ax.scatter(r.pct_FULL * 100, y, s=26, marker='|', color=ORANGE, zorder=4, lw=1.4)
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(1.03, y, f'{r.d_FULL_vs_B2:+.2f}', transform=tr, va='center', fontsize=6.9, color=ORANGE if r.d_FULL_vs_B2 > 0 else '#5B6B77')
import re as _re
labels = [f"{r['name'] if _re.search(r'(19|20)[0-9]{2}', str(r['name'])) else str(r['name']) + f' ({int(r.year)})'}"
          f"{' *' if r.seen_v1 else ''}{' †' if r.type == 'glacier detachment' else ''}" for _, r in T.iterrows()]
ax.set(yticks=range(len(T)), yticklabels=labels, ylim=(-.8, len(T) - .2), xlim=(0, 101), xticks=[0, 25, 50, 75, 90, 100], xlabel='Within-region percentile')
ax.tick_params(axis='y', labelsize=7)
ax.axvline(90, ls=':', lw=.8, color=GRAY)
ax.text(1.03, len(T) - .2, 'd', transform=blended_transform_factory(ax.transAxes, ax.transData), fontsize=7.6, va='bottom', fontweight='bold')
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=MODEL_COLOR['B0'], label='Population (B0)'),
                   Line2D([], [], marker='D', ls='', color=MODEL_COLOR['B2'], label='Geometry (B2)'),
                   Line2D([], [], marker='|', ls='', color=ORANGE, ms=8, mew=1.4, label='Full model')], loc='lower left', bbox_to_anchor=(-.02, 1.005),
          ncol=3, frameon=False, fontsize=7.2, columnspacing=1.0, handletextpad=.3)
clean(ax, 'x')
save(fig, 'ed2_events')
caption(caps, 'ed2_events', 'Within-region ranks of all 28 held-out events (2016–2025).',
        "Each row is a first-reported event glacier, ordered by its percentile under the geometry model B2. Grey circles: population baseline B0; blue "
        "diamonds: B2; orange ticks: full model. Numbers on the right are each event's contribution d to G of the full model over B2 (G is their mean, "
        f"{M['G']['all']:.3f}). * glacier examined by the researchers before the analysis; † low-angle glacier detachment. The dotted line marks the "
        "90th percentile.")

# ---------- ED3: robustness of the full-model increment ----------
fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.9)); fig.subplots_adjust(left=.32, right=.84, bottom=.1, top=.93, hspace=.62)
ax = axes[0]
rows = [('all', 'All (28)'), ('unseen', 'Not examined before (24)'), ('y2020', '2020–2025 (11)'), ('avalanche', 'Avalanches (23)')]
for y, (k, lab) in enumerate(rows):
    ax.plot([M['Gperm_mean'][k], M['Gperm_q95'][k]], [y, y], color=GRAY, lw=5, alpha=.75, solid_capstyle='butt')
    ax.scatter(M['G'][k], y, marker='D', s=28, color=ORANGE if M['p'][k] < .05 else '#5B6B77', zorder=3)
    ax.text(1.03, y, f"p = {M['p'][k]:.3f}", transform=blended_transform_factory(ax.transAxes, ax.transData), va='center', fontsize=7.3)
ax.axvline(0, ls='--', lw=.8, color=GRAY)
ax.set(yticks=range(4), yticklabels=[r[1] for r in rows], ylim=(3.6, -.6), xlim=(-.06, .12), xlabel='G, full model vs B2')
clean(ax, 'x'); panel(ax, 'a', 'Evaluation subsets')
ax = axes[1]
lab = {'eq_first_train': 'Earthquake-triggered\ntraining events removed', 'outline_after_train': 'Outline year at/after\nevent year removed',
       'loc_flag': 'Location–ID mismatch\nremoved', 'noid_near': 'Unmatched event within\n5 km removed'}
for y, (k, v) in enumerate(SE.items()):
    ax.plot([v['Gperm_mean']['all'], v['Gperm_q95']['all']], [y, y], color=GRAY, lw=5, alpha=.75, solid_capstyle='butt')
    ax.scatter(v['G']['all'], y, marker='D', s=28, color=ORANGE if v['p']['all'] < .05 else '#5B6B77', zorder=3)
    ax.text(1.03, y, f"p = {v['p']['all']:.3f}", transform=blended_transform_factory(ax.transAxes, ax.transData), va='center', fontsize=7.3)
ax.axvline(0, ls='--', lw=.8, color=GRAY)
ax.set(yticks=range(len(SE)), yticklabels=[lab[k].replace(chr(10), ' ') for k in SE], ylim=(len(SE) - .4, -.6), xlim=(-.06, .26), xlabel='G, full model vs B2')
ax.tick_params(axis='y', labelsize=7.6)
clean(ax, 'x'); panel(ax, 'b', 'Data-quality flags')
save(fig, 'ed3_robustness')
cu = SU['cuoga']
caption(caps, 'ed3_robustness', 'Sensitivity of the full-model increment over the geometry baseline.',
        "(a) Evaluation subsets sharing the main refits (999 within-region row permutations). (b) Re-analyses after removing flagged glaciers "
        "(199 permutations each): training event glaciers whose first event was earthquake-triggered or whose RGI outline year is the same as or later than the event year (removed from "
        "training only), and glaciers whose catalogue coordinates disagree with their RGI identifier or that lie within 5 km of an event without an RGI "
        "identifier (removed from all sets). Diamonds show observed G (orange for unadjusted p < 0.05); grey bars span the permutation-null mean to its 95th percentile. When the outline flag is applied, the baseline "
        "selects a much weaker penalty and the null mean rises to 0.13, so that G is not comparable with the other rows. The increment is also sensitive to the "
        f"penalty choice: removing a single training glacier (Cuoga, 2009) moves the cross-validated penalty of the full model from C = {cu['all_data']['C_FULL']:.4f} "
        f"to {cu['drop_cuoga_cv']['C_FULL']:.2f} and G from {cu['all_data']['G']:.3f} to {cu['drop_cuoga_cv']['G']:.3f}; with the penalty held at its "
        f"all-data value G is {cu['drop_cuoga_fixed_C']['G']:.3f}.")
write_captions(caps, 'ed_v2')
print('ED figures done')
