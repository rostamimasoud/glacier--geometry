"""Fig. 4: reported first-event rates by glacier size and relief, rate exponents, joint geometry in physical
units and within-region percentiles with size-matched comparisons.
Inputs: rate_classes.csv, descriptive_analyses.json (conditional-likelihood fits; region x window strata), event_inventory.csv,
evaluation_geometry_background.csv.gz, geometry_size_trends.csv, evaluation_event_geometry_percentiles.csv.
Post hoc descriptive display; no model is fitted by this script."""
from fig_common import *
import cmcrameri.cm as cmc
from scipy.ndimage import gaussian_filter
from matplotlib.transforms import blended_transform_factory as btf

S = J('descriptive_analyses.json'); RM = S['rate_models']
BN = pd.read_csv(DATA / 'rate_classes.csv')
EV = pd.read_csv(DATA / 'event_inventory.csv', dtype={'o1region': str, 'o2region': str})
BG = pd.read_csv(DATA / 'evaluation_geometry_background.csv.gz', dtype={'o2region': str})
TRD = pd.read_csv(DATA / 'geometry_size_trends.csv')
PE = pd.read_csv(DATA / 'evaluation_event_geometry_percentiles.csv', dtype={'o2region': str})
assert len(BG) == 132195 and len(PE) == 28 and (EV.period == 'training').sum() == 40
TRN, TST = EV[EV.period == 'training'], EV[EV.period == 'evaluation']
C26 = {k: v for k, v in S['cases_2026'].items() if not k.startswith('A9')}

f = plt.figure(figsize=(W2, 206 * MM))
top, h1 = .962, .195
# ------------------------------------------------------------------------------------------------ a, b rates
def rate_panel(ax, var, xlab, model, col_name, unit_fmt, xlim, xticks, xticklabels):
    for per, colr, mk, dx in (('training', TRAIN, 'o', 1 / 1.07), ('evaluation', EVAL, 'D', 1.07)):
        d = BN[(BN.variable == var) & (BN.period == per)]
        x = d.median_value.values * dx; y = d.rate_per_1000_glacier_decades.values
        pos = d.events.values > 0
        ax.errorbar(x[pos], y[pos], yerr=[y[pos] - np.maximum(d.ci_low.values[pos], 1e-6), d.ci_high.values[pos] - y[pos]], fmt='none',
                    ecolor=colr, lw=.7, capsize=1.4, alpha=.8, zorder=3)
        ax.scatter(x[pos], y[pos], s=20, marker=mk, color=colr, edgecolor='white', lw=.4, zorder=4)
        if (~pos).any():
            ax.scatter(x[~pos], d.ci_high.values[~pos], s=22, marker='v', facecolor='white', edgecolor=colr, lw=.8, zorder=4)
        an = S['display_anchors'][f'{per}_{model}']
        xx = np.logspace(np.log10(xlim[0] * 1.15), np.log10(xlim[1] / 1.15), 50)
        ax.plot(xx, an['c_per_year'] * xx ** an['b'] * 1e4, color=colr, lw=1.0, alpha=.9, zorder=2)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set(xlim=xlim, ylim=(.003, 30), xlabel=xlab, xticks=xticks, xticklabels=xticklabels)
    ax.minorticks_off(); ax.set_yticks([.01, .1, 1, 10]); ax.set_yticklabels(['0.01', '0.1', '1', '10'])
    lines = []
    for per in ('training', 'evaluation'):
        c = RM[per][model]['coef'][col_name]
        lines.append(f"{unit_fmt} = {c['estimate']:.2f} ({c['profile_95'][0]:.2f}–{c['profile_95'][1]:.2f})")
    ax.text(.04, .97, lines[0], transform=ax.transAxes, fontsize=6.0, va='top', color=TRAIN)
    ax.text(.04, .885, lines[1], transform=ax.transAxes, fontsize=6.0, va='top', color=EVAL)
    clean(ax, 'both')

a = f.add_axes([.085, top - h1, .25, h1])
rate_panel(a, 'area_km2', 'Glacier area (km²)', 'area', 'logA', 'b', (.1, 200), [.1, 1, 10, 100], ['0.1', '1', '10', '100'])
a.set_ylabel('First reports per\n1,000 glacier-decades', labelpad=2)
xx = np.array([.15, 150]); an = S['display_anchors']['training_area']
ref = lambda A: an['c_per_year'] * 1e4 * A * .3          # slope-1 reference (rate proportional to area), offset for legibility
a.plot(xx, ref(xx), color='#9AA0A6', ls=':', lw=.9, zorder=1)
a.text(.5, ref(.5) * .5, r'$\propto$ area', fontsize=5.8, color='#7A8086', ha='left', va='top')
letter(a, 'a', fig_xy=(.006, top + .012))
b = f.add_axes([.405, top - h1, .25, h1])
rate_panel(b, 'relief', 'Glacier relief (m)', 'relief', 'logR', 'k', (130, 4500), [200, 500, 1000, 2000, 4000], ['200', '500', '1000', '2000', '4000'])
letter(b, 'b', fig_xy=(.355, top + .012))
f.legend(handles=[Line2D([], [], marker='o', ls='-', lw=1, color=TRAIN, mec='white', label='First reported 2000–2015 (40 events; 396,660 glacier-windows)'),
                  Line2D([], [], marker='D', ls='-', lw=1, color=EVAL, mec='white', label='First reported 2016–2025 (28 events; 132,195 glaciers)'),
                  Line2D([], [], marker='v', ls='', mfc='white', mec=EVAL, label='Upper 95% bound, class without events')],
         loc='upper center', bbox_to_anchor=(.5, top - h1 - .043), ncol=3, fontsize=5.9, handlelength=1.6, columnspacing=1.0, handletextpad=.4)
# ------------------------------------------------------------------------------------------------ c exponents
c = f.add_axes([.825, top - h1, .16, h1])
rows = [('Area alone', 'area', 'logA'), ('Relief alone', 'relief', 'logR'), ('Area | relief', 'area+relief', 'logA'),
        ('Relief | area', 'area+relief', 'logR'), ('Area | relief, pop.', 'area+relief+population', 'logA'),
        ('Relief | area, pop.', 'area+relief+population', 'logR')]
for i, (lab, mdl, col) in enumerate(rows):
    for per, colr, mk, off in (('training', TRAIN, 'o', -.14), ('evaluation', EVAL, 'D', .14)):
        q = RM[per][mdl]['coef'][col]
        c.plot(q['profile_95'], [i + off] * 2, color=colr, lw=1.0, alpha=.8)
        c.scatter(q['estimate'], i + off, s=14, marker=mk, color=colr, edgecolor='white', lw=.3, zorder=3)
c.axvline(0, color=GRAY, ls='--', lw=.7); c.axvline(1, color=GRAY, ls=':', lw=.7)
c.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows], ylim=(len(rows) - .45, -.55), xlim=(-.8, 4.5), xticks=[0, 1, 2, 3, 4],
      xlabel='Rate exponent (95% CI)')
c.tick_params(axis='y', labelsize=6.0)
for tl in c.get_yticklabels():
    if tl.get_text().startswith('Relief |'):
        tl.set_fontweight('bold'); tl.set_color(RED)
clean(c, 'x'); letter(c, 'c', fig_xy=(.67, top + .012))
for i in (1.5, 3.5):
    c.axhline(i, color=LIGHT, lw=.6)
# ------------------------------------------------------------------------------------------------ d, e joint geometry
h2 = .235; y2 = top - h1 - .112 - h2
hexes = []
def overlay(ax, xcol, ycol):
    ax.scatter(TRN.area_km2, TRN[ycol], s=14, marker='o', facecolor=TRAIN, edgecolor='white', lw=.4, zorder=5)
    ax.scatter(TST.area_km2, TST[ycol], s=14, marker='o', facecolor=EVAL, edgecolor='white', lw=.4, zorder=6)
    for k, v in C26.items():
        ax.scatter(v['area_km2'], v['relief_m'] if ycol == 'relief' else v['slope_deg'], s=60, marker='*',
                   facecolor='white' if k.startswith('A11') else '#FFD23F', edgecolor=CASE, lw=.6, zorder=7)

d = f.add_axes([.085, y2, .36, h2])
LEV = [1, 3, 10, 30, 100, 300, 1000, 3000]
DCM = colors.ListedColormap(cmc.bamako_r(np.linspace(.0, .88, 256)))
def density(xv, yv, xr, yr, nx, ny):
    H, xe, ye = np.histogram2d(xv, yv, bins=[np.linspace(*xr, nx + 1), np.linspace(*yr, ny + 1)])
    Hs = gaussian_filter(H, 1.1)
    return .5 * (xe[1:] + xe[:-1]), .5 * (ye[1:] + ye[:-1]), Hs.T
gx, gy, Hd = density(np.log10(BG.area_km2), np.log10(BG.relief), (-1, np.log10(1500)), (np.log10(9), np.log10(7000)), 70, 60)
hx = d.contourf(10 ** gx, 10 ** gy, np.clip(Hd, .5, None), levels=LEV, cmap=DCM, norm=colors.LogNorm(1, 6000), extend='max', zorder=0)
d.contour(10 ** gx, 10 ** gy, Hd, levels=LEV, colors='#3D4A2A', linewidths=.2, alpha=.5, zorder=1)
d.set_xscale('log'); d.set_yscale('log')
hexes.append(hx)
d.plot(TRD.area_med, TRD.relief_q50, color='#1F2A30', lw=1.0, zorder=4, label='Median of all glaciers')
d.plot(TRD.area_med, TRD.relief_q90, color='#1F2A30', lw=.9, ls='--', zorder=4, label='90th percentile')
d.plot(TRD.area_med, TRD.relief_q10, color='#1F2A30', lw=.9, ls='--', zorder=4)
overlay(d, 'area_km2', 'relief')
d.set(xlim=(.1, 1500), ylim=(9, 7000), xlabel='Glacier area (km²)', ylabel='Relief (m)', xticks=[.1, 1, 10, 100, 1000],
      xticklabels=['0.1', '1', '10', '100', '1000'], yticks=[10, 100, 1000], yticklabels=['10', '100', '1000'])
d.minorticks_off()
letter(d, 'd', fig_xy=(.006, y2 + h2 + .012))
e = f.add_axes([.555, y2, .335, h2])
gx2, gy2, Hd2 = density(np.log10(BG.area_km2), BG.slope_deg, (-1, np.log10(1500)), (0, 62), 70, 60)
hx2 = e.contourf(10 ** gx2, gy2, np.clip(Hd2, .5, None), levels=LEV, cmap=DCM, norm=colors.LogNorm(1, 6000), extend='max', zorder=0)
e.contour(10 ** gx2, gy2, Hd2, levels=LEV, colors='#3D4A2A', linewidths=.2, alpha=.5, zorder=1)
e.set_xscale('log')
hexes.append(hx2)
e.plot(TRD.area_med, TRD.slope_q50, color='#1F2A30', lw=1.0, zorder=4)
e.plot(TRD.area_med, TRD.slope_q10, color='#1F2A30', lw=.9, ls='--', zorder=4)
e.plot(TRD.area_med, TRD.slope_q90, color='#1F2A30', lw=.9, ls='--', zorder=4)
overlay(e, 'area_km2', 'slope_deg')
r_sl = S['size_dependence']['slope_deg']['pooled_within_region_rank_correlation_with_area']
e.text(.03, .04, f'within-region rank correlation with area: {r_sl:.2f}', transform=e.transAxes, ha='left', va='bottom', fontsize=6.0,
       bbox=dict(fc='white', ec='none', alpha=.75, pad=.8))
zi = e.inset_axes([.60, .55, .37, .40]); zi.set_zorder(10); zi.set_facecolor('white')
for col_, lab_, ls_, c_ in (('Q_slope_deg', 'within region', '-', '#7A8086'), ('Mquintile_slope_deg', 'size-matched', '-', EVAL)):
    v_ = np.sort(PE[col_].to_numpy()); zi.step(np.r_[0, v_, 100], np.r_[0, np.arange(1, 29) / 28 * 100, 100], where='post', color=c_, lw=1.0, ls=ls_, label=lab_)
zi.plot([0, 100], [0, 100], color=GRAY, ls='--', lw=.6)
zi.set(xlim=(0, 100), ylim=(0, 100), xticks=[0, 50, 100], yticks=[0, 50, 100])
zi.tick_params(labelsize=5.6, length=1.6, pad=1)
zi.set_xlabel('slope percentile', fontsize=5.8, labelpad=1); zi.set_ylabel('events (%)', fontsize=5.8, labelpad=1)
for s_ in zi.spines.values():
    s_.set_visible(True); s_.set_linewidth(.5); s_.set_color('#7A8288')
zi.legend(loc='upper left', fontsize=5.3, frameon=False, handlelength=1.2, borderaxespad=.2, labelspacing=.2)
e.set(xlim=(.1, 1500), ylim=(0, 62), xlabel='Glacier area (km²)', ylabel='Mean surface slope (°)', xticks=[.1, 1, 10, 100, 1000],
      xticklabels=['0.1', '1', '10', '100', '1000'], yticks=[0, 15, 30, 45, 60])
e.minorticks_off()
letter(e, 'e', fig_xy=(.475, y2 + h2 + .012))
cax = f.add_axes([.905, y2 + .02, .011, h2 - .04]); cb = f.colorbar(hx2, cax=cax); cb.set_label('Glaciers per grid cell (smoothed)', fontsize=6.0)
cb.ax.tick_params(labelsize=5.8, length=2); cb.outline.set_linewidth(.4)
f.legend(handles=[Line2D([], [], ls='', marker='o', ms=4.2, mfc=TRAIN, mec='white', label='Event glacier, 2000–2015'),
                  Line2D([], [], ls='', marker='o', ms=4.2, mfc=EVAL, mec='white', label='Event glacier, 2016–2025'),
                  Line2D([], [], ls='', marker='*', ms=7.5, mfc='#FFD23F', mec=CASE, label='2026 case'),
                  Line2D([], [], ls='', marker='*', ms=7.5, mfc='white', mec=CASE, label='2026 case, provisional'),
                  Line2D([], [], color='#1F2A30', lw=1, label='Median'), Line2D([], [], color='#1F2A30', lw=.9, ls='--', label='10th / 90th percentile')],
         loc='upper center', bbox_to_anchor=(.5, y2 - .04), ncol=6, fontsize=5.9, handletextpad=.3, columnspacing=1.0)
# ------------------------------------------------------------------------------------------------ f percentiles
h3 = .25; y3 = .05
g = f.add_axes([.225, y3, .63, h3])
rows = [('Area', 'Q_area_km2', False), ('Relief', 'Q_relief', False), ('Relief, size-matched', 'Mquintile_relief', True),
        ('Mean slope', 'Q_slope_deg', False), ('Mean slope, size-matched', 'Mquintile_slope_deg', True),
        ('Maximum elevation', 'Q_zmax_m', False), ('Maximum elevation, size-matched', 'Mquintile_zmax_m', True)]
from scipy.stats import gaussian_kde
FAM = {'area': TEAL, 'relief': RED, 'slope': GOLD, 'zmax': PURPLE}
fam = lambda col: 'area' if 'area' in col else 'relief' if 'relief' in col else 'slope' if 'slope' in col else 'zmax'
xs_ = np.linspace(0, 100, 401)
for i, (lab, col, matched) in enumerate(rows):
    vals = PE[col].to_numpy(); c = FAM[fam(col)]
    kde = gaussian_kde(np.r_[vals, -vals, 200 - vals], bw_method=.22)          # reflected at 0 and 100
    dens = kde(xs_); dens = dens / dens.max() * .42
    g.fill_between(xs_, i - dens, i, color=c, alpha=.28 if matched else .5, lw=0, zorder=2)
    g.plot(xs_, i - dens, color=c, lw=.6, zorder=2)
    jit = np.random.default_rng(31 + i).uniform(.10, .34, len(vals))
    g.scatter(vals, i + jit, marker='D' if matched else 'o', s=8, color=c, alpha=.9, edgecolor='white', lw=.25, zorder=3)
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    g.plot([q1, q3], [i, i], color=DARK, lw=2.2, solid_capstyle='butt', zorder=4)
    g.scatter(med, i, marker='o', s=20, color='white', edgecolor=DARK, lw=.9, zorder=5)
    hi = col.endswith('relief')
    g.text(103, i, f'{med:.1f}', va='center', fontsize=6.3, color=c, fontweight='bold' if hi else 'normal')
    g.text(116, i, f'{int((vals >= 50).sum())}/28', va='center', fontsize=6.3, color=c, fontweight='bold' if hi else 'normal')
g.text(103, -.95, 'median', fontsize=6.0, va='center', color=MID); g.text(116, -.95, '≥ 50th', fontsize=6.0, va='center', color=MID)
for yy in (.5, 2.5, 4.5):
    g.axhline(yy, color=LIGHT, lw=.6)
g.axvline(50, color=GRAY, ls=':', lw=.9)
g.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows], ylim=(len(rows) - .45, -.6), xlim=(-1.8, 101.8), xticks=[0, 25, 50, 75, 100],
      xlabel='Percentile among glaciers of the same region (size-matched: same region and within-region area quintile)')
g.tick_params(axis='y', labelsize=6.3)
for tl, (lab, col, matched) in zip(g.get_yticklabels(), rows):
    tl.set_color(FAM[fam(col)])
    if col.endswith('relief'):
        tl.set_fontweight('bold')
clean(g, 'x'); letter(g, 'f', fig_xy=(.006, y3 + h3 + .012))
save(f, 'Fig4')
print('Fig4 written')
