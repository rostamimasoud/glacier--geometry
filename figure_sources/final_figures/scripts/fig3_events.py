"""Fig. 3: within-region ranks of the 28 evaluation events under the population baseline (B0) and the geometry model (B2) (a),
with each event glacier's area (b) and relief (c) against the distribution of its own second-order region.
Inputs: test_events_v2.csv, evaluation_geometry_background.csv.gz. No model is fitted by this script."""
from fig_common import *
import re
from matplotlib.ticker import FixedLocator, NullFormatter

T = pd.read_csv(DATA / 'test_events_v2.csv'); T['type'] = T['type'].fillna('')
BG = pd.read_csv(DATA / 'evaluation_geometry_background.csv.gz', dtype={'o2region': str})
assert len(T) == 28 and len(BG) == 132195
T = T.merge(BG[['rgi_id', 'area_km2', 'relief']], on='rgi_id', how='left'); assert T.area_km2.notna().all()
T = T.sort_values('pct_B2').reset_index(drop=True)
q = BG.groupby('o2region').agg(a25=('area_km2', lambda s: s.quantile(.25)), a50=('area_km2', 'median'), a75=('area_km2', lambda s: s.quantile(.75)),
                               a90=('area_km2', lambda s: s.quantile(.9)), r25=('relief', lambda s: s.quantile(.25)), r50=('relief', 'median'),
                               r75=('relief', lambda s: s.quantile(.75)), r90=('relief', lambda s: s.quantile(.9)))
T = T.join(q, on='o2region')
T['r_B0'] = rank_from_top(T.pct_B0).clip(.01, 100); T['r_B2'] = rank_from_top(T.pct_B2).clip(.01, 100)
top10 = T.pct_B2 >= .9; top1 = T.pct_B2 >= .99
assert top10.sum() == 18 and top1.sum() == 7
B0C = COL['B0']
cls = lambda p_: (HOT1, '#5E0A06') if p_ >= .99 else ((HOT10, '#8A2A0A') if p_ >= .9 else ('white', BLUE))

f = plt.figure(figsize=(W2, 150 * MM))
y0, hh = .108, .81
a = f.add_axes([.262, y0, .40, hh])
n = len(T)
a.axvspan(10, 1, color='#FDE6D8', lw=0, zorder=0); a.axvspan(1, .007, color='#F9CDBF', lw=0, zorder=0)
for xv in (10, 1):
    a.axvline(xv, color='#AEB8C1', lw=.55, zorder=1)
for y, r in T.iterrows():
    a.plot([r.r_B0, r.r_B2], [y, y], color='#CBD3DA', lw=1.0, zorder=2, solid_capstyle='butt')
    a.scatter(r.r_B0, y, s=12, color=B0C, edgecolor='white', lw=.3, zorder=3)
    fc_, ec_ = cls(r.pct_B2)
    a.scatter(r.r_B2, y, s=22, marker='D', facecolor=fc_, edgecolor=ec_, lw=.7, zorder=4)
lab = [f"{r['name'] if re.search(r'(19|20)[0-9]{2}', str(r['name'])) else str(r['name']) + f' ({int(r.year)})'}"
       f"{' *' if r.seen_v1 else ''}{' †' if r.type == 'glacier detachment' else ''}" for _, r in T.iterrows()]
a.set_xscale('log')
a.set(yticks=range(n), ylim=(-.8, n + 1.6), xlim=(135, .007))
a.set_yticklabels(lab)
for tl, tp in zip(a.get_yticklabels(), top10):
    tl.set_color(DARK if tp else MID)
    if tp:
        tl.set_fontweight('bold')
a.xaxis.set_major_locator(FixedLocator([100, 10, 1, .1, .01])); a.set_xticklabels(['100', '10', '1', '0.1', '0.01'])
a.xaxis.set_minor_locator(FixedLocator([v * 10 ** e for e in (-3, -2, -1, 0, 1) for v in range(2, 10)])); a.xaxis.set_minor_formatter(NullFormatter())
a.set_xlabel('Rank from the top of the region (% of its glaciers)')
a.tick_params(axis='y', length=0, pad=3, labelsize=6.0)
a.text(3.16, n + .55, 'top 10%', ha='center', va='center', fontsize=5.9, color='#B23A0E')
a.text(.085, n + .55, 'top 1%', ha='center', va='center', fontsize=5.9, color=HOT1)
a.text(3.16, n - .25, '18 of 28', ha='center', va='center', fontsize=7.2, fontweight='bold', color='#B23A0E')
a.text(.085, n - .25, '7 of 28', ha='center', va='center', fontsize=7.2, fontweight='bold', color=HOT1)
a.spines['left'].set_visible(False)
a.legend(handles=[Line2D([], [], marker='o', ls='', color=B0C, ms=3.6, label='population baseline B0'),
                  Line2D([], [], marker='D', ls='', mfc=HOT1, mec='#5E0A06', ms=3.8, label='geometry model B2, top 1%'),
                  Line2D([], [], marker='D', ls='', mfc=HOT10, mec='#8A2A0A', ms=3.8, label='geometry model B2, top 1–10%'),
                  Line2D([], [], marker='D', ls='', mfc='white', mec=BLUE, ms=3.8, label='geometry model B2, below the top 10%')],
         loc='upper left', bbox_to_anchor=(.02, .985), bbox_transform=f.transFigure, ncol=1, fontsize=5.9, handletextpad=.25, labelspacing=.3)
letter(a, 'a', fig_xy=(.006, .962))


def geom(ax, lo, med, hi, p90, val, xlab, xlim, ticks, ticklabels):
    for y, r in T.iterrows():
        ax.plot([r[lo], r[hi]], [y, y], color='#DADFE3', lw=3.0, solid_capstyle='butt', zorder=1)
        ax.plot([r[med]] * 2, [y - .3, y + .3], color='#8E979E', lw=.7, zorder=2)
        ax.plot([r[p90]] * 2, [y - .32, y + .32], color='#4A545D', lw=.7, ls=(0, (1.2, .8)), zorder=2)
        fc_, ec_ = cls(r.pct_B2)
        ax.scatter(r[val], y, s=18, marker='D', facecolor=fc_, edgecolor=ec_, lw=.7, zorder=3)
    ax.set_xscale('log'); ax.minorticks_off()
    ax.set(yticks=range(n), yticklabels=[], ylim=(-.8, n + 1.6), xlim=xlim, xticks=ticks, xticklabels=ticklabels, xlabel=xlab)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    clean(ax, 'x')


b = f.add_axes([.70, y0, .135, hh])
geom(b, 'a25', 'a50', 'a75', 'a90', 'area_km2', 'Area (km²)', (.05, 300), [.1, 1, 10, 100], ['0.1', '1', '10', '100'])
letter(b, 'b', fig_xy=(.69, y0 + hh + .025))
c = f.add_axes([.855, y0, .135, hh])
geom(c, 'r25', 'r50', 'r75', 'r90', 'relief', 'Relief (m)', (60, 6000), [100, 1000], ['100', '1000'])
letter(c, 'c', fig_xy=(.845, y0 + hh + .025))
n_rel = int((T.relief[top10] > T.r90[top10]).sum()); n_area = int((T.area_km2[top10] > T.a90[top10]).sum())
for ax_, txt in ((b, f'{n_area} of 18 above\nregional 90th pct.'), (c, f'{n_rel} of 18 above\nregional 90th pct.')):
    ax_.text(.5, (n + .9) / (n + 2.4), txt, transform=ax_.transAxes, ha='center', va='center', fontsize=5.6, color=HOT1, linespacing=1.05)
f.legend(handles=[Line2D([], [], color='#DADFE3', lw=3.0, label='regional interquartile range'),
                  Line2D([], [], color='#8E979E', lw=.7, label='regional median'),
                  Line2D([], [], color='#4A545D', lw=.7, ls=(0, (1.2, .8)), label='regional 90th percentile')],
         loc='lower left', bbox_to_anchor=(.69, .0), ncol=2, fontsize=5.6, handlelength=1.5, columnspacing=.8, handletextpad=.3)
save(f, 'Fig3')
out = T[['rgi_id', 'name', 'year', 'o2region', 'pct_B0', 'pct_B2', 'r_B0', 'r_B2', 'area_km2', 'relief', 'a25', 'a50', 'a75', 'a90',
         'r25', 'r50', 'r75', 'r90']]
out.to_csv(OUT / 'Fig3_source_data.csv', index=False)
print('Fig3 written; top-decile events with relief / area above the regional 90th percentile:', n_rel, n_area,
      '; events below the top decile with area below the regional 90th percentile:', int(((~top10) & (T.area_km2 < T.a90)).sum()), 'of', int((~top10).sum()))
