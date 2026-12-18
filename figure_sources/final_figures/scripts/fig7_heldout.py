"""Fig. 7: event-level ranks after excluding each event's region from training (a, b) and information-gain comparisons
with conditional region-bootstrap intervals (c). Inputs: heldout_event_predictions.csv and regional_summary.csv /
regional_aggregate.json (region-exclusion analysis of 3 November 2026; unchanged). No model is fitted by this script."""
from fig_common import *
from matplotlib.ticker import FixedLocator, NullFormatter

H = pd.read_csv(DATA / 'heldout_event_predictions.csv', dtype={'o2region': str})
R = pd.read_csv(DATA / 'regional_summary.csv', dtype={'region': str})
AG = J('regional_aggregate.json')
H = H.merge(R[['region', 'n_glaciers']], left_on='o2region', right_on='region', how='left')
assert len(H) == 28 and H.n_glaciers.notna().all()
quota = np.ceil(.1 * H.n_glaciers)
sh = {m: H[f'rank_{m}'] / H.n_glaciers * 100 for m in ('B1_heldout', 'B2_heldout', 'FULL_heldout', 'B2_frozen')}
cap = {m: H[f'rank_{m}'] <= quota for m in ('B1_heldout', 'B2_heldout', 'FULL_heldout', 'B2_frozen')}
assert cap['B2_frozen'].sum() == 18 and cap['B2_heldout'].sum() == 18 and cap['B1_heldout'].sum() == 14
assert (cap['B2_frozen'] == cap['B2_heldout']).all()
short = lambda s: str(s).replace(' (Dp-19)', '').replace('-2016', '').replace('-2019', '').replace('Mt. Rainier Volcano, ', 'Rainier ').replace(' glacier', '').replace(' Glacier', '')

f = plt.figure(figsize=(W2, 70 * MM))
lim = (.012, 130)


def scatter(ax, x, y, cx, cy, xl, yl, ann, stagger=None):
    ax.add_patch(plt.Rectangle((lim[0], lim[0]), 10 - lim[0], 10 - lim[0], fc='#FDE6D8', ec='none', zorder=0))
    ax.plot(lim, lim, color='#9AA1A8', ls=(0, (3, 2)), lw=.6, zorder=1)
    ax.axvline(10, color='#AEB8C1', lw=.55); ax.axhline(10, color='#AEB8C1', lw=.55)
    both, none = cx & cy, ~cx & ~cy
    ax.scatter(x[both], y[both], s=20, marker='D', color=HOT10, edgecolor='#7A1C06', lw=.5, zorder=3)
    ax.scatter(x[none], y[none], s=18, marker='D', facecolor='white', edgecolor='#6F7479', lw=.7, zorder=3)
    mix = ~(both | none)
    ax.scatter(x[mix], y[mix], s=24, marker='o', facecolor=GOLD, edgecolor='#6B4A00', lw=.5, zorder=4)
    for j, (i, (dx, dy, ha)) in enumerate(ann.items()):
        if stagger is not None:
            dy = stagger[j]
        ax.annotate(short(H.name_TE[i]), (x[i], y[i]), xytext=(dx, dy), textcoords='offset points', fontsize=5.6, ha=ha, va='center',
                    arrowprops={'arrowstyle': '-', 'lw': .45, 'color': '#6F7479', 'shrinkB': 2}, zorder=6)
    ax.set_xscale('log'); ax.set_yscale('log')
    t = [.1, 1, 10, 100]; tl = ['0.1', '1', '10', '100']
    ax.set(xlim=lim, ylim=lim, xticks=t, xticklabels=tl, yticks=t, yticklabels=tl, xlabel=xl, ylabel=yl)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(FixedLocator([v * 10 ** e for e in (-2, -1, 0, 1, 2) for v in range(2, 10)])); axis.set_minor_formatter(NullFormatter())
    clean(ax, 'both')


a = f.add_axes([.075, .215, .25, .643])
big = (sh['B2_heldout'] / sh['B2_frozen']).sort_values(ascending=False).index[:3].tolist()
ann_a = {big[0]: (-8, 8, 'right'), big[1]: (-16, -9, 'right'), big[2]: (-22, 9, 'right')}
scatter(a, sh['B2_frozen'], sh['B2_heldout'], cap['B2_frozen'], cap['B2_heldout'], 'Temporal B2: rank from top (% of region)',
        'Region-excluded B2 (% of region)', ann_a)
letter(a, 'a', fig_xy=(.006, .9))
a.text(.04, .96, '18 in the top 10% under both\n10 under neither', transform=a.transAxes, fontsize=6.0, va='top', color=DARK)
b = f.add_axes([.44, .215, .25, .643])
gain = (cap['B2_heldout'] & ~cap['B1_heldout'])
ann_b = {i: (16, 0, 'left') for i in H.index[gain | (~cap['B2_heldout'] & cap['B1_heldout'])]}
stag = [3, -6, -15, -24][:len(ann_b)]
order_b = sorted(ann_b, key=lambda q: -sh['B2_heldout'][q])
ann_b = {i: ann_b[i] for i in order_b}
scatter(b, sh['B1_heldout'], sh['B2_heldout'], cap['B1_heldout'], cap['B2_heldout'], 'Region-excluded B1: rank from top (% of region)',
        'Region-excluded B2 (% of region)', ann_b, stagger=stag)
letter(b, 'b', fig_xy=(.375, .9))
nb = int((sh['B2_heldout'] < sh['B1_heldout']).sum())
b.text(.04, .96, f'B2 ranks higher for {nb} of 28\ntop 10%: B1 {int(cap["B1_heldout"].sum())}, B2 {int(cap["B2_heldout"].sum())}', transform=b.transAxes,
       fontsize=6.0, va='top')
c = f.add_axes([.835, .215, .15, .643])
rows = [('frozen_B2_vs_B1', 'B2 vs B1,\ntemporal'), ('heldout_B2_vs_B1', 'B2 vs B1,\nregion-excluded'),
        ('heldout_B2_vs_frozen_B2', 'region-excluded\nvs temporal B2')]
for i, (k, lab) in enumerate(rows):
    g = AG['G'][k]; lo, hi = g['cluster_percentile_95_ci']
    colr = MID if k.startswith('heldout_B2_vs_frozen') else BLUE
    c.plot([lo, hi], [i, i], color=colr, lw=2.4, alpha=.3, solid_capstyle='butt'); c.scatter(g['G'], i, s=20, marker='D', color=colr, zorder=3)
    c.text(g['G'], i - .3, f"{g['G']:+.2f}", ha='center', va='bottom', fontsize=5.6, color=colr)
c.axvline(0, color='#8E959B', ls=(0, (1, 1.6)), lw=.7)
c.set(yticks=range(len(rows)), yticklabels=[r[1] for r in rows], ylim=(len(rows) - .5, -.7), xlim=(-.42, .75), xticks=[-.3, 0, .3, .6],
      xticklabels=['−0.3', '0', '0.3', '0.6'], xlabel='Gain (nats per event)')
clean(c, 'x'); letter(c, 'c', fig_xy=(.71, .9))
f.legend(handles=[Line2D([], [], marker='D', ls='', color=HOT10, mec='#7A1C06', ms=3.8, label='top 10% of its region under both rankings'),
                  Line2D([], [], marker='D', ls='', mfc='white', mec='#6F7479', ms=3.6, label='under neither'),
                  Line2D([], [], marker='o', ls='', color=GOLD, mec='#6B4A00', ms=4.0, label='under one ranking only')],
         loc='lower center', bbox_to_anchor=(.38, -.012), ncol=3, fontsize=5.8, handletextpad=.3, columnspacing=1.2)
save(f, 'Fig7')
pd.DataFrame({'name': H.name_TE, 'o2region': H.o2region, 'n_glaciers': H.n_glaciers, 'quota_10pct': quota,
              **{f'rank_share_pct_{m}': v for m, v in sh.items()}, **{f'captured_{m}': v for m, v in cap.items()}}).to_csv(OUT / 'Fig7_source_data.csv', index=False)
print('Fig7 written; largest drops:', [short(H.name_TE[i]) for i in big], '; B1->B2 changes:', [short(H.name_TE[i]) for i in ann_b])
