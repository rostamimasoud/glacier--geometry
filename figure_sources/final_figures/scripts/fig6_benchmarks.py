"""Fig. 6: event capture by fixed geometry rules and by the fitted models at identical regional screening budgets (a) and
paired B2-minus-comparator differences with conditional region-bootstrap intervals at every budget (b).
Inputs: benchmark_capture_summary.csv and benchmark_paired_differences.csv (stored outputs of the matched-budget
benchmark; 20,000 paired resamples of the 14 event-containing regions, seed 20261103). No model is fitted."""
from fig_common import *
from matplotlib.transforms import blended_transform_factory as btf

C = pd.read_csv(DATA / 'benchmark_capture_summary.csv'); D = pd.read_csv(DATA / 'benchmark_paired_differences.csv')
assert int(C[(C.method == 'B2') & (C.budget_percent == 10)].captured_events.iloc[0]) == 18
STY = {'RELIEF': ('relief only', RED, 's', '-'), 'AREA': ('area only', '#3B3F44', 'o', '-'),
       'COMPOSITE': ('area + relief rule', TEAL, '^', '-'), 'B2': ('B2 (fitted geometry)', BLUE, 'D', '-'),
       'FULL': ('FULL', COL['FULL'], 'P', LS['FULL']), 'B1': ('B1', COL['B1'], 'v', LS['B1']), 'B0': ('B0', COL['B0'], 'x', LS['B0'])}
f = plt.figure(figsize=(W2, 72 * MM))
a = f.add_axes([.07, .17, .45, .78])
a.axvspan(np.log10(10) - .04, np.log10(10) + .04, color='#FDE6D8', zorder=0)
ends = {}
for m, (lab, colr, mk, ls) in STY.items():
    d = C[C.method == m].sort_values('budget_percent')
    a.plot(np.log10(d.budget_percent), d.capture_fraction * 100, color=colr, ls=ls, lw=1.8 if m in ('B2', 'RELIEF') else 1.0, marker=mk,
           ms=4.0 if m != 'B0' else 4.4, mfc='white' if m in ('AREA', 'RELIEF', 'COMPOSITE') else colr, mec=colr, mew=.9, zorder=4 if m in ('B2', 'RELIEF') else 3)
    ends[m] = float(d.capture_fraction.iloc[-1] * 100)
hl = [Line2D([], [], color=STY[m][1], ls=STY[m][3], marker=STY[m][2], ms=3.6, lw=1.8 if m in ('B2', 'RELIEF') else 1.0,
             mfc='white' if m in ('AREA', 'RELIEF', 'COMPOSITE') else STY[m][1], mec=STY[m][1], label=STY[m][0]) for m in STY]
a.legend(handles=hl, loc='upper left', bbox_to_anchor=(.0, .93), ncol=2, fontsize=5.8, handlelength=2.2, labelspacing=.3, columnspacing=1.0)
r10 = {m: int(C[(C.method == m) & (C.budget_percent == 10)].captured_events.iloc[0]) for m in STY}
a.text(np.log10(10), 97, f'10% budget: relief {r10["RELIEF"]}, B2 {r10["B2"]}, area {r10["AREA"]} of 28', ha='center', va='bottom', fontsize=5.8,
       color=DARK)
a.set(xticks=np.log10([1, 5, 10, 20]), xticklabels=['1', '5', '10', '20'], xlim=(np.log10(.8), np.log10(25)), ylim=(0, 100),
      yticks=[0, 25, 50, 75, 100], xlabel='Glaciers selected in each region (%)', ylabel='Reported failures captured (%)')
sel = int(C[(C.method == 'B2') & (C.budget_percent == 10)].allocated_glaciers.iloc[0])
a.text(np.log10(10) + .05, 3, f'{sel:,} glaciers\nselected at 10%', fontsize=5.6, color=MID, va='bottom')
clean(a); letter(a, 'a', fig_xy=(.006, .955))
b = f.add_axes([.64, .24, .29, .71])
comps = ['AREA', 'RELIEF', 'COMPOSITE', 'B1']; budgets = [1, 5, 10, 20]
BM = {1: ('o', 'white'), 5: ('^', 'white'), 10: ('D', None), 20: ('s', 'white')}
for i, cmp_ in enumerate(comps):
    colr = STY[cmp_][1]
    for j, bud in enumerate(budgets):
        r = D[(D.comparator == cmp_) & (D.budget_percent == bud)].iloc[0]
        y = i + (j - 1.5) * .17
        b.plot([r.conditional_cluster_interval_lower * 100, r.conditional_cluster_interval_upper * 100], [y, y], color=colr, lw=1.0, alpha=.7)
        mk, fc = BM[bud]
        b.scatter(r.capture_fraction_difference * 100, y, s=18 if bud == 10 else 12, marker=mk, facecolor=fc or colr, edgecolor=colr, lw=.8, zorder=3)
    r10_ = D[(D.comparator == cmp_) & (D.budget_percent == 10)].iloc[0]
    b.text(1.03, i, f'{int(r10_.capture_count_difference):+d}/28', transform=btf(b.transAxes, b.transData), va='center', fontsize=6.0)
b.axvline(0, color='#8E959B', ls=(0, (1, 1.6)), lw=.7)
b.set(yticks=range(len(comps)), yticklabels=['area only', 'relief only', 'area + relief rule', 'B1'], ylim=(len(comps) - .45, -.62),
      xlim=(-42, 42), xticks=[-40, -20, 0, 20, 40], xlabel='B2 capture minus comparator (percentage points)')
b.text(1.03, -.62, 'at 10%', transform=btf(b.transAxes, b.transData), va='center', fontsize=5.8, color=MID)
b.text(-40, -.5, '← comparator captures more', fontsize=5.4, color=MID, va='center')
b.text(40, -.5, 'B2 captures more →', fontsize=5.4, color=MID, va='center', ha='right')
clean(b, 'x'); letter(b, 'b', fig_xy=(.545, .955))
h2 = [Line2D([], [], ls='', marker=BM[bd][0], mfc=BM[bd][1] or DARK, mec=DARK, ms=3.6, label=f'{bd}%') for bd in budgets]
b.legend(handles=h2, title='budget', loc='upper center', bbox_to_anchor=(.5, -.2), ncol=4, fontsize=5.8, handletextpad=.2, columnspacing=1.2,
         title_fontsize=5.8, alignment='left')
b.get_legend()._legend_box.align = 'left'
save(f, 'Fig6')
print('Fig6 written', r10)
