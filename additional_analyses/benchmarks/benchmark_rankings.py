#!/usr/bin/env python3
"""Post hoc, fixed-budget screening comparisons; see plan.txt written before results.

Run: python benchmark_rankings.py [--plot-only | --no-plot]
Dependencies: numpy, pandas; matplotlib for figure exports.
All paths resolve relative to this file. No original research files are modified.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import platform
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
FIG = ROOT / 'figures'
SEED = 20261103
NBOOT = 20000
BUDGETS = [1, 5, 10, 20]
METHODS = ['AREA', 'RELIEF', 'COMPOSITE', 'B0', 'B1', 'B2', 'FULL']
MODELS = ['B0', 'B1', 'B2', 'FULL']
COMPARATORS = ['AREA', 'RELIEF', 'COMPOSITE', 'B1']
LABELS = {'AREA': 'Area only', 'RELIEF': 'Relief only',
          'COMPOSITE': 'Area + relief, fixed rule', 'B0': 'B0: population + region',
          'B1': 'B1: B0 + area', 'B2': 'B2: B1 + geometry',
          'FULL': 'FULL: B2 + state'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lower_percentile(frame, column):
    """Proportion of the region with a strictly smaller value, including ties."""
    sizes = frame.groupby('o2region')['rgi_id'].transform('size')
    return (frame.groupby('o2region')[column].rank(method='min') - 1) / sizes


def analyse():
    OUT.mkdir(exist_ok=True)
    # Round-trip float parsing preserves the precision of the frozen CSV values.
    g = pd.read_csv(ROOT / 'data/geometry_evaluation.csv.gz', float_precision='round_trip')
    f = pd.read_csv(ROOT / 'data/frozen_evaluation.csv.gz', float_precision='round_trip')
    keys = ['rgi_id', 'o2region', 'had_event_2016_2025']
    d = g.merge(f, on=keys, validate='one_to_one').sort_values('rgi_id').reset_index(drop=True)
    assert len(d) == len(g) == len(f) == 132195
    assert d.rgi_id.is_unique
    assert d.had_event_2016_2025.isin([0, 1]).all()
    assert int(d.had_event_2016_2025.sum()) == 28
    region_meta = d.groupby('o2region').agg(n_glaciers=('rgi_id', 'size'),
                                          n_events=('had_event_2016_2025', 'sum'))
    assert len(region_meta) == 39
    event_regions = region_meta.index[region_meta.n_events.gt(0)].tolist()
    assert len(event_regions) == 14
    cols = ['area_km2', 'relief_m'] + ['p10_' + m for m in MODELS]
    assert np.isfinite(d[cols].to_numpy()).all()
    assert d.area_km2.gt(0).all() and d.relief_m.ge(0).all()
    d['score_AREA'] = d.area_km2
    d['score_RELIEF'] = d.relief_m
    d['geometry_pct_area'] = lower_percentile(d, 'area_km2')
    d['geometry_pct_relief'] = lower_percentile(d, 'relief_m')
    # Sum exact strict-lower counts before division so mathematically equal
    # composites remain tied (separate float divisions could split equal sums).
    lower_area = (d.groupby('o2region').area_km2.rank(method='min') - 1).astype('int64')
    lower_relief = (d.groupby('o2region').relief_m.rank(method='min') - 1).astype('int64')
    n_region = d.o2region.map(region_meta.n_glaciers)
    d['score_COMPOSITE'] = (lower_area + lower_relief) / (2 * n_region)
    for method in MODELS:
        d['score_' + method] = d['p10_' + method]
    summary, regions, events, compat, ties = [], [], [], [], []
    selection = {}
    for method in METHODS:
        score = 'score_' + method
        ordered = d.sort_values(['o2region', score, 'rgi_id'],
                                ascending=[True, False, True], kind='mergesort')
        ranks = ordered.groupby('o2region').cumcount() + 1
        d['rank_' + method] = ranks.reindex(d.index)
        d['strictlower_pct_' + method] = lower_percentile(d, score)
        for region, group in d.groupby('o2region'):
            stored = group['pct_' + method] if method in MODELS else None
            actual = group['strictlower_pct_' + method]
            ties.append({'method': method, 'o2region': region, 'n_glaciers': len(group),
                         'unique_scores': int(group[score].nunique()),
                         'rows_in_score_ties': int(group[score].duplicated(keep=False).sum()),
                         'stored_vs_recomputed_percentile_n_different':
                         int((~np.isclose(stored, actual, rtol=0, atol=1e-12)).sum())
                         if stored is not None else None,
                         'stored_vs_recomputed_percentile_max_abs_difference':
                         float((stored - actual).abs().max()) if stored is not None else None})
        for budget in BUDGETS:
            n_region = d.o2region.map(region_meta.n_glaciers)
            # Exact integer form of ceil(budget * N_r / 100), avoiding float roundoff.
            slots = (budget * n_region + 99) // 100
            chosen = d['rank_' + method].le(slots)
            selection[(method, budget)] = chosen.to_numpy()
            captured = chosen & d.had_event_2016_2025.eq(1)
            summary.append({'method': method, 'label': LABELS[method], 'budget_percent': budget,
                            'allocated_glaciers': int(chosen.sum()),
                            'allocated_fraction': float(chosen.mean()),
                            'captured_events': int(captured.sum()), 'total_events': 28,
                            'capture_fraction': float(captured.sum() / 28),
                            'allocation_regions': 39, 'event_regions': 14})
            for region, group in d.groupby('o2region'):
                ids = group.index
                n = len(group)
                k = (budget * n + 99) // 100
                assert int(chosen.loc[ids].sum()) == k
                cutoff = group.loc[group['rank_' + method].eq(k), score].iloc[0]
                regions.append({'method': method, 'budget_percent': budget, 'o2region': region,
                                'n_glaciers': n, 'allocated_glaciers': k,
                                'n_events': int(group.had_event_2016_2025.sum()),
                                'captured_events': int(captured.loc[ids].sum()),
                                'cutoff_score': float(cutoff),
                                'n_tied_at_cutoff': int(group[score].eq(cutoff).sum()),
                                'n_selected_at_cutoff': int((group[score].eq(cutoff) & chosen.loc[ids]).sum())})
            for row in d.loc[d.had_event_2016_2025.eq(1)].itertuples():
                events.append({'rgi_id': row.rgi_id, 'o2region': row.o2region, 'method': method,
                               'budget_percent': budget, 'selected': int(chosen.loc[row.Index]),
                               'rank_descending': int(getattr(row, 'rank_' + method)),
                               'score': float(getattr(row, score)),
                               'strictlower_percentile': float(getattr(row, 'strictlower_pct_' + method))})
            definitions = [('recomputed_strictlower', d['strictlower_pct_' + method])]
            if method in MODELS:
                definitions.append(('original_stored_percentile', d['pct_' + method]))
            for definition, percentile in definitions:
                old_chosen = percentile.ge(1 - budget / 100)
                compat.append({'method': method, 'budget_percent': budget,
                               'percentile_definition': definition,
                               'allocated_glaciers': int(old_chosen.sum()),
                               'captured_events': int((old_chosen & d.had_event_2016_2025.eq(1)).sum()),
                               'equal_budget_selection_n_different': int((chosen != old_chosen).sum())})
    summary = pd.DataFrame(summary)
    regions = pd.DataFrame(regions)
    events = pd.DataFrame(events)
    compat = pd.DataFrame(compat)
    orig = compat.query("method == 'B2' and percentile_definition == 'original_stored_percentile'").set_index('budget_percent')
    assert orig.loc[10, 'captured_events'] == 18 and orig.loc[1, 'captured_events'] == 7
    assert orig.loc[10, 'allocated_glaciers'] == 13203
    assert summary.groupby('budget_percent').allocated_glaciers.nunique().eq(1).all()
    # Paired region-cluster bootstrap, conditional on fixed scores and this event-region set.
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(event_regions), size=(NBOOT, len(event_regions)))
    denominators = region_meta.loc[event_regions, 'n_events'].to_numpy()[draws].sum(axis=1)
    boot_rates = np.empty((NBOOT, len(BUDGETS), len(METHODS)))
    pairs = []
    for bi, budget in enumerate(BUDGETS):
        for mi, method in enumerate(METHODS):
            r = regions.query('method == @method and budget_percent == @budget').set_index('o2region')
            captured_by_region = r.loc[event_regions, 'captured_events'].to_numpy()
            boot_rates[:, bi, mi] = captured_by_region[draws].sum(axis=1) / denominators
            lower, upper = np.quantile(boot_rates[:, bi, mi], [.025, .975])
            mask = summary.method.eq(method) & summary.budget_percent.eq(budget)
            summary.loc[mask, 'conditional_cluster_interval_lower'] = lower
            summary.loc[mask, 'conditional_cluster_interval_upper'] = upper
        for comparator in COMPARATORS:
            left = selection[('B2', budget)]
            right = selection[(comparator, budget)]
            e = d.had_event_2016_2025.eq(1).to_numpy()
            left_only = int((left & ~right & e).sum())
            right_only = int((~left & right & e).sum())
            difference = boot_rates[:, bi, METHODS.index('B2')] - boot_rates[:, bi, METHODS.index(comparator)]
            low, high = np.quantile(difference, [.025, .975])
            pairs.append({'reference': 'B2', 'comparator': comparator, 'budget_percent': budget,
                          'capture_count_difference': left_only - right_only,
                          'capture_fraction_difference': (left_only - right_only) / 28,
                          'b2_only_events': left_only, 'comparator_only_events': right_only,
                          'both_capture_events': int((left & right & e).sum()),
                          'neither_capture_events': int((~left & ~right & e).sum()),
                          'conditional_cluster_interval_lower': float(low),
                          'conditional_cluster_interval_upper': float(high),
                          'bootstrap_replicates': NBOOT, 'bootstrap_seed': SEED,
                          'resampled_event_regions': len(event_regions)})
    pairs = pd.DataFrame(pairs)
    summary.to_csv(OUT / 'capture_summary.csv', index=False)
    regions.to_csv(OUT / 'region_level_results.csv', index=False)
    events.to_csv(OUT / 'event_level_results.csv', index=False)
    compat.to_csv(OUT / 'percentile_compatibility.csv', index=False)
    pd.DataFrame(ties).to_csv(OUT / 'tie_and_percentile_audit.csv', index=False)
    pairs.to_csv(OUT / 'paired_capture_differences.csv', index=False)
    region_meta.to_csv(OUT / 'region_population.csv')
    keep = keys + ['area_km2', 'relief_m', 'geometry_pct_area', 'geometry_pct_relief']
    keep += [c for c in d if c.startswith(('score_', 'rank_', 'strictlower_pct_'))]
    d[keep].to_csv(OUT / 'all_glacier_rankings.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    np.savez_compressed(OUT / 'conditional_cluster_bootstrap.npz',
                        event_regions=np.array(event_regions), draws=draws,
                        event_denominators=denominators, capture_fractions=boot_rates,
                        budgets_percent=np.array(BUDGETS), methods=np.array(METHODS))
    data = {'analysis_status': 'post hoc; 3 November 2026; no new independent data',
            'n_glaciers': len(d), 'n_events': 28, 'n_regions': 39, 'n_event_regions': 14,
            'primary_budget_percent': 10, 'secondary_budgets_percent': [1, 5, 20],
            'summary': summary.to_dict(orient='records'),
            'paired_differences': pairs.to_dict(orient='records'),
            'original_percentile_compatibility': compat.to_dict(orient='records'),
            'bootstrap': {'replicates': NBOOT, 'seed': SEED, 'unit': 'event-containing o2region',
                          'conditional_on': 'fixed scores and observed event-containing regions',
                          'training_uncertainty_included': False, 'independent_validation': False}}
    (OUT / 'summary.json').write_text(json.dumps(data, indent=2) + '\n')
    provenance = {'completed_utc': datetime.now(timezone.utc).isoformat(),
                  'python': sys.version, 'platform': platform.platform(),
                  'numpy': np.__version__, 'pandas': pd.__version__,
                  'script_sha256': sha(__file__),
                  'validation': ['132195 unique glaciers and 28 event glaciers',
                                 '39 allocated regions including 25 with no reported events',
                                 '14 event-containing regions resampled as clusters',
                                 'identical ceil(f*N_r) allocations for every method',
                                 'original B2 top10 18/28 and top1 7/28 reproduced',
                                 'original B2 top10 selects 13203 glaciers']}
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(summary.query('budget_percent == 10').to_string(index=False))
    print('\nPRIMARY PAIRED COMPARISONS\n' + pairs.query('budget_percent == 10').to_string(index=False))


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator
    FIG.mkdir(exist_ok=True)
    s = pd.read_csv(OUT / 'capture_summary.csv')
    p = pd.read_csv(OUT / 'paired_capture_differences.csv').query('budget_percent == 10').set_index('comparator')
    colors = {'AREA': '#A97921', 'RELIEF': '#31866A', 'COMPOSITE': '#76559C',
              'B0': '#777D82', 'B1': '#D38F71', 'B2': '#17619A', 'FULL': '#D55733'}
    markers = {'AREA': 'o', 'RELIEF': 's', 'COMPOSITE': '^', 'B0': 'x', 'B1': 'v', 'B2': 'D', 'FULL': 'P'}
    styles = {'AREA': '-', 'RELIEF': '-', 'COMPOSITE': '-', 'B0': ':', 'B1': '--', 'B2': '-', 'FULL': '-.'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'axes.labelsize': 8, 'axes.titlesize': 9,
                         'axes.linewidth': .7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'svg.fonttype': 'none', 'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=(7.28, 4.65))
    gs = fig.add_gridspec(1, 2, left=.085, right=.98, top=.82, bottom=.38,
                          width_ratios=[1.12, 1], wspace=.69)
    a, b = [fig.add_subplot(gs[0, i]) for i in range(2)]
    a.axvspan(9.55, 10.45, color='#EDF2F6', zorder=0)
    for method in ['B0', 'B1', 'AREA', 'RELIEF', 'COMPOSITE', 'FULL', 'B2']:
        z = s.query('method == @method').sort_values('budget_percent')
        a.plot(z.budget_percent, 100 * z.capture_fraction, color=colors[method],
               ls=styles[method], marker=markers[method], markersize=4.0,
               linewidth=1.4 if method == 'B2' else 1.05,
               markerfacecolor='white' if method in ['AREA', 'RELIEF', 'COMPOSITE'] else colors[method],
               markeredgewidth=.95, label=LABELS[method], zorder=4 if method == 'B2' else 3)
    a.set(xlim=(0, 21), ylim=(0, 100), xticks=BUDGETS,
          xlabel='Glaciers screened in each region (%)', ylabel='Reported events captured (%)')
    a.yaxis.set_major_locator(MultipleLocator(25))
    a.text(10.7, 92, 'Primary\nbudget', fontsize=7, color='#59636D', va='top')
    for idx, comparator in enumerate(COMPARATORS):
        row = p.loc[comparator]
        x = 100 * row.capture_fraction_difference
        lo = 100 * row.conditional_cluster_interval_lower
        hi = 100 * row.conditional_cluster_interval_upper
        b.plot([lo, hi], [idx, idx], color=colors[comparator], lw=1.8, solid_capstyle='round')
        b.scatter([x], [idx], marker='D', s=27, color=colors[comparator], zorder=5)
        b.text(57.5, idx, f'{int(row.capture_count_difference):+d}/28', fontsize=7.5, va='center', ha='right')
    b.axvline(0, color='#667078', ls='--', lw=.8, zorder=0)
    b.set(yticks=range(4), yticklabels=['Area only', 'Relief only', 'Fixed composite', 'B1: B0 + area'],
          ylim=(3.65, -.65), xlim=(-47, 61), xticks=[-40, -20, 0, 20, 40],
          xlabel='B2 capture minus comparator\n(percentage points)')
    b.text(.98, 1.015, 'Count difference', transform=b.transAxes, fontsize=6.8, ha='right', color='#59636D')
    for ax, letter, title in [(a, 'a', 'Matched-budget event capture'),
                              (b, 'b', 'Top-decile paired differences')]:
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='both', labelsize=7.5, width=.65, length=3)
        ax.grid(axis='y' if ax is a else 'x', color='#E9ECEF', lw=.6, zorder=-5)
        ax.text(-.16 if ax is a else -.42, 1.13, letter, transform=ax.transAxes,
                fontsize=11, fontweight='bold', va='bottom')
        ax.set_title(title, loc='left', pad=25, fontweight='bold', fontsize=8.5)
    handles = [Line2D([0], [0], color=colors[m], ls=styles[m], marker=markers[m],
                      markersize=4, linewidth=1.1,
                      markerfacecolor='white' if m in ['AREA', 'RELIEF', 'COMPOSITE'] else colors[m],
                      label=LABELS[m]) for m in METHODS]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.515, .09),
               ncol=3, frameon=False, fontsize=7, columnspacing=1.9, handlelength=2.5,
               labelspacing=.85)
    fig.text(.085, .045, '28 events | 39 allocation regions | 14 event-containing regions', fontsize=7, color='#59636D')
    fig.text(.98, .045, 'Post hoc comparison of frozen rankings', fontsize=7, color='#59636D', ha='right')
    for ext in ['pdf', 'svg']:
        fig.savefig(FIG / ('Fig7.' + ext))
    fig.savefig(FIG / 'Fig7.png', dpi=1200)
    fig.savefig(FIG / 'Fig7_preview.png', dpi=180)
    plt.close(fig)
    (FIG / 'figure_provenance.json').write_text(json.dumps({
        'created_utc': datetime.now(timezone.utc).isoformat(), 'matplotlib': matplotlib.__version__,
        'python': sys.version, 'script_sha256': sha(__file__),
        'capture_summary_sha256': sha(OUT / 'capture_summary.csv'),
        'paired_differences_sha256': sha(OUT / 'paired_capture_differences.csv'),
        'size_inches': [7.28, 4.65], 'png_dpi': 1200}, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if not args.plot_only:
        analyse()
    if not args.no_plot:
        plot()
