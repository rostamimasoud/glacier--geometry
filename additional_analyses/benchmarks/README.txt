SIMPLE-RANK BENCHMARKS

Fixed area, relief and equal-weight area-relief rankings compared with the frozen
B0/B1/B2/FULL models at identical within-region allocation budgets.

Reproduce using Python 3.10+ with numpy, pandas and matplotlib:

  python benchmark_rankings.py
  python benchmark_rankings.py --no-plot     (compute data only)
  python benchmark_rankings.py --plot-only   (regenerate figures from computed CSVs)

The script resolves all paths relative to itself and reads only the included data files.

INPUTS
  data/geometry_evaluation.csv.gz: glacier IDs, region, first-event label, static geometry.
  data/frozen_evaluation.csv.gz: same IDs, regions and labels, frozen probability predictions and original percentiles.

OUTPUTS
  results/capture_summary.csv: seven methods by four equal-allocation budgets, capture and conditional bootstrap bounds.
  results/paired_capture_differences.csv: B2 minus area, relief, fixed composite and B1, including discordant counts and paired conditional intervals.
  results/event_level_results.csv: each event/method/budget, selection, rank, score and strict-lower percentile.
  results/region_level_results.csv: each of 39 regions/method/budget, allocated slots, events, captured events and cutoff ties.
  results/region_population.csv: 39 regional population and event counts, including no-event regions.
  results/all_glacier_rankings.csv.gz: all 132,195 glaciers with scores and deterministic ranks.
  results/percentile_compatibility.csv: threshold allocations/capture compared with the equal-slot primary rule.
  results/tie_and_percentile_audit.csv: within-region ties and agreement of original stored versus recomputed model percentiles.
  results/conditional_cluster_bootstrap.npz: seed-fixed region draws, event denominators, capture fractions.
  results/summary.json: combined structured results and caveats.

FIGURES
  figures/Fig7.pdf, figures/Fig7.svg: vector exports. figures/Fig7.png: 1,200 dpi PNG.

INTERPRETATION
The primary budget selects ceil(0.10 * N_r) glaciers in every region, with identical ascending RGI ID tie-breaking for
all methods. All 39 regions are allocated slots; conditional uncertainty resamples the 14 event-containing regions jointly
across methods, with within-region events kept together and an event-weighted denominator recalculated for every draw.
These intervals are descriptive and do not establish fitting uncertainty, independent validation, causal inference or a
superiority test. B1 includes population, region and area; it is not the pure area rule.
