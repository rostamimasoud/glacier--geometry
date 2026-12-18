ADDITIONAL ANALYSES

Two analyses using the existing historical catalogue: fixed geometry rules at matched
screening budgets (benchmarks/) and prediction after excluding each training region
(regional_validation/).

CONTENTS
  benchmarks/
    Fixed area, relief and equal-weight area-relief rankings compared with the frozen
    B0/B1/B2/FULL models at identical within-region allocation budgets.
    benchmark_rankings.py is the analysis script; data/ holds the two compressed inputs;
    results/ holds all glacier ranks, event and region summaries, and paired differences.
    Generated figures map to manuscript Fig. 7.
  regional_validation/
    Temporal models trained with each region entirely excluded, covering all 39 regions.
    folds/ holds the fitting and inner selection records. predictions_fixed.csv.gz is the
    frozen prediction table without outcomes; evaluation_labels.csv.gz makes saved-prediction
    evaluation self-contained. evaluate_regional_validation.py evaluates the saved predictions
    without fits; plot_regional_validation.py renders the comparison. Generated figures map
    to manuscript Fig. 8.

REPRODUCE THE TABLES AND FIGURES WITHOUT REFITTING

  python additional_analyses/benchmarks/benchmark_rankings.py
  python additional_analyses/regional_validation/evaluate_regional_validation.py
  python additional_analyses/regional_validation/plot_regional_validation.py

The benchmark uses its own bundled inputs. The regional evaluator also reads
figure_sources/statistics/data/frozen_evaluation.csv.gz. No external raw-data archive is
needed for these operations. Numerical dependencies are NumPy and pandas; plotting also
needs Matplotlib.

OPTIONAL FULL REGIONAL REFITTING

run_regional_validation.py is supplied for a fresh reanalysis. It requires the separate
study-specific model inputs listed in the parent data_manifest.json: WP6/units.csv;
WP6/cov/climate_pop_dhdt.csv, chelsa_tterm.csv, iceboost_stats.csv, iceboost_scale.csv;
WP7/cov/cov_windows_v2.csv; WP7/catalog_v2/labels_v2.csv. These inputs are not bundled here.
Set GLACIER_DATA_ROOT to the separate data root and use a new output directory:

  export GLACIER_DATA_ROOT=/absolute/path/to/glacier-data
  python additional_analyses/regional_validation/run_regional_validation.py prepare --out /absolute/path/to/new-analysis
  python additional_analyses/regional_validation/run_regional_validation.py run --out /absolute/path/to/new-analysis --jobs 2
  python additional_analyses/regional_validation/evaluate_regional_validation.py --out /absolute/path/to/new-analysis

Copy plot_regional_validation.py into the new-analysis directory before plotting, because it
reads tables next to itself.
