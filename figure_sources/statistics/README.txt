STATISTICAL FIGURE SOURCES

scripts/build_statistics_figures.py regenerates Fig2, Fig3, Fig6 and ED_Fig4 from
bundled frozen observations and model results. No model is fitted. Default
output is rendered/ here; GLACIER_FIGURE_OUTPUT overrides the destination.
Prefer the master build_all_figures.py runner at the package root.

The descriptive geometry plots were added after seeing the
original results. They add neither fitted models nor hypothesis tests. Rank
variables stored on [0,1] are displayed as percentiles on [0,100]. Selection at
nominal fraction f means displayed percentile >= 100(1-f); ties and finite
regional samples can change the actually selected fraction.

captions_and_methods.txt describes the figures; input_provenance.json records
original research input hashes. descriptive_summary.json and verification.json
preserve source-stage checks. The optional prepare_figure_data.py script can
extract new plot tables when the external research inputs are available:
  python scripts/prepare_figure_data.py --research-root /path/to/research --output-root /path/to/new-extraction
This extraction is unnecessary for figure reproduction and cannot rerun the
historical model fitting or reconstruct the dates of the original freeze.
