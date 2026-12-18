MANUSCRIPT FIGURES AND THE DESCRIPTIVE ANALYSES BEHIND THEM (18 November 2026)

This directory renders every figure of the manuscript (Fig. 1-7, Extended Data Fig. 1-3) from stored inputs and contains
the descriptive analyses. No figure script fits a statistical model.

FIGURES (file = printed number)
  Fig1     a: Langtang Lirung Glacier (RGI2000-v7.0-G-15-05732) on the Copernicus GLO-30 DEM with its RGI 7.0 outline and the
           model descriptors, inset with the surface and IceBoost bed along the lowest third of a central flow path;
           b: predictors of the four nested models with their top-10% counts; c: ranking of the nine 2016-2025 failures
           among the 1,747 glaciers of the European Alps (region 11-01) under B0 and B2; d: study glaciers and events
           (Equal Earth, Alps and High Mountain Asia insets); e: event windows and predictor information periods (fig1_overview.py)
  Fig2     capture curves with bootstrap intervals (headline: 18 of 28 in the regional top 10%), events by rank class,
           information-gain ladder, observed and expected events by decile with the top-decile rate ratio, evaluation
           subsets (fig2_main.py)
  Fig3     ranks of the 28 evaluation events (rank from the top of each region, logarithmic) with each glacier's area and
           relief against its region (fig3_events.py)
  Fig4     first-report rates by area and relief, rate exponents, joint geometry as smoothed density contours with a
           size-matched slope inset, within-region and size-matched percentiles (fig4_scaling.py)
  Fig5     2026 check: global ranks; the four cases on grey Sentinel-2 imagery blended with a GLO-30 hillshade, assigned
           glacier in blue and neighbours in pale blue (RGI 7.0 outlines); frozen ranks and geometry (fig5_2026.py)
  Fig6     fixed geometry rules versus fitted models at equal screening budgets (fig6_benchmarks.py)
  Fig7     event ranks after excluding each region from training and information-gain comparisons (fig7_heldout.py)
  ED_Fig1  sensitivity of the state increment to subsets and data-quality flags; ED_Fig2 state-predictor increments,
           bootstrap, leave-one-out and coefficients; ED_Fig3 synthetic-outcome diagnostics
           (edfig_state_sensitivity_synthetic.py)
Style (scripts/fig_common.py): 180 mm wide, Arial 5.5-7 pt, 8 pt bold lowercase panel letters, no titles inside figures;
blue for 2000-2015 and red for 2016-2025 events, warm colours for top-ranked glaciers, framed world maps on dark shaded relief,
hypsometric terrain in Fig. 1a, raincloud panels in Fig. 4f, Crameri scientific colour maps; editable text in PDF/SVG,
PNG at 1,200 dpi (Fig5 at 600 dpi because it is dominated by satellite imagery).

REGENERATE
  python build_figures.py --output-dir /path/to/output        (about 25 s)
Environment used for the delivered files: Python 3.12.16, NumPy 2.2.6, pandas 2.3.3, Matplotlib 3.11.2, SciPy 1.13.1,
cartopy 0.26.0, rasterio 1.5.2, geopandas 1.2.0, shapely 2.2.0, pyproj 3.8.0, scikit-image 0.26.0, cmcrameri 1.10,
Pillow 13.0.0 (list: ../../requirements-figures-2026-11-18.txt). Two complete runs gave byte-identical PDF, SVG, PNG and
source-data files.

EXTERNAL MAP INPUTS (data/external; all anonymous, open licences; record in the prepare script)
  python prepare_external_inputs.py       downloads them again
  - Copernicus GLO-30 DEM windows around the four 2026 cases (AWS open-data bucket copernicus-dem-30m). Licence notice:
    produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018 provided
    under COPERNICUS by the European Union and ESA; all rights reserved.
  - RGI 7.0 outlines around the same sites from the GLIMS web feature service (CC BY 4.0).
  - Natural Earth 1:50m grey shaded relief, land, coastline and lake polygons (public domain).
  The Sentinel-2 crops, frozen 2026 records and the IceBoost grid of Fig1a are read from ../core/data; the predictor values
  printed in Fig1a are in data/fig1a_case.json (GLACIER_DATA_ROOT=/path python analysis/extract_fig1a_case.py).

DESCRIPTIVE ANALYSES (analysis/)
  FIGURE_OUTPUT=/path python analysis/descriptive_analyses.py analyse
      reads data/ and reproduces descriptive_analyses.json, rate_classes.csv, reliability_deciles.csv,
      evaluation_event_geometry_percentiles.csv, geometry_size_trends.csv, event_inventory.csv and
      evaluation_geometry_background.csv.gz byte for byte: rate classes with exact Poisson intervals; log-linear rate
      models within region-by-window strata (conditional likelihood) with profile-likelihood intervals and 2,000
      region-cluster bootstrap resamples (seed 20261109); size-matched percentiles; decile comparison of observed and
      expected events; exact top-decile rate ratios; event-level comparisons of the region-held-out predictions.
  GLACIER_DATA_ROOT=/path python analysis/descriptive_analyses.py prepare
      rebuilds the input tables from the external derived data listed in ../../data_manifest.json.
  GLACIER_DATA_ROOT=/path FIGURE_OUTPUT=/path python analysis/bootstrap_ladder.py 200
      refits B0, B1, B2 and FULL in the 200 stored glacier-level Poisson bootstrap resamples (seeds (20261014, 7, r))
      and checks every FULL-vs-B2 value against ../statistics/data/bootstrap.json (all 200 identical in the executed run).
  These analyses were run in the base environment (Python 3.12.7, NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.1).

DATA
  data/ holds the inputs and stored outputs used by the figures (stored results of the registered analysis, the frozen
  predictions, the matched-budget and region-exclusion outputs, the outputs of the two analysis scripts and external/).
  source_data/ holds per-event source tables for Fig. 3 and Fig. 7 and the spatial provenance of Fig. 5.

All quantities describe reported first events in an observer-based catalogue; they do not separate physical
susceptibility from detectability and are not causal effects.
