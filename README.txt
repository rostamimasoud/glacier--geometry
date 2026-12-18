GLACIER GEOMETRY AND REPORTED GLACIER FAILURES: ANALYSIS AND FIGURE CODE

Code, stored numerical outputs and figure inputs for the study "Glacier geometry ranks reported failures within
regions" (Yang, Rostami, Fallah and Fu). The manuscript itself is not part of this repository.

CONTENTS
  WP7/                  first-event risk sets, time-window predictors, the regularized logistic models, permutation,
                        bootstrap, leave-one-out and sensitivity procedures, prediction freezing and the 2026 check
  WP6/                  upstream geometry, population, CHELSA, IceBoost and historical-activity processing and the
                        information-gain and permutation routines
  WP4/                  shared statistical helpers
  additional_analyses/  fixed geometry rules at matched screening budgets (benchmarks/) and prediction after excluding
                        each training region (regional_validation/)
  figure_sources/       figure code and inputs (core/, statistics/, retained/, final_figures/); see its README.txt
  Supplementary_Data/   Supplementary Data 1-12 of the paper, the tabular data that are not printed as tables
                        (CSV, one header row; see its README.txt)
  records/              registration and freeze records of the analysis, copied unchanged
  data_manifest.json    external derived inputs needed for full refitting (not redistributed)
  DATA_SOURCES.txt      public source datasets and their DOIs

QUICK START
  python -m pip install -r requirements-figures-2026-11-18.txt
  python figure_sources/final_figures/build_figures.py --output-dir rendered

Rendering the figures needs no model fitting or external data. Full model refits need the derived inputs listed in
data_manifest.json, placed under a directory given by the environment variable GLACIER_DATA_ROOT
(requirements.txt lists the analysis dependencies). Local absolute paths recorded in provenance files are shown as
<home>/ or <workspace>/ placeholders; numerical content is unchanged.
