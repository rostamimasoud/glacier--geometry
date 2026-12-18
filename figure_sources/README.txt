FIGURE SOURCES

Run ../build_all_figures.py with Python 3.12. The README at the package root lists
printed figure labels versus stable asset names. All nine figures regenerate
from the data bundled here; no models are refitted or downloaded.

core/: Fig1 and Fig4 (study design and retrospective 2026 map panels).
statistics/: Fig2, Fig3, Fig6 and ED_Fig4 (evaluation and descriptive checks).
retained/: ED_Fig1, ED_Fig2 and ED_Fig3 (all events, sensitivity, synthetic nulls).

Each scripts/ directory uses its sibling data/ directory. The environment
variable GLACIER_FIGURE_OUTPUT redirects all generated figures and diagnostics.
The master runner sets it automatically and disables bytecode caches.

Scientific data values were preserved. Portability changes redirect outputs,
rename the immutable IceBoost input directory from iceboost_cache to
iceboost_grids, and map three retained source names to manuscript asset names.
The statistical extraction script now requires --output-root for its generated
input copy so an extraction cannot silently overwrite the distributed inputs.
The displayed percentile threshold in the statistical caption is clarified as
100(1-f), where f is the nominal selected fraction; stored ranks use 0–1 units.

root describes the final portable package. The original and packaged hashes
