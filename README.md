# Glacier geometry ranks reported failures within regions

Haidi Yang, Masoud Rostami, Bijan Fallah, Li-Yun Fu

Analysis and figure code, stored model outputs and figure inputs for this study. The manuscript itself is not part of this repository.

Input data and DOIs are listed in `DATA_SOURCES.txt`; the derived inputs needed for full refitting are inventoried in `data_manifest.json`; the tabular model outputs are in `Supplementary_Data/`.

To render the figures without refitting:

    python -m pip install -r requirements-figures-2026-11-18.txt
    python figure_sources/final_figures/build_figures.py --output-dir rendered

To refit the models, place the derived inputs listed in `data_manifest.json` under `$GLACIER_DATA_ROOT` and follow the WP7 pipeline. Full details are in `README.txt`.
