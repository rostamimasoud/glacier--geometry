#!/usr/bin/env python3
"""Extract the stored predictor values of the glacier shown in Fig. 1a (Langtang Lirung, RGI2000-v7.0-G-15-05732) for the
evaluation window, from the derived covariate tables listed in ../../../data_manifest.json.

  GLACIER_DATA_ROOT=/path python analysis/extract_fig1a_case.py      writes data/fig1a_case.json

Values are the model inputs for the 2016-2025 window (no new computation): CHELSA terminus temperature, the 1996-2015
summer warming trend, the 2010-2014 elevation-change rate and its change from 2005-2009, population within 50 km and the
IceBoost bed slopes."""
import hashlib, json, os
from pathlib import Path
import pandas as pd

ROOT = Path(os.environ['GLACIER_DATA_ROOT']).expanduser().resolve()
OUT = Path(__file__).resolve().parents[1] / 'data' / 'fig1a_case.json'
GID = 'RGI2000-v7.0-G-15-05732'
SRC = {'windows': 'WP7/cov/cov_windows_v2.csv', 'chelsa': 'WP6/cov/chelsa_tterm.csv', 'iceboost': 'WP6/cov/iceboost_scale.csv',
       'pop': 'WP6/cov/climate_pop_dhdt.csv'}
row = {k: pd.read_csv(ROOT / v).set_index('rgi_id').loc[GID] for k, v in SRC.items()}
rec = {'rgi_id': GID, 'window': 'evaluation (2016-2025)',
       'terminus_temperature_C': round(float(row['chelsa']['T_term']), 2),
       'warming_trend_K_per_decade': round(float(row['windows']['warm20_TE']), 2),
       'elevation_change_rate_m_per_yr': round(float(row['windows']['dhdt_P3']), 2),
       'change_in_rate_m_per_yr': round(float(row['windows']['dhdt_P3'] - row['windows']['dhdt_P2']), 2),
       'population_within_50km': int(round(float(row['pop']['pop50']))),
       'bed_slope_mean_deg': round(float(row['iceboost']['bed_slope100_mean']), 1),
       'bed_slope_lower_third_deg': round(float(row['iceboost']['bed_slope100_lower']), 1),
       'sources': {v: hashlib.sha256((ROOT / v).read_bytes()).hexdigest() for v in SRC.values()}}
OUT.write_text(json.dumps(rec, indent=1) + '\n')
print(json.dumps(rec, indent=1))
