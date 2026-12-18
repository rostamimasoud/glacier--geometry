"""Shared loaders for the v2 figures (style, colours and save() come from figure_common.py)."""
import json
import numpy as np
import pandas as pd
from figure_common import plt, save, panel, clean, ROOT, DATA, FIGURES, BLUE, ORANGE, TEAL, DARK, GRAY, LIGHT, CATEGORY_COLORS

MODEL_LABEL = {'B0': 'Population', 'B1': '+ Area', 'B2': '+ Geometry', 'FULL': '+ Glacier state'}
MODEL_COLOR = {'B0': '#8C99A3', 'B1': '#D9B768', 'B2': BLUE, 'FULL': ORANGE}
REGIONS = {'01': 'Alaska', '02': 'W. Canada / USA', '08': 'Scandinavia', '11': 'Central Europe', '12': 'Caucasus / Middle East',
           '13': 'Central Asia', '14': 'South Asia West', '15': 'South Asia East', '16': 'Low Latitudes', '17': 'Southern Andes'}


def J(name):
    return json.loads((DATA / name).read_text())


def units():
    return pd.read_csv(DATA / 'units_v2.csv.gz', dtype={'o1region': str, 'o2region': str})


def test_events():
    T = pd.read_csv(DATA / 'test_events_v2.csv')
    T['type'] = T['type'].fillna('')
    return T


def g_ladder():
    m = J('main.json')
    return {k: v['all'] for k, v in m['ladder'].items()}


def caption(store, key, title, text):
    store[key] = dict(title=title, text=text)


def write_captions(store, name):
    (FIGURES / f'captions_{name}.json').write_text(json.dumps(store, indent=2, ensure_ascii=False) + '\n')
