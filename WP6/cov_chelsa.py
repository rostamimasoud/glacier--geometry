#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP6 协变量: 末端年均气温 T_term (预注册 v0.2 第 3 节). 沿用 H1 的方法与代码 (WP4/compute_h1_cold.py: CHELSA V2.1 bio1 1981-2010,
按 strip 区间匿名读取; CHELSA 自带地形 dem_latlong 订正):
    T_term = bio1(末端像元) - 6.5 K/km * (zmin_RGI7 - z_CHELSA(像元))
末端像元 = RGI 7.0 termlon/termlat (缺失时用中心点). 全部单元, 不读事件表. 输出 WP6/cov/chelsa_tterm.csv
"""

# Portable release adaptation (2026-11-02): path configuration only.
from pathlib import Path as _Path
import os as _os
_CODE_ROOT = _Path(__file__).resolve().parents[1]
_DATA_ROOT = _Path(_os.environ.get('GLACIER_DATA_ROOT', str(_CODE_ROOT / 'data'))).expanduser().resolve()
def _data_path(relative=''):
    return str(_DATA_ROOT / relative)
def _code_path(relative=''):
    return str(_CODE_ROOT / relative)

import sys, time
import numpy as np, pandas as pd
sys.path.insert(0, _code_path('WP4'))
import compute_h1_cold as H1

W = _data_path('WP6')
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
U = pd.read_csv(f'{W}/units.csv', dtype={'o1region': str})
lon = U.termlon.where(U.termlon.notna(), U.cenlon).values
lat = U.termlat.where(U.termlat.notna(), U.cenlat).values
rows, cols = H1.pix_rc(lon, lat)
pix = set(zip(rows.tolist(), cols.tolist()))
log(f'{len(U)} units, {len(pix)} distinct CHELSA pixels, {len(set(rows.tolist()))} strips')
t0 = time.time(); b1 = H1.read_bio1(pix); log(f'bio1 read {time.time() - t0:.0f}s')
t0 = time.time(); dem, meta = H1.read_dem(pix); log(f'CHELSA dem read {time.time() - t0:.0f}s', meta)
U['bio1_C'] = [b1[(r, c)] for r, c in zip(rows, cols)]
U['z_chelsa'] = [dem[(r, c)] for r, c in zip(rows, cols)]
U['T_term'] = U.bio1_C - 6.5 / 1000.0 * (U.zmin_m - U.z_chelsa)
U[['rgi_id', 'bio1_C', 'z_chelsa', 'T_term']].to_csv(f'{W}/cov/chelsa_tterm.csv', index=False)
log('DONE | missing T_term', int(U.T_term.isna().sum()), '| quantiles 5/50/95', np.round(U.T_term.quantile([.05, .5, .95]).values, 2).tolist())
