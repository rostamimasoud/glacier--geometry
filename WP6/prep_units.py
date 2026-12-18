#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP6 研究单元清单 (预注册 v0.2 第 2 节): RGI 7.0, 面积 >= 0.1 km2, 非海洋末端, O1 区 01/02/08/11/12/13/14/15/16/17.
只用 RGI 7.0 属性; 不读事件表. 输出 WP6/units.csv (含 RGI 7.0 几何属性, 后续协变量按 rgi_id 合并).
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

import pandas as pd

REG = ['01', '02', '08', '11', '12', '13', '14', '15', '16', '17']
A = pd.read_csv(_data_path('data_open/RGI2000-v7.0-G-global-attributes.csv'), dtype={'o1region': str, 'o2region': str},
                usecols=['rgi_id', 'o1region', 'o2region', 'area_km2', 'term_type', 'surge_type', 'cenlon', 'cenlat', 'termlon', 'termlat',
                         'zmin_m', 'zmax_m', 'zmed_m', 'slope_deg', 'aspect_deg', 'lmax_m', 'src_date'])
U = A[A.o1region.isin(REG) & (A.area_km2 >= 0.1) & (A.term_type != 1)].sort_values('rgi_id').reset_index(drop=True)
U.to_csv(_data_path('WP6/units.csv'), index=False)
print(len(U), 'units; by O1:', U.o1region.value_counts().sort_index().to_dict(), '| O2 regions:', U.o2region.nunique())
