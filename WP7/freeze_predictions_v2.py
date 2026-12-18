#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
冻结 v2 的逐冰川预测 (在把任何 2026 年事件对应到冰川之前运行). 只用冻结的 model_v2.py / run_v2.py 与 v2 训练标签 (2000-2015).
输出 WP7/prospective/pred_frozen_v2.csv: 检验期风险集 (2016 年前无事件) 的全部单元,
  B0 (人口), B1 (+面积), B2 (+几何), FULL (+冰床/气候/高程变化) 的 10 年期概率与区内百分位 (严格小于的比例).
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

import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys
import numpy as np, pandas as pd
sys.path.insert(0, _code_path('WP7')); sys.path.insert(0, _code_path('WP6'))
import model_v2 as M
import run_v2 as R

B, L, Y = R.real()
pan = M.Panel(B, Y)
orig = B.order[pan.te_u]
out = pd.DataFrame({'rgi_id': L.rgi_id.values[orig], 'o2region': B.regions[pan.rc_te],
                    'had_event_2016_2025': (pan.yte == 1).astype(int)})
for k in ('B0', 'B1', 'B2', 'FULL'):
    r = pan.fit_cv(M.SPECS[k])
    out[f'p10_{k}'] = r['p10']
    out[f'pct_{k}'] = pd.Series(r['p10']).groupby(out.o2region.values).rank(method='min').sub(1).values / out.groupby('o2region').o2region.transform('size').values
    M.log(f'{k}: C={r["C"]}')
os.makedirs(f'{M.W7}/prospective', exist_ok=True)
out.to_csv(f'{M.W7}/prospective/pred_frozen_v2.csv', index=False)
M.log(f'saved {len(out)} units')
