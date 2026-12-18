#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WP6 历史活动协变量 (GEAR1 '平滑地震活动' 的类比; 预注册 v0.2 第 3 节) 与训练期结局.
只读事件表的 RGI 7.0 编号与年份 (不读任何状态协变量), 合并到单元清单上:
- hist_kernel: 1900-2015 年有事件的冰川 (同一冰川只计 1 次), 以高斯核 (带宽 25 km) 平滑到每个单元中心,
  不含单元自身 (自身是否有过事件另列 own_hist). 主检验的预测集只含 own_hist == 0 的冰川, 因此不会泄漏结局.
- y_train: 2000 年以前无事件、2000-2015 年至少一次 -> 1; 2000-2015 年无事件且 2000 年前无事件 -> 0; 2000 年前有事件 -> NaN (训练集外).
- y_test: 2016 年以前无事件 (own_hist == 0) 的冰川中, 2016-2025 年至少一次 -> 1, 否则 0; 其余 NaN.
注意: 本脚本生成结局标签. 预注册冻结前只运行带 --no-outcome 的模式 (只算 hist_kernel 与 own_hist, 不写 y_train/y_test).
输出 WP6/cov/history.csv (或 history_outcome.csv)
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

import sys
import numpy as np, pandas as pd

W = _data_path('WP6'); DD = _data_path('data_open')
BW = 25.0
U = pd.read_csv(f'{W}/units.csv', dtype={'o1region': str})
x = pd.ExcelFile(f'{DD}/bashkova2026/glacier_breakoff_database.xlsx')
B = pd.concat([x.parse(s) for s in x.sheet_names if s != 'References'], ignore_index=True)
B['year'] = pd.to_numeric(B.year, errors='coerce')
A7 = pd.read_csv(f'{DD}/RGI2000-v7.0-G-global-attributes.csv', usecols=['rgi_id', 'cenlon', 'cenlat'])
B = B.merge(A7, left_on='rgi_v7_id', right_on='rgi_id', how='inner')       # 有效 RGI 7.0 编号
B = B[B.year.notna()]
hist = B[B.year <= 2015].drop_duplicates('rgi_v7_id')                         # 1900-2015, 每冰川 1 次 (含研究单元以外的冰川)
own = U.rgi_id.isin(hist.rgi_v7_id).values
lat0 = np.radians(U.cenlat.values)
k = np.zeros(len(U))
for lo, la, gid in zip(hist.cenlon.values, hist.cenlat.values, hist.rgi_v7_id.values):
    d = 6371 * np.hypot(np.radians(U.cenlat.values - la), np.radians(U.cenlon.values - lo) * np.cos(lat0))
    w = np.exp(-0.5 * (d / BW) ** 2)
    w[U.rgi_id.values == gid] = 0.0                                           # 不含自身
    k += w
out = pd.DataFrame({'rgi_id': U.rgi_id, 'own_hist': own.astype(int), 'hist_kernel': k, 'log_hist_kernel': np.log1p(k)})
if '--no-outcome' in sys.argv:
    out.to_csv(f'{W}/cov/history.csv', index=False)
    print(f'history covariate only (no outcome written): own_hist={int(own.sum())} units; hist_kernel>0.01: {int((k > 0.01).sum())}')
else:
    pre2000 = set(B[B.year < 2000].rgi_v7_id); trn = set(B[B.year.between(2000, 2015)].rgi_v7_id); tst = set(B[B.year.between(2016, 2025)].rgi_v7_id)
    g = U.rgi_id
    out['y_train'] = np.where(g.isin(pre2000), np.nan, g.isin(trn).astype(float))
    out['y_test'] = np.where(own, np.nan, g.isin(tst).astype(float))
    out.to_csv(f'{W}/cov/history_outcome.csv', index=False)
    print(f'y_train: {int(np.nansum(out.y_train))} positives of {int(out.y_train.notna().sum())} | y_test: {int(np.nansum(out.y_test))} positives of {int(out.y_test.notna().sum())}')
